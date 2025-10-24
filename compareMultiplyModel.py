from omegaconf import OmegaConf
from anomalib.engine import Engine
from anomalib.models import get_model
from anomalib.data import get_datamodule
import multiprocessing
from pathlib import Path

from anomalib.data import Folder  # 在 v2.x 中，可能使用 Folder datamodule
from lightning.pytorch.callbacks import EarlyStopping

# 移除对 inferMyData.batch_infer 的外部依赖，改为文件内实现
# from inferMyData import batch_infer
import time
import glob
import os

# 新增本文件内推理所需的依赖
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import math
from anomalib.deploy import TorchInferencer

# ----- 寻找导出模型路径 -----
def _find_exported_path(export_ret):
    if export_ret:
        if isinstance(export_ret, (str, Path)):
            return str(export_ret)
        if isinstance(export_ret, (list, tuple)) and len(export_ret) > 0:
            return str(export_ret[0])
    candidates = list(Path(".").rglob("*.pt")) + list(Path(".").rglob("*.pth"))
    for name in ("export.pt", "model.pt", "exported_model.pt"):
        p = Path(name)
        if p.exists():
            return str(p)
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(candidates[0])
    return None

def train_myself_data():
    # 1️⃣ 模型配置路径与加载（保留配置文件名用于结果命名）
    model_cfg_path = Path("./examples/configs/model/fastflow.yaml")
    config_model = OmegaConf.load(model_cfg_path)

    root_dir = Path("./dataset_root")

    # 2️⃣ 创建数据配置
    data_cfg = OmegaConf.create({
        "class_path": "anomalib.data.Folder",
        "init_args": {
            "name":"DianFeng",
            "root": str(root_dir),
            "normal_dir": "Train",
            "abnormal_dir": "Test/NG",
            "normal_test_dir": "Test/OK",
            "train_batch_size": 16,
            "eval_batch_size": 16,
            "num_workers": 0,
        }
    })

    # 3️⃣ Trainer 配置
    if "trainer" not in config_model:
        trainer_cfg = OmegaConf.create({
            "trainer": {
                "max_epochs": 5,
                "accelerator": "auto",
                "devices": 1,
                "callbacks": None
            }
        })
    else:
        trainer_cfg = {}

    metrics_cfg = OmegaConf.create({"metrics": {
            "image": ["AUROC", "F1Score"],
            "pixel": [],
            "threshold": {
                "method": "adaptive",
                "manual_image": None,
                "manual_pixel": None
            }
        }})

    # 4️⃣ 合并配置
    config = OmegaConf.merge(config_model, {"data": data_cfg}, trainer_cfg, metrics_cfg)

    # 5️⃣ 初始化模型和数据
    model = get_model(config.model)
    datamodule = get_datamodule(config)

    # 从 trainer_cfg 中读取 max_epochs（fallback 为 5）
    max_epochs = 5

    # 6️⃣ 启动训练引擎
    engine = Engine(
        max_epochs=max_epochs,
        enable_model_summary=True,
    )

    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)

    # 导出 torch 可直接推理（尝试捕获返回路径）
    try:
        export_ret = engine.export(model=model, export_type="torch")
    except Exception:
        export_ret = None



    model_path = _find_exported_path(export_ret)
    if model_path is None:
        print("未找到导出的推理模型文件。请手动提供 model_path 给 validate_inference。")
        return

    # 指定 OK 与 NG 文件夹（相对于 root_dir）
    ok_dir = root_dir / "Test" / "OK"
    ng_dir = root_dir / "Test" / "NG"

    # 统一保存到 validation_results 目录（不再按子目录区分）
    validation_save = Path("./validation_results")
    validation_save.mkdir(parents=True, exist_ok=True)

    # 构造输出名使用 config 文件名 + max_epochs + OK/NG
    model_base = model_cfg_path.stem

    if ok_dir.exists():
        batch_infer(model_path, str(ok_dir), save_dir=str(validation_save), tag=f"{model_base}_{max_epochs}_OK")
    else:
        print(f"OK 目录不存在: {ok_dir}")

    if ng_dir.exists():
        batch_infer(model_path, str(ng_dir), save_dir=str(validation_save), tag=f"{model_base}_{max_epochs}_NG")
    else:
        print(f"NG 目录不存在: {ng_dir}")

    print(f"推理验证完成，结果保存在: {validation_save}")

def load_model(model_path, device="cuda"):
    """加载已导出的推理模型（TorchInferencer）"""
    inferencer = TorchInferencer(path=model_path, device=device)
    return inferencer

def _safe_get(predictions, key):
    """安全获取 predictions 中的字段，优先使用索引，再尝试属性访问。"""
    try:
        return predictions[key]
    except Exception:
        return getattr(predictions, key, None)

def _to_numpy(x):
    """把 tensor 或 numpy 转为 numpy 数组（不改变输入如果已是 numpy）。"""
    if x is None:
        return None
    try:
        # torch tensor
        if hasattr(x, "detach") and hasattr(x, "cpu"):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    # 已是 numpy
    return np.array(x)

def _create_combined_image_from_predictions(image_rgb, predictions, mask_threshold=0.5, cmap_name="hot", overlay_color=(255,0,0), alpha=0.3):
    """
    返回合并图像：左半为 原图+mask 叠加，右半为热力图（RGB numpy）。
    使用安全访问，不会触发 dataclass 的迭代/深拷贝。
    """
    original_height, original_width = image_rgb.shape[:2]

    anomaly_map = _safe_get(predictions, "anomaly_map")
    anomaly_mask = _safe_get(predictions, "pred_mask")

    anomaly_map = _to_numpy(anomaly_map)
    anomaly_mask = _to_numpy(anomaly_mask)

    if anomaly_map is None:
        raise RuntimeError("无法从 predictions 中获取 anomaly_map 字段。")
    if anomaly_mask is None:
        # 如果没有 pred_mask，构造空 mask（全 0）
        anomaly_mask = np.zeros_like(anomaly_map)

    # squeeze 兼容
    try:
        anomaly_map = np.squeeze(anomaly_map)
    except Exception:
        pass
    try:
        anomaly_mask = np.squeeze(anomaly_mask)
    except Exception:
        pass

    # 调整尺寸
    anomaly_map_resized = cv2.resize(anomaly_map, (original_width, original_height))
    mask_binary = (anomaly_mask > mask_threshold).astype(np.uint8) * 255
    mask_binary = cv2.resize(mask_binary, (original_width, original_height))

    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = image_rgb.copy()
    if len(contours) > 0:
        cv2.drawContours(overlay, contours, -1, overlay_color, 2)

    mask_overlay = np.zeros_like(image_rgb)
    if len(contours) > 0:
        cv2.drawContours(mask_overlay, contours, -1, overlay_color, -1)

    left = cv2.addWeighted(overlay, 1, mask_overlay, alpha, 0)

    # normalize anomaly_map to [0,1]
    norm_map = anomaly_map_resized.astype(np.float32)
    if norm_map.max() > 1.0 or norm_map.min() < 0.0:
        norm_map = (norm_map - norm_map.min()) / (norm_map.max() - norm_map.min() + 1e-8)
    cmap = plt.get_cmap(cmap_name)
    colored = (cmap(norm_map)[:, :, :3] * 255).astype(np.uint8)

    combined = np.concatenate([left, colored], axis=1)
    return combined

def batch_infer(model_path, image_dir, save_dir=None, thumb_max_width=512, cols=4, tag=None):
    """
    简化版批量推理（只输出一张合并图）。
    - 如果提供 tag，则输出文件名为 <tag>.png（满足：config名 + epoch + OK/NG）
    - 所有结果均保存在同一 save_dir（validation_results）
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inferencer = load_model(model_path, device=device)

    image_dir = Path(image_dir)
    image_paths = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png")))
    n = len(image_paths)
    print(f"共检测到 {n} 张图片 in {image_dir}")

    if n == 0:
        print("目录中没有图片，跳过。")
        return None

    save_dir = Path(save_dir) if save_dir else Path("./results")
    save_dir.mkdir(parents=True, exist_ok=True)

    thumbs = []

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"无法读取: {img_path}, 跳过")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        predictions = inferencer.predict(img_rgb)

        # 尝试从 predictions 提取得分（兼容多种返回格式）
        score = None
        for key in ("anomaly_score", "score", "pred_score", "image_score"):
            val = None
            try:
                val = predictions[key]
            except Exception:
                val = getattr(predictions, key, None)
            if val is None:
                continue
            try:
                score = float(val.cpu().item()) if hasattr(val, "cpu") else float(val)
            except Exception:
                try:
                    score = float(val)
                except Exception:
                    score = None
            if score is not None:
                break
        if score is None:
            try:
                vals = None
                try:
                    vals = predictions["scores"]
                except Exception:
                    vals = getattr(predictions, "scores", None)
                if vals is not None:
                    first = vals[0]
                    score = float(first.cpu().item()) if hasattr(first, "cpu") else float(first)
            except Exception:
                score = None

        combined = _create_combined_image_from_predictions(img_rgb, predictions)
        h, w = combined.shape[:2]
        scale = min(1.0, thumb_max_width / w)
        tw, th = int(w * scale), int(h * scale)
        thumb = cv2.resize(combined, (tw, th))
        thumbs.append((thumb, img_path.name, score))

    # 生成大图：网格排列缩略图并在下方写 filename 和 score
    n = len(thumbs)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    pad = 10
    text_h = 20

    col_widths = []
    row_heights = []
    for c in range(cols):
        maxw = 0
        for r in range(rows):
            idx = r * cols + c
            if idx < n:
                w = thumbs[idx][0].shape[1]
                if w > maxw:
                    maxw = w
        col_widths.append(maxw)
    for r in range(rows):
        maxh = 0
        for c in range(cols):
            idx = r * cols + c
            if idx < n:
                h = thumbs[idx][0].shape[0]
                if h > maxh:
                    maxh = h
        row_heights.append(maxh + text_h + pad)

    total_w = sum(col_widths) + pad * (cols + 1)
    total_h = sum(row_heights) + pad * (rows + 1)

    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255

    y = pad
    idx = 0
    for r in range(rows):
        x = pad
        for c in range(cols):
            if idx >= n:
                break
            thumb, name, score = thumbs[idx]
            th, tw = thumb.shape[:2]
            canvas[y:y+th, x:x+tw] = thumb
            label = f"{name}  score:{'' if score=='' or score is None else f'{score:.4f}'}"
            txt_y = y + th + int(text_h*0.8)
            cv2.putText(canvas, label, (x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)
            x += col_widths[c] + pad
            idx += 1
        y += row_heights[r]

    # 输出文件名：如果提供 tag，则直接使用 tag 作为文件名（满足用户命名要求）
    if tag:
        out_name = f"{tag}.png"
    else:
        model_name = Path(model_path).stem
        inferred_tag = "OK" if "OK" in image_dir.name.upper() else ("NG" if "NG" in image_dir.name.upper() else image_dir.name)
        out_name = f"{model_name}_{inferred_tag}.png"

    out_path = save_dir / out_name
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    print(f"已保存合并图: {out_path} （包含 {n} 张缩略图）")
    return str(out_path)

def train_all_models():
    model_configs_dir = Path("./examples/configs/model2/")
    model_configs = list(model_configs_dir.glob("*.yaml"))

    for model_cfg_path in model_configs:
        print(f"正在处理模型配置: {model_cfg_path.name}")
        try:
            # 加载模型配置
            config_model = OmegaConf.load(model_cfg_path)

            root_dir = Path("./dataset_root")

            # 创建数据配置
            data_cfg = OmegaConf.create({
                "class_path": "anomalib.data.Folder",
                "init_args": {
                    "name": "DianFeng",
                    "root": str(root_dir),
                    "normal_dir": "Train",
                    "abnormal_dir": "Test/NG",
                    "normal_test_dir": "Test/OK",
                    "train_batch_size": 16,
                    "eval_batch_size": 16,
                    "num_workers": 0,
                }
            })

            # Trainer 配置
            if "trainer" not in config_model:
                trainer_cfg = OmegaConf.create({
                    "trainer": {
                        "max_epochs": 30,
                        "accelerator": "auto",
                        "devices": 1,
                        "callbacks": None
                    }
                })
            else:
                trainer_cfg = {}

            metrics_cfg = OmegaConf.create({"metrics": {
                "image": ["AUROC", "F1Score"],
                "pixel": [],
                "threshold": {
                    "method": "adaptive",
                    "manual_image": None,
                    "manual_pixel": None
                }
            }})

            # 合并配置
            config = OmegaConf.merge(config_model, {"data": data_cfg}, trainer_cfg, metrics_cfg)

            # 初始化模型和数据
            model = get_model(config.model)
            datamodule = get_datamodule(config)

            # 从 trainer_cfg 中读取 max_epochs（fallback 为 5）
            max_epochs = 30
            try:
                max_epochs = min(int(trainer_cfg.trainer.max_epochs),max_epochs)
            except Exception:
                max_epochs = 30
            # max_epochs = 30

            # 启动训练引擎
            engine = Engine(
                max_epochs=max_epochs,
                enable_model_summary=True,
            )

            engine.fit(model=model, datamodule=datamodule)
            engine.test(model=model, datamodule=datamodule)

            # 导出 torch 可直接推理
            export_ret = engine.export(model=model, export_type="torch")

            # 寻找导出模型路径
            model_path = _find_exported_path(export_ret)
            if model_path is None:
                print("未找到导出的推理模型文件。请手动提供 model_path 给 validate_inference。")
                continue

            # 指定 OK 与 NG 文件夹（相对于 root_dir）
            ok_dir = root_dir / "Test" / "OK"
            ng_dir = root_dir / "Test" / "NG"

            # 统一保存到 validation_results 目录
            validation_save = Path("./validation_results")
            validation_save.mkdir(parents=True, exist_ok=True)

            # 构造输出名使用 config 文件名 + max_epochs + OK/NG
            model_base = model_cfg_path.stem

            if ok_dir.exists():
                batch_infer(model_path, str(ok_dir), save_dir=str(validation_save), tag=f"{model_base}_{max_epochs}_OK")
            else:
                print(f"OK 目录不存在: {ok_dir}")

            if ng_dir.exists():
                batch_infer(model_path, str(ng_dir), save_dir=str(validation_save), tag=f"{model_base}_{max_epochs}_NG")
            else:
                print(f"NG 目录不存在: {ng_dir}")

            print(f"推理验证完成，结果保存在: {validation_save}")

        except Exception as e:
            print(f"处理模型配置 {model_cfg_path.name} 时发生错误: {e}")

if __name__ == "__main__":
    os.environ["TRUST_REMOTE_CODE"] = "1"
    multiprocessing.freeze_support()
    train_all_models()