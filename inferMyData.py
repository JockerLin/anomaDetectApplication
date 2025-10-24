import torch
import cv2
import numpy as np
from pathlib import Path
# from anomalib.models.image.patchcore import PatchcoreLightning
from anomalib.deploy import TorchInferencer
from torchvision import transforms
import matplotlib.pyplot as plt
import os
import math
import csv

def load_model(model_path, device="cuda"):
    """加载 PatchCore 训练好的模型"""
    inferencer = TorchInferencer(path=model_path, device=device)
    return inferencer

def infer_image(inferencer, image_path, save_path=None):
    """对单张图片进行推理"""
    # 读取图像
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"无法读取图像: {image_path}")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_height, original_width = image_rgb.shape[:2]

    # 执行推理
    predictions = inferencer.predict(image_rgb)

    # 获取结果并调整大小
    anomaly_map = predictions["anomaly_map"]
    if anomaly_map.requires_grad:
        anomaly_map = anomaly_map.detach()
    anomaly_map = anomaly_map.squeeze().cpu().numpy()

    anomaly_map = cv2.resize(anomaly_map, (original_width, original_height))

    anomaly_mask = predictions["pred_mask"]
    if anomaly_mask.requires_grad:
        anomaly_mask = anomaly_mask.detach()
    anomaly_mask = anomaly_mask.squeeze().cpu().numpy()

    # 创建掩码轮廓
    mask_binary = (anomaly_mask > 0.5).astype(np.uint8) * 255
    mask_binary = cv2.resize(mask_binary, (original_width, original_height))
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 创建叠加图
    overlay = image_rgb.copy()
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)  # 蓝色轮廓

    # 创建半透明mask
    mask_overlay = np.zeros_like(image_rgb)
    cv2.drawContours(mask_overlay, contours, -1, (255, 0, 0), -1)

    # 叠加原始图像和mask
    alpha = 0.3
    result = cv2.addWeighted(overlay, 1, mask_overlay, alpha, 0)

    # 可视化结果
    plt.figure(figsize=(12, 6))

    # 原始图像+缺陷轮廓
    plt.subplot(1, 2, 1)
    plt.title("Original Image with Defects")
    plt.imshow(result)
    plt.axis('off')

    # 异常图
    plt.subplot(1, 2, 2)
    plt.title("Anomaly Map")
    plt.imshow(anomaly_map, cmap='hot')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.axis('off')

    # 保存或显示图像
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()

    return

def batch_infer_simple(model_path, image_dir, save_dir=None):
    """批量推理整个目录"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inferencer = load_model(model_path, device=device)

    image_dir = Path(image_dir)
    image_paths = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.bmp"))
    print(f"共检测到 {len(image_paths)} 张图片")

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        save_path = Path(save_dir) / f"{img_path.stem}_result.png"
        infer_image(inferencer, img_path, save_path=save_path)

# 新增：根据 inferencer 的预测构建合并结果（不修改 infer_image）
def _create_combined_image_from_predictions(image_rgb, predictions):
    """
    返回一个 RGB numpy 图像：左半为 原图+mask 叠加，右半为热力图（彩色）。
    """
    original_height, original_width = image_rgb.shape[:2]

    anomaly_map = predictions["anomaly_map"].squeeze().cpu().numpy()
    anomaly_map_resized = cv2.resize(anomaly_map, (original_width, original_height))

    anomaly_mask = predictions["pred_mask"].squeeze().cpu().numpy()
    mask_binary = (anomaly_mask > 0.5).astype(np.uint8) * 255
    mask_binary = cv2.resize(mask_binary, (original_width, original_height))
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = image_rgb.copy()
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

    mask_overlay = np.zeros_like(image_rgb)
    cv2.drawContours(mask_overlay, contours, -1, (255, 0, 0), -1)
    alpha = 0.3
    left = cv2.addWeighted(overlay, 1, mask_overlay, alpha, 0)

    # 将 anomaly_map 转为彩色图 (0-255)
    norm_map = np.clip(anomaly_map_resized, 0, 1)
    cmap = plt.get_cmap("hot")
    colored = (cmap(norm_map)[:, :, :3] * 255).astype(np.uint8)  # RGB

    # 合并左右图像
    combined = np.concatenate([left, colored], axis=1)  # H x (2W) x 3
    return combined


# 修改 batch_infer：保持 infer_image 不变，新增内存合成并生成大图与记录文件
def batch_infer(model_path, image_dir, save_dir=None, thumb_max_width=512, cols=4):
    """批量推理整个目录，并生成一张记录所有结果的大图和一份 CSV 记录"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inferencer = load_model(model_path, device=device)

    image_dir = Path(image_dir)
    image_paths = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png")))
    n = len(image_paths)
    print(f"共检测到 {n} 张图片")

    save_dir = Path(save_dir) if save_dir else Path("./results")
    save_dir.mkdir(parents=True, exist_ok=True)

    summary = []  # 列表记录 (filename, score, saved_path)

    thumbs = []  # 存放缩略图和文本信息

    for img_path in image_paths:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"无法读取: {img_path}, 跳过")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # 获取预测（用于 score 和 mask/map）
        predictions = inferencer.predict(img_rgb)

        # 尝试读取 anomaly score（字段名兼容处理）
        score = None
        for key in ("anomaly_score", "score", "pred_score", "image_score"):
            if key in predictions:
                val = predictions[key]
                try:
                    score = float(val.cpu().item()) if hasattr(val, "cpu") else float(val)
                except Exception:
                    try:
                        score = float(val)
                    except Exception:
                        score = None
                break
        if score is None:
            # 有些 inferencer 返回字典嵌套
            if "scores" in predictions:
                try:
                    score = float(predictions["scores"][0])
                except Exception:
                    score = None

        # 生成内存中的合并结果图
        combined = _create_combined_image_from_predictions(img_rgb, predictions)

        # 保存单张合并结果（BGR）
        single_save = save_dir / f"{img_path.stem}_result.png"
        cv2.imwrite(str(single_save), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

        # 记录 summary
        summary.append((img_path.name, score if score is not None else "", str(single_save)))

        # 生成缩略图（保持纵横比，按最大宽度）
        h, w = combined.shape[:2]
        scale = min(1.0, thumb_max_width / w)
        tw, th = int(w * scale), int(h * scale)
        thumb = cv2.resize(combined, (tw, th))
        thumbs.append((thumb, img_path.name, score))

        # 仍然调用原 infer_image（保持不变）以兼容用户原有保存行为（可选）
        try:
            infer_image(inferencer, img_path, save_path=str(save_dir / f"{img_path.stem}_plt.png"))
        except Exception:
            # 不阻塞主流程
            pass

    # 写 CSV 记录
    csv_path = save_dir / "batch_summary.csv"
    with open(csv_path, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "score", "result_path"])
        for row in summary:
            writer.writerow(row)

    # 生成大图：网格排列缩略图并在下方写 filename 和 score
    if len(thumbs) == 0:
        print("没有生成任何缩略图。")
        return

    n = len(thumbs)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    pad = 10
    text_h = 24

    # 统一列宽和行高（以第一列最大宽度、最大高度为基准）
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

    canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255  # 白底

    y = pad
    idx = 0
    for r in range(rows):
        x = pad
        for c in range(cols):
            if idx >= n:
                break
            thumb, name, score = thumbs[idx]
            th, tw = thumb.shape[:2]
            # 放置缩略图在 (y, x)
            canvas[y:y+th, x:x+tw] = thumb
            # 写文本（文件名 和 score）
            label = f"{name}  score:{'' if score=='' or score is None else f'{score:.4f}'}"
            txt_y = y + th + int(text_h*0.8)
            cv2.putText(canvas, label, (x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
            x += col_widths[c] + pad
            idx += 1
        y += row_heights[r]

    batch_save = save_dir / "batch_result.png"
    cv2.imwrite(str(batch_save), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    print(f"已保存单图至: {save_dir}，汇总图: {batch_save}，记录: {csv_path}")

if __name__ == "__main__":
    os.environ["TRUST_REMOTE_CODE"] = "1"

    model_path = r"./results/Patchcore/custom/latest/weights/torch/model.pt"  # 训练生成的模型
    image_dir = r"./dataset_root/Test/NG"  # 要推理的图像文件夹
    save_dir = r"./results/251023/"  # 保存推理结果

    batch_infer(model_path, image_dir, save_dir)
