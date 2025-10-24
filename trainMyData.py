import multiprocessing
from pathlib import Path

from anomalib.data import Folder  # 在 v2.x 中，可能使用 Folder datamodule
from anomalib.models import Patchcore
from anomalib.models import Fastflow
from anomalib.engine import Engine
from anomalib.post_processing import PostProcessor


def train_model():
    # 1. 数据集路径
    root_dir = Path("./dataset_root")  # 修改为你自己的数据集根目录
    # 假设数据结构为： dataset_root/train/good/* ; dataset_root/test/good/* ; dataset_root/test/defect/*

    # 2. 创建 datamodule
    datamodule = Folder(
        name="custom",
        root=root_dir,
        normal_dir="Train",
        abnormal_dir="Test/NG",
        train_batch_size=16,
        eval_batch_size=16,
        num_workers=0  # Windows 下建议设0
    )
    datamodule.setup()

    # 3. 初始化模型（Patchcore）
    model = Patchcore(
        num_neighbors=6,
        backbone="resnet18"
    )
    # model = Fastflow(
    #     backbone="resnet18",
    #     evaluator=True, # 开启后会提示gt_mask未配置，无法验证继续训练,fix 在其类方法configure_evaluator增加strict=False
    # )

    # 4. 创建训练引擎
    engine = Engine(
        max_epochs=10,
        enable_model_summary=True
    )

    # 5. 开始训练
    engine.fit(datamodule=datamodule, model=model)

    # 6. 评估 / 测试
    results = engine.test(datamodule=datamodule, model=model)
    print("Test results:", results)

    # 7. 导出模型为 Torch 格式（或 ONNX 等）
    engine.export(
        model=model,
        export_type="torch"
    )
    print("Training + export done.")

def infer_model():
    print("infer_model")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    train_model()
