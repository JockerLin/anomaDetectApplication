from omegaconf import OmegaConf
from anomalib.engine import Engine
from anomalib.models import get_model
from anomalib.data import get_datamodule
import multiprocessing
from pathlib import Path

from anomalib.data import Folder  # 在 v2.x 中，可能使用 Folder datamodule
from lightning.pytorch.callbacks import EarlyStopping

def train_mv_data():

    # 1️⃣ 加载 PatchCore 模型配置
    config_model = OmegaConf.load("./examples/configs/model/fastflow.yaml")

    # 2️⃣ 创建数据配置
    data_cfg = OmegaConf.create({
        "class_path": "anomalib.data.MVTecAD",
        "init_args": {
            "root": "./datasets/MVTecAD",
            "category": "bottle",
            "train_batch_size": 8,
            "eval_batch_size": 8,
        }
    })

    if "trainer" not in config_model:
        # 3️⃣ Trainer 配置
        trainer_cfg = OmegaConf.create({
            "trainer": {
                "max_epochs": 5,
                "accelerator": "auto",
                "devices": 1,
                "callbacks": None  # ✅ 禁用潜在冲突的 callback
            }
        })
    else:
        trainer_cfg={}

    # 4️⃣ 合并配置
    config = OmegaConf.merge(config_model, {"data": data_cfg}, trainer_cfg)

    # 5️⃣ 初始化模型和数据
    model = get_model(config.model)
    datamodule = get_datamodule(config)
    datamodule.num_workers = 0

    # 6️⃣ 清理异常 callback
    # if "callbacks" in config.trainer:
    #     config.trainer.pop("callbacks")

    # 7️⃣ 启动训练引擎
    engine = Engine(max_epochs=10,
            enable_model_summary=True)
    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)

def train_myself_data():

    # 1️⃣ 加载 PatchCore 模型配置
    config_model = OmegaConf.load("./examples/configs/model/fastflow.yaml")

    root_dir = Path("./dataset_root")  # 修改为你自己的数据集根目录
    # 假设数据结构为： dataset_root/train/good/* ; dataset_root/test/good/* ; dataset_root/test/defect/*

    # 2. 创建 datamodule
    datamodule = Folder(
        name="DianFeng",
        root=root_dir,
        normal_dir="Train",
        abnormal_dir="Test/NG",
        train_batch_size=16,
        eval_batch_size=16,
        num_workers=0  # Windows 下建议设0
    )
    datamodule.setup()


    # 2️⃣ 创建数据配置
    # data_cfg = OmegaConf.create({
    #     "class_path": "anomalib.data.MVTecAD",
    #     "init_args": {
    #         "root": "./datasets/MVTecAD",
    #         "category": "bottle",
    #         "train_batch_size": 8,
    #         "eval_batch_size": 8,
    #     }
    # })
    #
    # if "trainer" not in config_model:
    #     # 3️⃣ Trainer 配置
    #     trainer_cfg = OmegaConf.create({
    #         "trainer": {
    #             "max_epochs": 5,
    #             "accelerator": "auto",
    #             "devices": 1,
    #             "callbacks": None  # ✅ 禁用潜在冲突的 callback
    #         }
    #     })
    # else:
    #     trainer_cfg={}
    #
    # # 4️⃣ 合并配置
    # config = OmegaConf.merge(config_model, {"data": data_cfg}, trainer_cfg)
    config = config_model

    # 5️⃣ 初始化模型和数据
    model = get_model(config.model)
    # datamodule = get_datamodule(config)
    # datamodule.num_workers = 0

    # 6️⃣ 清理异常 callback
    # if "callbacks" in config.trainer:
    #     config.trainer.pop("callbacks")

    # 7️⃣ 启动训练引擎
    engine = Engine(max_epochs=30,
            enable_model_summary=True)
    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)


def train_myself_data2():
    # 1️⃣ 加载模型配置
    config_model = OmegaConf.load("./examples/configs/model/fastflow.yaml")

    root_dir = Path("./dataset_root")

    # 2️⃣ 创建数据配置
    data_cfg = OmegaConf.create({
        "class_path": "anomalib.data.Folder",
        "init_args": {
            "name":"DianFeng",
            "root": str(root_dir),
            "normal_dir": "Train",  # 正常样本文件夹
            "abnormal_dir": "Test/NG",  # 异常样本文件夹
            "normal_test_dir": "Test/good",  # 正常测试样本文件夹(可选)
            "train_batch_size": 16,
            "eval_batch_size": 16,
            "num_workers": 0,
        }
    })

    # 3️⃣ Trainer 配置
    if "trainer" not in config_model:
        # 3️⃣ Trainer 配置
        trainer_cfg = OmegaConf.create({
            "trainer": {
                "max_epochs": 5,
                "accelerator": "auto",
                "devices": 1,
                "callbacks": None  # ✅ 禁用潜在冲突的 callback
            }
        })
    else:
        trainer_cfg = {}

    metrics_cfg = OmegaConf.create({"metrics": {
            "image": ["AUROC", "F1Score"],  # 仅使用分类指标
            "pixel": [],  # 不使用分割相关指标
            "threshold": {
                "method": "adaptive",
                "manual_image": None,
                "manual_pixel": None
            }
        }})

    # 4️⃣ 合并配置
    config = OmegaConf.merge(config_model, {"data": data_cfg}, trainer_cfg,metrics_cfg)
    # config.task = "classification"

    # 5️⃣ 初始化模型和数据
    model = get_model(config.model)
    datamodule = get_datamodule(config)


    # 6️⃣ 启动训练引擎
    engine = Engine(
        max_epochs=30,
        enable_model_summary=True,
    )

    engine.fit(model=model, datamodule=datamodule)
    engine.test(model=model, datamodule=datamodule)
    # 导出torch可直接推理
    engine.export(model=model,export_type="torch")

    # engine.model()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    train_myself_data2()