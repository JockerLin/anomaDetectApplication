异常检测效果对比

win+py
环境配置：

lib: https://github.com/open-edge-platform/anomalib

用conda 安装相关依赖后
使用 pip install -e . 本地安装源码可调

fastflow无gt_mask训练不了的问题
需要修改fastflow\lightning_model.py configure_evaluator功能行205-214，添加flag：strict=False，这样在缺少验证gt_mask时就不会被严格评估，也不会报错。
我在 2.3.0-dev 上验证了它有效。
origin:


```python
image_auroc = AUROC(fields=["pred_score", "gt_label"], prefix="image_")
pixel_auroc = AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_")
val_metrics = [image_auroc, pixel_auroc]

# test_metrics
image_auroc = AUROC(fields=["pred_score", "gt_label"], prefix="image_")
image_f1score = F1Score(fields=["pred_label", "gt_label"], prefix="image_")
pixel_auroc = AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_")
pixel_f1score = F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_")
```

modify:
```python
image_auroc = AUROC(fields=["pred_score", "gt_label"], prefix="image_", strict=False)
pixel_auroc = AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False)
val_metrics = [image_auroc, pixel_auroc]

# test_metrics
image_auroc = AUROC(fields=["pred_score", "gt_label"], prefix="image_", strict=False)
image_f1score = F1Score(fields=["pred_label", "gt_label"], prefix="image_", strict=False)
pixel_auroc = AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_", strict=False)
pixel_f1score = F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_", strict=False)
```