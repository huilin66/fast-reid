# 模型导出记录（Export Notes）

## ⚙️ 训练

配置：`configs/signboard/bagtricks_R50.yml`（数据集 Signboard）

```bash
# 在 fast-reid 仓库根目录下执行
python tools/train_net.py --config-file configs/signboard/bagtricks_R50.yml
```

- 训练日志与权重输出至 `OUTPUT_DIR`（`tools/logs/market1501/bagtricks_R50/`，含
  `model_best.pth` / `model_final.pth` / 中间 checkpoint / `metrics.json` / `log.txt`）
- 最终指标：Signboard Rank-1 94.47 / Rank-5 97.81 / Rank-10 98.20 / mAP 91.52

## ✅ 验证（eval）

对应 `demo.ipynb`：

```bash
# 在 fast-reid 仓库根目录下执行
python tools/train_net.py --eval-only \
    --config-file configs/signboard/bagtricks_R50.yml \
    MODEL.WEIGHTS /data/huilin/projects/fast-reid/tools/logs/market1501/bagtricks_R50/model_best.pth
```

- 评估日志在 `logs/market1501/bagtricks_R50/log.txt`（与其配套的 `config.yaml` 为 eval 配置：`NUM_CLASSES: 0`，`WEIGHTS` 指向上面的 `model_best.pth`）

## 🚀 导出

## `outputs/onnx_model/isds.onnx`（最终部署的 ReID 模型）

由 bagtricks_R50 训练好的 `model_best.pth` 通过 `tools/deploy/onnx_export.py` 导出，
与部署侧各 `reid_model.onnx` 逐字节一致（md5 `b1a6e7e1bb37b227d71f966256fde38b`）。

```bash
# 在 fast-reid 仓库根目录下执行
python tools/deploy/onnx_export.py \
    --config configs/signboard/bagtricks_R50.yml \
    --name isds \
    --output outputs/onnx_model \
    --opts MODEL.WEIGHTS /data/huilin/projects/fast-reid/tools/logs/market1501/bagtricks_R50/model_best.pth
```

- **config**：`configs/signboard/bagtricks_R50.yml`（数据集 Signboard，`OUTPUT_DIR: logs/market1501/bagtricks_R50`）
- **权重来源**：`tools/logs/market1501/bagtricks_R50/model_best.pth`
- **导出工具**：`tools/deploy/onnx_export.py`

## `outputs/onnx_model/msmt_sbs_R101-ibn.onnx`

参考导出（MSMT17 预训练 sbs_R101-ibn，来自 FastReID Model Zoo），非本仓库训练产物。
