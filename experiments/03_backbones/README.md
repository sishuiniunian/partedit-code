# 实验组 03：多原生编辑基座 LoRA 统一微调与评测

对应核心代码：`backbone_training/`（含 `backends.py`、`data.py`、`worker.py`、`evaluate.py`、`container.sh`、`run.sh`、`launch.sh`、`direct.sh`、`monitor.py`、`status.py`）。

## 支持任务
- `remote` 队列（默认）：`q21`、`q21_swatch`、`q2511`、`q2511_swatch`、`kontext`
- `local` 队列（`PROFILE=local`）：`sd15`、`sdxl`

## 常用命令
```bash
bash experiments/03_backbones/run.sh plan kontext
bash experiments/03_backbones/run.sh check kontext
bash experiments/03_backbones/run.sh smoke kontext
bash experiments/03_backbones/run.sh launch kontext
bash experiments/03_backbones/run.sh status
```
- 4 卡自动：`NPROC=4, GLOBAL_BATCH=8, accum=2`；8 卡自动：`NPROC=8, GLOBAL_BATCH=8, accum=1`。
- 本地 `$PARTEDIT_ROOT/models/` 中已就绪的底座权重（如 `kontext`）自动免下载复用。
- 输出目录：`$PARTEDIT_ROOT/outputs/03_backbones/`。
