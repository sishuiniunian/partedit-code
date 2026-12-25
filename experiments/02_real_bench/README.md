# 实验组 02：Real-186 真实照片跨轮次评测 & 防溢色空间配置

对应核心代码：`partedit/real_bench.py`、`partedit/bench_progress.py`、`partedit/bench_weights.py`、`configs/real_bench/exp09~exp10*.yaml`、`REAL_BENCH.md`。

## 常用命令
```bash
# 盘点 $PARTEDIT_ROOT/outputs 下所有已导出的训练权重
bash experiments/02_real_bench/run.sh inventory

# 仅核查文件与清单，不占 GPU
bash experiments/02_real_bench/run.sh dry-run --suite 01_flux_fill/main_5ep

# 使用全部可见 GPU（4 卡或 8 卡）运行 Real-186 评测
bash experiments/02_real_bench/run.sh eval --suite 01_flux_fill/main_5ep
```
默认读取 `$PARTEDIT_ROOT/datasets/real_bench_pairs/human_coarse_manifest.jsonl`（由 `setup_workspace.sh` 自动软链至 `datasets/real`）。
