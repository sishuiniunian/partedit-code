# 实验组 01：FLUX.1-Fill-dev 颜色条件注入架构对比

对应核心代码：`partedit/`、`configs/base.yaml`、`configs/exp01~exp08.yaml`、`run_all.sh`、`run_continue_20ep.sh`。

## 所需模型
- `black-forest-labs/FLUX.1-dev`（VAE `ae.safetensors`、CLIP/T5 编码器与 Tokenizer）— 若宿主机已预置，`setup_workspace.sh` 自动零拷贝软链。
- `black-forest-labs/FLUX.1-Fill-dev`（主权重 `flux1-fill-dev.safetensors`，~23 GB）— 若本地未预置，运行 `prepare` 时需配置有访问权限的 `HF_TOKEN`。

## 常用命令
```bash
# 从仓库根目录执行（已设置 PARTEDIT_ROOT）
bash experiments/01_flux_fill/run.sh check
EXPS="exp04_color_token" bash experiments/01_flux_fill/run.sh smoke
bash experiments/01_flux_fill/run.sh run
bash experiments/01_flux_fill/run.sh continue
```
输出目录：`$PARTEDIT_ROOT/outputs/01_flux_fill/`。
4 卡自动 `NGPU=4, GRAD_ACCUM=2`；8 卡自动 `NGPU=8, GRAD_ACCUM=1`（均保持 `GLOBAL_BATCH=8`）。
