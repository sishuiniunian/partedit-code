# Part-Edit 单机八卡直接训练

在平台已分配的 GPU 环境中执行下面一段 Bash。只需这份说明，无需预先上传代码、权重、数据或构建镜像。每台机器只启动一个进程，由脚本调用 torchrun。

## 运行条件

- 单机 8 张 RTX 4090 24GB，每张至少空闲 22 GiB。建议内存 256 GiB，共享内存 32 GiB，可写持久盘 2 TB。
- Linux x86_64，NVIDIA 驱动支持 CUDA 12.4，提供 nvidia-smi、Bash、Git、flock、python3（3.11 或 3.12，含 venv 和 pip）。无需 sudo。可选平台预装的 Python 3.11 GPU 环境。
- 允许访问 GitHub、PyPI、download.pytorch.org 和 Hugging Face。平台密钥变量 HF_TOKEN 填入只读令牌，账号需获准访问 black-forest-labs/FLUX.1-Kontext-dev 和 black-forest-labs/FLUX.1-dev。不要把令牌写进命令或文件。
- 默认将所有文件放到 /data/partedit_8gpu。若持久盘挂在别处，在平台设置 PARTEDIT_ROOT 为该盘内的绝对目录。中断后保持路径不变。

## 启动命令

复制整个代码块到平台的 Bash 启动命令栏。保持前台执行。

```bash
set -euo pipefail
export PARTEDIT_ROOT="${PARTEDIT_ROOT:-/data/partedit_8gpu}"
mkdir -p "$PARTEDIT_ROOT"
cd "$PARTEDIT_ROOT"
if [ ! -d code-da10ed1/.git ]; then
  git clone --single-branch -b backbone-training https://github.com/sishuiniunian/partedit-code.git code-da10ed1
fi
cd code-da10ed1
git checkout --detach da10ed16a03bead1877bc324312543e36bda5430
exec bash backbone_training/direct.sh
```

## 自动执行内容

首次自动创建独立 Python 环境、安装依赖、检查八卡通信、下载并校验 [ZiYu1510/partedit](https://huggingface.co/datasets/ZiYu1510/partedit) 的 Blender 和 Real-186 数据。按需下载 Qwen 和 FLUX 权重，复用已下载文件。

依次执行 q2511、q2511_swatch、q21、q21_swatch、kontext。每项先做两步预检，通过后训练 8,343 条样本，5 轮共 5,215 步，全局批量 8，LoRA rank 32，学习率 1e-4。保留 1024×1024 和 1200×800 原图，Qwen 2.1 横图右补 16 列，推理后裁回。每进程 PyTorch 分配上限 21 GiB。每项结束后进行 30 步推理并评测 Blender150 和 Real-186。

## 查看与恢复

在持久化目录下查看 logs/startup.log（安装及运行）、logs/container.log（队列）、logs/live.json（显卡）、native/full/模型名/logs/rank0.jsonl（步数与 ETA）。指标汇总为 all_metrics.csv。每 200 步及轮末保存断点。失败后先查看日志，排除问题后重新执行相同启动命令，已完成的正式任务会跳过。
