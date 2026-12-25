# Part-Edit: Coarse-Mask Accurate RGB Part-Level Recoloring

本仓库整合了 **Part-Edit** 项目的全部实验代码、配置、数据下载校验脚本与多卡通信验证工具。

**设计原则：**
1. **单仓库开箱即用**：只需 `git clone` 本仓库，按本 README 指定一个大容量数据目录 `PARTEDIT_ROOT`（例如 `/root/data`），即可运行全部三组实验，无需切换分支或手动改路径。
2. **全资源路径隔离**：数据集、模型权重、Conda 环境、HuggingFace/PyTorch/Pip 缓存、临时文件与训练输出 **100% 落在 `$PARTEDIT_ROOT` 下**，绝不写满小容量系统盘 `/`。
3. **4 卡 ↔ 8 卡无缝扩展与防卡顿**：所有入口自动探测可见 GPU 数量（支持 `2 / 4 / 8` 卡），通过梯度累积保持 `GLOBAL_BATCH = 8` 恒定（4 卡自动 `accum=2`，8 卡自动 `accum=1`），默认内置 NCCL/DDP 防死锁配置与断点无损续跑。

---

## 1. 仓库结构与 `$PARTEDIT_ROOT` 目录布局

### 1.1 代码仓库结构（`git clone` 后目录）
```text
partedit-code/
├── README.md                      # 本文档
├── env.sh                         # 统一环境变量、缓存隔离、NCCL 防卡顿与 GPU 数量自动探测
├── requirements.txt               # 实验组 1 & 2 (FLUX.1-Fill / Real-Bench) 依赖
├── Dockerfile                     # 可选容器镜像构建文件
│
├── scripts/                       # 基础设施与验证工具
│   ├── setup_workspace.sh         # 一键初始化 $PARTEDIT_ROOT 目录并自动软链本地预置模型
│   ├── download_data.py           # ZiYu1510/partedit 多并发断点续传 + SHA256 校验解压
│   └── check_nccl.py              # 4 卡 / 8 卡 NCCL All-Reduce 通信、带宽与显存护栏压测
│
├── experiments/                   # 按实验方向整理的统一启动入口
│   ├── 01_flux_fill/              # [实验组 1] FLUX.1-Fill-dev 8 组颜色条件注入对比 + 20 Ep 续训
│   │   ├── run.sh
│   │   └── README.md
│   ├── 02_real_bench/             # [实验组 2] Real-186 真实照片跨轮次评测 + exp09/10 防溢色配置
│   │   ├── run.sh
│   │   └── README.md
│   └── 03_backbones/              # [实验组 3] 多原生编辑基座 LoRA 微调与评测（kontext/q21/q2511/sd15/sdxl）
│       ├── run.sh
│       └── README.md
│
├── configs/                       # 实验组 1 & 2 YAML 配置（base.yaml, exp01~08, real_bench/exp09~10）
├── partedit/                      # 实验组 1 & 2 核心代码包
├── backbone_training/             # 实验组 3 核心代码套件（含 requirements-8gpu.txt / requirements-sd.txt）
├── tests/                         # 单元测试套件
└── vendor/DiffSynth-Studio/       # 内置 DiffSynth-Studio 2.1.12（零源码修改）
```

### 1.2 指定工作目录布局（`$PARTEDIT_ROOT`，运行 `setup_workspace.sh` 自动创建）
```text
$PARTEDIT_ROOT/                    # 例如 /root/data 或 /data1/partedit
├── datasets/
│   ├── blender/                   # 3D Blender 合成集（train 8,343 / val 492 / test 966）
│   ├── real/                      # Real-186 真实照片评测集（186 例）
│   └── real_bench_pairs -> real   # 自动软链，确保实验组 2 与实验组 3 共用同一份解包
├── models/
│   ├── black-forest-labs/         # 本地预置模型软链或按需下载的权重
│   └── metrics/                   # LPIPS 指标权重（alexnet + lpips_alex_lin）
├── outputs/
│   ├── 01_flux_fill/              # 实验组 1 训练/推理/评测结果
│   ├── 02_real_bench/             # 实验组 2 真实照片评测结果
│   └── 03_backbones/              # 实验组 3 多基座缓存、断点、预测与汇总 CSV
├── envs/                          # Conda / Python 环境（CONDA_ENVS_DIRS）
├── cache/                         # 统一缓存（hf / torch / pip / xdg / conda_pkgs）
├── tmp/                           # 临时文件目录（TMPDIR）
└── logs/                          # 运维与数据下载日志
```

---

## 2. 快速上手（任意 4 卡 / 8 卡 Linux GPU 服务器）

### 一键运行（激活虚拟环境后仅需一行命令）
只要先激活对应的虚拟环境，执行任意 `experiments/*/run.sh` 都会**自动完成目录初始化、预置模型软链、缺失数据集下载校验、NCCL 多卡通信自检**，随后直接开跑：
```bash
git clone https://github.com/sishuiniunian/partedit-code.git && cd partedit-code
source /root/data/envs/partedit/bin/activate       # 切换到统一虚拟环境（或 conda activate）
PARTEDIT_ROOT=/root/data bash experiments/03_backbones/run.sh launch kontext
```

---

### 分步说明（首次配置环境时参考）

#### Step 1：指定数据目录（可选手动预初始化）
```bash
export PARTEDIT_ROOT=/root/data
bash scripts/setup_workspace.sh "$PARTEDIT_ROOT"
source ./env.sh
```

### Step 2：在 `$PARTEDIT_ROOT/envs/partedit` 创建统一 Python 环境（一套环境通跑全部三组实验）
三组实验的依赖完全兼容（`backbone_training/requirements-8gpu.txt` 是 `requirements.txt` 加上 `bitsandbytes`）：

- **全新服务器（无预装 PyTorch）**：
  ```bash
  conda create -p "$PARTEDIT_ROOT/envs/partedit" python=3.11 pip -y
  conda activate "$PARTEDIT_ROOT/envs/partedit"
  python -m pip install -r backbone_training/requirements-8gpu.txt pytest
  ```
- **已有 PyTorch CUDA 栈的云主机（如 `ebcloud`，秒建免重下 3.5 GB PyTorch 轮子）**：
  ```bash
  python -m venv --system-site-packages "$PARTEDIT_ROOT/envs/partedit"
  source "$PARTEDIT_ROOT/envs/partedit/bin/activate"
  grep -vE '^(#|--extra-index-url|torch==|torchvision==|triton==|nvidia-)' backbone_training/requirements-8gpu.txt > "$PARTEDIT_ROOT/tmp/req_overlay.txt"
  python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ -r "$PARTEDIT_ROOT/tmp/req_overlay.txt" pytest
  ```

### Step 3：一键下载并校验数据集（公开仓库，无需 Token）
从 HuggingFace `ZiYu1510/partedit` 多并发断点续传下载 3D Blender（21.8 GiB）、Real-186（1.32 GiB）和 LPIPS 指标权重，自动校验 SHA256 并解压到 `$PARTEDIT_ROOT/datasets/`：
```bash
# 国内服务器默认走 https://hf-mirror.com；海外或直连可设 HF_ENDPOINT=https://huggingface.co
python scripts/download_data.py --root "$PARTEDIT_ROOT" --workers 6
```
> 已解压且校验通过的分片会自动跳过，支持任意中断后续传；解压完成后自动清理临时 `.tar` 包。

### Step 4：多卡通信与防卡顿预检（正式训练前必跑）
```bash
NGPU=$(partedit_detect_ngpu)
python -m torch.distributed.run --standalone --nproc_per_node="$NGPU" scripts/check_nccl.py
```
该脚本会验证每张可见 GPU 的显存、BF16 支持、`gather_object`/`barrier` 同步，以及 1 MiB / 32 MiB / 128 MiB 连续 All-Reduce 延迟与带宽，提前排除 NCCL 通信卡死风险。

---

## 3. 分实验运行指南

| 实验组 | 入口脚本 | 核心内容 | 所需底座模型 |
| :--- | :--- | :--- | :--- |
| **01. FLUX.1-Fill 架构对比** | `experiments/01_flux_fill/run.sh` | `exp01`~`exp08` 8 组颜色注入对比 + 20 Ep 续训 | `FLUX.1-dev`（共享 VAE/T5/CLIP）+ `FLUX.1-Fill-dev` |
| **02. Real-Bench 真实照片评测** | `experiments/02_real_bench/run.sh` | Real-186 每 4 轮跨轮次评测 + `exp09/10` 防溢色配置 | 复用实验组 1 底座与已导出 LoRA 权重 |
| **03. 多原生编辑基座微调** | `experiments/03_backbones/run.sh` | `kontext`、`q21`、`q21_swatch`、`q2511`、`q2511_swatch`、`sd15`、`sdxl` | `FLUX.1-Kontext-dev` + `FLUX.1-dev` / `Qwen-Image-*` / `SD1.5` / `SDXL` |

### 实验组 1：`FLUX.1-Fill-dev` 架构对比（详情见 [experiments/01_flux_fill/README.md](experiments/01_flux_fill/README.md)）
```bash
bash experiments/01_flux_fill/run.sh check
EXPS="exp04_color_token" bash experiments/01_flux_fill/run.sh smoke    # 小样本冒烟
bash experiments/01_flux_fill/run.sh run                               # 正式 5 Ep 全量 8 组
bash experiments/01_flux_fill/run.sh continue                          # 20 Ep 续训
```

### 实验组 2：`Real-186` 跨轮次评测（详情见 [experiments/02_real_bench/README.md](experiments/02_real_bench/README.md)）
```bash
bash experiments/02_real_bench/run.sh inventory
bash experiments/02_real_bench/run.sh dry-run --suite 01_flux_fill/main_5ep
bash experiments/02_real_bench/run.sh eval --suite 01_flux_fill/main_5ep
```

### 实验组 3：多原生基座微调与评测（详情见 [experiments/03_backbones/README.md](experiments/03_backbones/README.md)）
```bash
bash experiments/03_backbones/run.sh plan kontext                      # 查看 4/8 卡执行计划
bash experiments/03_backbones/run.sh check kontext                     # GPU 显存护栏 + NCCL 检查
bash experiments/03_backbones/run.sh smoke kontext                     # 2 步全链路冒烟（编码+DDP训练+推理+评测）
bash experiments/03_backbones/run.sh launch kontext                    # 正式 5 Ep 训练 + Blender966/150 + Real-186 评测
bash experiments/03_backbones/run.sh launch q21 q21_swatch q2511 q2511_swatch kontext
bash experiments/03_backbones/run.sh status                            # 查看实时进度与 ETA
```
> 若本地 `$PARTEDIT_ROOT/models/` 已存在所需模型（如通过 `setup_workspace.sh` 软链的 `FLUX.1-Kontext-dev` 与 `FLUX.1-dev`），`backbone_training/data.py` 会自动检测到并跳过下载。

---

## 4. 4 卡 → 8 卡扩展与防卡顿设计说明

1. **自动卡数适配与等价全局批量**：
   - `env.sh` 中的 `partedit_detect_ngpu` 自动按 `CUDA_VISIBLE_DEVICES` 或 `nvidia-smi -L` 识别卡数。
   - 保持 `GLOBAL_BATCH=8` 不变：4 卡时自动 `GRAD_ACCUM=2`（实验组 1）或 `accum=2`（实验组 3）；迁至 8 卡机时无需改任何代码，自动切换为 `NPROC=8, accum=1`。
   - 也可显式指定：`CUDA_VISIBLE_DEVICES=0,1,2,3` 或 `NPROC=4` / `NGPU=4`。
2. **NCCL / DDP 防卡死机制**：
   - 默认开启 `NCCL_IB_DISABLE=1`、`NCCL_P2P_DISABLE=1`、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`、`CUDA_DEVICE_ORDER=PCI_BUS_ID` 与 DDP 进程组超时保护，避免消费级 4090 PCIe 拓扑下 P2P 死锁。
   - 取消多进程 fork DataLoader，采用无状态确定性切片读取，消除 `/dev/shm` 与 fork 挂起。
   - `partedit/metrics_core.py`、`partedit/modules.py` 与 `backbone_training/metrics_core.py` 均使用 PyTorch LUT D65 Lab，彻底消除 Linux glibc `powf/cbrtf` 慢路径卡顿。
3. **24 GB 显存护栏与断点续跑**：
   - 所有训练/推理进程配置 PyTorch 分配器硬上限（20.5~21 GiB）与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
   - 编码缓存、滚动断点（`latest.pt` / `ckpt/latest`）与逐图原子推理均支持中断后秒级续跑。

---

## 5. 测试与回归校验

```bash
source ./env.sh
pytest tests/                                    # 实验组 1 & 2 单元测试
bash backbone_training/test_direct.sh            # 实验组 3 8 卡调度与断点续跑回归测试
python backbone_training/test_runtime.py         # 显存自适应与并发加载逻辑单元测试
```
