# Part-Edit 基础模型统一微调与评测套件（8×RTX 4090 24GB 专用）

本目录用于将 **Part-Edit 的 3D 合成训练集（8,343 样本）** 公平微调到各开源基础图像编辑/修复模型上，并统一在 **Blender-150（3D）** 与 **Real-186（真实照片 Zero-Shot）** 上以**纯 Raw 直出 + 8 项无黑盒指标**完成全自动评测（对应 `PART_EDIT_README.md §3`）。

> **设计目标**：给远端 **8×RTX 4090（24 GB）** 机器上的工程师或 AI 代理做到**零心智负担、一键拉起、严格不超 24 GB 显存、高 GPU 利用率、随时可查细粒度进度、中断后原地断点续训**。

---

## 1. 一键上手（8×RTX 4090 24GB 标准流程）

### 步骤 1：克隆代码并安装环境
```bash
git clone -b backbone-training git@github.com:sishuiniunian/partedit-code.git
# 或 HTTPS：git clone -b backbone-training https://github.com/sishuiniunian/partedit-code.git
cd partedit-code/backbone_training

# 自动创建两个隔离虚拟环境：$ROOT/env (DiffSynth + Qwen/FLUX + NF4) 与 $ROOT/sd (Diffusers + SD1.5/SDXL)
export ROOT="${ROOT:-$HOME/partedit_base_runs}"
bash setup.sh
```

### 步骤 2：配置 HuggingFace 下载（数据公开，部分 FLUX 权重需 Token）
- **数据集**（自动从公开仓库 `ZiYu1510/partedit` 拉取并做 SHA256 校验，**无需 Token**）：
  - 3D Blender 数据集（`dataset/`，固定版本 `17355762e8db956b2e355c728c0791795813098f`）：train `8,343` / val `492` / test `966` / `b150` `150`
  - Real-186 真实照片集（`real_bench/`，固定版本 `40f4768187755b79e3dd729ce4dea0299db5469b`）：`186` 例
- **公开模型**（无需 Token，直接下载）：
  - `Qwen/Qwen-Image-Edit-2511`、`Qwen/Qwen-Image`、`Qwen/Qwen-Image-Edit`（`q2511`, `q2511_swatch`）
  - `Qwen/Qwen-Image-2.1`（`q21`, `q21_swatch`）
  - `stable-diffusion-v1-5/stable-diffusion-inpainting`（`sd15`）
  - `diffusers/stable-diffusion-xl-1.0-inpainting-0.1`（`sdxl`）
- **门控模型**（需提前在 HuggingFace 同意协议并设置 `HF_TOKEN`）：
  - `black-forest-labs/FLUX.1-Kontext-dev` + `black-forest-labs/FLUX.1-dev`（`kontext`）
  - `black-forest-labs/FLUX.2-dev`（`flux2`, `flux2_swatch`）

```bash
# 如需代理或国内镜像，按机器实际情况配置：
# export HF_ENDPOINT=https://hf-mirror.com
# 如要跑 kontext / flux2，请先导出有权限的 HF Token：
# export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
```

### 步骤 3：后台一键运行（每个模型自动先跑 smoke 自检，通过后立即跑 full 5-Epoch 全量）
```bash
mkdir -p "$ROOT/logs"

# 方案 A：跑全部 9 个基础模型任务（含门控 FLUX）
nohup bash launch.sh > "$ROOT/logs/nohup.out" 2>&1 &

# 方案 B：如果暂未配置 FLUX HF_TOKEN，先一键跑完 6 个完全公开免 Token 模型
nohup bash launch.sh q2511 q2511_swatch sdxl sd15 q21 q21_swatch > "$ROOT/logs/nohup.out" 2>&1 &

# 方案 C：仅跑单个指定模型（先 smoke 再 full）
nohup bash launch.sh q2511 > "$ROOT/logs/nohup.out" 2>&1 &
```

> **支持任意数量 GPU（默认 8 卡）**：若只用 4 张卡，执行前加 `NPROC=4 CUDA_VISIBLE_DEVICES=0,1,2,3`（需保证 `GLOBAL_BATCH` 能被 `NPROC` 整除，默认 `GLOBAL_BATCH=8` 支持 1/2/4/8 卡）。

---

## 2. 9 个基础模型任务与 24GB 显存安全保障

所有模型均严格遵循相同微调与评测协议：**仅使用 `coarse_mask`（推理/训练绝不泄露 `exact_mask` 或测试真图）**、LoRA `rank=32`、`lr=1e-4`、`weight_decay=0.01`、`GLOBAL_BATCH=8`、`5 epochs`、`SIDE=512`、`30 steps` 推理、纯 Raw 直出零后处理。

| 任务名 (`job`) | 基础模型 | 条件注入方式 | 冻结主干精度 | 24GB 显存优化 | 本地 21 GiB 上限实测峰值 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `sd15` | `stable-diffusion-inpainting` | 原生 9 通道 mask + 文本 HEX | BF16 | 训练期 VAE 留 CPU | 编码 `0.75 GiB` / 训练 `2.29 GiB` ✅ |
| `sdxl` | `sdxl-1.0-inpainting-0.1` | 原生 9 通道 mask + 文本 HEX | BF16 | 训练期 VAE 留 CPU | 编码 `2.54 GiB` / 训练 `6.47 GiB` ✅ |
| `kontext` | `FLUX.1-Kontext-dev` | 原图红框粗 mask + 文本 HEX | NF4 QLoRA | 离线缓存 + VAE 留 CPU | 编码 `9.76 GiB` / 训练 `8.33 GiB` ✅ |
| `q2511` | `Qwen-Image-Edit-2511` | 双图 `[src, mask]` + 文本 HEX | NF4 QLoRA | 离线缓存 + VAE 留 CPU | 编码 `16.24 GiB` / 训练 `13.43 GiB` ✅ |
| `q2511_swatch` | `Qwen-Image-Edit-2511` | 三图 `[src, mask, 256px 色块]` + HEX | NF4 QLoRA | 离线缓存 + VAE 留 CPU | 编码 `16.27 GiB` / 训练 `13.70 GiB` ✅ |
| `q21` | `Qwen-Image-2.1` | 双图 `[src, mask]` + 文本 HEX | BF16 | 离线缓存 + VAE 留 CPU | 编码 `17.61 GiB` / 训练 `15.72 GiB` ✅ |
| `q21_swatch` | `Qwen-Image-2.1` | 三图 `[src, mask, 256px 色块]` + HEX | BF16 | 离线缓存 + VAE 留 CPU | 编码 `17.85 GiB` / 训练 `16.37 GiB` ✅ |
| `flux2` | `FLUX.2-dev` (32B) | 双图 `[src, mask]` + 文本 HEX | NF4 + `_OffloadMatMul4bit` | 大层锁页零滞留流式卸载 + 激活卸载 | 编码 `15.17 GiB` / 训练 `8.60 GiB` ✅ |
| `flux2_swatch` | `FLUX.2-dev` (32B) | 三图 `[src, mask, 256px 色块]` + HEX | NF4 + `_OffloadMatMul4bit` | 大层锁页零滞留流式卸载 + 激活卸载 | 编码 `15.17 GiB` / 训练 `8.82 GiB` ✅ |

### 关键显存与吞吐工程保障
1. **严格 24GB 安全线**：每个 rank 启动时通过 `torch.cuda.set_per_process_memory_fraction` 强制限制在 `CAP_GIB=21` GiB 以内；同时每 25 步采样 `nvidia-smi`，超过 `23 GiB` 自动报警中止，杜绝 OOM 拖垮整机。
2. **两阶段解耦 + 异步预取保高 GPU 利用率**：
   - `encode` 阶段：多卡分片预先编码文本与图像潜变量到磁盘 `.pt`，彻底释放庞大的文本编码器（T5 / Qwen2.5-VL / Mistral-3）；
   - `train` 阶段：仅主干 DiT/UNet 常驻 GPU（VAE 留在 CPU，推理前再上卡），配合后台 `ThreadPoolExecutor` 异步预取下一 batch 的 `.pt` 缓存，消除磁盘读停顿；仅同步小体量 LoRA 梯度（`sync_grad`）。
3. **串行加载防主机内存爆掉**：通过 `load*.lock` 控制同时将权重加载进主机 RAM 的进程数（默认 `LOAD_PARALLEL=1`，主机内存充裕如 `>= 512 GB` 时可设 `LOAD_PARALLEL=2` 加快启动）。

---

## 3. 详细日志、进度查看与断点续训

所有运行日志与产物默认写入 `$ROOT`（默认 `~/partedit_base_runs`，不污染 Git 仓库）：

```text
$ROOT/
├── all_metrics.csv                      # 所有已完成任务的 8 项指标自动汇总总表
├── logs/
│   ├── install.log                      # setup.sh 安装日志 + env.freeze / sd.freeze
│   ├── queue.log                        # 队列总调度日志（含每个模型阶段时间戳）
│   └── gpus.csv                         # 每 10 秒全卡硬件遥测（显存/GPU利用率/功耗/温度）
└── <TAG>/                               # 默认 default
    ├── smoke/<job>/                     # 预检输出
    └── full/<job>/                      # 全量 5-Epoch 输出
        ├── config.json                  # 不可变运行配置锁（防参数混跑）
        ├── cache/{train,b150,real}/*.pt # 离线编码缓存（存在自动跳过）
        ├── latest.pt                    # 最新断点（含 LoRA 权重 + AdamW 状态 + step）
        ├── ep1.safetensors .. ep5.safetensors
        ├── b150/{cases.csv,summary.csv,*.png}
        ├── real/{cases.csv,summary.csv,*.png}
        ├── complete                     # 任务完成标记（存在则 launch.sh 自动跳过）
        └── logs/
            ├── encode.log / train.log / eval.log
            ├── rank0.jsonl .. rank7.jsonl  # 每步完整 JSONL 日志
            └── status0.json .. status7.json # 原子更新的最新状态快照
```

### 常用监控命令
```bash
# 1. 一键查看所有卡实时进度、ETA、loss、grad_norm、峰值显存 + 已完成指标总表
ROOT=~/partedit_base_runs python3 status.py

# 2. 实时盯总队列日志
tail -f ~/partedit_base_runs/logs/queue.log

# 3. 查看单卡 JSONL 详细步日志（每步含 loss / grad_norm / lr / seconds / images_sec / peak_MiB）
tail -f ~/partedit_base_runs/default/full/q2511/logs/rank0.jsonl

# 4. 查看全卡利用率与功耗历史
tail -n 16 ~/partedit_base_runs/logs/gpus.csv
```

### 断点续训（直接重跑同一命令即可）
- **编码中断**：已生成的 `cache/<split>/<id>.pt` 自动跳过；
- **训练中断**：自动检测 `latest.pt`，恢复 LoRA 权重、`fused=True` AdamW 优化器状态及 `step` 继续训练，随机种子与样本顺序完全确定性复现；
- **推理中断**：已生成的 `<split>/<id>.png` 自动跳过；
- **整队列中断**：重新执行 `nohup bash launch.sh ... &`，带 `complete` 标记的任务自动跳过。

---

## 4. 评测指标（8 项纯 Raw 统一口径，与 `PART_EDIT_README.md §3` 逐位一致）

| 区域 | 指标 | 说明 |
| :--- | :--- | :--- |
| **Mask 外面** | `BG-PSNR` ↑ / `BG-dE00` ↓ | 非目标区（$1 - M_{\text{gt}}$）相对原图的 RGB PSNR 与平均 CIEDE2000 色差 |
| | `Boundary-dE` ↓ | $M_{\text{gt}}$ 外扩 15px 紧邻环带的平均 CIEDE2000 色差（衡量边缘溢色） |
| **Mask 里面（颜色）** | `Target-dE` ↓ / `Target_lt5_pct` ↑ | 各向异性 MeanShift 漫反射主色色差与 $\Delta E_{00}<5$ 达标率 |
| | `GT-Cov@10` ↑ / `In-PSNR` ↑ | 统一对照期望真图 `target_image` 的像素级 $\Delta E_{00}<10$ 覆盖率与内部 RGB PSNR |
| **Mask 里面（光影）** | `Shading_r_L` ↑ / `Grad-Sim` ↑ | Mask 内明度 $L^*$ Pearson 相关系数与内缩 1px 后 Sobel 梯度余弦相似度 |

---

## 5. 本机验证记录

脱敏验证摘要保存在 `logs/local_verification_summary.md`（在 `lab-59` RTX 4090 上以 `CAP_GIB=21` 实测通过单卡 21 GiB 显存压测、多卡 DDP 梯度同步、中断后 `latest.pt` 断点续训与 8 项评测一致性核对）。
