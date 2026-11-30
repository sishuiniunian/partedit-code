# Part_Edit_Experiments — 8 组控制变量基线全自动 8×4090-24G 实验工程

- **面向接手部署的 AI / 开发者**：本文档是一份**端到端零猜测操作手册**。
- **目标色标注算法说明与方法对比**：详见 [`docs/COLOR_EXTRACTION_METHOD.md`](docs/COLOR_EXTRACTION_METHOD.md) 与 [`common/color_extractor.py`](common/color_extractor.py)（`Ours-Lite` 受光漫反射外观色提取算法、对比 Paint-Anything / ColourCrafter 实测数据，以及原始 Blender Albedo 备份说明）。
>
> **共享缓存构建与校验 → 实验 1（8卡训练 → 8卡并行推理 → 全量评测 → 更新汇总表）→ 实验 2 → … → 实验 8（全自动连续运行不停歇，支持断电/中断自动续跑）**。

---

## 0. 8 组受控基线实验总览

所有 8 组实验严格控制在同一底座（`FLUX.1-Fill-dev` + `keep_source`）、同一严格 3D 对象级零泄露划分（`datasets/blender`：`8,343` 训练 / `492` 验证 / `966` 测试，2,500 个独立 3D 资产、23 类分层划分、`train`/`val`/`test` 对象重叠 `0`）、同一 DiT LoRA (`r=32`, `lr=1e-4`, `seed=42`, `max_pixels=1048576`)、统一 8 卡有效全局 Batch Size (`8`) 与统一训练轮数（默认 `20 epochs`）：

| 顺序 | 实验 ID (`--exp`) | 方法键 | 核心对比范式 | 新增参数 | 8×4090-24G 训练策略 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `exp07_sca_v1` | `sca_v1` | **Ours (SCA-V1)**：3D CIELAB → MLP → 粗 Mask 空间残差注入 | ~0.40M | `sft:train`（共享缓存，仅驻留 FP8 DiT） |
| 2 | `exp08_sca_v2` | `sca_v2` | **Ours (SCA-V2)**：3D CIELAB + 原图相对明度 `S_token` → 4D MLP 空间残差注入 | ~0.40M | `sft:train`（共享缓存 + 0.13GB 明度旁路） |
| 3 | `exp01_rgb_precolor` | `rgb_precolor` | 像素级 RGB 预涂色（0 架构改动最朴素基线） | 0 | `sft:train`（共享缓存 + 4GB 预涂旁路） |
| 4 | `exp04_color_token` | `implicit_color_token` | 隐式 Color Token 序列拼接（无 AdaLN / 无 Fourier） | ~4.21M | `sft:train`（共享缓存） |
| 5 | `exp06_vae_swatch` | `vae_swatch` | 纯色参考图过冻结 FLUX VAE 扩充至 96 通道 | ~0.20M | `sft:train`（共享缓存 + 4GB 色卡旁路） |
| 6 | `exp03_paint_anything` | `paint_anything` | `<color> #HEX </color>` 标签 + 高噪声（σ ≥ 0.8）纯色锚点 | 0 | `sft:train`（标签缓存 + 4096 纯色锚点池） |
| 7 | `exp05_controlnet` | `color_controlnet` | 前 2 层并行 ControlNet（384 维防纯黑歧义输入） | ~226M | `sft:train`（共享缓存 + 4GB 控制图旁路） |
| 8 | `exp02_text_lora` | `text_lora` | T5-XXL + CLIP-L + DiT 在线联合 BF16 LoRA | ~13.8M | `text_train.py`（CPU 卸载冻结文本权重） |

### 宿主机硬件与存储建议

- **GPU**：8 × NVIDIA RTX 4090 24 GiB（兼容 48 GiB 改装卡），需安装 NVIDIA 驱动与 NVIDIA Container Toolkit。
- **主机内存（RAM）**：推荐 ≥ 128 GiB（`exp02_text_lora` 在 8 进程 CPU 卸载 T5-XXL 时内存开销最高）。
- **磁盘空间**：建议在 `$PART_EDIT_RESOURCES` 所在高速盘预留 **≥ 350 GiB**（官方模型 ~42 GB + 原始数据集 ~25 GB + 共享缓存 ~57 GB + 旁路缓存/锚点池 ~65 GB + 8 组权重与推理产出 ~45 GB；如磁盘紧张，可在连跑命令加 `--prune-sidecars` 自动清理已完工实验的临时旁路缓存）。
- **宿主机软件**：Bash、Python 3.10+、Docker（支持 `--gpus`）。**宿主机无需安装 Conda 或 PyTorch**，全部 ML 依赖封装在 Docker 镜像中。

---

## 1. 给接手 AI 的标准执行清单（按顺序执行）

### Step 1：拉取代码仓库

```bash
git clone https://github.com/sishuiniunian/partedit-code.git Part_Edit_Experiments
cd Part_Edit_Experiments
```

选定一个大容量高速盘目录作为统一资源根目录（**必须是绝对路径**）：

```bash
export PART_EDIT_RESOURCES=/data/part_edit_resources
export PART_EDIT_IMAGE=part-edit-experiments:stage8
mkdir -p "$PART_EDIT_RESOURCES"
```

---

### Step 2：下载数据集、官方 FLUX 权重与 LPIPS 指标权重

- **项目专属数据 & LPIPS 权重仓库（HuggingFace Dataset）**：`ZiYu1510/partedit`
- **官方底模仓库（HuggingFace Model）**：`black-forest-labs/FLUX.1-Fill-dev`、`black-forest-labs/FLUX.1-dev`
- **国内服务器加速提示**：如果目标机在国内访问 HuggingFace 较慢，可先执行 `export HF_ENDPOINT=https://hf-mirror.com` 再下载。

#### 2.1 目标目录结构契约（必须严格满足）

无论通过自动脚本还是手动/离线方式下载，完成后 `$PART_EDIT_RESOURCES` 下的目录结构必须如下：

```text
$PART_EDIT_RESOURCES/
├── datasets/
│   └── blender/
│       ├── manifests/
│       │   ├── train.jsonl          # 标准清单（8,343 条，2,125 个 3D 对象，0 对象泄露）
│       │   ├── val.jsonl            # 标准清单（492 条，124 个 3D 对象，0 对象泄露）
│       │   └── test.jsonl           # 标准清单（966 条，251 个 3D 对象，0 对象泄露）
│       ├── images/                  # 所有 source_image / target_image / coarse_mask PNG（9,801 × 3）
│       └── exact_masks/             # 全量 9,801 个精确部件 GT mask（所有 split 均具备，评测与诊断读取）
├── models/
│   ├── black-forest-labs/
│   │   ├── FLUX.1-Fill-dev/
│   │   │   └── flux1-fill-dev.safetensors
│   │   └── FLUX.1-dev/
│   │       ├── ae.safetensors
│   │       ├── text_encoder/model.safetensors
│   │       ├── text_encoder_2/model-00001-of-00002.safetensors
│   │       ├── text_encoder_2/model-00002-of-00002.safetensors
│   │       ├── tokenizer/{merges.txt,special_tokens_map.json,tokenizer_config.json,vocab.json}
│   │       └── tokenizer_2/{spiece.model,tokenizer.json,special_tokens_map.json,tokenizer_config.json}
│   └── metrics/
│       ├── alexnet-owt-7be5be79.pth
│       └── lpips_alex_lin.pth
├── cache/                           # 由 run-all 自动按需构建与校验，无需手动拷贝
└── outputs/                         # 所有实验产出、日志、推理图与总汇总表
```

#### 2.2 方式 A（推荐）：一行命令下载校验（当 `configs/resources.json` 已填入 commit 与 SHA256 时）

导出有权访问 `ZiYu1510/partedit`、`black-forest-labs/FLUX.1-Fill-dev` 和 `black-forest-labs/FLUX.1-dev` 的 HuggingFace Token，然后运行：

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
# 国内服务器可取消下行注释走镜像加速：
# export HF_ENDPOINT=https://hf-mirror.com

bash run.sh prepare --resources "$PART_EDIT_RESOURCES" --only all
```

#### 2.3 方式 B：直接用 `huggingface-cli` 下载 `ZiYu1510/partedit` + 官方底模并按契约放置

如果不想校验远端 commit hash，或想手动分步下载（同样 100% 校验分片 SHA256）：

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
# 国内服务器可加：export HF_ENDPOINT=https://hf-mirror.com

# 1. 下载数据集分片与 LPIPS 权重（来自 ZiYu1510/partedit）
mkdir -p "$PART_EDIT_RESOURCES/.downloads/partedit" "$PART_EDIT_RESOURCES/models/metrics"
huggingface-cli download ZiYu1510/partedit --repo-type dataset \
  --local-dir "$PART_EDIT_RESOURCES/.downloads/partedit"

# 2. 离线校验 SHA256 并原子解包数据集到 $PART_EDIT_RESOURCES/datasets/blender
bash run.sh prepare --resources "$PART_EDIT_RESOURCES" \
  --bundle "$PART_EDIT_RESOURCES/.downloads/partedit/dataset/bundle_index.json" \
  --only dataset --offline

# 3. 放置 LPIPS 权重到 $PART_EDIT_RESOURCES/models/metrics/
cp "$PART_EDIT_RESOURCES/.downloads/partedit/metrics/alexnet-owt-7be5be79.pth" \
   "$PART_EDIT_RESOURCES/.downloads/partedit/metrics/lpips_alex_lin.pth" \
   "$PART_EDIT_RESOURCES/models/metrics/"

# 4. 下载官方 FLUX 底模到对应目录
huggingface-cli download black-forest-labs/FLUX.1-Fill-dev flux1-fill-dev.safetensors \
  --local-dir "$PART_EDIT_RESOURCES/models/black-forest-labs/FLUX.1-Fill-dev"
huggingface-cli download black-forest-labs/FLUX.1-dev \
  ae.safetensors text_encoder/model.safetensors \
  text_encoder_2/model-00001-of-00002.safetensors \
  text_encoder_2/model-00002-of-00002.safetensors \
  tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json \
  tokenizer_2/spiece.model tokenizer_2/tokenizer.json tokenizer_2/special_tokens_map.json tokenizer_2/tokenizer_config.json \
  --local-dir "$PART_EDIT_RESOURCES/models/black-forest-labs/FLUX.1-dev"
```

> **提示**：如果本机其它目录已经存在官方权重，无需重复复制，所有 `run.sh` 命令均支持 `--base-models /existing/black-forest-labs --metric-weights /existing/metrics` 以只读方式直接挂载！
>
> **从旧版 pair-level 划分升级到新版 3D 对象级零泄露划分**：若目标机 `$PART_EDIT_RESOURCES` 里已解包过旧版数据集或生成过旧版缓存，请先清理旧的 `$PART_EDIT_RESOURCES/datasets/blender` 与 `$PART_EDIT_RESOURCES/cache/blender`（`models/` 无需重下；旧 `.downloads/` 里未变的 `data-00000.tar .. data-00009.tar` 也可直接硬链接/移动到新版本 `.downloads/dataset-<new_rev>/dataset/` 下复用，仅需拉取 ~1.82 GiB 的 `data-00010.tar` 与 `bundle_index.json`），再重新运行 `bash run.sh prepare --resources "$PART_EDIT_RESOURCES" --only dataset`。

---

### Step 3：构建 Docker 镜像并执行全量预检

```bash
# 1. 构建镜像（构建阶段会自动运行 scripts/check_runtime.py 验证所有 8 组模块与依赖）
bash run.sh build

# 2. 运行容器内完整预检：验证 CUDA 8卡、数据集 3 个 split、官方底模与 LPIPS 权重全部就位
bash run.sh check --scope all \
  --resources "$PART_EDIT_RESOURCES" \
  --gpus 0,1,2,3,4,5,6,7
```

**验收标准**：命令退出码为 `0`，JSON 输出包含 `"status": "passed"`、`"visible_gpus": 8` 以及 `train`/`val`/`test` 样本数。如任何文件缺失或路径错误，此步骤会立即明确报错，**切勿跳过**。

*(可选推荐：正式开跑 20 epoch 之前，先用 4 条样本、1 个 epoch 跑一轮 5 分钟全链路冒烟，确认 8 卡通信、24G 显存、推理、评测、出表 100% 畅通)*：

```bash
bash run.sh run-all \
  --resources "$PART_EDIT_RESOURCES" \
  --gpus 0,1,2,3,4,5,6,7 \
  --suite-id smoke_all_8exp \
  --epochs 1 --limit 16
```

---

### Step 4：一条命令启动 8×4090-24G 全 8 组连续自动实验（训练 → 推理 → 评测 → 下一个）

> **显存统一策略**：容器与启动器已默认启用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，且全部 8 组 YAML 已统一标定为 `memory_budget_gib: 22.0`（`exp07_sca_v1` / `exp08_sca_v2` / `exp01` / `exp03` / `exp04` / `exp06` 为 `uncheckpointed_single_blocks=6`，`exp02_text_lora` 为 `5`，`exp05_controlnet` 为 `0`）。训练期 `nvidia-smi` 进程驻留显存统一稳定在 **20.5–22.5 GiB**（持续高于 20 GiB 防止低利用率误杀，同时在 24 GiB 物理 4090 上留有 1.5–2.5 GiB 安全余量）；**无需再手动传 `--memory-budget-gib`**。

```bash
bash run.sh run-all \
  --resources "$PART_EDIT_RESOURCES" \
  --gpus 0,1,2,3,4,5,6,7 \
  --suite-id full_8exp_20ep \
  --detach --monitor \
  --container-name part-edit-suite-8x4090
```

这条命令会**在后台常驻 Docker 容器中不停歇地顺序跑完所有 8 组实验**：
1. 首次自动用 8 卡并行构建并校验共享缓存 `cache/blender/keep_source_verified`（约 3 分钟，全组共用）；
2. 对每一组实验依次自动执行：**按需构建旁路缓存 → 8 卡 DDP 20 epoch 训练 → 立即 8 卡并行分片推理（966 张独立 3D 对象测试图）→ 立即多卡全量评测（8 项主指标 + LPIPS + 诊断指标）→ 实时刷新汇总表**；
3. 自动清理显存并无缝进入下一组实验；默认单组若遇异常会记录错误后**继续跑后续实验**（如需遇错即停可加 `--stop-on-error`）；
4. 如需仅跑指定子集，传入 `--exps exp07_sca_v1 exp01_rgb_precolor exp04_color_token`；如磁盘紧张，追加 `--prune-sidecars`。

---

## 2. 实时监控、查看总表与断点续跑

```bash
# 查看后台容器运行状态
bash run.sh status --container part-edit-suite-8x4090

# 实时跟踪训练/推理/评测日志
docker logs -f --tail 100 part-edit-suite-8x4090

# 实时查看已完成实验的指标对比总表（每跑完一组立刻自动更新）
cat "$PART_EDIT_RESOURCES/outputs/full_8exp_20ep/suite_summary.md"
cat "$PART_EDIT_RESOURCES/outputs/full_8exp_20ep/suite_summary.csv"

# 查看详细进度状态与各实验日志
cat "$PART_EDIT_RESOURCES/outputs/full_8exp_20ep/suite_state.json"
```

### 断电 / 中断自动续跑

如果机器重启或任务意外中断，**只需删除旧同名容器后重新执行完全相同的 `run-all` 命令（保持同一个 `--suite-id`）**：
- 已完成的缓存：自动校验 `cache_manifest.json` 后跳过；
- 已完成的实验：直接跳过；
- 中断在半途的训练：自动检测最新已落盘的 `epoch-K.safetensors`（或 `exp02_text_lora` 的 `state-N.pt`）并接着往后训；
- 已生成的推理图：自动跳过重复推理，直接评测。

---

## 3. 常用单步调试命令

```bash
bash run.sh list           # 查看全部 8 组已实现实验
bash run.sh smoke          # 无底模 CPU 单元测试 + 模块自检
bash run.sh plan --resources "$PART_EDIT_RESOURCES" --exp exp05_controlnet --gpus 0,1,2,3,4,5,6,7 --run-id plan_ctrl
bash run.sh train --resources "$PART_EDIT_RESOURCES" --exp exp04_color_token --gpus 0,1,2,3,4,5,6,7 --run-id exp04_run
bash run.sh infer --resources "$PART_EDIT_RESOURCES" --exp exp04_color_token --gpus 0,1,2,3,4,5,6,7 \
  --checkpoint outputs/exp04_run/lora/epoch-19.safetensors --run-id exp04_infer
bash run.sh eval  --resources "$PART_EDIT_RESOURCES" --exp exp04_color_token --gpus 0,1,2,3,4,5,6,7 \
  --predictions outputs/exp04_infer/eval/preds --run-id exp04_eval
```

---

## 4. 在原机打包数据集上传 HuggingFace 的参考步骤（给原机维护者）

如果要把当前服务器的数据集打包发布到 HuggingFace 供目标 8×4090 机器下载：

```bash
# 1. 在原工程数据上生成标准清单与 tar 分片 + SHA256 校验索引
python3 scripts/convert_manifests.py --source-root /path/to/3Ddata --output /tmp/std_manifests
python3 scripts/bundle_resources.py pack --plan /tmp/std_manifests/bundle_sources.local.json \
  --output /tmp/blender_bundle --shard-mib 2048

# 2. 上传 /tmp/blender_bundle 中的 bundle_index.json 与 data-*.tar 到 HF Dataset 仓库
huggingface-cli upload <HF_USER>/part-edit-blender /tmp/blender_bundle . --repo-type dataset

# 3. 将提交后的 40 位 commit hash 与 sha256sum(bundle_index.json) 填入 configs/resources.json 并提交 GitHub
```
