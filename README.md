# Part_Edit_Experiments — `real-bench-every4` 分支（真实照片跨轮次评测）

> **给目标机 AI / 操作者的完整执行清单（请严格按顺序执行，细节另见 [`REAL_BENCH.md`](REAL_BENCH.md)）**

### 1. 铁律（开始前确认）
- **保留原环境不动**：不要修改或删除现有训练目录、容器和正在运行的任务；**禁止运行 `run_all.sh` 或 `run_continue_20ep.sh`**。
- **只用空闲卡**：先检查 `nvidia-smi` 与当前分配的显卡，不打断他人任务；可用 `--ngpu 2/4/8` 或 `--gpus 2,3,6,7` 指定卡号（不传则默认用全部可见卡）。
- **分支与数据已全部托管就绪**：
  - 代码：`https://github.com/sishuiniunian/partedit-code.git`，分支 `real-bench-every4`
  - 真实照片评测集（公开，无需 `HF_TOKEN`）：`https://huggingface.co/datasets/ZiYu1510/partedit`，固定 revision `40f4768187755b79e3dd729ce4dea0299db5469b`（`real_bench/bundle_index.json` + `real_bench/real_bench_pairs.tar`，1.32 GiB，5,564 文件，默认 `human_coarse_manifest.jsonl` 186 张）

### 2. 标准 6 步流程（在宿主机新目录执行，复用已有容器镜像，无需重建镜像）

1. **拉取或更新代码到独立目录**（若已有 `partedit-real-eval` 目录则 `git pull --ff-only`）：
   ```bash
   git clone --branch real-bench-every4 --single-branch https://github.com/sishuiniunian/partedit-code.git partedit-real-eval
   cd partedit-real-eval
   ```
2. **自动定位已有资源目录 `R` 与镜像 `IMAGE`**：找到原训练挂载的资源根目录（其下应有 `models/` 与 `outputs/<suite>/exp*/lora/`）以及已有 Docker 镜像（如 `partedit:v2`），替换下方变量：
   ```bash
   R=/data/partedit          # 按本机实际资源目录替换
   IMAGE=partedit:v2         # 按本机实际镜像名替换
   ```
3. **下载并校验真实照片评测集**（已存在且校验通过时自动跳过；如需国内加速追加 `-e HF_ENDPOINT=https://hf-mirror.com`）：
   ```bash
   docker run --rm -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit "$IMAGE" \
     python -m partedit.prepare --real-bench --resources /resources
   ```
   （如在原 Python 环境直接运行：`python -m partedit.prepare --real-bench --resources "$R"`）
4. **盘点全部正式训练套件与已导出轮次**（排除 `smoke`、`debug` 和测试套件）：
   ```bash
   docker run --rm -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit "$IMAGE" \
     python -m partedit.real_bench --resources /resources --inventory
   ```
5. **对每个正式套件 `S` 先做 `--dry-run` 与 8 张照片小样验证**（核查权重 `LOAD OK`、无报错、能正常产出指标）：
   ```bash
   S=main_5ep                # 替换为盘点出的正式套件名
   opts=(--gpus all --shm-size 32g --ipc host -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit)
   cmd=(python -m partedit.real_bench --resources /resources --suite "$S" --every 4)
   # 如只需部分卡，追加：cmd+=(--ngpu 4) 或 cmd+=(--gpus 2,3,6,7)

   docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --dry-run
   # 按 dry-run 结果替换为实际存在的模型名和第 4 轮权重：
   docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --exps exp04_color_token --epochs 4 --limit 8
   ```
6. **小样通过后，按正式套件依次在后台启动全量评测**（默认 `human_coarse_manifest.jsonl` 186 张，每 4 轮一评，支持中断后重跑续评）：
   ```bash
   docker run -d --name "real-bench-$S" "${opts[@]}" "$IMAGE" "${cmd[@]}"
   docker logs -f "real-bench-$S"
   ```

### 3. 监控与完工汇报要求
- 进度查看：进入输出目录 `$R/outputs/real_bench/<suite>/human_coarse_manifest-186-051e2a7b6194/`，查看 `tail -f progress.log`、`cat progress.json`、`cat summary.csv`。
- 完成后向用户逐套件汇报：**完成图片数、失败数、各模型/轮次关键指标（`DE00_HEX`、`DE00_ref`、`IoU` 等）、`summary.csv` 完整路径，以及缺失/跳过的权重**。
- 详细参数（切换卡数、四份清单、`--watch`、`--lpips`、权重审计口径）见 [`REAL_BENCH.md`](REAL_BENCH.md)。

---

# Part_Edit_Experiments (v2)

> 本分支新增的 Qwen、FLUX.1-Kontext 和 SD 基座微调请按 [八卡直接运行说明](backbone_training/README_8GPU.md)（SD 和容器方案见 [单独说明](backbone_training/README.md)） 操作。以下命令用于旧版 FLUX.1-Fill 实验。

基于魔搭开源框架 **DiffSynth-Studio 2.1.12**（原样内置于 `vendor/DiffSynth-Studio`，零源码修改）的 FLUX.1-Fill-dev 部件改色 8 组对照实验套件，针对 **8 × RTX 4090（物理 24 GB）** 无人值守长跑重构。

## 5 步快速上手（目标 8 × 4090-24G 服务器）

```bash
# 1. 拉取仓库
git clone https://github.com/sishuiniunian/partedit-code.git && cd partedit-code

# 2. 构建镜像（含内置单元测试校验）
docker build -t partedit:v2 .

# 3. 准备数据挂载目录与 HuggingFace Token（需有 FLUX.1-Fill-dev / FLUX.1-dev 访问权限）
export HF_TOKEN=hf_xxx
mkdir -p /data/partedit

# （可选推荐）提前一次性下载资源并构建持久化全部 7 个缓存（后续任何调试/冒烟/正式运行都直接秒级复用，不再重算）
docker run --rm --gpus all --shm-size 32g --ipc host \
  -e HF_TOKEN -v /data/partedit:/resources partedit:v2 \
  bash -c "python -m partedit.prepare --all && python -m partedit.prepare --cache all --num-shards 8"

# 4. 先跑一轮快速冒烟（64 条样本 × 1 epoch，自动复用已有缓存，验证 8 卡通信、24G 显存无 OOM 及全链路产出）
docker run --rm --gpus all --shm-size 32g --ipc host \
  -e HF_TOKEN -e LIMIT=64 -e EPOCHS=1 -e SUITE=smoke \
  -v /data/partedit:/resources partedit:v2

# 5. 冒烟通过后，启动正式 5 epoch 全量 8 组实验（支持宿主机重启/异常自动续跑）
docker run -d --name partedit --gpus all --shm-size 32g --ipc host --restart unless-stopped \
  -e HF_TOKEN -v /data/partedit:/resources partedit:v2
```

### 实时查看进度与结果
```bash
docker logs -f partedit                                # 实时日志（每 10 步 / 每张图 / 缓存每 15s）
cat /data/partedit/outputs/main_5ep/status.json        # 当前实验、阶段、百分比、ETA
cat /data/partedit/outputs/main_5ep/summary.md         # 8 组指标汇总表（每完成一组实时更新）
```

> 若目标机需要 HF 镜像或代理，直接在 `docker run` 中追加 `-e HF_ENDPOINT=...` 或 `-e http_proxy=... -e https_proxy=...` 即可。

---

## 核心改进（对比旧版）

- **解决多卡长跑卡死（Epoch 13 挂起）**：
  - 镜像默认启用 `NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1`、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`，DDP 进程组超时 **30 分钟**（任一卡异常立即退出并由容器重启续跑，不再无限死锁）。
  - 取消多进程 fork DataLoader，改为每卡无状态确定性直接读取缓存（`torch.Generator().manual_seed(seed + epoch)` 按 rank 切片），彻底消除 8 进程 × 多 worker 在 `/dev/shm` 与磁盘 I/O 上的竞争与 fork 死锁。
  - `exp03_paint_anything` 8 卡同步触发 512×512 锚点步，消除跨卡分辨率不一致造成的等待。
- **真正无损的断点续跑**：
  - 固定输出目录 `/resources/outputs/$SUITE/$exp/{ckpt,lora,preds,metrics,logs}`，不再产生 `_resume_*` / `_aborted_*` 目录。
  - 每 400 步（≈ 40–60 分钟）及每 epoch 末原子写入 `ckpt/latest`（含可训练权重 + AdamW 状态 + 各 rank RNG + step），任意时刻 `docker kill` 重启后无缝续训。
  - 推理逐图原子落盘（`.tmp.png → {sid}.png`），重启只补缺失图片。
- **透明实时日志**：缓存构建每 15 秒汇总 8 卡总进度与 ETA；训练每 10 步打印 loss、滑动平均、步速、ETA、NVML 显存；推理每张图打印耗时与 ETA，主进程每 60 秒汇总全 shard 总进度；同步刷新 `status.json`。

---

## 8 组实验一览（统一 5 epoch，FLUX.1-Fill-dev + keep_source）

公共超参：DiT LoRA `r=32`、`lr=1e-4`、`seed=42`、`max_pixels=1048576`、8 卡全局 batch 8、**5 epoch**（5,215 步）；推理 `steps=30, guidance=3.5, seed=42`；数据 `train 8343 / val 492 / test 966`。

| 顺序 | 实验 | Method | 条件注入方式 | 旁路缓存 | 未检查点 Single Blocks | 预估训练时长（8×4090） |
|---|---|---|---|---|---|---|
| 1 | `exp07_sca_v1` | `sca_v1` | `#HEX → CIELAB(3) → MLP` 粗掩码图像 Token 残差 | 无 | 6 | ~7–9 h |
| 2 | `exp08_sca_v2` | `sca_v2` | `CIELAB(3) + 相对明度 S_token(1) → MLP 4→128→3072` | `shading` | 6 | ~7–9 h |
| 3 | `exp01_rgb_precolor` | `rgb_precolor` | 像素级涂色后过 VAE 作为 Fill 条件 | `precolor` | 6 | ~7–9 h |
| 4 | `exp04_color_token` | `implicit_color_token` | `Lab → K=4` 个 4096 维 Token 拼到文本序列末尾 | 无 | 6 | ~7–9 h |
| 5 | `exp06_vae_swatch` | `vae_swatch` | 纯色图 VAE 16 通道拼到 Fill 条件（80→96） | `swatch` | 6 | ~7–9 h |
| 6 | `exp03_paint_anything` | `paint_anything` | `<color> #HEX </color>` 提示 + 15% 高噪声纯色锚点 | `pa_prompt` + `pa_anchors` | 6 | ~7–9 h |
| 7 | `exp05_controlnet` | `color_controlnet` | 前 2 层并行 ControlNet（384 维输入） | `ctrl` | 0 | ~8–10 h |
| 8 | `exp02_text_lora` | `text_lora` | T5-XXL + CLIP-L（在线 BF16）+ DiT 联合 LoRA | 仅共享缓存 | 5 | ~12–16 h |

---

## 显存目标与配置（物理 24 GB RTX 4090，NVML 进程总占用口径）

| 阶段 | Allocator 上限 | 目标稳态（NVML） | 峰值上限（NVML） | 机制 |
|---|---|---|---|---|
| 训练（7 组 DiT） | 20.5 GiB | 17–20 GiB | ≤ 21.5 GiB | FP8 DiT + 共享缓存 + 选择性梯度检查点（`uncheckpointed_single_blocks`） |
| 训练（`exp02_text_lora`） | 20.5 GiB | 17–20 GiB | ≤ 21.5 GiB | 冻结文本线性层 CPU 卸载 + `uncheckpointed_single_blocks=5` |
| 推理（8 组全部） | 20.5 GiB | ≥ 17 GiB | ≤ 21.5 GiB | FP8 DiT + FP8 T5 + CLIP + VAE 全常驻 GPU（`exp02` 常驻 10 层 BF16 T5 block） |
| 缓存 / 评测（分钟级） | 20.5 GiB | 短时可 < 16 GiB | ≤ 21.5 GiB | 8 卡并行分片构建与多进程评测 |

> 注：重构交付时开发机 `lab-59` 8 卡处于全满状态，待目标 24G 机跑完第 4 步冒烟命令后，可直接从 `/data/partedit/outputs/smoke/*/train_perf.json` 与 `infer_perf.shard0.json` 查看每组实测 `peak_nvml_gib` / `steady_nvml_gib` 并按需微调各 `configs/exp*.yaml` 中的 `uncheckpointed_single_blocks`。

---

## 常用单阶段调试命令

```bash
# 仅检查数据/模型/GPU 完整性
python -m partedit.prepare --check --resources /data/partedit

# 仅跑单个实验（如 exp07_sca_v1）
docker run --rm --gpus all --shm-size 32g --ipc host \
  -e HF_TOKEN -e EXPS="exp07_sca_v1" -e NGPU=8 \
  -v /data/partedit:/resources partedit:v2
```

> 历史数据制作脚本（`relabel_3ddata_ours_lite.py`、`resplit_object_level.py`、`bundle_resources.py` 等）保留在 git 历史 `7cc7b69` 之前。
