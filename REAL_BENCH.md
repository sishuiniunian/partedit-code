# 真实照片推理与跨轮次对比

使用已训练好的权重，沿用原有八种方法的推理流程。不会启动训练或重下底模。先找到旧任务挂载的资源根目录（如 `/data/partedit`），其中应有 `models/` 和 `outputs/<suite>/exp*/lora/`。每个 suite 独立运行，跳过没有对应配置或没有指定轮次的模型并在日志提示。默认每 4 轮评一次，实际 Ep4、8、12、16、20 对应文件名 `epoch-3`、`7`、`11`、`15`、`19`。`exp02` 使用同名目录。仅有 `final` 权重时无法推断实际轮次。

## 真实照片评测集（HuggingFace 已托管）

- **代码仓库与分支**：`https://github.com/sishuiniunian/partedit-code.git`（分支 `real-bench-every4`）
- **数据仓库（公开，无需 `HF_TOKEN`）**：`https://huggingface.co/datasets/ZiYu1510/partedit`
- **固定版本（revision）**：`40f4768187755b79e3dd729ce4dea0299db5469b`
- **远端文件**：
  - `real_bench/bundle_index.json`（SHA256: `a385f50e433c871aab42409980fd9c5b32fb0d6c82f98e5f8be20feec9a76d96`）
  - `real_bench/real_bench_pairs.tar`（1.32 GiB，5,564 个文件，SHA256: `baa3c59aaca0023f27b8e4d450753c4b36ae3fa18e1c4cdc3f2ea66dd353118b`）
- **默认安装目录**：`$R/datasets/real_bench_pairs/`（解包后自动写入 `.resource_receipt.json`，重复运行自动跳过，不会影响已有的 `datasets/blender`、`models/` 或 `outputs/`）

> 如目标机在国内访问 HuggingFace 较慢，可在下载命令中追加 `-e HF_ENDPOINT=https://hf-mirror.com`（容器）或 `export HF_ENDPOINT=https://hf-mirror.com`（宿主机）。

## 启动时选择 2、4、8 卡

不传卡数时默认使用当前环境全部可见的 CUDA 设备。只分配 4 卡的容器无需传参。可见不代表空闲，共享服务器请按分配情况指定设备。下表参数追加在 `python -m partedit.real_bench` 命令后。每次启动只选一种方式。

| 本次分配 | 参数 |
|---|---|
| 全部可见卡 | 不加参数 |
| 前 2、4、8 张可见卡 | `--ngpu 2`、`--ngpu 4`、`--ngpu 8` 三选一 |
| 指定卡号 | 例如 `--gpus 2,3,6,7` |

如果启动环境有 `CUDA_VISIBLE_DEVICES=2,3,6,7`，默认使用这四张，`--ngpu 2` 使用 2、3。显式卡号也按该列表的原始编号填写。只看到 4 张时若请求 8 张，会在正式推理前报错。无 GPU 的机器仍可用 `--dry-run` 做文件检查，此时不验证硬件。

切换卡数时等上一进程退出，再用相同的套件、清单、权重、资源路径和样本限制重启，只改 GPU 参数。已评分的任务直接复用，未完成的任务按剩余图片重新均分。运行中不会自动增减 GPU。原训练入口不受影响。

## 给目标机 AI 的任务

在原服务器上保留现有训练、容器和工作区，使用 `https://github.com/sishuiniunian/partedit-code.git` 的 `real-bench-every4` 分支独立检出到新目录（如 `partedit-real-eval`）。查找原资源根目录（含 `models/` 和 `outputs/<suite>/exp*/lora/`）与已有容器镜像（如 `partedit:v2`），并列出所有正式训练套件，排除 `smoke`、`debug` 和测试套件。检查 `$R/datasets/real_bench_pairs/human_coarse_manifest.jsonl` 是否存在；若不存在，执行 `python -m partedit.prepare --real-bench --resources /resources` 从 HuggingFace `ZiYu1510/partedit`（revision `40f4768187755b79e3dd729ce4dea0299db5469b`）一键下载、校验 SHA256 并解包到 `$R/datasets/real_bench_pairs`。核对本次分配的显卡及其空闲情况，不打断其他任务。先执行 `--inventory` 和 `--dry-run` 汇报全部套件、模型和轮次，再取一个存在的模型、一个实际第 4 轮权重、8 张照片验证当前卡数的推理和评测。小样通过后按套件依次在后台全量运行（默认 `human_coarse_manifest.jsonl`）。逐项核实图片数、失败数、指标、`summary.csv` 路径和漏掉的权重。不要运行 `run_all.sh` 或 `run_continue_20ep.sh`。

## 在已有容器镜像中运行

在宿主机的新目录下执行。下例假设所有显卡均已分配给当前任务。若只想用前四张可见卡，可在定义 `cmd` 后执行 `cmd+=(--ngpu 4)`；若只用指定卡号（如 2,3,6,7），可执行 `cmd+=(--gpus 2,3,6,7)`。用挂载覆盖镜像中的旧代码，不需要重建镜像。GPU 编号按容器内可见顺序设置。

```bash
# 1. 独立检出 real-bench-every4 分支（不影响原有训练目录与容器）
git clone --branch real-bench-every4 --single-branch https://github.com/sishuiniunian/partedit-code.git partedit-real-eval
cd partedit-real-eval

# 2. 设置资源根目录、套件名与已有镜像名（按实际环境替换）
R=/data/partedit
S=main_5ep
IMAGE=partedit:v2
opts=(--gpus all --shm-size 32g --ipc host -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit)

# 3. 从 HuggingFace 一键下载、校验 SHA256 并解包 real_bench_pairs 到 $R/datasets/real_bench_pairs
#    （已存在且校验通过时自动跳过；如需国内镜像可追加 -e HF_ENDPOINT=https://hf-mirror.com）
docker run --rm -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit "$IMAGE" \
  python -m partedit.prepare --real-bench --resources /resources

# 4. 盘点所有正式训练套件与已导出的轮次
docker run --rm -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -w /workspace/partedit "$IMAGE" \
  python -m partedit.real_bench --resources /resources --inventory

# 5. 定义评测命令（默认读取 /resources/datasets/real_bench_pairs/human_coarse_manifest.jsonl）
cmd=(python -m partedit.real_bench --resources /resources --suite "$S" --every 4)

# 6. dry-run 校验数据与全部入选权重
docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --dry-run

# 7. 8 张照片小样验证（按 dry-run 结果替换存在的模型名及轮次）
docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --exps exp04_color_token --epochs 4 --limit 8

# 8. 核查小样成功后启动后台全量评测
docker run -d --name "real-bench-$S" "${opts[@]}" "$IMAGE" "${cmd[@]}"
docker logs -f "real-bench-$S"
```

> 若 `real_bench_pairs` 已手动放在宿主机其他路径 `D=/path/to/real_bench_pairs`，可在 `opts` 追加 `-v "$D:/bench:ro"` 并在 `cmd` 追加 `--manifest /bench/human_coarse_manifest.jsonl`。

## 在原 Python 环境中运行

```bash
# 1. 下载校验 real_bench_pairs 到 /data/partedit/datasets/real_bench_pairs
python -m partedit.prepare --real-bench --resources /data/partedit

# 2. 盘点与 dry-run
python -m partedit.real_bench --resources /data/partedit --inventory
python -m partedit.real_bench --resources /data/partedit --suite main_5ep --every 4 --dry-run
```

> **手动下载备选**（不使用 `prepare.py` 时）：
> ```bash
> mkdir -p "$R/datasets/real_bench_pairs"
> huggingface-cli download ZiYu1510/partedit real_bench/real_bench_pairs.tar \
>   --repo-type dataset --revision 40f4768187755b79e3dd729ce4dea0299db5469b \
>   --local-dir "$R/.downloads/real_bench_manual"
> tar -xf "$R/.downloads/real_bench_manual/real_bench/real_bench_pairs.tar" -C "$R/datasets/real_bench_pairs"
> ```

去掉 `--dry-run` 正式运行。默认选中所有有配置且权重存在的模型，每卡一个分片，依次评估各模型权重。`--gpus 2,3` 可指定两卡。`--epochs 4 8` 可指定实际轮次。`--watch 300` 可每 300 秒扫描新权重，只用于已分配独立推理卡时，不检查显卡是否被训练占用。未指定 `--watch` 时处理已有权重后退出。失败退出后可重复原命令，复用已完成的评分和未完成任务的临时预测。若更换了同名权重，请先移走对应旧的评测子目录。

默认清单为资源目录下 `datasets/real_bench_pairs/human_coarse_manifest.jsonl`。可用 `--manifest` 指定其他路径，清单与 `pairs/` 同级。当前版本包含以下四份，选一份即可。

| 清单 | 样本 | 含义 |
|---|---:|---|
| `human_coarse_manifest.jsonl` | 186 | 筛选保留，优先手绘粗掩码（默认） |
| `kept_manifest.jsonl` | 186 | 相同保留样本，使用原始粗掩码 |
| `human_only_manifest.jsonl` | 214 | 全部手绘样本，包含部分未保留样本 |
| `all_manifest.jsonl` | 733 | 全部原始配对 |

推理只用原图、粗掩码和含目标色的 prompt。精细掩码和参考图只用于校验和评分。`--lpips` 需要原本地 LPIPS 资源，默认关闭。终端 `DE00_HEX` 对应 `deltaE00_target_hex`，比较目标 HEX。`DE00_ref` 对应 `deltaE00_target`，比较合成参考图的部件代表色。

终端会显示各模型和轮次的表格。在资源目录的 `outputs/real_bench/<suite>/<清单名>-<样本数>-<摘要>/` 查看 `summary.csv`，逐样本明细位于 `<模型>/eval_ep004/metrics/per_case.csv`。每个权重成功评分且写出汇总表后清理本次生成的临时预测，旧版图片不动。日志和评分状态用于续跑。不同模型筛选条件会按本次选择重建汇总表。新版真实照片入口始终评分，不再使用 `--infer-only`。

## 盘点、检查与进度

先用以下命令列出资源目录中各套件的实际轮次。请排除测试套件，对每个正式套件分别做预检、小样和全量。原八组之外，`configs/real_bench` 下还提供 `exp09`、`09a`、`09b`、`10a`、`10b`、`10c` 的推理配置。空间训练损失不会在推理时挂载。

```bash
python -m partedit.real_bench --resources /resources --inventory
# 容器环境可在上方 opts 和 cmd 定义后执行
docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --inventory
```

`--dry-run` 会读取所有入选权重并比对当前模型预期的参数名和张量形状，记录 SHA-256、LoRA 对数、附加模块张量数和权重路径。`exp02` 另校验 DiT、CLIP、T5 文件校验和。若有 `resolved_config.json`，会核对方法和实验名。相同结构的权重若首次使用前被错误改名且没有可信记录，仅凭形状和首次计算的摘要无法证明来源。没有配置或权重的实验会提示跳过，检查失败的权重不会用于推理。其他有效任务继续，最后以非零状态报告失败项。

正式运行时在控制台及各实验 `logs/infer_*_shard*.log` 查看 `LOAD OK` 或 `LOAD FAILED`。使用热加载时核对已挂载的 LoRA A、B 对数。融合加载时没有挂载计数。已评分的任务显示 `cached`，无需重新加载模型。

每套评测的输出根目录含 `progress.log` 和 `progress.json`。进入启动时打印的输出目录后运行以下命令。

```bash
tail -f progress.log
cat progress.json
```

默认每 30 秒和阶段切换时汇报，可用 `--log-interval 60` 修改。`images` 为当前权重的已生成数，`scored` 为评分数，`jobs OK` 含缓存复用，`failed` 为失败权重数。`stage left` 是当前阶段预计剩余时间，`batch left` 和 `finish` 是本次扫描的单套件预计剩余时间及结束时间（服务器时区）。首次出图前显示 `pending`，先按已生成的新图片速度粗估，之后用已完成的整轮任务耗时估计后续权重。首轮预测可能受加载开销和未计入的评分时间影响。监控模式不包含未来尚未发现的权重。
