# Part-Edit 基座微调与评测 · Docker

> 已申请到八卡环境时直接使用 [八卡下载与启动 README](README_8GPU.md)，无需 Docker。

**这次只跑原生编辑基座 LoRA。** 使用本目录的 [Dockerfile](Dockerfile)，从仓库根目录构建。仓库根目录原有的 Dockerfile 和 run_all.sh 用于之前的 FLUX.1-Fill 实验。请保留整个仓库，远程镜像会读取根目录的 requirements.txt 和 vendor/DiffSynth-Studio。

| 机器 | 镜像 | 默认队列 | 宿主机默认 ROOT |
|---|---|---|---|
| 远程 8 × 4090 24GB | partedit-backbones:remote | q21、q21_swatch、q2511、q2511_swatch、kontext | ~/partedit_base_runs |
| 本地 2 卡 | partedit-backbones:local | sd15、sdxl | ~/partedit_sd_runs |

每个模型先做小规模训练、推理和评测（smoke），通过后自动跑正式实验（full），完成两套评测再换模型。两个队列拒绝跨组任务和 FLUX.2。当前不跑 Color Token 消融、数据规模实验或外部公开集。

## 分辨率和实验可比性

旧 FLUX.1-Fill 主实验的 base.yaml 使用 max_pixels=1048576。逐份读取 keep_source_verified 中的训练缓存，4,230 张为 1024×1024，4,113 张为 1200×800。该缓存按清单行号命名。

训练和推理默认使用 `SIDE=native TAG=native`。SD 1.5、SDXL、Qwen 2511 和 FLUX.1 Kontext 直接使用上述两种尺寸。Qwen 2.1 的宽高需要对齐到 32，横图在右侧补 16 列到 1216×800，方图不变。其他尺寸同样只在右侧或下方补齐。图像和目标图复制边缘，粗掩码补零。补齐区域参与训练，保存预测前裁掉。评测发现原生模式预测尺寸不符会报错。

更新代码后需重新构建对应镜像。旧版 512 的缓存、权重和指标保留在原目录。复现旧流程可显式设置 `SIDE=512 TAG=default`。切换分辨率、卡数或全局批量要换 TAG。原生 smoke 的 Blender 测试在至少两卡时包含方图和横图，full 保持原始评测清单。

三卡预检举例，按需选择镜像。正式八卡训练使用默认配置，勿沿用三卡的 TAG 和全局批量。

```bash
TAG=native3 GPUS=2,3,4 NPROC=3 GLOBAL_BATCH=3 bash docker.sh local smoke
TAG=native3 GPUS=2,3,4 NPROC=3 GLOBAL_BATCH=3 bash docker.sh remote smoke
```

见 [原生尺寸验证](logs/native_verification.md) 和 [旧版 512 吞吐对照](logs/runtime_verification.md)。

## 给远程 8 卡机器的执行步骤

宿主机需要 Git、Bash、可访问的 Docker Engine、NVIDIA Container Toolkit、支持 CUDA 12.4 的驱动及可用的 8 张卡。无需宿主机 Conda、Python 或 CUDA 工具链。将 ROOT 放在可写的大容量本地 SSD，留出镜像、数据压缩包与解包文件、多个基座、特征缓存、预测和断点的空间。

在当前 shell 配好 Hugging Face 只读令牌 HF_TOKEN。账号需要能访问 ZiYu1510/partedit、black-forest-labs/FLUX.1-Kontext-dev 和 black-forest-labs/FLUX.1-dev。令牌只在运行时通过环境变量传入，不要写进 Dockerfile、Git 或共享日志。

```bash
git clone -b backbone-training https://github.com/sishuiniunian/partedit-code.git
cd partedit-code/backbone_training
# 已有该分支时，进入 backbone_training 后用 git pull --ff-only 更新
export ROOT="$HOME/partedit_base_runs"
# 如未设置 HF_TOKEN，可在交互终端执行以下一行
if [ -z "${HF_TOKEN:-}" ]; then read -rsp 'HF_TOKEN ' HF_TOKEN && echo; fi
export HF_TOKEN
docker version && nvidia-smi
bash docker.sh remote plan
bash docker.sh remote build && bash docker.sh remote check && bash docker.sh remote start
bash docker.sh remote logs
```

- `plan` 只打印计划。`build` 构建镜像并检查导入。`check` 在容器里检查每张卡的可见性、BF16、远程至少 22 GiB 空闲显存（本地至少 20 GiB）和 NCCL all-reduce，不下载权重。
- `start` 后台启动，自动执行 GPU 检查并按需下载。首次启动可直接执行上面的命令。退出日志跟踪用 Ctrl+C，训练继续运行。
- 可选的 `bash docker.sh remote prepare` 在 CPU 容器内先下载并校验数据，预取队列需要的模型。可加任务名，例如 `bash docker.sh remote prepare q2511`。同一 ROOT 同时只跑一个准备或训练任务。
- 只做预检用 `bash docker.sh remote smoke q2511`。若 Kontext 授权还没通过，先用 `bash docker.sh remote start q2511 q2511_swatch q21 q21_swatch`，之后用 `bash docker.sh remote start kontext`。
- 若需访问镜像站，设置受信任的 HF_ENDPOINT。可以设置 HF_HUB_DISABLE_XET=1。更新代码后重新 build，已运行的容器仍使用旧镜像。

## 本机 SD1.5 和 SDXL

在同一分支的 backbone_training 目录执行。卡号按当时空闲情况选择。以下示例保留 lab-59 的两卡设置。

```bash
export ROOT="$HOME/partedit_sd_runs"
nvidia-smi
export GPUS=2,4
bash docker.sh local plan
bash docker.sh local build && bash docker.sh local check && bash docker.sh local start
bash docker.sh local logs
```

lab-59 自动只读挂载已有的 ~/partedit_probe/models、~/partedit_lab59_resources/datasets/blender 和 ~/archive/zhouzy/Part_Edit_file/collect_photo_seg/real_bench_pairs。模型沿用原绝对路径，以匹配既有 config.json。其他机器可设置 MODELS、BLENDER、REAL 为完整的宿主机绝对目录，未提供的资源按需下载。提供 MODELS 会关闭模型下载，需包含对应模型的完整文件。新机器如需下载，请提前导出 HF_TOKEN。

仅测试 SDXL 可用 `GPUS=2,4 bash docker.sh local smoke sdxl`。要单独验证新容器能从头训练，可用 `TAG=docker_test GPUS=2,4 bash docker.sh local smoke sd15`，避免命中已有预检断点。单卡新实验可用 `TAG=single NPROC=1 GPUS=2 bash docker.sh local start sd15`。全局批量默认 8，NPROC 必须整除 GLOBAL_BATCH。

## 与旧实验对应的 Docker 参数

镜像沿用旧版固定摘要的 PyTorch 2.6.0、CUDA 12.4、cuDNN 9。远程使用仓库内置 DiffSynth、Transformers 5 和 bitsandbytes，本地使用 Diffusers 和 Transformers 4。两个镜像的工作目录为 /workspace/partedit/backbone_training。宿主机 ROOT 挂载到 /resources，容器使用宿主机用户的 UID/GID，独立分配 32 GiB 共享内存上限，默认关闭 NCCL P2P 和 IB。

如果调度平台要求提供原始 Docker 命令，以下为远程默认队列的示例。**与上面的脚本二选一**，在仓库根目录执行。

```bash
export ROOT="${ROOT:-$HOME/partedit_base_runs}"
mkdir -p "$ROOT"
docker build -f backbone_training/Dockerfile --target remote -t partedit-backbones:remote .
docker run --rm -d --init --name partedit-backbones-remote \
  --gpus all --shm-size 32g --user "$(id -u):$(id -g)" \
  -e USER=partedit -e HOME=/tmp/partedit -e HF_TOKEN \
  -v "$ROOT:/resources" partedit-backbones:remote launch
docker logs -f partedit-backbones-remote
docker exec partedit-backbones-remote python status.py
```

本地构建参数改成 `--target local -t partedit-backbones:local`，运行时使用该镜像和独立容器名、ROOT，GPU 参数用 `--gpus '"device=2,4"'`。容器内切勿再次指定物理卡号。lab-59 建议直接用脚本，自动加入三个只读挂载。入口支持 plan、check、prepare、smoke、launch、status、bash、python。修改旧实验的根目录 Dockerfile 不会改变这套镜像。

## 远程 24 GiB 显存、吞吐与对照条件

默认值随镜像生效。优先关注每秒训练图片数、同步耗时和剩余显存。下载、等锁、加载、CPU 评测时，GPU 利用率会下降。

- **容量保护**。启动远程任务前要求每卡至少 22 GiB 空闲。每个工作进程的 PyTorch 分配器上限取 CAP_GIB 和启动空闲量减 2 GiB 的较小值，CAP_GIB 默认 21，可设 18 至 21。每步检查整卡占用，读到已用量达到 23 GiB 或剩余量不超过 1 GiB 会停止任务。NCCL、CUDA 上下文和其他进程会占用额外显存，瞬时峰值和外部抢占仍可能导致 OOM。
- **减少重复计算**。原生尺寸下 Qwen 默认 ACT_OFFLOAD=1，将检查点激活卸载到 CPU，需留意主机内存。Kontext 默认使用自适应保留激活。每次训练或恢复的首步全部使用梯度检查点。后续按各卡实时可用显存逐块判断是否保留激活，ACT_TARGET_GIB 在原生模式默认 14，旧数字模式下 Qwen 默认 17、Kontext 默认 18，表示前向阶段的软目标，包含模型和优化器。预算还要为反传留至少 3 GiB。接近分配器上限会下调目标。在梯度同步前若因保留激活发生 PyTorch OOM，该卡清空本步梯度并用相同样本和随机种子重试一次，后续回到全部重算。基础模式、加载、通信和优化器异常会直接报错，避免重复更新。ADAPTIVE_ACT=0 可关闭此优化，ACT_OFFLOAD=1 也会关闭它。
- **减少卡间等待**。默认 SHAPE_BATCH=auto。新建的远程八卡 full 按该数据集元数据 render_batch 区分 square 和 bulk，先按原逻辑打乱和补齐，再优先把同尺寸样本分组，并随机打乱分组。原图尺寸分别为 1024×1024 和 1200×800。每轮 8,343 条样本加 1 条补齐，仍为 1,043 步。每轮样本集合、全局批量和更新次数不变，样本顺序及每步的随机数对应关系会改变。已有实验从 config.json 恢复原策略。严格复现旧顺序可设 SHAPE_BATCH=0。要让新建本地 SD 对照也使用相同分组，可用新 TAG 并设 SHAPE_BATCH=1。显式改变已保存的分组策略需要新 TAG。
- **数据及通信**。CPU 预读下一张图，训练预取下一批特征，远程使用页锁定内存。初始广播和梯度同步按约 32 MiB 分组。远程按训练阶段启动时可用主机内存估算 1 至 4 个并发权重加载进程，兼顾容器内存限制。若主机内存偏紧，可用 LOAD_PARALLEL=1。建议把 ROOT 放在本地 NVMe 上，避免八个进程反复读取网络盘。
- **对照检查**。以下命令分别使用独立的 TAG 比较同样的两步 smoke，第一步包含预热。两步只检查能否运行。正式吞吐应在八卡稳定训练时，结合持续多步的 avg_images_sec 和各卡 sync_ms 判断。

```bash
TAG=check_auto bash docker.sh remote smoke kontext
TAG=check_recompute ADAPTIVE_ACT=0 bash docker.sh remote smoke kontext
```

## 日志、停止和恢复

```bash
# 以下以远程为例，本机把 remote 换成 local 并使用本地 ROOT
bash docker.sh remote status
tail -f "$ROOT/logs/container.log"
# 确需中断时执行
bash docker.sh remote stop
# 保持 ROOT、TAG、卡数、配置和数据不变，重新启动可恢复
bash docker.sh remote start
```

容器退出后自动清理，文件保留在宿主机。机器重启后需重新执行 start。status 在独立 CPU 容器内读取快照，AGE 表示距离上次更新的秒数。进程是否存活以 `docker ps` 为准，ETA 只代表当前阶段。

- `$ROOT/logs/` 下 build-*.log 记录构建，*.freeze 记录包版本，container.log 包含设备 UUID、NCCL、准备和队列输出，queue.log 记录训练阶段，gpus.csv 约每 2 秒采集一次可见 GPU 的负载、显存、功率和温度。phases.jsonl 按 session 记录每次切换和上一阶段耗时。phase.json 记录当前阶段、任务序号、下一个任务及错误位置，live.json 保存最新设备快照。每 30 秒输出一次 HEARTBEAT，等待加载时也会显示。
- `$ROOT/$TAG/{smoke,full}/模型名/` 下 config.json 保存参数。原生模式 TAG 默认 native。logs/rank*.jsonl 记录每步样本、loss、梯度范数、学习率、吞吐、显存和 ETA，status*.json 为最新快照。GPU 序号是容器内编号，可通过 container.log 的 UUID 映射到物理卡。
- 各任务 logs/devices.jsonl 按 UUID 关联 GPU、进程、任务和阶段。训练时同一阶段约一分钟平均利用率低于 70%、显存占用达到 22 GiB 或剩余量低于约 1.5 GiB 会在心跳中提示。样本不足或加载阶段不会触发训练低利用率提示。status 里 avg60 表示同一活动最近 60 秒的采样均值。
- 每步字段包含等数据 input_wait_ms、前反向 forward_backward_ms、同步 sync_ms、优化器 optimizer_ms、当步 images_sec、含保存等开销的累计 avg_images_sec、保留与重算块数、当步分配与预留峰值。输入等待与 GPU 时间可能重叠。sync_ms 包含等其他卡的时间。遇到长时间低利用率，先看 loading / waiting_for_host_RAM，再看 input_wait_ms 和各卡 sync_ms 是否分化。
- logs/performance.json 按卡汇总本次调用的加载、排队、保存时间、显存、利用率、耗时中位数和 P95。步耗时统计排除预热首步。另见队列日志 PERF 行。若任务太短没有采到训练利用率，显示 n/a。
- latest.pt 和每轮 ep*.safetensors 保存在挂载目录。编码缓存和预测文件按样本跳过，训练从最近断点恢复。完成所有评测后写入 complete。每轮最后一个批次从打乱后的开头补足。
- 正式任务 b966、real 保存 PNG，b150 从 b966 复用图片。三组各保存 cases.csv 和 summary.csv。全局 all_metrics.csv 的 run 列区分 smoke 与 full。只汇报 full。
- Docker socket permission denied 表示当前账号无法连接 Docker 引擎，请联系管理员开通访问或使用已授权的容器节点。若 NCCL 检查失败，先检查容器可见 GPU 和驱动。若显存不足，检查其他进程，对 DiT 可换新 TAG 并设 ACT_OFFLOAD=1 做预检。仍需在真实 8 卡机器上观察整卡峰值和吞吐。

## 对照协议

训练仅用 ZiYu1510/partedit 的 Blender 8,343 个样本，校验 492 条验证集、966 条测试集的文件路径。全测 Blender966，同时按 blender150.txt 单独汇总固定 150 条，并另测 Real-186。data.py 固定 dataset 与 real_bench 版本并校验 tar SHA256。推理不读取目标图或精确掩码像素。原生分辨率、LoRA rank 32、学习率 1e-4、5 轮、seed 42、30 步推理。所有输出直接评测，评测时按原图尺寸对齐。不同基座的条件接口和量化策略不同，不能把跨基座差异全部归因于颜色条件。

| 任务 | 输入 | 主干 |
|---|---|---|
| q2511、q2511_swatch | 原图、粗掩码、HEX，后者加第三张色块 | Qwen-Image-Edit-2511，NF4 |
| q21、q21_swatch | 同上 | Qwen-Image-2.1，原生尺寸使用 NF4，旧数字模式为 BF16 |
| kontext | 粗掩码红色轮廓和 HEX | FLUX.1-Kontext-dev，NF4 |
| sd15、sdxl | 原生九通道修复，遮挡原图、粗掩码和 HEX | SD1.5、SDXL Inpainting，BF16 |

按 PART_EDIT_README §3 计算 BG-PSNR、BG-dE00、Boundary-dE（外环 15px）、Target-dE（附 <5 比例）、GT-Cov@10、In-PSNR、Shading_r_L、Grad-Sim。3D 主色参考渲染目标，真实照片主色参考指定 HEX。两套 GT-Cov@10 和 In-PSNR 都对照 target_image。退化样本的无定义指标排除并标注有效计数。预检证据见 logs/local_verification_summary.md。
