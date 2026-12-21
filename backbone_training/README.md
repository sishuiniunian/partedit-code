# Part-Edit 基座微调与评测 · Docker

**这次只跑原生编辑基座 LoRA。** 使用本目录的 [Dockerfile](Dockerfile)，从仓库根目录构建。仓库根目录原有的 Dockerfile 和 run_all.sh 用于之前的 FLUX.1-Fill 实验。请保留整个仓库，远程镜像会读取根目录的 requirements.txt 和 vendor/DiffSynth-Studio。

| 机器 | 镜像 | 默认队列 | 宿主机默认 ROOT |
|---|---|---|---|
| 远程 8 × 4090 24GB | partedit-backbones:remote | q2511、q2511_swatch、q21、q21_swatch、kontext | ~/partedit_base_runs |
| 本地 2 卡 | partedit-backbones:local | sd15、sdxl | ~/partedit_sd_runs |

每个模型先做小规模训练、推理和评测（smoke），通过后自动跑正式实验（full），完成两套评测再换模型。两个队列拒绝跨组任务和 FLUX.2。当前不跑 Color Token 消融、数据规模实验或外部公开集。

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

- `plan` 只打印计划。`build` 构建镜像并检查导入。`check` 在容器里检查每张卡的可见性、BF16、至少 20 GiB 空闲显存和 NCCL all-reduce，不下载权重。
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

- `$ROOT/logs/` 下 build-*.log 记录构建，*.freeze 记录包版本，container.log 包含设备 UUID、NCCL、准备和队列输出，queue.log 记录训练阶段，gpus.csv 每 10 秒记录可见 GPU 的负载与显存。
- `$ROOT/$TAG/{smoke,full}/模型名/` 下 config.json 保存参数。TAG 默认 default。logs/rank*.jsonl 记录每步样本、loss、梯度范数、学习率、吞吐、显存和 ETA，status*.json 为最新快照。GPU 序号是容器内编号，可通过 container.log 的 UUID 映射到物理卡。
- latest.pt 和每轮 ep*.safetensors 保存在挂载目录。编码缓存和预测文件按样本跳过，训练从最近断点恢复。完成所有评测后写入 complete。每轮最后一个批次从打乱后的开头补足。
- b150、real 各保存 PNG、cases.csv、summary.csv。全局 all_metrics.csv 的 run 列区分 smoke 与 full。只汇报 full。
- Docker socket permission denied 表示当前账号无法连接 Docker 引擎，请联系管理员开通访问或使用已授权的容器节点。若 NCCL 检查失败，先检查容器可见 GPU 和驱动。若显存不足，检查其他进程，对 DiT 可换新 TAG 并设 ACT_OFFLOAD=1 做预检。CAP_GIB 默认 21，仅约束 PyTorch 分配器，采样超过 23 GiB 会报错。仍需在真实 8 卡机器上观察整卡峰值和吞吐，无法靠采样保证瞬时总显存和利用率。

## 对照协议

训练仅用 ZiYu1510/partedit 的 Blender 8,343 个样本，校验 492 条验证集、966 条测试集的文件路径。按 blender150.txt 固定抽取 150 条测试样本并另测 Real-186。data.py 固定 dataset 与 real_bench 版本并校验 tar SHA256。推理不读取目标图或精确掩码像素。512 长边、LoRA rank 32、学习率 1e-4、5 轮、seed 42、30 步推理。所有输出直接评测，评测时按原图尺寸对齐。不同基座的条件接口和量化策略不同，不能把跨基座差异全部归因于颜色条件。

| 任务 | 输入 | 主干 |
|---|---|---|
| q2511、q2511_swatch | 原图、粗掩码、HEX，后者加第三张色块 | Qwen-Image-Edit-2511，NF4 |
| q21、q21_swatch | 同上 | Qwen-Image-2.1，BF16 |
| kontext | 粗掩码红色轮廓和 HEX | FLUX.1-Kontext-dev，NF4 |
| sd15、sdxl | 原生九通道修复，遮挡原图、粗掩码和 HEX | SD1.5、SDXL Inpainting，BF16 |

按 PART_EDIT_README §3 计算 BG-PSNR、BG-dE00、Boundary-dE（外环 15px）、Target-dE（附 <5 比例）、GT-Cov@10、In-PSNR、Shading_r_L、Grad-Sim。3D 主色参考渲染目标，真实照片主色参考指定 HEX。两套 GT-Cov@10 和 In-PSNR 都对照 target_image。退化样本的无定义指标排除并标注有效计数。预检证据见 logs/local_verification_summary.md。
