# Part-Edit 基座微调与评测

只训练原生编辑基座的 LoRA。两台机器分别运行自己的队列。FLUX.2 已停用，不会下载权重，也不能通过任务名启动。既往测试记录保留在本地。

| 机器 | 命令 | 顺序 | 产物根目录 |
|---|---|---|---|
| 远程 8 × 4090 24GB | `bash launch.sh` | q2511、q2511_swatch、q21、q21_swatch、kontext | ~/partedit_base_runs |
| 本地 2 卡 | `CUDA_VISIBLE_DEVICES=2,4 bash local_sd.sh` | sd15、sdxl | ~/partedit_sd_runs |

每个任务先跑小规模 smoke。通过后自动开始 full，跑完两套评测后再启动下一项。入口拒绝跨队列的任务名。两台机器分别使用独立的锁、日志、环境和结果表。未排入 Color Token 消融、数据规模实验或公开集测试。

## 远程 8 卡操作

需要 Linux、Git、Python 3.11（含 venv）、支持 CUDA 12.4 的驱动和足够的主机内存、磁盘空间。建议用本机 SSD 存放 ROOT。确认 8 张卡空闲，并让当前 shell 的 HF_TOKEN 有权访问数据及 black-forest-labs/FLUX.1-Kontext-dev 和 FLUX.1-dev。不要把令牌写入代码或日志。

```bash
git clone -b backbone-training https://github.com/sishuiniunian/partedit-code.git
cd partedit-code/backbone_training
export ROOT="$HOME/partedit_base_runs"
mkdir -p "$ROOT/logs"
PLAN_ONLY=1 bash launch.sh
nohup bash launch.sh >> "$ROOT/logs/nohup.out" 2>&1 </dev/null &
```

已有同分支仓库可执行 `git pull --ff-only`。没有 Kontext 权限时可先运行 `bash launch.sh q2511 q2511_swatch q21 q21_swatch`，获权后单独运行 `bash launch.sh kontext`。若只想预检，用 `bash setup.sh && bash run.sh smoke q2511`。远程只安装 DiffSynth 相关环境，脚本不需要远程安装 SD 环境。

## 本地 SD

本地入口优先复用 lab-59 已有的 Blender、Real-186、~/partedit_probe/models 及 flux-fill 和 qwen-image-edit 两个 Python 环境。后者仅供读取数据、评测及汇总，无需再下载 Qwen。其他机器缺少这些资源时按需创建 SD 环境与下载数据、模型。可覆盖 BLENDER、REAL、MODELS、SDPY、QPY。

```bash
PLAN_ONLY=1 bash local_sd.sh
nvidia-smi
# 先检查是否已有队列，避免重复启动。卡号按机器实际空闲情况选择。
export ROOT="$HOME/partedit_sd_runs"
mkdir -p "$ROOT/logs"
CUDA_VISIBLE_DEVICES=2,4 nohup bash local_sd.sh >> "$ROOT/logs/nohup.out" 2>&1 </dev/null &
```

指定一个模型可用 `CUDA_VISIBLE_DEVICES=2,4 bash local_sd.sh sdxl`。单卡可设 NPROC=1。全局批量默认 8，2 卡时每卡累积 4 次，8 卡时每卡 1 次。NPROC 必须整除 GLOBAL_BATCH。不同实验改用不同 TAG，恢复同一任务时保持配置与数据不变。

## 进度与中断恢复

```bash
# 本地
PROFILE=local python3 status.py
tail -f ~/partedit_sd_runs/logs/queue.log
# 远程
python3 status.py
tail -f ~/partedit_base_runs/logs/queue.log
```

设置了自定义 ROOT 时，以上脚本和日志路径均使用该目录。status 的 GPU 是进程内序号，物理卡映射见 queue.log 的 START 行。ETA 仅代表当前阶段。预检的数值不能用于论文比较。

- `$ROOT/logs/` 记录安装、队列、故障和每 10 秒的全机 GPU 遥测。卡间共享时注意排除其他任务。
- `$ROOT/$TAG/{smoke,full}/模型名/` 下的 config.json 保存参数。TAG 默认为 default。logs/rank*.jsonl 含训练样本、每步 loss、梯度范数、学习率、吞吐、显存和 ETA，status*.json 为最新快照。
- 训练时保存 latest.pt 和每轮 ep*.safetensors。编码缓存和预测文件按样本跳过，重跑同一启动命令从最近断点续训。只有全部评测完成才会写 complete。每轮最后一个批次会从打乱后的开头补足。
- b150、real 分别保存 PNG、cases.csv、summary.csv。全局 all_metrics.csv 的 run 列区分 smoke 与 full。只汇报 full。
- 如发生 OOM，先检查是否有其他进程。对 DiT 可用新的 TAG 和 ACT_OFFLOAD=1 预检。调整 SIDE 会改变比较条件。CAP_GIB 默认 21，只约束 PyTorch 分配器。采样超过 23 GiB 会报错，无法保证两次采样之间的整卡峰值。用真实 8 卡预检和长任务日志评估吞吐及显存。

## 对照协议

训练仅用 ZiYu1510/partedit 的 Blender 8,343 个样本，校验 492 条验证集、966 条测试集的文件路径。按 blender150.txt 固定抽取 150 条测试样本并另测 Real-186。data.py 固定 dataset 与 real_bench 版本并校验 tar SHA256。推理不读取目标图或精确掩码像素。512 长边、LoRA rank 32、学习率 1e-4、5 轮、seed 42、30 步推理。所有输出直接评测，评测时按原图尺寸对齐。不同基座的条件接口和量化策略不同，不能把跨基座差异全部归因于颜色条件。

| 任务 | 输入 | 主干 |
|---|---|---|
| q2511、q2511_swatch | 原图、粗掩码、HEX，后者加第三张色块 | Qwen-Image-Edit-2511，NF4 |
| q21、q21_swatch | 同上 | Qwen-Image-2.1，BF16 |
| kontext | 粗掩码红色轮廓和 HEX | FLUX.1-Kontext-dev，NF4 |
| sd15、sdxl | 原生九通道修复，遮挡原图、粗掩码和 HEX | SD1.5、SDXL Inpainting，BF16 |

按 PART_EDIT_README §3 计算 BG-PSNR、BG-dE00、Boundary-dE（外环 15px）、Target-dE（附 <5 比例）、GT-Cov@10、In-PSNR、Shading_r_L、Grad-Sim。3D 主色参考渲染目标，真实照片主色参考指定 HEX。两套 GT-Cov@10 和 In-PSNR 都对照 target_image。退化样本的无定义指标排除并标注有效计数。预检证据见 logs/local_verification_summary.md。
