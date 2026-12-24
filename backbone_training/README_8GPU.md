# Part-Edit 单机八卡 · 使用已激活的 Python 环境

交付给服务器用户的两个文件是 [requirements-8gpu.txt](requirements-8gpu.txt) 和 [start_8gpu.sh](start_8gpu.sh)。环境手动创建一次，后续每次只提交同一条启动命令。脚本不会创建环境、安装包、修改 HOME 或要求登录。无需 Docker、HF_TOKEN 或人工下载模型。

## 准备环境一次

Linux x86_64，单机 8 张 RTX 4090 24GB，每张建议空闲至少 22 GiB。需要 Bash、Git、flock、nvidia-smi，驱动支持 CUDA 12.4。建议内存 256 GiB、共享内存 32 GiB、持久存储 1.5 至 2 TB。计算节点需能访问 GitHub、Hugging Face 和下载 CDN。安装依赖时还需访问 PyPI 和 PyTorch 下载站。

在存放这两个文件的目录中手动执行以下命令。已准备好 Python 3.11 的用户可直接在自己的环境中执行安装和检查。

```bash
conda create -n partedit python=3.11 pip -y
conda activate partedit
python -m pip install -r requirements-8gpu.txt
python -m pip check
```

## 唯一的训练启动命令

在队列里选择上述环境，以可写持久盘为工作目录，启动一个任务副本。平台必须让 python 指向已安装依赖的解释器。工作目录内放好启动脚本。

```bash
bash start_8gpu.sh
```

默认输出为当前工作目录下的 partedit_8gpu。也可以执行 `bash start_8gpu.sh /data1/partedit` 指定主目录。如有多个挂载盘，可选配环境变量 PARTEDIT_DATA、PARTEDIT_HF、PARTEDIT_MODELS，分别指定解包数据、下载缓存和模型的绝对路径。训练特征、输出和断点在主目录。恢复时保留同一路径、相同配置，再运行同一命令即可。无需手动运行 torchrun，避免同时提交八个副本。

## 自动流程

脚本拉取固定版本的代码，检查包导入、GPU 和 NCCL，下载并校验 [训练集和评测数据](https://huggingface.co/datasets/ZiYu1510/partedit)。Qwen 权重来自官方公开仓库，FLUX 组件来自 [ZiYu1510/partedit-kontext](https://huggingface.co/ZiYu1510/partedit-kontext)。FLUX 仅用于符合 [Black Forest Labs 非商业许可](https://huggingface.co/ZiYu1510/partedit-kontext/blob/main/LICENSE.md) 的研究，下载和使用前请阅读许可。匿名下载可能受限速，提示登录以提高配额时无需输入令牌。

| 顺序 | 任务 | 条件 |
|---|---|---|
| 1 | q21 | Qwen-Image-2.1，原图、粗掩码、HEX 指令 |
| 2 | q21_swatch | 以上条件再加目标颜色纯色色卡 |
| 3 | q2511 | Qwen-Image-Edit-2511，原图、粗掩码、HEX 指令 |
| 4 | q2511_swatch | 以上条件再加目标颜色纯色色卡 |
| 5 | kontext | FLUX.1 Kontext dev，原图上画粗掩码红色轮廓，HEX 指令要求改色并去除轮廓 |

每项先做两步预检，成功后单独建立正式缓存。8,343 条 Blender 训练样本，5 轮共 5,215 次更新，全局批量 8，LoRA rank 32，学习率 1e-4，seed 42。保留 1024×1024、1200×800，Qwen 2.1 横图右补 16 列，推理后裁回。冻结主干大线性层使用 NF4，BF16 计算，PyTorch 分配器每进程最多 21 GiB。每项训练后运行 30 步推理和 Blender150、Blender966、Real-186 三组九项评测。推理只使用原图、粗掩码和目标色。目标图用于训练监督或评测，精确掩码只用于评测。

## 进度和恢复

队列标准输出自动显示模型序号、当前阶段、各卡显存与负载、训练步数、损失、速度和当前阶段预计剩余时间。启动和长时间下载阶段可能尚无训练 ETA。训练过程约每 30 秒输出一次 HEARTBEAT。不会向外部账号发送消息。

- 主目录 logs/startup.log 记录运行输出，logs/phase.json 记录阶段，logs/live.json 记录设备状态。
- native/full/任务名/logs/rank0.jsonl 记录训练步骤。每 50 步及每轮末保存 latest.pt，每轮另存 LoRA 权重。
- 预测在 native/full/任务名/b966 和 real。b150 从 b966 逐图结果中按 blender150.txt 固定名单抽取，每个模型只生成 966 + 186 张图。b150、b966、real 各有 cases.csv 和 summary.csv。all_metrics.csv 同时含预检和正式结果，论文统计只取 run 以 native/full/ 开头的行。正式队列完整结束后应有 15 行正式汇总。旧版任务使用新版启动脚本和原目录补测，只有 complete_b966 标记才跳过正式任务。
- 下载调用失败自动有限重试。训练失败会退出并记录原因，重新提交可跳过已完成任务、复用已编码样本并从最后保存的断点恢复。

## 被平台中止后续跑

使用新版脚本，在原环境和相同挂载路径下运行。参数指向包含 native 和 logs 的原任务根目录。

```bash
bash start_8gpu.sh --resume /data1/partedit
```

如果原来从默认工作目录启动且没有指定路径，可在同一目录执行 `bash start_8gpu.sh --resume`。找不到首项完成标记或断点时会停止。旧版训练参数、缓存和 latest.pt 沿用，未落盘的步骤需要重算。logs/resume-*.json 保存恢复前的最后一次阶段和 GPU 采样。训练曾保存过断点但文件遗失时，请先恢复原文件。

新版跳过已完成的预检，在训练期间预取后续不同基座的权重，正式出图后由 CPU 在后台评测，允许下一组开始。评测完成后才写 complete_b966。若最后一项评测被终止，已有 predictions_ready 的任务仅重做评测。预检、加载、首次下载和末尾 CPU 评测仍可能出现显存占用低的时段。
