# 第五部分：SCA-V1 真实短训与单进程完整状态恢复

本入口只做五次参数更新和两张图推理，不用于评价编辑质量，也不启动 20 epoch 长训。
与 `smoke` 的 CPU/模块检查不同，`smoke-train` 会加载完整 DiT、使用真实缓存进行反向传播。

## 前提

- 已按第四部分准备标准图像数据，训练清单前两条与指定旧缓存对应；测试清单至少两条，有精确 mask。
- FLUX-Fill、VAE、T5/CLIP、tokenizer 和 LPIPS 权重可用；可通过只读挂载复用本机权重。
- 明确指定缓存目录和其中少量缓存文件，不扫描或复制全量 56 GiB 缓存。
- 一张有足够空闲显存的 GPU；默认 22 GiB PyTorch allocator 预算，仍需为 CUDA 上下文和其他进程预留空间。

```bash
bash run.sh smoke-train \
  --resources /path/to/prepared/resources \
  --gpus 1 \
  --base-models /path/to/models/black-forest-labs \
  --metric-weights /path/to/lpips-weights \
  --cache-source /path/to/train_en_keep_source \
  --cache-files 0/0.pth 1/0.pth \
  --run-id sca_v1_smoke_001 --memory-budget-gib 22
```

默认镜像 `part-edit-experiments:stage5`。上述 cache-files 仅对应当前已核查的前两条样本；
其他数据集需要显式选择对应缓存，不允许只凭文件排序假设样本相同。
可以先加 `--dry-run` 查看 Docker 命令。

## 实际检查

1. 核查缓存提示词、分辨率及粗 mask 的 64 通道打包，使用当前冻结 VAE 重算源图和目标图 latent。
   允许 BF16 数值误差（atol=0.02、rtol=0.002），记录最大误差。缓存文本 embedding 沿用原缓存，未重新生成。
2. 单独加载 FP8 DiT，训练 r32 DiT LoRA 和 396800 参数的 SCA-V1；不启用 S_token。
3. 连续训练五次更新，第 3、5 步保存状态及可推理的 safetensors。
4. 退出训练进程，在新进程加载第 3 步状态，继续两次更新。
5. 比较第五步权重、AdamW 状态、调度器及后两步 loss；权重要求逐元素完全一致。
6. 使用第五步权重按默认 30 个采样步编辑两张测试图，并运行完整指标（包含 LPIPS）。

训练状态不重复保存冻结底模，而是记录其 SHA256 和训练契约；数据缓存、代码、LoRA rank、
学习率、种子及参数布局不一致时拒绝恢复。保存 Python/NumPy/Torch/CUDA RNG 和轮转数据索引步数。
当前仅支持单 GPU、单进程；不支持跨 world size 恢复。

短训使用显式常数学习率 1e-4，不继承旧 runner 的 ConstantLR 默认前五步 factor=1/3 行为。
因此这些五步输出只能用于工程验收，不能当作与历史长训对齐的性能实验。
原来的 `train` 入口仍使用旧训练器，其 rolling/epoch checkpoint 不具备本入口的完整恢复语义。

输出位于 `$PART_EDIT_RESOURCES/outputs/<run-id>/`：每阶段日志、缓存验证、完整状态、推理权重、
loss 和最终 `validation.json`。输出目录已存在时拒绝覆盖；失败时保留日志，重新运行需新 run-id。

即使在 48 GiB 显卡上通过 22 GiB allocator 预算，也不能宣称物理 24 GiB 显卡已验收。
本部分不验证八卡通信、全部七组实验、HF 下载或长训收敛。

## 当前服务器验收结果

GPU 1 上已完成：五步训练、3→5 状态恢复、两图推理和评测，全部阶段退出 0。
连续/恢复第五步的可训练权重最大差值为 0，AdamW 状态、调度器和后两步 loss 一致。
训练峰值 allocated 14.802 GiB / reserved 16.418 GiB。
实际图像保持原分辨率；推理使用 30 个采样步，结果仅用于工程验证。
报告索引：`reports/stage5_training.local.json`。
