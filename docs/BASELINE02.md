# ② 文本编码器 LoRA baseline

目的：检验联合训练文本编码器是否能改善 HEX 目标色理解。复用 FLUX-Fill 和原始源图条件，
开启 keep_source；不加入颜色 MLP、独立 color token 或额外明度通道。

## 训练通路

- 图像端：只复用经过 VAE/mask 核验的原始源图缓存，拒绝 RGB 预涂色缓存。
- 文本端：每步读取原始 HEX prompt，在线运行 T5-XXL 和 CLIP-L；删除缓存中的两种文本 embedding 与 text_ids。
- DiT LoRA：r32，lr=1e-4；T5 与 CLIP LoRA：r16，lr=5e-5，AdamW，恒定学习率。
- T5 覆盖 q/k/v/o；本框架 CLIP 同等注意力投影名为 to_q/to_k/to_v/to_out，逐层核对实际匹配数量。
- 文本底模与 LoRA 都使用 BF16，T5 长度 512、CLIP 长度 77；base/LoRA dropout 均固定为 0。
- 每步分别检查 DiT、T5、CLIP 聚合梯度非零且有限，并检查两种在线 embedding 收到 loss 梯度。

## 24G 显存策略

T5 的 BF16 底模加 DiT 与反向激活不能直接全部常驻 24G。冻结文本线性权重常驻 CPU，
前向和输入梯度反向时按层传至 GPU；PEFT LoRA、小型归一化层和词嵌入留在 GPU。
自定义 frozen-linear backward 不保存 GPU 上的完整底模权重副本，GPU 计算仍为 BF16。
文本 blocks 使用非重入 activation checkpoint，DiT 复用可选激活保留策略。

这种方案需要额外主机内存和 CPU→GPU 传输，单步速度必须实测。八进程会分别加载文本底模，
目标服务器还需要充足的主机内存；不使用 GPU 间模型切分，因此每张卡仍是一份 DDP replica。
八卡分支仅同步可训练 GPU LoRA，排除冻结 CPU 权重与 buffers，并为各 rank 保存独立随机状态。
当前代码支持八卡命令构造；实际 NCCL、吞吐和显存仍需在目标服务器验收。

## 本地短训

```bash
bash run.sh smoke-train --exp exp02_text_lora \
  --resources /path/to/prepared/resources --gpus 1 \
  --base-models /path/to/models/black-forest-labs \
  --metric-weights /path/to/lpips-weights \
  --cache-source /path/to/train_en_keep_source --cache-files 0/0.pth 1/0.pth \
  --run-id text_smoke_001 --memory-budget-gib 22.4 \
  --uncheckpointed-single-blocks 7 \
  --detach --monitor --container-name part-edit-text-smoke-001
```

该入口先核验两条图像缓存，连续更新五步，从第三步重放后两步，再加载三份 LoRA 对两张测试图推理和评测。
7 blocks + 22.4 GiB allocator 已通过本机五步训练与完整恢复；实际 NVML 峰值以验收报告为准。
allocator 限制和 resident 实际显存口径不同，不能混用。
最终结果以本机验收报告为准。只做工程闭环，五步效果不能用于论证方法优越性。

## 三份推理权重与恢复

每个 `step-N/` 包含 `dit.safetensors`、`t5.safetensors`、`clip.safetensors`、`manifest.json`。
manifest 固定三份文件名及 SHA256；缺少或篡改任意一份均拒绝加载，不回退成仅 DiT LoRA 推理。
`state-N.pt` 另存优化器、调度器、可训练参数、数据/底模/代码身份与各 rank RNG，用于完整恢复。
推理 bundle 不能替代训练 state。

正式训练读取 `resources/cache/blender/keep_source_verified/cache_manifest.json`。
缓存 sample_id 数量和顺序须与当前训练清单完全一致，逐文件校验 SHA256，并逐步校验 raw prompt。
目前全量 verified cache 尚未准备，不会自动读取旧机器的绝对缓存路径。

```bash
bash run.sh plan --exp exp02_text_lora --resources /srv/part-edit/resources \
  --gpus 0,1,2,3,4,5,6,7 --run-id text_eight_plan

bash run.sh train --exp exp02_text_lora --resources /srv/part-edit/resources \
  --gpus 0,1,2,3,4,5,6,7 --run-id text_train_20epoch

# 新输出目录完整恢复；checkpoint 路径相对 resources。
bash run.sh train --exp exp02_text_lora --resources /srv/part-edit/resources \
  --gpus 0,1,2,3,4,5,6,7 --run-id text_train_resume \
  --resume-state outputs/text_train_20epoch/lora/state-1042.pt

bash run.sh infer --exp exp02_text_lora --resources /srv/part-edit/resources --gpus 0 \
  --checkpoint outputs/text_smoke_001/continuous/step-5 --run-id text_infer
```

`1042` 仅是 8330 条训练样本、八卡 batch=8 时每 epoch 的更新数，实际以清单和报告为准。
每个实验独占八卡、实验依次运行的安排保持一致；这里不会自动启动全部七组。

## 对比边界

现有共享缓存的文本 embedding 是继承的，没有重新在线核验；本实验明确使用 BF16 文本编码器。
正式比较时需要统一文本底模精度，或补充冻结 BF16 文本编码器对照，避免把精度变化的收益都归因于 LoRA。
所有实验仍需统一数据、分辨率、有效全局 batch 和训练预算，并使用完整测试集评测。

## 自动查看机器内存

`bash run.sh check` 会输出 CPU 总内存、当前可用量、有限容器内存上限及剩余量。
正式 train 的 run_meta.json 也会记录同一快照。它是只读快照，不代表八卡负载已经验证可容纳。
无需预先手动填写“正常配置”；目标机器上运行后即可获得实际值。

## 实际验收结果

汇总：`reports/stage7_text_lora.local.json`。Docker 内 32 项测试通过。
五次真实更新、第三步恢复两步、两图推理及完整指标均通过。恢复参数最大差值为 0，
优化器、调度器、loss 与三份导出 LoRA 文件完全一致。每步三组 LoRA 梯度均非零有限，
两种在线文本 embedding 收到梯度，三组 LoRA B 权重都发生更新。

DiT LoRA 参数 153157632，T5 LoRA 参数 12582912，CLIP LoRA 参数 1179648。
训练 allocated 峰值 20.770148 GiB、reserved 22.228516 GiB；容器 PID 过滤后的训练 NVML 峰值
22.738281 GiB。使用约 48 GiB 改装卡和 22.4 GiB allocator 上限，7 个 single blocks 保留激活。
这不等于物理 24 GiB 或八卡显存已验收。

五步计算阶段均值约 12.80 秒/步（共享 GPU，含预热，不含加载/哈希/保存），仅供诊断。
主机 RAM 峰值、八卡 CPU 权重复制与启动峰值仍需实测；不根据“正常配置”推断内存容量。
