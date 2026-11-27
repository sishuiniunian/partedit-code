# ① RGB 色块预处理 baseline

`exp01_rgb_precolor`：在粗 mask 内直接覆盖目标 RGB，mask 外像素保持逐字节不变。
将覆盖后的图像作为 FLUX-Fill 条件，开启 keep_source，训练同样的 r32 DiT LoRA。
不添加颜色 MLP、不添加颜色 token、不输入明度旁路。源图片、目标图和粗 mask 不修改。

可选 `lab_ab` 保留原图 Lab L，仅替换 a/b，属于额外的更强像素预处理变体；主配置是 `rgb_replace`。
训练和推理均调用同一个 `common/precolor.py`，避免条件不一致。

## 缓存

先核验原缓存与源图/目标图 VAE 及粗 mask 一致，再用冻结 VAE 重算 RGB 覆盖图的条件 latent。
目标 latent、文本 embedding、粗 mask、样本划分保持一致，转换缓存写入独立输出目录。
当前只验证少量显式指定的缓存；全量缓存准备和八卡正式训练要在后续验收。

## 短训验收

```bash
bash run.sh smoke-train --exp exp01_rgb_precolor \
  --resources /path/to/prepared/resources --gpus 1 \
  --base-models /path/to/models/black-forest-labs \
  --metric-weights /path/to/lpips-weights \
  --cache-source /path/to/train_en_keep_source --cache-files 0/0.pth 1/0.pth \
  --run-id rgb_smoke_003 --memory-budget-gib 22.4 \
  --uncheckpointed-single-blocks 8 \
  --detach --monitor --container-name part-edit-rgb-smoke-003
```

训练五步，并从第三步恢复后重放两步；比较状态后对两张图推理并评测。
8 个 single blocks 保留激活已通过本机单卡短训，实测训练进程 resident 峰值 22.546875 GiB。
初始 10 blocks 在第二步触及 22.5 GiB allocator 上限，失败日志保留；不作为推荐设置。
`--detach` 使用后台容器，避免长任务受命令会话时限影响；`--monitor` 只统计该容器 PID 的显存。

```bash
bash run.sh status --container part-edit-rgb-smoke-003
docker logs --tail 30 part-edit-rgb-smoke-003
```

不自动删除后台容器，便于检查退出码与 OOMKilled；后续可在确认结束后自行清理。
报告路径由启动器打印。五步模型不是正式 baseline 质量结果。

## 本地验收结果

`reports/stage6_rgb_precolor.local.json` 汇总实际工程验收。27 项镜像内测试通过。
真实五步 + 第三步恢复两步通过，连续/恢复权重最大差值 0，优化器、调度器与 loss 一致。
两图推理和包括 LPIPS 的评测均完成；各阶段退出 0。LoRA 参数 153157632，颜色 adapter 参数 0。
PyTorch allocated 峰值 20.362752 GiB、reserved 22.041016 GiB，NVML 训练进程峰值 22.546875 GiB。
该结果来自约 48 GiB 改装卡加 allocator 预算，不代表已在物理 24 GiB 显卡或八卡 DDP 上通过。
只覆盖两个缓存样本和两张测试图，正式长训与全量缓存尚待验证。
