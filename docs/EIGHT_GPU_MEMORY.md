# 八张 4090 的显存目标与调度约定

用户要求：每个实验独占八卡分布式训练，实验按顺序运行；每卡实际进程显存约 22–23 GiB。
配置在 `configs/hardware/8x4090.yaml`，① baseline 单卡短训与显存验证已通过。
八卡通信、NCCL 额外开销、全量缓存、正式吞吐及物理 24 GiB 显卡仍需实测。

## 固定控制变量

- 每卡一个进程，micro batch=1，梯度累积=1；八卡有效全局 batch=8。
- 七组实验使用一致的数据划分、分辨率、LoRA rank 和训练预算。
- 不通过提高分辨率或增加无效张量填充显存；不同分辨率会影响方法对比。
- 不同时启动多个八卡实验；前一个实验退出后再启动下一个。

## 显存调优

优先保留部分 single blocks 的真实激活，减少反向重算，保持模型结构与有效 batch 不变。
`--uncheckpointed-single-blocks N` 控制末尾 N 个 single blocks；其余 blocks 仍做梯度检查点。
通过新项目的运行时包装器实现，不修改 vendor 或旧工程源码。
每种方法要单独 profiling；额外 ControlNet / 文本分支的开销不能直接沿用 SCA 的配置。

RGB 单卡已验证 allocator 上限 22.4 GiB、8 个 single blocks 保留激活。它是 PyTorch allocator 限制，不是实际占用保证，
也不包含全部 CUDA/NCCL 外部开销。若 OOM，减少保留激活的 block 数，使用新 run-id 重测。
八卡 DDP 会增加同步 bucket 和通信开销，单卡接近上限的设置不能直接宣布八卡已验收。

## 分开记录三个口径

1. `max_memory_allocated`：PyTorch 活跃张量峰值。
2. `max_memory_reserved`：PyTorch allocator 保留峰值。
3. NVML 进程 resident 显存：nvidia-smi 使用量，包含上下文等。

`scripts/monitor_gpu_job.py` 从 docker top 获取本容器的宿主 PID，再过滤 nvidia-smi 记录，
排除同卡其他任务。每 GPU 独立记录峰值，目标 22–23 GiB 以进程 resident 口径检查。
若没有采到训练进程数据，不报告目标已达到。

RGB 单卡实际训练进程峰值 22.546875 GiB；详细结果见 `reports/stage6_rgb_precolor.local.json`。

现有 `train` 提供八卡命令构造，但全量/缓存后端尚未完成本阶段的八卡内存与通信验证。
可先通过 `plan --gpus 0,1,2,3,4,5,6,7` 审核配置，不能把计划当成实际运行结果。

## ② 文本 LoRA

②使用 BF16 在线 T5/CLIP，不能复用旧文本 embedding。冻结文本线性底模卸载到 CPU，
各卡保留自己的 trainable LoRA 与图像副本。CPU RAM/PCIe 开销计入正式吞吐验收。
单卡结果不能代替八卡 NCCL/bucket 开销检查；参数以 `BASELINE02.md` 与本地验收报告为准。

## 统一 20.5–22.5 GiB（24 GiB 物理卡安全 + 防低利用率误杀）标定

为兼顾 24 GiB 物理 RTX 4090（`23.99 GiB`）零 OOM 余量，以及集群防低显存利用率误杀（训练期持续 ≥ 20 GiB），
现统一采用以下配置：

- **分配器抗碎片**：在 `docker/Dockerfile` 与 `scripts/launch.py` 默认启用 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，消除 `1024×1024`（4096 tokens）与 `1200×800`（3750 tokens）混合分辨率交替造成的缓存块碎片。
- **统一 allocator 上限**：全部 8 组 YAML 统一设为 `memory_budget_gib: 22.0`（`launch.py` / `run_suite.py` 默认不再硬编码 `22.4` 覆盖 YAML），并统一限制 `set_per_process_memory_fraction <= 0.94`。
- **各实验选择性梯度检查点档位（不改 batch / 分辨率 / 结构，无假张量填充）**：
  - `exp07_sca_v1` / `exp08_sca_v2` / `exp01_rgb_precolor` / `exp03_paint_anything` / `exp04_color_token` / `exp06_vae_swatch`：`uncheckpointed_single_blocks: 6`（2 卡 DDP 混合分辨率实测 `nvidia-smi` 稳态 `21.08–21.14 GiB`，8 卡预估 `21.5–21.9 GiB`）。
  - `exp02_text_lora`：`uncheckpointed_single_blocks: 5`（2 卡 DDP 实测稳态 `21.15–21.17 GiB`、峰值 `21.60 GiB`，8 卡预估 `21.6–22.3 GiB`）。
  - `exp05_controlnet`：`uncheckpointed_single_blocks: 0`（2 卡 DDP 实测稳态/峰值 `21.74–21.75 GiB`，8 卡预估 `22.1–22.5 GiB`）。
- **推理加速与显存稳态**：`scripts/pipeline.py` 默认关闭 `--cpu_offload`（FP8 DiT + FP8 T5 常驻 GPU），单图推理从 ~53s 提速至 ~25–28s（2× 加速），显存稳态约 `17.7–20.6 GiB`（不跌至 1 GiB）。
