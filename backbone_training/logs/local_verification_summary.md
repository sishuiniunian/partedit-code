# 本机脱敏验证记录（2026-12-20）

以下为在 RTX 4090 上强制执行 `CAP_GIB=21`（模拟并严于 24 GB RTX 4090 上限）的完整端到端预检记录，确认全部 9 套基础模型任务均可安全上线 8×RTX 4090（24 GB）集群。

---

## 1. 数据清单与 8 项评测指标逐位一致性核对

- **清单规模核对**：`train = 8,343` / `val = 492` / `b150 = 150` / `test = 966` / `real = 186`（全部通过完整性与文件存在校验，无 `exact_mask` 或目标图泄露至推理输入）。
- **8 项指标与主仓 `eval_clean_raw.py` 逐项比对**（容差 `rtol=1e-7, atol=1e-7`）：
  - Blender-150 样本：8/8 指标全部精确一致（`PASS b150`）；
  - Real-186 样本：8/8 指标全部精确一致（`PASS real`）；
  - 指标列表：`BG-PSNR`、`BG-dE00`、`Boundary-dE`、`Target-dE`（+ `Target_lt5_pct`）、`GT-Cov@10`、`In-PSNR`、`Shading_r_L`、`Grad-Sim`（已按最新规范移除 `CR`）。

---

## 2. 全部 9 套基础模型端到端全链路验证结果（`CAP_GIB=21`）

全部任务均完整跑通：`encode`（离线缓存）→ `train`（LoRA `rank=32`, `fused=True` AdamW, DDP `sync_grad`, checkpoint 落盘）→ `predict`（`b150` + `real` 原生纯 Raw 推理）→ `evaluate.py`（8 项指标导出 `cases.csv` / `summary.csv`）→ `summary.py`（合并至 `all_metrics.csv`）→ `status.py`（实时监控）与 `monitor.py`（10 秒 `gpus.csv` 遥测）。

| 任务 (`job`) | 验证配置 | 冻结主干策略 | 编码峰值显存 | 训练+推理峰值显存 | 结论 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `sd15` | 3 卡 DDP `run.sh smoke` | BF16 + VAE 留 CPU | `0.75 GiB` (`768 MiB`) | `2.29 GiB` (`2,340 MiB`) | ✅ PASS |
| `sdxl` | 3 卡 DDP `run.sh smoke` | BF16 + VAE 留 CPU | `2.54 GiB` (`2,598 MiB`) | `6.47 GiB` (`6,626 MiB`) | ✅ PASS |
| `kontext` | 2 卡 DDP + **中途中断续训** | NF4 QLoRA + VAE 留 CPU | `9.76 GiB` (`9,990 MiB`) | `8.33 GiB` (`8,526 MiB`) | ✅ PASS |
| `q2511` | 2 卡 DDP `run.sh smoke` | NF4 QLoRA + VAE 留 CPU | `16.24 GiB` (`16,626 MiB`) | `13.43 GiB` (`13,756 MiB`) | ✅ PASS |
| `q2511_swatch` | 2 卡 DDP `run.sh smoke` | NF4 QLoRA + VAE 留 CPU | `16.27 GiB` (`16,658 MiB`) | `13.70 GiB` (`14,030 MiB`) | ✅ PASS |
| `q21` | 2 卡 DDP `run.sh smoke` | BF16 + VAE 留 CPU | `17.61 GiB` (`18,034 MiB`) | `15.72 GiB` (`16,100 MiB`) | ✅ PASS |
| `q21_swatch` | 2 卡 DDP `run.sh smoke` | BF16 + VAE 留 CPU | `17.85 GiB` (`18,278 MiB`) | `16.37 GiB` (`16,760 MiB`) | ✅ PASS |
| `flux2` | `run.sh smoke` | NF4 + `_OffloadMatMul4bit` + 激活卸载 | `15.17 GiB` (`15,530 MiB`) | `8.60 GiB` (`8,806 MiB`) | ✅ PASS |
| `flux2_swatch` | `run.sh smoke` | NF4 + `_OffloadMatMul4bit` + 激活卸载 | `15.17 GiB` (`15,534 MiB`) | `8.82 GiB` (`9,028 MiB`) | ✅ PASS |

> 全量 9 套任务最大峰值显存为 **`17.85 GiB`**（`q21_swatch` 编码阶段），在 24 GB RTX 4090 上至少保留 **> 6 GiB 安全余量**。

---

## 3. 断点续训、多卡同步与容错验证

1. **中途断点续训验证（`kontext` 2 卡 DDP）**：
   - 第 1 轮以 `STOP_AFTER_STEPS=1` 在第 1 步保存 `latest.pt` 后主动退出；
   - 第 2 轮重跑 `run.sh smoke kontext`：自动检测到 `pending: 0` 跳过编码，加载 `latest.pt` 恢复 LoRA 权重、`fused=True` AdamW 优化器状态及 `step=1`（`event=resume`），双卡无缝完成第 2 步更新、保存 `ep1.safetensors`、分片出图并产出完整 `all_metrics.csv`。
2. **关键排错与加固记录**：
   - **修复 `FLUX.2-dev`（32B）在 24GB 上 OOM**：定位到 `bitsandbytes.MatMul4Bit` 在 PyTorch `checkpoint(use_reentrant=False)` 下会将 `w_gpu` 滞留在 `ctx.tensors` 导致 128 个大层累加至 20+ GiB；改为自定义零滞留 `_OffloadMatMul4bit` 后，训练峰值显存直降至 `8.60 / 8.82 GiB`。
   - **修复 `FLUX.2-dev` Text Encoder 在 Transformers 5 下的位置参数报错**：在 `backends.py` 中直接绑定 `Mistral3ForConditionalGeneration.forward` 关键字接口。
   - **异步预取与断网保护**：训练循环加入 `ThreadPoolExecutor` 异步预取 `.pt` 缓存，消除 I/O 气泡；`worker.py` 标准输出捕获 `BrokenPipeError`，防止 SSH 断开导致长任务异常中止。
