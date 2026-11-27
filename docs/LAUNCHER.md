# 第四部分：统一 Bash 启动

本文保留第四阶段说明。当前 stage6 已接通 SCA-V1 与 RGB baseline，默认镜像 `part-edit-experiments:stage6`。
新功能及验证范围以 `BASELINE01.md`、`EIGHT_GPU_MEMORY.md` 为准；尚不支持七组正式批量长训。

宿主机需要 Bash、Python 3.11+、Docker；只有 GPU 任务需要兼容的驱动和 NVIDIA Container Toolkit。
ML 依赖在镜像内，不使用宿主机 Conda。资源路径必须显式配置，不回退旧工程。
`--resources` 是宿主机绝对路径；容器内固定映射为 `/resources`。

```bash
bash run.sh list
bash run.sh build
bash run.sh check
bash run.sh smoke
```

默认镜像为 `part-edit-experiments:stage4`；除 build 外，镜像不存在时自动从本目录构建。
当前 smoke 仅做无底模的模块/运行时检查，后续阶段再接入真实五步训练。
第五部分已新增独立的 `smoke-train` 命令，真实短训与完整恢复见 `docs/TRAINING_SMOKE.md`；
当前默认镜像已更新为 `part-edit-experiments:stage5`。
加 `--gpus 0` 可验证 GPU；`check --scope runtime` 默认不检查模型或数据，不能当完整资源就绪证明。

## 本地准备（HF 仓库尚未创建时）

```bash
bash run.sh prepare --resources /srv/part-edit/resources \
  --bundle /path/to/bundle_index.json --only dataset --offline

bash run.sh check --resources /srv/part-edit/resources --scope data
```

分片必须与 index 保持相对位置。准备时校验分片和文件内容，再原子安装到 datasets/blender。
重复执行会校验已安装文件并跳过重新解包；数据被篡改时失败，不静默覆盖。
带 subset 标记的小包在报告和训练计划中明确标为子集。

## 复用本机已有权重

不用复制数十 GB 权重，可将已有 `black-forest-labs` 目录和 LPIPS 目录只读挂载：

```bash
bash run.sh check --resources /srv/part-edit/resources --scope all \
  --base-models /path/to/models/black-forest-labs
```

这仅检查必需文件存在，不是权重内容或加载验证。
`--base-models`、`--metric-weights` 也适用于 train/infer/eval；prepare 禁止写入这些只读挂载。
模型、数据挂载与代码独立；不修改源目录，也不需要挂载旧工程代码或旧环境。

## 先看训练计划

```bash
bash run.sh plan --resources /srv/part-edit/resources \
  --exp exp07_sca_v1 --gpus 0,1,2,3,4,5,6,7 --run-id plan_sca_v1
```

plan 检查清单并生成 `outputs/<run-id>/inputs/fill.jsonl`、`run_meta.json`，不执行训练或验证模型就绪。
计划记录源清单哈希、训练样本数、子集状态、参数、命令、有效 batch 和更新次数估算。
20 epoch 与历史 11120 updates 不绑定。输出目录已存在时拒绝覆盖，不提供伪装的完整续训。

`--dry-run` 更轻量：只输出 Docker 命令，不创建目录、不运行容器。

## 已接通的底层执行入口

当前只接通 exp07_sca_v1，其余六组尚未实现，不支持 all 批量长训。
以下命令会实际执行；完整训练闭环将在下一阶段验证后再用于正式实验：

```bash
bash run.sh train --resources /srv/part-edit/resources --exp exp07_sca_v1 \
  --gpus 0 --run-id sca_v1_run

bash run.sh infer --resources /srv/part-edit/resources --gpus 0 \
  --checkpoint outputs/sca_v1_run/lora/epoch-19.safetensors --run-id sca_v1_infer

bash run.sh eval --resources /srv/part-edit/resources \
  --predictions outputs/sca_v1_infer/eval/preds --run-id sca_v1_eval
```

checkpoint 和 predictions 参数相对资源根目录。推理单进程运行；训练多卡每卡一进程。
eval 默认 CPU LPIPS；可显式 `--no-lpips` 跳过，此时报告会标记，不能作为完整指标结果。
标准清单的 sample_id 与图片文件名无须相同；推理不读取 target_image/exact_mask，评测严格要求它们。

## HF 下载接口

HF 仓库尚未创建，因此默认 config 的 repo/revision/SHA256 仍留空，远端准备会明确失败。
发布后填写 configs/resources.json（或 prepare --config 自定义文件）：

- dataset：repo_id、40 位 commit revision、index_sha256。
- official_models/metric_weights：repo_id、revision，以及每个文件的 remote_path、path、sha256。
- 官方模型本地/远端布局尚未核验，不能简单把占位配置当作已验证下载清单。

只下载显式文件，固定 commit 并校验 SHA256，已校验的文件不重复下载。
可通过宿主环境变量 HF_TOKEN 授权；启动器仅传变量名，不在命令或配置中打印 token。
只有在线 prepare 允许容器联网，其他运行任务默认断网。当前不含缓存和参考模型的自动下载。
远端下载逻辑做了替身测试；本阶段未进行真实 HF 下载验证。

## 实际验收

```bash
python3 scripts/validate_launcher.py \
  --bundle /path/to/smoke/bundle_index.json \
  --metric-weights /path/to/metric-weights \
  --base-models /path/to/models/black-forest-labs \
  --report-dir reports/stage4_launcher
```

使用每个 split 两条真实数据，调用 run.sh 完成本地准备、重复校验、数据检查、训练计划、
oracle 评测，以及缺模型/未配置 HF 的失败检查；不执行 FLUX 训练。
oracle 是评测自检图：精确 mask 内使用目标图，外部使用原图，不是模型预测或某个 baseline。
不能假定完整目标渲染图的部件外像素与原图完全相同。
