# 第三部分：独立代码与 Docker 运行环境

## 已整理的代码

- `training/`：旧训练入口、keep_source 和颜色条件模块的独立副本。
- `evaluation/`：旧推理、指标和 LPIPS 实现的独立副本。
- `vendor/DiffSynth-Studio/`：当前框架的实际 Python 源码、许可证及训练辅助文件，不从旧路径导入。
- `provenance/copied_sources.json`：来源与复制后文件指纹；原件保持不变。
- `requirements.lock.txt`：72 项运行依赖的精确版本快照，尚不包含 wheel 哈希。
- `docker/Dockerfile`：官方 PyTorch 2.6.0 / CUDA 12.4 基础镜像，固定到 digest。

第三部分当时尚未实现高层实验入口、标准 manifest 适配、下载器和统一 `run.sh`。
第四部分已接入 SCA-V1 入口和本地准备，最新操作见 `docs/LAUNCHER.md`。
此阶段的 `training/train.py`、`evaluation/infer.py` 和 `evaluation/evaluate.py` 是底层 Fill 格式接口，
不能将第二阶段的标准 manifest 不经转换直接传入。

## 构建

在新项目根目录执行；Dockerfile 不打包数据、权重、旧环境、输出或本机报告。

```bash
docker build -f docker/Dockerfile -t part-edit-experiments:stage3 .
```

构建时安装固定依赖、执行 `pip check`，并进行 CPU 检查。构建报告存于镜像内
`/opt/part-edit/build-validation.json`。下载依赖需要网络，但验证阶段不需要下载模型。
构建失败会返回非零状态。

## 无模型运行检查

以下命令只验证容器环境和小型 CPU 模块，不训练 FLUX：

```bash
docker run --rm --network none part-edit-experiments:stage3

docker run --rm --network none --gpus '"device=0"' \
  part-edit-experiments:stage3 \
  python scripts/check_runtime.py --require-gpu
```

第二条额外执行一次很小的 CUDA 张量计算，不加载底模，也不验证多卡通信或单卡 24GiB 训练容量。
目标机器需要兼容的 NVIDIA 驱动与 NVIDIA Container Toolkit。

## 本地资源约定

后续底模、tokenizer 应放入 `$PART_EDIT_RESOURCES/models/black-forest-labs/...`。
LPIPS 两份权重放入 `$PART_EDIT_RESOURCES/models/metrics/`。
默认环境变量是 `PART_EDIT_RESOURCES=/resources`；实际资源通过 bind mount 挂载到容器。
代码默认禁用隐式模型下载，缺文件直接报错；下载器仅在独立准备阶段工作。

完整 LPIPS 自检需要上述两份指标权重：

```bash
docker run --rm --network none \
  --mount type=bind,src=/path/to/metric-weights,dst=/resources/models/metrics,readonly \
  part-edit-experiments:stage3 python evaluation/test_metrics.py --device cpu
```

## 与旧代码的明确差异

- 只导入本项目打包的框架，取消旧目录的环境变量回退路径。
- 不继承旧的同卡多 rank 映射逻辑；新启动器将按每卡一个进程配置。
- 评测要求显式精确 mask；缺失或尺寸不符直接失败，不退回粗 mask，不静默缩放。
- 推理出现失败样本时返回非零状态。
- 原训练脚本的 rolling/epoch checkpoint 仅保存可训练模型权重，不能视为完整优化器续训。
  后续训练闭环需要另行实现优化器、调度器、随机状态和进度的保存/恢复。

本阶段验收不等于已跑通真实 FLUX 训练或七组 baseline，也不代表已经完成 HF 发布。

## 一次执行容器验收

宿主机已有 Docker 访问权限后，可执行：

```bash
python3 scripts/validate_container.py \
  --image part-edit-experiments:stage3 --gpu 0 \
  --metric-weights /path/to/metric-weights \
  --report-dir reports/stage3_container
```

报告目录必须不存在；保存构建报告、GPU 检查报告、LPIPS 日志及镜像 ID。
验收期间关闭容器网络，只挂载报告目录和只读指标权重，不挂载旧工程或旧环境。
