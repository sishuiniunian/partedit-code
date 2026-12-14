# 真实照片推理与跨轮次对比

使用已训练好的权重，沿用原有八种方法的推理流程。不会启动训练或下载模型。先找到旧任务挂载的资源根目录，其中应有 `models/` 和 `outputs/<suite>/exp*/lora/`。每个 suite 独立运行，跳过没有对应配置或没有指定轮次的模型并在日志提示。默认每 4 轮评一次，实际 Ep4、8、12、16、20 对应文件名 epoch-3、7、11、15、19。exp02 使用同名目录。仅有 final 权重时无法推断实际轮次。

## 给目标机 AI 的任务

在原八卡服务器上保留现有训练、容器和工作区，使用 sishuiniunian/partedit-code 的 real-bench-every4 分支独立检出。查找已上传的 real_bench_pairs 目录、原 FLUX 模型以及所有正式训练套件，排除 smoke、debug 和测试套件。把下方命令中的资源目录、suite、容器镜像、数据路径按实际环境替换。核对八卡空闲情况，不打断其他任务。先 dry-run 汇报模型和轮次，再取一个存在的模型、一个实际第 4 轮权重、8 张照片验证八卡推理和评测。通过后按套件依次在后台全量运行，默认 human_coarse_manifest.jsonl。逐项核实图片数、失败数、指标、汇总表路径和漏掉的权重。不要运行 run_all.sh 或 run_continue_20ep.sh。若找不到测试集，请报告缺少的路径。

## 在已有容器镜像中运行

在宿主机的新目录下执行。用挂载覆盖镜像中的旧代码，不需要重建镜像。GPU 编号按容器内可见顺序设置。

```bash
git clone --branch real-bench-every4 --single-branch https://github.com/sishuiniunian/partedit-code.git partedit-real-eval
cd partedit-real-eval
R=/data/partedit
D=/data/real_bench_pairs
S=main_5ep
IMAGE=partedit:v2
opts=(--gpus all --shm-size 32g --ipc host -v "$PWD:/workspace/partedit:ro" -v "$R:/resources" -v "$D:/bench:ro" -w /workspace/partedit)
cmd=(python -m partedit.real_bench --resources /resources --suite "$S" --manifest /bench/human_coarse_manifest.jsonl --every 4 --gpus 0,1,2,3,4,5,6,7)
docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --dry-run
# 按 dry-run 结果替换模型名及轮次
docker run --rm "${opts[@]}" "$IMAGE" "${cmd[@]}" --exps exp04_color_token --epochs 4 --limit 8
# 核查小样成功后启动全量
docker run -d --name "real-bench-$S" "${opts[@]}" "$IMAGE" "${cmd[@]}"
docker logs -f "real-bench-$S"
```

## 在原 Python 环境中运行

```bash
python -m partedit.real_bench --resources /data/partedit --suite main_5ep \
  --manifest /data/real_bench_pairs/human_coarse_manifest.jsonl --every 4 --dry-run
```

去掉 --dry-run 正式运行。默认选中所有有配置且权重存在的模型，每卡一个分片，依次评估各模型权重。--gpus 2,3 可指定两卡。--epochs 4 8 可指定实际轮次。--watch 300 可每 300 秒扫描新权重，只用于已分配独立推理卡时，不检查显卡是否被训练占用。未指定 --watch 时处理已有权重后退出。失败退出后可重复原命令，复用已完成的评分和未完成任务的临时预测。若更换了同名权重，请先移走对应旧的评测子目录。

默认清单为资源目录下 datasets/real_bench_pairs/human_coarse_manifest.jsonl。可用 --manifest 指定其他路径，清单与 pairs/ 同级。当前本地版本有以下四份，选一份即可。

| 清单 | 样本 | 含义 |
|---|---:|---|
| human_coarse_manifest.jsonl | 186 | 筛选保留，优先手绘粗掩码 |
| kept_manifest.jsonl | 186 | 相同保留样本，使用原始粗掩码 |
| human_only_manifest.jsonl | 214 | 全部手绘样本，包含部分未保留样本 |
| all_manifest.jsonl | 733 | 全部原始配对 |

推理只用原图、粗掩码和含目标色的 prompt。精细掩码和参考图只用于校验和评分。--lpips 需要原本地 LPIPS 资源，默认关闭。终端 DE00_HEX 对应 deltaE00_target_hex，比较目标 HEX。DE00_ref 对应 deltaE00_target，比较合成参考图的部件代表色。

终端会显示各模型和轮次的表格。在资源目录的 outputs/real_bench/<suite>/<清单名>-<样本数>-<摘要>/ 查看 summary.csv，逐样本明细位于 <模型>/eval_ep004/metrics/per_case.csv。每个权重成功评分且写出汇总表后清理本次生成的临时预测，旧版图片不动。日志和评分状态用于续跑。不同模型筛选条件会按本次选择重建汇总表。新版真实照片入口始终评分，不再使用 --infer-only。
