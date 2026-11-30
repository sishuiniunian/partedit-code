# 第二部分：数据可迁移与分片打包

当前工具仅使用 Python 标准库；不加载 GPU，不安装依赖，不上传资源，不修改旧工程。
所有命令在新项目根目录运行。下列 `/path/to/...` 均须替换为实际路径。

## 路径约定

`PART_EDIT_RESOURCES` 必须显式指定；不自动回退到旧服务器目录。

```text
$PART_EDIT_RESOURCES/
  datasets/blender/
    images/                   before/after/粗 mask
    exact_masks/              已存在的精确 mask
    manifests/{train,val,test}.jsonl
    metadata/conversion_report.json
  models/
  cache/
  outputs/
```

清单中的路径全部相对 `datasets/blender/`，不是相对 `manifests/`。
`target_image` 与 `exact_mask` 是训练监督/评估字段，后续模型输入适配器只能读取允许的输入字段。
当前英文 split 共 9,801 条（2,500 个独立 3D 对象，23 个类别），已通过 `scripts/resplit_object_level.py` 按 **3D 对象级（去除 `square__`/`bulk__` 批次前缀与 `__pair_N` 后缀后的原始对象 ID）+ 类别分层 85/10/5** 严格划分：
- `train`：8,343 条（2,125 个 3D 对象，square 4,230 + bulk 4,113，23/23 类）；
- `val`：492 条（124 个 3D 对象，square 248 + bulk 244，23/23 类）；
- `test`：966 条（251 个 3D 对象，square 490 + bulk 476，23/23 类）；
- `train` / `val` / `test` 之间原始 3D 对象重叠为 **0 / 0 / 0**，同一 3D 对象的 `square`（1024×1024）与 `bulk`（1200×800）渲染全部归属同一 split。
- 全部 9,801 条样本均已包含精确部件 `exact_mask`（缺失 0 条；`data-00000.tar .. data-00009.tar` 保持字节不变，新增精确 mask 与新清单增量打包在 `data-00010.tar`）。
`object_name` 暂为 null，不根据不可靠的文件名编造语义；保留已有 `part_name`、原始 prompt、颜色和 source_id。
`asset_id` 从 source_id 去除 `__pair_N` 后缀得到；`scripts/convert_manifests.py` 保留传入的样本划分，不静默重划分。

## 生成全量清单（不复制图片）

```bash
python3 scripts/convert_manifests.py \
  --source-project /path/to/old/Part_Edit \
  --output outputs/migration_blender
```

输出：相对路径 JSONL、无本机路径的转换报告、含绝对源路径的 `bundle_sources.local.json`。
后者只在当前机器准备上传包时使用，不提交 Git，也不打入 HF 分片。
拒绝覆盖已有输出；重做时用新的输出目录。

快速子集可加 `--limit-per-split 2`，产物会明确标记 `subset: true`，不得作为全量数据发布。

## 打包、校验、换路径解包

```bash
python3 scripts/bundle_resources.py pack \
  --plan outputs/migration_blender/bundle_sources.local.json \
  --output outputs/blender_bundle --shard-mib 2048

python3 scripts/bundle_resources.py verify \
  --index outputs/blender_bundle/bundle_index.json

python3 scripts/bundle_resources.py extract \
  --index outputs/blender_bundle/bundle_index.json \
  --output "$PART_EDIT_RESOURCES/datasets/blender"
```

打包约 22 GiB 全量图片会读取并写出相应数据，请预留磁盘空间。当前阶段仅执行小子集打包。
分片是独立、未压缩 tar；2 GiB 为有效载荷目标，tar 头有额外开销，单个大文件不拆分。
`bundle_index.json` 保存逐分片及逐文件 SHA256、大小和相对路径，不包含源机器绝对路径。
不包含 index 自身校验和，后续通过固定 HF commit 标识整个发布版本。
校验器检查所有文件内容、大小、重复成员和危险路径；拒绝软链接及路径越界。
解包先校验全部分片，再写入一个不存在的新目录；中断后残留目录不会被静默覆盖。
当前没有提供断点打包功能，打包失败时需另选输出目录重试。

HF Dataset 仓库只需发布 `bundle_index.json` 与 `data-*.tar`。下载器将在下一阶段实现。
基础缓存、明度缓存和参考模型不包含在本次图片数据包中，后续用各自计划单独打包。

## 验证

```bash
python3 -m unittest discover -s tests -v
```

完整复验（生成全量清单并打包每个 split 两条真实样本，工作目录须不存在）：

```bash
python3 scripts/validate_migration.py \
  --source-project /path/to/old/Part_Edit \
  --work-dir outputs/stage2_validation \
  --report reports/stage2_validation.local.json
```

覆盖环境路径缺失、路径越界、缺图、缺精确 mask、颜色不一致、文件改变、分片损坏、跨目录恢复等情况。
目前验证文件路径与字节完整性；不等同于图片语义、mask 几何对齐、缓存张量或训练正确性验证。
