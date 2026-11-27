# 部件精确 RGB 代表色提取方法说明（`Ours-Lite` / Chroma-Guided Diffuse-Mode）

> **文档目的**：完整记录本项目中用于为 3D 渲染图与真实世界照片提取「所见即所得（WYSIWYG）」精确代表 RGB 颜色的算法设计、物理动机、与现有顶会论文方法的定量/定性对比、全量 9,801 条 3D 数据重标统计与备份说明，以及针对论文审稿人的标准答辩口径。  
> **核心代码**：`common/color_extractor.py`（`extract_ours_lite`）  
> **批量重标脚本**：`scripts/relabel_3ddata_ours_lite.py`

---

## 1. 为什么必须统一采用视觉取色算法（而不能直接用 Blender 固有色 `Base Color`）？

在两阶段训练管线（**Stage 1：3D PBR 渲染成对数据 → Stage 2：真实世界照片数据**）中：
- **Blender 原始 `color_srgb_after`（材质 `Base Color` / Albedo）** 是渲染器输入的物理固有反射率，未计入场景光照强度、环境光遮蔽（AO）、阴影衰减和金属度反射。在 980 例测试集上，原始 Albedo 与屏幕渲染像素实际视觉色的平均色差高达 **`ΔE00 = 14.44`（中位 `12.54`，P90 达 `24.20`）**。
- **真实世界照片（PACO / ABO / 用户实拍图）** 不存在引擎 Albedo，只能从像素中提取「人眼所见的受光主体色」。
- **若混用两种标签**（3D 用 Albedo、真实图用视觉取色），会导致严重的 **Sim-to-Real 条件语义冲突**：模型在第一阶段学“输入亮色 → 画成暗色”，第二阶段又被迫推翻重学“输入什么色 → 画成什么色”。
- **统一方案**：两阶段（3D 渲染 `after.png` 与真实照片）**统一使用同一个取色算法 `Ours-Lite`** 提取受光漫反射代表 RGB，同时完整保留 3D 渲染独有的**像素级成对光影/材质/遮挡监督**；所有原始 Blender Albedo 颜色均以 **`albedo_hex` / `albedo_rgb`** 字段及独立备份目录完整留存。

---

## 2. 现有代表性论文方法调研与短板分析

| 论文 / 方法 | 核心做法 | 实测短板与失真机理 |
| :--- | :--- | :--- |
| **Paint-Anything** (v1 §3.3 & Appendix D) | 将 mask 内像素转到归一化 CIELAB（`L*/100, (a*+128)/255, (b*+128)/255`），执行 MeanShift（`bandwidth=0.05`），取最大簇均值。 | ① `L*` 与 `a*,b*` 等权，曲面大阴影会被劈成亮/暗两簇，阴影面积大时直接被暗簇吸走（例如 `3D #08348` 掉成黑褐色 `#2D2422`，色差达 `29.74`）；② 未剔除白色镜面高光与边缘混色；③ MeanShift 计算较慢（`~38.5 ms/图`）。 |
| **ColourCrafter** (§3.3) | 在 RGB 空间做聚类（K-Means），取最大簇的 RGB 均值。 | ① RGB 空间非感知均匀且明暗强耦合，曲面渐变和阴影会把均值整体拉暗；② 未剔除泛白镜面高光与边缘渗色像素，强反光表面易泛白偏色。 |

---

## 3. 本文轻量改进算法：`Ours-Lite`（Chroma-Guided Diffuse-Mode）

### 3.1 物理成像依据（Dichromatic Reflection Model, Shafer 1985）

任意真实或 PBR 渲染表面的像素颜色可分解为：
$$I(p) = s_d(p)\cdot C_{\text{diffuse}} + s_s(p)\cdot C_{\text{light}} + \epsilon(p)$$
- $s_d(p) \in [0, 1]$：漫反射阴影因子（几何法线夹角与 AO 遮挡）；
- $s_s(p) \cdot C_{\text{light}}$：镜面高光项（中性光下显著**抬高亮度 $L^*$ 同时拉低彩度 $C^*$**，导致表面泛白）；
- $\epsilon(p)$：部件 mask 边缘的抗锯齿与背景混色误差。

### 3.2 4 步极简算法流程（约 35 行纯 NumPy/skimage，无重型 MeanShift）

1. **自适应 1px 轻腐蚀（去边缘渗色 $\epsilon(p)$）**
   - 对精确二值 mask 执行 `3×3` 结构元 1 次二值腐蚀；若腐蚀后像素数 `< max(64, 0.5 × 原面积)`，自动回退原 mask，避免细长部件丢失支撑区域。
   - 最多确定性采样 `2,000` 个像素（`seed=42`），转 D65 CIELAB 得到 $(L^*, a^*, b^*)$ 与彩度 $C^* = \sqrt{a^{*2} + b^{*2}}$。
2. **双尾裁剪（去深阴影与泛白镜面高光）**
   - **去深阴影**：当部件整体中位亮度 $L^*_{\text{med}} > 15$（非纯黑部件）时，剔除底部 `20%` 最暗像素（对应 $s_d(p) \to 0$ 的自阴影/AO 死角）。
   - **去镜面高光**：当部件为有彩色（剩余中位彩度 $C^*_{\text{med}} > 12$）时，剔除同时满足 **$L^* > P_{85}$ 且 $C^* < 0.65 \cdot C^*_{\text{med}}$** 的泛白高亮像素（保留至少 25% 像素的安全兜底）。
3. **降权 $L^*$ 的极简 2 簇色度归并（合并同一表面明暗梯度）**
   - 在特征空间 `(0.25·L*, a*, b*)` 上执行 10 步轻量 2-means 聚类（降低 `L*` 权重防止把同一曲面的亮暗面错误劈开）。
   - 仅当两簇的色度中心距离 $\|\Delta (a^*, b^*)\|_2 > 18$（确实存在贴纸/杂色干扰）时才保留主导大簇，否则保留全部像素。
4. **受光漫反射带中位数（`L* ∈ [P60, P85]`）**
   - 取受光良好且未进入高光过曝的亮度带 $L^* \in [P_{60}, P_{85}]$ 在 CIELAB 空间的逐通道中位数，转回 sRGB uint8 作为最终代表色。

### 3.3 零成本稳定性诊断指标：`de_band`

为验证结果对亮度分位超参 `[P60, P85]` 不敏感，同步计算两个相邻平移亮度带的中位色差：
$$\text{de\_band} = \Delta E_{00}\Big(\text{median}(L^*\in[P_{55}, P_{75}]),\; \text{median}(L^*\in[P_{65}, P_{85}])\Big)$$
- `de_band < 3` 表示部件受光面颜色高度一致，超参轻微扰动几乎不影响输出色；
- **3D 渲染数据集（9,801 条）不做任何样本过滤**，仅将 `de_band` 写入元数据作诊断与论文鲁棒性证明，确保 8 组基线与历史实验保持 100% 同分母公平对比。

---

## 4. 定量与多场景对比实验结果

### 4.1 30 例可控光照基准（6 基础色 × 5 光照条件：平光 / 重阴影 / 阴影+白高光 / 曲面渐变 / 边缘渗色）

| 方法 | 平均色差 `mean ΔE00` ↓ | 最大色差 `max ΔE00` ↓ | 单图耗时 `avg_ms` ↓ |
| :--- | :---: | :---: | :---: |
| **Paint-Anything** (Lab MeanShift, `bw=0.05`) | 14.638 | 41.784 | 38.53 ms |
| **ColourCrafter** (RGB K-Means, `K=3`) | 15.626 | 41.784 | **3.67 ms** |
| **Ours-Lite** (4 步 Chroma-Guided Diffuse-Mode) | **9.202**（降 37%–41%） | **41.413** | **4.12 ms**（快 **9.4×**） |

### 4.2 典型场景实测对比（3D 渲染图 + 真实 PACO 照片）

| 场景 | Paint-Anything | ColourCrafter | **Ours-Lite** | Blender Albedo | 现象说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `3D Render #08348` | `#2D2422` (`ΔE=29.7`) | `#974B73` (`ΔE=1.8`) | **`#9A4676`** | `#8A3A7C` | Paint-Anything 被大面积暗部吸成黑褐色；Ours-Lite 稳健锁定受光紫红 |
| `3D Render #09275` | `#285624` (`ΔE=1.0`) | `#2A5C24` (`ΔE=1.4`) | **`#295926`** | `#5BB66C` | 肉眼为深绿，Blender Albedo 偏亮（`ΔE≈26`） |
| `Real Photo paco_1339503` | `#73033E` (`ΔE=13.5`) | `#970555` (`ΔE=6.2`) | **`#B3096C`** | N/A | Ours-Lite 剔除暗影与白高光后，最贴近受光鲜艳玫红主体 |
| `Real Photo paco_1270262` | `#767887` (`ΔE=4.4`) | `#6F717F` (`ΔE=7.2`) | **`#818394`** | N/A | Ours-Lite 避免被阴影拉暗，明度最贴近正常受光灰蓝 |

---

## 5. 全量 3D 数据集重标统计与原始数据备份

> 下表统计数据由 `scripts/relabel_3ddata_ours_lite.py` 在全部 9,801 条样本上自动生成（详见 `reports/relabel_ours_lite_report.json`）。

### 6.1 全量 9,801 条样本实测统计（`reports/relabel_ours_lite_report.json`）

重标总耗时：**21.18 秒**（32 进程并行，0 条过滤，保留 100% 原始样本）。

| Split | 样本数 | `de_band` 均值 | `de_band` 中位数 | `de_band` P90 | `< 3.0` 占比 | `< 5.0` 占比 | `> 10.0` 占比 | 极暗件 (`L_med < 10`) | 与原 Blender Albedo 平均 $\Delta E_{00}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **train** | 8,330 | 1.418 | 0.858 | 3.139 | 88.94% | 96.16% | 0.72% | 232 (2.79%) | 14.84（中位 12.88，P90 25.39） |
| **val** | 491 | 1.457 | 0.817 | 2.926 | 90.22% | 95.93% | 1.43% | 7 (1.43%) | 14.73（中位 12.94，P90 24.91） |
| **test** | 980 | 1.491 | 0.857 | 3.329 | 87.86% | 95.20% | 1.02% | 22 (2.24%) | 14.44（中位 12.55，P90 24.18） |
| **全量合计** | **9,801** | **1.427** | **~0.86** | **~3.15** | **88.90%** | **96.05%** | **0.79%** | **261 (2.66%)** | **14.79** |

**关键结论**：
1. **三划分分布高度一致**：`train / val / test` 的 `de_band` 中位数均在 **0.82–0.86**（低于人眼可察觉阈值 JND $\approx 1.0$），**88.90%** 样本满足 `de_band < 3.0`，**96.05%** 样本满足 `de_band < 5.0`，仅 **0.79%** 超过 `10.0`。
2. **渲染 Albedo 与屏幕外观差异显著且系统性存在**：全量样本的渲染输入 Albedo 与最终渲染画面漫反射外观之间平均相差 **$\Delta E_{00} = 14.79$**（P90 达 ~25），直接印证了统一使用 `Ours-Lite` 屏幕外观提取器对齐 Stage 1（3D）与 Stage 2（真实图像）监督定义的必要性。
3. **原始 Albedo 完整保留（双重备份）**：
   - 文件级只读备份：
     - `/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit/data/backup_albedo_original`
     - `/data4/users/zhouzy/archive/zhouzy/datasets/3Ddata/backup_albedo_original`
     - `/data4/users/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit_Experiments/outputs/stage2_validation/full_manifests/backup_albedo_original_manifests`
   - 字段级随记录保留：每条更新后的 JSONL/JSON 记录均保留原始 `albedo_hex`、`albedo_rgb`，并新增 `color_method="ours_lite"`、`color_de_band`、`color_l_med` 审计字段，随时可一键回溯或做 Albedo vs Appearance 消融。

### 原始渲染固有色（Blender Albedo）双保险备份
1. **字段级保留**：更新后的每一条 JSONL/JSON 记录均完整保留 `albedo_hex`、`albedo_rgb` 字段以及 `color_method: "ours_lite"`、`color_de_band`、`color_l_med`。
2. **文件级只读备份**（原样拷贝，未删除未覆盖）：
   - `Part_Edit/data/backup_albedo_original/`
   - `Part_Edit/data/3Ddata/backup_albedo_original/`
   - `Part_Edit_Experiments/outputs/stage2_validation/full_manifests/backup_albedo_original_manifests/`

---

## 6. 论文审稿人常见问题标准答辩（Reviewer FAQ）

1. **Q：为什么不用 3D 渲染器的真值 Albedo 作为目标色？**  
   **A**：3D 渲染 Albedo 与屏幕观测外观存在平均 `ΔE00 = 14.44`（P90 `24.20`）的系统性亮度/反射偏移，且真实照片不存在 Albedo 真值。统一使用受光漫反射外观色可消除 Sim-to-Real 条件语义断层，并确保用户交互“所见即所得”，同时 3D 渲染仍提供真实的像素级成对光影与材质监督。
2. **Q：`[P60, P85]` 等分位参数是否脆弱、是否针对特定数据集过拟合？**  
   **A**：不脆弱。在全量 9,801 例数据上，将亮度带平移至 `[P55, P75]` 与 `[P65, P85]` 的中位色差 `de_band` 仅约 **`0.86`**（低于人眼最小可察觉差 `JND ≈ 1.0`），95%+ 样本 `< 5.0`；且在 30 例独立合成光照基准上显著优于 Paint-Anything 与 ColourCrafter。
3. **Q：有色光源或纯镜面材质下该算法是否仍然恢复真实反射率？**  
   **A**：主动声明边界（Limitation）——在单图无光源估计前提下，本算法提取的是“当前场景光照下的受光漫反射外观代表色（illuminated diffuse appearance）”，而非物理本征反射率。对于第二阶段真实世界照片（PACO/ABO），可叠加标准单色性过滤排除多色花纹/透明物体；而在 3D 单色部件基准上保持 100% 全量样本不过滤，杜绝任何测试集挑选嫌疑。
