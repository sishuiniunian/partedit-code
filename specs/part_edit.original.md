# `08_different_baseline` — 可复用基线实验架构与工程实现规范

> **文档用途**：本文档既是面向研究者的**全套基线实验总蓝图**，也是可直接投喂给 AI 编码助手（Claude Code / Codex / Cursor 等）的**工程实现说明书**。  
> **建议保存路径**：`/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit/08_different_baseline/README_SPEC.md`

---

## 1. 项目上下文与核心设计原则

### 1.1 路径约定
* **主工程根目录**：`/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit`
* **基线工作区根目录**：`/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit/08_different_baseline`
* **已有主训练缓存目录**：`/home/zhouzy/fast_cache/train_en_keep_source`（包含 `input_latents`、`fill_condition`、`prompt_emb`、`pooled_prompt_emb` 及颜色元数据）
* **对齐主参考实验**：`r32_en_sca_v2_ep20`（`FLUX.1-Fill-dev` + `--keep_source` + DiT LoRA `r=32` + 20 epoch / 11,120 steps）

### 1.2 四条强制工程原则（保障长期可复用、易改动）
1. **零侵入主工程**：所有新代码、预处理脚本、配置文件、评测脚本必须收口在 `08_different_baseline/` 目录下。通过 `sys.path` 引用现有目录（如 `04_training/`）中的稳定代码，**禁止直接覆盖或破坏原有主干训练代码**。
2. **数据与方法完全解耦**：任何基线（Tier A / B / C）都只读取标准 `manifest.jsonl`。未来从 **Blender 合成测试集** 切换到 **PACO-LVIS / ABO / Unsplash 真实测试集**，只需在命令行切换 `--dataset_cfg`，**零代码修改**。
3. **YAML 配置驱动 + 命令行点号覆写**：所有超参（学习率、LoRA 秩、总步数、颜色空间模式、SAM 提示策略、测试集路径等）全部外置到 YAML 中，支持通过 CLI 动态覆写（例如 `training.epochs=5 model.num_color_tokens=8`）。
4. **先自测后长训（Smoke-Test First）**：每个实验模块必须提供 5-step / 2-sample 的快速断言验收脚本，确认梯度流、噪声步范围、掩码对齐无静默 Bug 后，方可启动 20 epoch 正式训练。

---

## 2. 推荐目录结构

请在 `08_different_baseline/` 下严格按以下树形结构组织代码：

```text
08_different_baseline/
├── README_SPEC.md                        # 本规范文档
├── configs/
│   ├── datasets/                         # 各类训练/验证/压力测试集配置（即插即换）
│   │   ├── blender_train.yaml
│   │   ├── blender_val.yaml
│   │   ├── paco_real_val.yaml
│   │   ├── abo_real_val.yaml
│   │   └── brush_stress_val.yaml         # 欠涂/过涂/框选压力测试集
│   ├── tier_a_controlled/                # Tier A: 7 组同底座可控范式基线
│   │   ├── _base_tier_a.yaml             # 共享公共超参（底座、seed、20ep、LR）
│   │   ├── exp01_lab_precolor.yaml
│   │   ├── exp02_text_lora.yaml
│   │   ├── exp03_paint_anything.yaml
│   │   ├── exp04_color_token.yaml
│   │   ├── exp05_controlnet.yaml
│   │   ├── exp06_vae_swatch.yaml
│   │   └── exp07_sca_v1.yaml
│   ├── tier_b_cascade/                   # Tier B: 2 组 SAM 两阶段级联基线
│   │   ├── b1_sam_lab_recolor.yaml
│   │   └── b2_sam_gen_inpaint.yaml
│   └── tier_c_external/                  # Tier C: 外部开源 SOTA 适配器
│       ├── ext_ctrlcolor.yaml
│       ├── ext_colorbind.yaml
│       ├── ext_colorpeel.yaml
│       ├── ext_flux_kontext.yaml
│       ├── ext_qwen_edit.yaml
│       ├── ext_flux2_hex.yaml
│       └── ext_colourcrafter_stub.yaml   # 预留桩：权重开源后直接填入路径
├── common/
│   ├── __init__.py
│   ├── registry.py                       # 全局注册表（TRAINER / RUNNER / PREPROC）
│   ├── config_loader.py                  # 支持 _base_ 继承与 CLI dot-override 的 YAML 加载器
│   ├── color_utils.py                    # 统一 skimage RGB/Lab/Hex 转换与最近邻 CSS4 色名映射
│   ├── mask_utils.py                     # 粗掩码模拟（欠涂/标准/过涂/BBox）与边缘羽化
│   ├── manifest.py                       # 标准 JSONL 读取器与字段校验器
│   └── base_runner.py                    # 抽象基类（统一 infer / profile / meta 落盘）
├── tier_a_controlled/
│   ├── preprocess/
│   │   ├── build_exp1_lab_precolor.py
│   │   ├── build_exp3_anchor_pool.py
│   │   ├── build_exp5_ctrl_sidecar.py
│   │   └── build_exp6_swatch_sidecar.py
│   ├── modules/
│   │   ├── implicit_color_token.py       # Exp 4: 零初始化 Lab -> K=4 Color Token
│   │   ├── flux_color_controlnet.py      # Exp 5: 2 层并行 FluxColorControlNet (~200M)
│   │   └── high_noise_anchor_loss.py     # Exp 3: FlowMatch 高噪声步纯色锚点封装
│   ├── train_wrapper.py                  # Tier A 统一训练入口
│   └── infer_wrapper.py                  # Tier A 统一推理入口
├── tier_b_cascade/
│   ├── sam_refiner.py                    # 可配置 SAM2 / SAM3 粗掩码精修器
│   ├── b1_non_gen_recolor.py             # Tier B1: SAM + Lab/HSV 经典调色
│   └── b2_gen_inpaint.py                 # Tier B2: SAM + FLUX.1-Fill / Qwen 重绘
├── tier_c_external/
│   ├── base_external.py                  # 支持指定独立 conda python_bin 的子进程隔离基类
│   ├── adapter_ctrlcolor.py
│   ├── adapter_colorbind.py
│   ├── adapter_colorpeel.py
│   ├── adapter_flux_kontext.py
│   ├── adapter_qwen_edit.py
│   ├── adapter_flux2_hex.py
│   └── adapter_colourcrafter.py
├── eval/
│   ├── metrics.py                        # 全套指标计算（严格基于 exact_mask）
│   ├── run_eval.py                       # 统一评测入口
│   └── export_tables.py                  # 汇总多组实验输出 CSV / Markdown / LaTeX 表
├── scripts/
│   ├── run_train.sh                      # 统一训练启动脚本
│   ├── run_infer.sh                      # 统一推理启动脚本
│   ├── run_eval.sh                       # 统一评测启动脚本
│   └── smoke_test_all.py                 # 自动化冒烟与断言测试套件
└── outputs/                              # 统一实验产出目录（不入 git）
```

---

## 3. 统一数据接口与输出规范

### 3.1 输入数据协议（`manifest.jsonl`）
所有数据集（Blender 合成集、PACO-LVIS 真实集、ABO 真实集、Unsplash 自筛集）均通过一个小脚本导出为统一 `manifest.jsonl`，每行一个样本：

```json
{
  "sample_id": "paco_000142_chair_cushion",
  "source_image": "/abs/path/to/source.png",
  "coarse_mask": "/abs/path/to/coarse_brush_mask.png",
  "exact_mask": "/abs/path/to/gt_exact_part_mask.png",
  "target_image": "/abs/path/to/gt_target_or_null.png",
  "target_rgb": [138, 58, 124],
  "target_hex": "#8A3A7C",
  "object_name": "chair",
  "part_name": "cushion",
  "prompt_template": "Recolor the {part_name} of the {object_name} in the masked region to {color_str}.",
  "meta": {
    "domain": "real_paco",
    "brush_type": "standard"
  }
}
```

* **字段说明**：
  * `coarse_mask`：二值 PNG（255 表示用户涂抹区，0 表示背景），**仅用于模型推理输入**。
  * `exact_mask`：二值 PNG（255 表示部件真值边界），**严禁喂给测试期模型，仅用于评测脚本 `eval/metrics.py` 计算所有定量指标**。
  * `target_image`：在 Blender 合成验证集和真实逆向成对验证集上为具体文件路径；在真实正向评测集（PACO/ABO/Unsplash）上设为 `null`。评测脚本遇到 `null` 时自动跳过 `PSNR_target`，照常计算全部无参考改色与背景保持指标。

### 3.2 统一预测输出格式
任何方法（Tier A / B / C）推理完成后，必须落盘到 `outputs/<exp_name>/<dataset_name>/`：
* `preds/<sample_id>.png`：与 `source_image` 同分辨率的 RGB 编辑结果。
* `aux/<sample_id>_refined_mask.png`：可选辅助图（例如 Tier B 的 SAM 精修掩码，方便做失败案例可视化）。
* `run_meta.json`：自动记录实验元信息，供论文效率对比表直接读取：

```json
{
  "exp_name": "exp07_sca_v1",
  "dataset_name": "paco_real_val",
  "trainable_params_total": 12345678,
  "trainable_params_adapter": 401408,
  "peak_vram_mb": 18420.5,
  "avg_latency_sec": 3.42,
  "resolved_config": {},
  "git_commit": "abc1234"
}
```

---

## 4. 公共基础模块规范（`common/`）

### 4.1 颜色空间与命名工具（`common/color_utils.py`）
* **严格禁止 OpenCV Lab**：OpenCV 的 `cv2.COLOR_RGB2LAB` 会将 $L^*, a^*, b^*$ 强行映射到 `[0, 255]`，极易引发隐蔽数值错误。全项目统一使用 `skimage.color.rgb2lab` 和 `skimage.color.lab2rgb`（物理标准范围：$L^* \in [0, 100]$，$a^*, b^* \in [-128, 128]$）。
* **神经网络归一化 Lab 向量**（与 SCA 保持严格一致）：
  $$c_{\text{lab}} = \left[\frac{L^*}{100.0},\; \frac{a^*}{128.0},\; \frac{b^*}{128.0}\right] \in \mathbb{R}^3$$
* **主色提取（用于真值标注与鲁棒性评测）**：内置基于归一化 CIELAB 空间的 MeanShift 聚类函数（带宽 $h = 0.05$，对齐 Paint-Anything 设置），返回占比最大的主导簇中心 RGB 与 Hex。
* **最近邻颜色名映射**：内置 `rgb_to_nearest_css_name(rgb)`，在 CIELAB 空间按 CIEDE2000 距离匹配 144 个 CSS4 标准色名，供只接受自然语言颜色词的外部基线（如 `FLUX.1-Kontext`、`ColorBind`）使用。

### 4.2 配置文件加载器（`common/config_loader.py`）
* 支持 `_base_` 继承机制（深度合并字典）与 CLI 点号覆写。示例：

```yaml
# configs/tier_a_controlled/_base_tier_a.yaml
backbone:
  model_name: "FLUX.1-Fill-dev"
  keep_source: true
  lora_rank: 32
training:
  epochs: 20
  max_steps: 11120
  lr_dit_lora: 1.0e-4
  seed: 42
  precision: "bf16"
  shared_cache_dir: "/home/zhouzy/fast_cache/train_en_keep_source"
```

```yaml
# configs/tier_a_controlled/exp04_color_token.yaml
_base_: "_base_tier_a.yaml"
exp_name: "exp04_color_token"
method:
  type: "implicit_color_token"
  num_color_tokens: 4
  hidden_dim: 256
  use_pooled_proj: false
  use_fourier: false
```

### 4.3 粗掩码模拟工具（`common/mask_utils.py`）
提供可复现（固定 seed）的 4 种粗涂抹生成器，用于压力测试：
1. `under_brush`：欠涂抹（仅覆盖精确部件的 $30\% \sim 50\%$ 或随机中心笔刷轨迹）。
2. `standard`：标准人手粗涂（形态学膨胀 + 随机不规则圆刷抖动）。
3. `over_brush`：严重越界过涂（面积扩大至真实部件的 $150\% \sim 200\%$，刻意覆盖相邻部件与背景）。
4. `bbox`：直接用精确部件的外接矩形框作为粗掩码。

---

## 5. Tier A：7 组同底座可控范式基线详细实现规范

**严格控制变量铁律**：Exp 1 到 Exp 7 必须共用同一底座 `FLUX.1-Fill-dev`（开启 `--keep_source`）、同一套训练样本、同一 DiT LoRA (`r=32`)、相同随机种子与相同总训练步数（20 epoch / 11,120 steps）。

### 5.1 Exp 7（优先级 P0）：纯净版 SCA-V1（`exp07_sca_v1.yaml`）
* **目标**：补齐 `S_token` 消融闭环，验证仅使用 0.40M 参数的 `SpatialColorXEmbedder(in_dim=3)` 跑满 20 epoch 的真实性能。
* **公式**：
  $$F' = F + m \cdot \text{MLP}(c_{\text{lab}})$$
  其中 $F \in \mathbb{R}^{B \times N_{\text{img}} \times 3072}$ 为 `x_embedder` 输出特征，$m \in [0, 1]^{B \times N_{\text{img}} \times 1}$ 为下采样至 token 网格 $(H/16, W/16)$ 的粗掩码，MLP 末层零初始化。
* **实现与缓存**：直接复用现有 `--keep_source --use_spatial_color_cond`（显式关闭 `S_token`）与 `/home/zhouzy/fast_cache/train_en_keep_source`。
* **验收断言**：确认 `S_token` 开关为 `False`，打印适配器可训练参数量约为 `0.40M`。

### 5.2 Exp 1（优先级 P1）：图像色块预处理（`exp01_lab_precolor.yaml`）
* **目标**：模型结构 0 改动的最强朴素像素基线，正面回应“为什么不直接把目标色画在输入图上”。
* **默认策略（Lab 仅换色度）**：在 `scripts/preprocess/build_exp1_lab_precolor.py` 中，用 `skimage.color.rgb2lab` 转换源图 $I_{\text{src}}$ 与目标色 $C_{\text{tgt}}$：
  $$L_{\text{cond}} = L_{\text{src}}$$
  $$a_{\text{cond}} = (1 - M) \cdot a_{\text{src}} + M \cdot a_{\text{tgt}}, \quad b_{\text{cond}} = (1 - M) \cdot b_{\text{src}} + M \cdot b_{\text{tgt}}$$
  经 `skimage.color.lab2rgb` 转回并裁剪到 `[0.0, 1.0]` 作为新的 `flux_fill_image`。同时在 YAML 中预留 `mode: lab_ab | alpha_blend` 选项（默认 `lab_ab`，避免被审稿人质疑硬涂破坏光影）。
* **缓存与推理**：对预处理后的图重跑一次 `sft:data_process` 生成独立缓存（如 `/home/zhouzy/fast_cache/train_en_exp1_lab_precolor`）；推理阶段对测试集 `flux_fill_image` 执行完全相同的 Lab 色度替换。
* **验收断言**：随机抽检 5 张预处理图，确认 $M=0$ 区域满足 `max(|I_cond - I_src|) == 0`，且 $M=1$ 区域无 NaN 或色域裁剪溢出伪影。

### 5.3 Exp 4（优先级 P1）：隐式独立 Color Token 序列拼接（`exp04_color_token.yaml`）
* **论文定位**：命名为 `Color-Token (Seq-Concat)`（受 Token 级融合思路启发，切勿直接等同于 ColourCrafter 原版架构）。它是与 SCA 最纯粹的变量对照——输入同为 3 维归一化 Lab，唯一区别是**隐式 Attention 路由 vs. 粗掩码显式空间绑定**。
* **模块实现（`tier_a_controlled/modules/implicit_color_token.py`）**：
  * 输入：$c_{\text{lab}} \in \mathbb{R}^{B \times 3}$。
  * 结构：`Linear(3, H) -> SiLU -> Linear(H, K * 4096)`（YAML 可配 `K=4, H=256`，约 4.2M 参数；若 `H=128` 约 2.1M），**末层权重与偏置严格零初始化**。
  * **剥离干扰变量**：彻底关闭旧版 `PartEditColorAdapter` 的 `pooled_proj`（全局 AdaLN 调制）与 Fourier 编码。
  * 前向拼接：将输出 reshape 为 `[B, K, 4096]` 拼在 `prompt_emb` 末尾，同时在 `txt_ids` 末尾补 `[B, K, 3]` 全零张量。
* **缓存**：直接复用共享主缓存，无需重做缓存。
* **验收断言**：Step 0 验证 `color_tokens.abs().max() == 0.0`；Step 1 验证适配器参数梯度非零，且 `pooled_prompt_emb` 未被修改。

### 5.4 Exp 6（优先级 P1）：纯色参考图 VAE 通道拼接（`exp06_vae_swatch.yaml`）
* **目标**：回答“FLUX VAE 天生懂颜色，为什么不直接把目标色画成纯色图过 VAE 当通道条件”。
* **实现（`build_exp6_swatch_sidecar.py`）**：
  * 保持原图 `flux_fill_image` 不动；为每个样本构造全图纯目标色 RGB 张量（归一化到 `[-1, 1]`），通过冻结 FLUX VAE 编码为 `[16, H/8, W/8]` 的 `swatch_latents`，保存为旁路缓存（兼容现有 `_ShadingSidecarLoader`）。
  * 复用 `patch_part_edit_modules.py` 中已有的零初始化 `ExpandedXEmbedder`（将 `fill_condition` 从 80 通道扩至 96 通道，$2 \times 2$ Patchify 后多出 64 维经零初始化 `Linear(64, 3072)` 注入）。
  * 推理时按测试图分辨率实时编码纯色图并拼接。
* **验收断言**：确认 patchify 前 `fill_condition.shape[1] == 96`，且 Step 0 额外投影层输出全零、Step 1 梯度非零。

### 5.5 Exp 3（优先级 P1）：Paint-Anything 纯文本范式（`exp03_paint_anything.yaml`）
* **目标**：0 新增网络参数，将纯文本控色路线复现到当前 SOTA 上限（对齐 Paint-Anything 的两项核心设计：显式标签包裹 HEX + 高噪声步纯色锚点）。
* **核心实现细节与两大致命防坑**：
  1. **显式标签包裹 HEX**：提示词严格采用 `<color> #RRGGBB </color>` 格式（大写 6 位十六进制），例如 `"Recolor the part in the masked region to <color> #8A3A7C </color>."`。重跑一次 `sft:data_process` 缓存文本 embedding（YAML 中可保留切换 `RGB(r,g,b)` 的格式选项以便对比）。
  2. **构建 10,000 条 $512 \times 512$ 纯色锚点旁路池（`build_exp3_anchor_pool.py`）**：
     * 均匀采样目标色 $c_{\text{tgt}} \sim \mathcal{U}\{0, \dots, 255\}^3$。
     * **【防捷径泄露硬规】**：因为训练开启了 `--keep_source`，**绝不允许 `source_image = target_image`**！必须独立采样一个不同源色 $c_{\text{src}}$ 满足 $\|c_{\text{src}} - c_{\text{tgt}}\|_2 > 30$ 作为 `source_image`（强迫模型必须读懂文本 HEX 完成跨色变换）。
     * `mask` 设为全 1（经 $8 \times 8$ pixel-unshuffle 为 `[64, 64, 64]`），与 `source_latents` 拼成 `[80, 64, 64]` 的 `fill_condition`。
  3. **【高噪声步方向硬断言】**（`high_noise_anchor_loss.py`）：
     * 训练中以概率 $p = 0.15$ 采样纯色锚点，且强制锚点仅在**高噪声区间 $\sigma \in [0.8, 1.0]$**（即 $z_t = (1 - \sigma) z_0 + \sigma \epsilon$，对应 Paint-Anything 消融最优值 $t_{\text{gate}} = 0.8$）计算 Flow Matching Loss，低噪声区间留给真实 3D 部件数据。
     * **务必先检查 DiffSynth `FlowMatchScheduler.sigmas` 是升序还是降序**，切勿盲填 `min_timestep_boundary`！必须在训练启动时打印并断言 `anchor_sigma.min() >= 0.8`、`normal_sigma.min() < 0.2`，以及 `mean(|anchor_target_latents - anchor_source_latents|) > 0.1`。

### 5.6 Exp 5（优先级 P2）：轻量并行 ControlNet 分支（`exp05_controlnet.yaml`）
* **目标**：以 ~200M 参数的标准并行空间控制分支对比 0.40M SCA，论证参数效率（缩减约 500 倍）。
* **模块实现（`tier_a_controlled/modules/flux_color_controlnet.py`）**：
  * 控制图旁路缓存（`build_exp5_ctrl_sidecar.py`）：构造 $I_{\text{ctrl}} = M \odot C_{\text{tgt}}$，过冻结 VAE 得 `[16, H/8, W/8]` 的 `ctrl_color_latents`。
  * **防纯黑目标歧义输入**：将 `noisy_packed` (64) + `ctrl_color_packed` (64) + `coarse_mask_packed` (256，直接取自 `fill_condition[16:]`) 拼接为 384 维送入 `control_x_embedder`，确保目标色为纯黑 `RGB(0,0,0)` 时 ControlNet 仍能清晰感知粗掩码边界。
  * 复制主干前 2 层 `FluxJointTransformerBlock` 权重（开启 gradient checkpointing），每层输出过零初始化 `Linear(3072, 3072)` 残差加回主干对应层。
* **验收断言**：Step 0 残差输出绝对最大值等于 `0.0`；启动前打印精确可训练参数量与单步峰值显存。

### 5.7 Exp 2（优先级 P2）：文本编码器联合 LoRA 微调（`exp02_text_lora.yaml`）
* **目标**：正面回答“冻结 T5-XXL / CLIP-L 导致看不懂 HEX，解冻微调是否可行”，同时量化其显存与时间开销。
* **实现细节**：
  * **混合在线数据流**：图像侧继续读取共享主缓存的 `input_latents` 和 `fill_condition`；文本侧跳过缓存，在线将原始 HEX prompt 字符串喂给挂载 PEFT LoRA（`r=16` 或 `32`，`bf16`，开启 `gradient_checkpointing`）的 T5-XXL（目标模块 `["q", "k", "v", "o"]`）和 CLIP-L（目标模块 `["q_proj", "k_proj", "v_proj", "out_proj"]`）。
  * **【防静默零梯度硬规】**：彻底移除训练期包裹在文本编码器外的 `torch.no_grad()` 或 `.detach()`。优化器分组设置：`DiT LoRA` (`lr=1e-4`)、`Text Encoder LoRA` (`lr=5e-5`)。
  * 推理脚本必须同时加载 DiT、T5、CLIP 三份 LoRA 权重。
* **验收断言**：5-step 冒烟测试必须断言 T5 LoRA 与 CLIP LoRA 参数的 `grad.norm() > 0`，并记录单步耗时与峰值显存。

---

## 6. Tier B：两阶段 SAM 级联基线规范（`tier_b_cascade/`）

正面回应审稿人最高频质疑：**“为什么不先用 SAM 把粗涂抹精修成精确部件掩码，再直接调色或重绘？”**

### 6.1 公共精修器（`sam_refiner.py`）
* 支持通过 YAML 切换 `backend: sam2 | sam3` 及本地权重路径。
* 内置 3 种从粗掩码 $M$ 提取 SAM 提示的策略（YAML 配置 `prompt_strategy` 方便消融）：
  1. `box_and_pos_points`（默认）：取 $M$ 的外接矩形框 + 在 $M$ 内部按距离变换（`cv2.distanceTransform`）峰值与最远点采样取 $3 \sim 5$ 个正点 + 在 $M$ 外扩环带采样 $4$ 个负点。
  2. `box_only`：仅外接矩形框。
  3. `centroid_point`：仅距离变换最大中心点。
* 所有精修掩码保存至 `outputs/.../aux/<sample_id>_refined_mask.png`，用于分析 SAM 在模糊边界或细碎部件上的失败案例。

### 6.2 Tier B1：非生成式级联（`b1_non_gen_recolor.py`）
* 输入：`source_image`、`refined_mask`、`target_rgb`。
* 支持 YAML 配置 `method: lab_shift | lab_replace | hsv_replace`：
  * `lab_shift`（推荐默认）：在 `skimage` Lab 空间统计 `refined_mask` 内部主色 $(L_{\text{dom}}, a_{\text{dom}}, b_{\text{dom}})$，对色度施加平移 $\Delta a = a_{\text{tgt}} - a_{\text{dom}}, \Delta b = b_{\text{tgt}} - b_{\text{dom}}$，并对亮度施加阻尼偏移 $\Delta L = \gamma (L_{\text{tgt}} - L_{\text{dom}})$（$\gamma \in [0.0, 0.5]$ 可配），最后按高斯羽化掩码（`feather_sigma: 1.5`）无缝贴回原图。
* **对比价值**：代表传统图形学天花板，天然背景零污染，但在**大跨度明度变化（黑改黄/蓝改白）**、**强反光材质**和 **SAM 漏切/错切**场景下会暴露明显短板。

### 6.3 Tier B2：生成式级联（`b2_gen_inpaint.py`）
* 输入：`source_image`、`refined_mask`、`target_rgb` / `target_hex`。
* 支持 YAML 配置 `generator: flux_fill_dev | qwen_image_edit | flux_kontext`，以及 `hard_preserve_bg: true | false`（是否用羽化后的 `refined_mask` 硬贴回背景以隔离背景泄漏与分割误差）。

---

## 7. Tier C：外部开源 SOTA 适配器规范（`tier_c_external/`）

### 7.1 环境隔离机制（`base_external.py`）
由于老版 SD1.5 模型（如 Control-Color）与新版 DiT 模型（FLUX.1-Kontext / Qwen-Image-Edit / FLUX.2）存在 `diffusers` / `torch` 版本冲突，`base_external.py` 统一支持在 YAML 中指定 `python_bin: "/path/to/conda_env/bin/python"`，通过子进程调用对应环境执行推理，但强制读写完全一致的 `manifest.jsonl` 和 `outputs/` 目录。

### 7.2 可直接复现的外部开源模型清单

| 适配器文件 | 模型 / 论文 | 开源仓库 / 权重 | 输入适配方式 |
| :--- | :--- | :--- | :--- |
| `adapter_ctrlcolor.py` | **Control-Color** (IJCV 2025) | `github.com/ZhexinLiang/Control-Color` | 传入源图 + 粗掩码区域提示 + 目标 RGB 色点/色板 |
| `adapter_colorbind.py` | **ColorBind** (WACV 2026) | `github.com/TAU-VAILab/color-edit` | 传入源图 + 部件词 + 最近邻 CSS 色名 + 精确 `target_rgb` |
| `adapter_colorpeel.py` | **ColorPeel** (ECCV 2024) | `github.com/moatifbutt/color-peel` | 传入源图 + 目标 RGB 三元组 |
| `adapter_flux_kontext.py` | **FLUX.1-Kontext-dev** (2025) | `huggingface.co/black-forest-labs/FLUX.1-Kontext-dev` | 指令改色（YAML 可切换纯色名 / 色名+Hex） |
| `adapter_qwen_edit.py` | **Qwen-Image-Edit** (2025) | `huggingface.co/Qwen/Qwen-Image-Edit` | 指令改色，直接调用 `diffusers` |
| `adapter_flux2_hex.py` | **FLUX.2-klein-base-4B** (2026) | `huggingface.co/black-forest-labs/FLUX.2-klein-base-4B` | Zero-shot 原生 Hex 指令编辑 |
| `adapter_colourcrafter.py` | **ColourCrafter** (ECCV 2026, 预留桩) | `github.com/YangYuqi317/ColourCrafter` | 传入源图 + 纯色参考图 + `"Colour the {part_name}"`（待权重开源即激活） |

---

## 8. 统一评测与论文自动出表系统（`eval/`）

**评测铁律**：所有模型输出无论输入是什么粗掩码，在 `eval/metrics.py` 中**一律严格按照 `manifest.jsonl` 中的真值 `exact_mask` 计算指标**，彻底保证跨范式公平性。

### 8.1 核心评测指标清单
* **部件色准（仅统计 `exact_mask` 内部像素）**：
  * `deltaE00_ref`（主指标，越低越好）：预测部件主色/均值色与 `target_rgb` 的 CIEDE2000 色差（同时输出 Mean-RGB 与 MeanShift 主色两个口径以证鲁棒性）。
  * `ACBench_score`（越高越好，与 Paint-Anything 对齐）：
    $$s = 100 \cdot \max\left(0,\; 1 - \frac{\max(0,\; \text{MAE}_{\text{RGB}} - 16)}{48}\right)$$
  * `MAE_RGB` 与 `MAE_Hue`（与 ColourCrafter 对齐）。
* **光影与结构保真（`exact_mask` 内部）**：
  * `SSIM_L_target`（越高越好）：在 CIE Lab 亮度通道 $L^*$ 上计算编辑图与源图在部件边界框内的 SSIM。
  * `PSNR_target`（越高越好）：当 `target_image` 非空时计算编辑图与真值图在部件内的 PSNR。
* **越界溢出与背景保真（体现粗笔刷容错核心卖点）**：
  * `LPIPS_non`（越低越好）：在非部件区域 $(1 - M_{\text{exact}})$ 计算与源图的 LPIPS。
  * `COR`（越低越好）：统计涂抹溢出环带 $(M_{\text{coarse}} \setminus M_{\text{exact}})$ 及背景区的像素色偏溢出率。
  * `IoU_thr10`（越高越好）：编辑前后 $\Delta E_{00}(\text{pred}, \text{src}) > 10$ 的变化区域与 `exact_mask` 的交并比。
* **资源效率**：自动读取 `run_meta.json` 中的新增参数量（M）、峰值显存（MB）与单图推理延迟（s）。

### 8.2 一键运行与自动出表命令（`scripts/`）

```bash
# 1. 启动任意 Tier A 实验（支持 CLI 随时改参数）
bash scripts/run_train.sh configs/tier_a_controlled/exp04_color_token.yaml training.epochs=20

# 2. 对任意方法切换任意测试集（Blender -> PACO 真实集只需换一个 YAML）
bash scripts/run_infer.sh configs/tier_a_controlled/exp07_sca_v1.yaml configs/datasets/paco_real_val.yaml
bash scripts/run_infer.sh configs/tier_b_cascade/b1_sam_lab_recolor.yaml configs/datasets/paco_real_val.yaml
bash scripts/run_infer.sh configs/tier_c_external/ext_qwen_edit.yaml configs/datasets/paco_real_val.yaml

# 3. 统一评测并自动汇总生成论文 CSV / Markdown / LaTeX（自动加粗最优、下划线次优）
bash scripts/run_eval.sh --dataset_cfg configs/datasets/paco_real_val.yaml --pred_root outputs/
python eval/export_tables.py --dataset paco_real_val --output_dir outputs/tables/
```

---

## 9. 论文实验版面映射与专项加分实验

为了让这批实验无缝支撑顶会论文叙事，建议按如下结构组织主表与补充分析：

1. **论文 Table 1（外部系统与两阶段级联综合对比）**：在 **Blender 合成测试集** 与 **PACO/ABO/Unsplash 真实测试集** 上，横向对比 **Tier C（外部开源 SOTA）** + **Tier B（SAM 非生成式/生成式两阶段级联）** + **Ours（SCA）**。核心论点：通用指令模型搞不定部件消歧与 24-bit 精准色值；SAM 两阶段管线在大跨度明度变化、材质高光耦合和模糊部件边界上失效。
2. **论文 Table 2（同底座颜色注入范式严格消融）**：集中呈现 **Tier A（Exp 1 到 Exp 7）** 的精度与效率（参数量 / 显存 / 耗时）。清晰讲出技术演进阶梯：**像素硬改（Exp 1） -> 文本微调/纯色锚点（Exp 2, 3） -> 全局视觉通道（Exp 6） -> 隐式 Token 注意力（Exp 4） -> 200M 重型 ControlNet（Exp 5） -> 0.40M 空间对齐显式注入 SCA（Exp 7）**。
3. **专项压力测试图（Brush Robustness）**：使用 `common/mask_utils.py` 生成的 `under_brush` / `standard` / `over_brush` / `bbox` 四档粗掩码，绘制 `deltaE00_ref` 与 `COR` 随涂抹越界率变化的折线图，证明模型学到的是“结合未遮挡源图的部件语义边界吸附”，而非过拟合单一笔刷形状。
4. **Sim-to-Real 数据消融表**：对比 `仅真实逆向数据` vs. `仅 Blender 合成数据` vs. `Blender + 真实逆向混合微调`，证明 3D PBR 渲染提供了真实世界缺失的物理光影解耦监督，少量真实逆向数据即可完成无缝域迁移。

---

## 10. 分阶段实施路线图（供 AI 编码助手严格按步执行）

> **致编码助手**：严禁一次性写完所有文件！请严格按 Phase 1 至 Phase 5 分阶段提交代码，每完成一个 Phase 必须运行对应的冒烟检查并打印验收日志给用户确认，再进入下一阶段。

* **Phase 1 — 公共底座与评测对齐**
  * 实现 `common/*`、`eval/*`、`configs/datasets/*` 和 `scripts/run_eval.sh`。
  * **验收**：使用已有模型 `r32_en_sca_v2_ep20` 的推理输出跑一遍 `eval/run_eval.py`，确认 `deltaE00_ref`、`SSIM_L_target`、`IoU_thr10`、`LPIPS_non` 与历史脚本结果误差小于 `$10^{-4}$`。
* **Phase 2 — Tier B（SAM 两阶段级联）**
  * 实现 `tier_b_cascade/sam_refiner.py`、`b1_non_gen_recolor.py`、`b2_gen_inpaint.py` 及对应 YAML。
  * **验收**：在 10 张验证样本上跑通推理与评测，人工目检 `aux/*_refined_mask.png` 与输出图。
* **Phase 3 — Tier A 零缓存重构基线（Exp 7, Exp 4, Exp 6）**
  * 实现 `train_wrapper.py`、`infer_wrapper.py` 及 Exp 7 (`sca_v1`)、Exp 4 (`color_token`)、Exp 6 (`vae_swatch`)。
  * **验收**：通过 `smoke_test_all.py` 中关于零初始化、通道数 `96`、`S_token` 关闭及 Step 1 梯度非零的全部断言。
* **Phase 4 — Tier A 定制缓存与重型基线（Exp 1, Exp 3, Exp 5, Exp 2）**
  * 实现预处理脚本、ControlNet 分支、Paint-Anything 锚点封装与在线文本 LoRA 数据流。
  * **验收**：严格通过 Exp 1 掩码外零差值检查、Exp 3 `anchor_sigma >= 0.8` 且源/目标色不重合断言、Exp 5 显存核验及 Exp 2 T5/CLIP 梯度非零断言。
* **Phase 5 — Tier C 外部开源适配器与自动出表**
  * 实现 `base_external.py` 及各开源 SOTA 适配器，跑通 `eval/export_tables.py` 一键生成多模型对比 LaTeX 表格。