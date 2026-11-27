"""Part_Edit 三大解耦改进模块（颜色色卡 + 黑白光影素描 + 边界禁区加权损失）。

设计原则：
1. 不修改 third_party/DiffSynth-Studio 源码，全部通过运行时挂载与包装实现；
2. 三个模块完全独立可开关（--use_color_cond / --use_shading_cond / --use_boundary_loss），
   支持一键跑阶梯消融实验（Exp1: +Color -> Exp2: +Color+Shading -> Exp3: +Color+Shading+Boundary）；
3. 所有新增可训练参数均挂载在 pipe.dit 下且采用零初始化（Step 0 行为 100% 等价于预训练 FLUX.1-Fill），
   由 DiffSynth 的 ModelLogger 自动随 LoRA 一并保存进 epoch-X.safetensors，
   推理时可自动检测并无缝加载；
4. 同时兼容 sft 在线训练、sft:data_process + sft:train 预缓存训练、FP8 量化与 DDP (--exclude_frozen_ddp)。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffsynth.diffusion.base_pipeline import PipelineUnit

HEX_PATTERN = re.compile(r"#([0-9a-fA-F]{6})")


# ---------------------------------------------------------------------------
# 色彩空间工具：纯 NumPy 实现精确 sRGB <-> CIELAB (D65)
# ---------------------------------------------------------------------------

def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _lab_f(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta ** 3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * delta ** 2) + 4.0 / 29.0)


def _lab_f_inv(t: np.ndarray) -> np.ndarray:
    delta = 6.0 / 29.0
    return np.where(t > delta, t ** 3, 3.0 * (delta ** 2) * (t - 4.0 / 29.0))


def _parse_hex_srgb_and_lab(prompt: str) -> Optional[Tuple[float, float, float, float, float, float]]:
    """从 prompt 中解析 #RRGGBB 并计算归一化 [R, G, B, L*/100, a*/128, b*/128] (D65)。无效或缺失返回 None。"""
    m = HEX_PATTERN.search(prompt or "")
    if not m:
        return None

    hex_str = m.group(1)
    r = int(hex_str[0:2], 16) / 255.0
    g = int(hex_str[2:4], 16) / 255.0
    b = int(hex_str[4:6], 16) / 255.0

    rgb = np.array([r, g, b], dtype=np.float64)
    lin = _srgb_to_linear(rgb)
    # sRGB (D65) -> CIE XYZ
    x = 0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]
    y = 0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]
    z = 0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]

    # D65 白点归一化
    fx = _lab_f(x / 0.95047)
    fy = _lab_f(y / 1.00000)
    fz = _lab_f(z / 1.08883)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)

    return (
        float(r),
        float(g),
        float(b),
        float(np.clip(L / 100.0, 0.0, 1.0)),
        float(np.clip(a / 128.0, -1.0, 1.0)),
        float(np.clip(b_ch / 128.0, -1.0, 1.0)),
    )


def hex_to_color_vec(prompt: str) -> torch.Tensor:
    """从 prompt 中解析 #RRGGBB，输出 6 维连续色彩向量 [R, G, B, L*/100, a*/128, b*/128]。"""
    parsed = _parse_hex_srgb_and_lab(prompt)
    if parsed is None:
        # 兜底中性灰
        return torch.tensor([[0.5, 0.5, 0.5, 0.5359, 0.0, 0.0]], dtype=torch.float32)
    return torch.tensor([list(parsed)], dtype=torch.float32)


def hex_to_lab_vec(prompt: str, strict: bool = True) -> Optional[torch.Tensor]:
    """从 prompt 中解析 #RRGGBB，输出 3 维归一化 CIELAB 向量 [L*/100, a*/128, b*/128]。

    训练阶段 strict=True 时缺失或无效 HEX 直接报错；推理阶段 strict=False 返回 None 以显式关闭残差。
    """
    parsed = _parse_hex_srgb_and_lab(prompt)
    if parsed is None:
        if strict:
            raise ValueError(f"Missing or invalid #RRGGBB hex color in prompt: {prompt!r}")
        return None
    return torch.tensor([[parsed[3], parsed[4], parsed[5]]], dtype=torch.float32)


def extract_grayscale_shading_image(
    source_image: Image.Image,
    coarse_mask: Image.Image,
    width: int,
    height: int,
    feather_radius: float = 2.0,
) -> Image.Image:
    """模块 2 核心预处理：抽干粗掩码内原图的旧颜色，只保留去基底明度后的纯黑白 3D 光影素描图。

    原理：
    - 将原图转换至感知均匀的 CIELAB 亮度通道 L* (0..100)，彻底抛弃色度 (a*, b*)；
    - 在 coarse_mask 内减去局部亮度中位数 med_L，并重新居中到中性灰 50：
        L_rel = clip(50 + (L* - med_L), 0, 100)
      这样既抹除了原图旧颜色，也消除了深色/浅色基底明度锁死，100% 保留高光、褶皱和阴影起伏；
    - coarse_mask 外部填充均匀中性灰 (L* = 50)，边界做轻微羽化避免 VAE 块效应。
    """
    src = source_image.convert("RGB")
    if src.size != (width, height):
        src = src.resize((width, height), Image.Resampling.BICUBIC)
    msk = coarse_mask.convert("L")
    if msk.size != (width, height):
        msk = msk.resize((width, height), Image.Resampling.NEAREST)

    rgb = np.asarray(src, dtype=np.float32) / 255.0
    lin = _srgb_to_linear(rgb)
    Y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    L = 116.0 * _lab_f(Y) - 16.0  # [0, 100]

    mask_arr = np.asarray(msk, dtype=np.uint8)
    mask_bin = mask_arr >= 128
    med_L = float(np.median(L[mask_bin])) if np.any(mask_bin) else 50.0

    L_rel = np.clip(50.0 + (L - med_L), 0.0, 100.0)

    if feather_radius > 0:
        alpha_img = Image.fromarray((mask_bin.astype(np.uint8) * 255), mode="L").filter(
            ImageFilter.GaussianBlur(radius=feather_radius)
        )
        alpha = np.asarray(alpha_img, dtype=np.float32) / 255.0
    else:
        alpha = mask_bin.astype(np.float32)

    L_final = alpha * L_rel + (1.0 - alpha) * 50.0
    # 将无色亮度 L* (a*=0, b*=0) 精确还原为 sRGB 灰度
    Y_out = _lab_f_inv((L_final + 16.0) / 116.0)
    gray_srgb = np.clip(_linear_to_srgb(Y_out) * 255.0, 0.0, 255.0).astype(np.uint8)
    rgb_gray = np.stack([gray_srgb, gray_srgb, gray_srgb], axis=-1)
    return Image.fromarray(rgb_gray, mode="RGB")


def build_boundary_loss_weight_map(
    target_image: Image.Image,
    source_image: Image.Image,
    coarse_mask: Image.Image,
    width: int,
    height: int,
    w_gt_base: float = 5.0,
    w_gt_max: float = 8.0,
    w_ring: float = 4.0,
    w_bg: float = 1.0,
    diff_thresh: int = 6,
) -> torch.Tensor:
    """模块 3 核心预处理：构造潜空间三区域权重图 (1, 1, H/8, W/8)。

    - 靶心区 (M_gt，真实发生改色的目标部件)：权重 w_gt (5.0 ~ 8.0，小部件自动加权)；
    - 外圈禁区 (M_coarse \\ M_gt，粗涂鸦盖住但不应变色的周边区域)：权重 w_ring (4.0)；
    - 外部背景 (1 - M_coarse)：权重 w_bg (1.0)；
    最后按全图均值归一化，保持整体 Loss 量级和学习率与标准 FlowMatchSFTLoss 完全一致。
    """
    tgt = target_image.convert("RGB")
    src = source_image.convert("RGB")
    msk = coarse_mask.convert("L")
    if tgt.size != (width, height):
        tgt = tgt.resize((width, height), Image.Resampling.BICUBIC)
    if src.size != (width, height):
        src = src.resize((width, height), Image.Resampling.BICUBIC)
    if msk.size != (width, height):
        msk = msk.resize((width, height), Image.Resampling.NEAREST)

    tgt_arr = np.asarray(tgt, dtype=np.int16)
    src_arr = np.asarray(src, dtype=np.int16)
    max_diff = np.max(np.abs(tgt_arr - src_arr), axis=-1)

    coarse_bin = np.asarray(msk, dtype=np.uint8) >= 128
    gt_bin = (max_diff > diff_thresh) & coarse_bin
    if not np.any(gt_bin):
        gt_bin = max_diff > diff_thresh
    if not np.any(gt_bin):
        gt_bin = coarse_bin

    gt_t = torch.from_numpy(gt_bin.astype(np.float32))[None, None]
    coarse_t = torch.from_numpy(coarse_bin.astype(np.float32))[None, None]

    # 下采样至 FLUX VAE 潜空间分辨率 (H/8, W/8)
    gt_lat = F.avg_pool2d(gt_t, kernel_size=8, stride=8) > 0.05
    coarse_lat = F.max_pool2d(coarse_t, kernel_size=8, stride=8) > 0.5
    ring_lat = coarse_lat & (~gt_lat)

    # 小部件自适应加权：当目标部件面积占比 < 5% 时平滑提升靶心权重至 w_gt_max
    gt_frac = float(gt_lat.float().mean().item())
    if gt_frac > 0.0 and gt_frac < 0.05:
        scale = min(w_gt_max / max(w_gt_base, 1e-6), math.sqrt(0.05 / gt_frac))
        w_gt = min(w_gt_max, w_gt_base * scale)
    else:
        w_gt = w_gt_base

    weight = torch.full_like(gt_lat, fill_value=w_bg, dtype=torch.float32)
    weight[ring_lat] = w_ring
    weight[gt_lat] = w_gt
    weight = weight / weight.mean().clamp_min(1e-6)
    return weight  # (1, 1, H/8, W/8)


# ---------------------------------------------------------------------------
# 模块 1：显式连续色彩色卡适配器 (PartEditColorAdapter)
# ---------------------------------------------------------------------------

class PartEditColorAdapter(nn.Module):
    """将 6 维连续目标色 [R, G, B, L*, a*, b*] 映射为：
    1) N 个专属色彩色卡 Token (B, num_tokens, 4096)，拼接到 T5 prompt_emb 后经 context_embedder 进入全局 Joint Attention；
    2) 1 个全局色彩残差向量 (B, 768)，残差加到 CLIP pooled_prompt_emb 上经 pooled_text_embedder 调制全部 57 层 AdaLN。

    输出投影层全部采用零初始化，确保训练第 0 步 100% 保持预训练 FLUX.1-Fill 分布不震荡。
    """

    def __init__(self, num_tokens: int = 4, num_freqs: int = 10, hidden_dim: int = 1024):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        in_dim = 6 * (1 + 2 * num_freqs)  # 126

        # 注册固定多频傅里叶频率缓冲区
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)

        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # 路径 A：生成 N 个色卡 Token（与 T5 prompt_emb 4096 维对齐）
        self.token_proj = nn.Linear(hidden_dim, num_tokens * 4096)
        # 路径 B：生成 AdaLN 色彩残差（与 CLIP pooled_prompt_emb 768 维对齐）
        self.pooled_proj = nn.Linear(hidden_dim, 768)

        nn.init.zeros_(self.token_proj.weight)
        nn.init.zeros_(self.token_proj.bias)
        nn.init.zeros_(self.pooled_proj.weight)
        nn.init.zeros_(self.pooled_proj.bias)

    def encode_fourier(self, color_vec: torch.Tensor) -> torch.Tensor:
        # color_vec: (B, 6)
        x = color_vec.float()
        angles = x.unsqueeze(-1) * self.freqs.to(device=x.device, dtype=torch.float32)  # (B, 6, F)
        sin_f = torch.sin(angles).flatten(1)
        cos_f = torch.cos(angles).flatten(1)
        return torch.cat([x, sin_f, cos_f], dim=-1)

    def forward(self, color_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dtype = self.token_proj.weight.dtype
        feat = self.encode_fourier(color_vec).to(device=self.token_proj.weight.device, dtype=dtype)
        h = self.backbone(feat)
        color_tokens = self.token_proj(h).view(-1, self.num_tokens, 4096)
        delta_pooled = self.pooled_proj(h)
        return color_tokens, delta_pooled


# ---------------------------------------------------------------------------
# 模块 2：零初始化潜空间通道扩展包装器 (ExpandedXEmbedder)
# ---------------------------------------------------------------------------

class ExpandedXEmbedder(nn.Module):
    """在不触碰预训练（含 FP8 量化）x_embedder 的前提下，额外接入 16 通道（patchify 后 64 维）光影素描潜变量。"""

    def __init__(self, base_embedder: nn.Module, extra_in_dim: int = 64, out_dim: int = 3072):
        super().__init__()
        self.base_embedder = base_embedder
        self.extra_in_dim = extra_in_dim
        self.extra_proj = nn.Linear(extra_in_dim, out_dim, bias=False)
        nn.init.zeros_(self.extra_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_x = x[..., :-self.extra_in_dim]
        extra_x = x[..., -self.extra_in_dim:]
        out = self.base_embedder(base_x)
        extra_out = self.extra_proj(extra_x.to(device=self.extra_proj.weight.device, dtype=self.extra_proj.weight.dtype))
        return out + extra_out.to(dtype=out.dtype)


# ---------------------------------------------------------------------------
# 模块 SCA：空间对齐颜色适配器 (SpatialColorXEmbedder V1 / V2)
# ---------------------------------------------------------------------------

def extract_spatial_shading_tokens(
    source_image: Image.Image,
    coarse_mask: Image.Image,
    width: int,
    height: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """SCA-V2 光影提取：从完整原始 RGB 图像计算相对明度并按 Mask 加权平均池化对齐到图像 Token。

    步骤：
    1. 对 source_image 与 coarse_mask 使用与 FillCondition 一致的 (width, height) LANCZOS 缩放与 >=0.5 二值化；
    2. 转换至 D65 CIELAB 提取 L_src (0..100)，计算粗 Mask 内像素明度中位数 L_base；
    3. 计算相对明度 S(p) = (L_src(p) - L_base) / 100；
    4. 使用 kernel=stride=16 的 Mask 加权平均池化 S_token = AvgPool(S*M) / (AvgPool(M)+eps)，
       对粗 Mask 完全未覆盖的 Token 严格置 0，返回形状 [1, (H/16)*(W/16), 1] (float32)。
    """
    if width <= 0 or height <= 0 or width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"width and height must be positive multiples of 16, got ({width}, {height})")

    src = source_image.convert("RGB")
    if src.size != (width, height):
        src = src.resize((width, height), resample=Image.LANCZOS)
    msk = coarse_mask.convert("L")
    if msk.size != (width, height):
        msk = msk.resize((width, height), resample=Image.LANCZOS)

    rgb = np.asarray(src, dtype=np.float32) / 255.0
    lin = _srgb_to_linear(rgb)
    Y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    L_src = (116.0 * _lab_f(Y) - 16.0).astype(np.float32)

    mask_np = np.asarray(msk, dtype=np.float32) / 255.0
    mask_bin = mask_np >= 0.5
    L_base = float(np.median(L_src[mask_bin])) if np.any(mask_bin) else 50.0
    S = ((L_src - L_base) / 100.0).astype(np.float32)

    S_t = torch.from_numpy(S)[None, None]
    M_t = torch.from_numpy(mask_bin.astype(np.float32))[None, None]
    num = F.avg_pool2d(S_t * M_t, kernel_size=16, stride=16)
    den = F.avg_pool2d(M_t, kernel_size=16, stride=16)
    s_grid = torch.where(den > 0.0, num / (den + eps), torch.zeros_like(num))
    return s_grid.flatten(2).transpose(1, 2).contiguous()  # (1, N_tok, 1)


def apply_shading_ablation_mode(
    shading_tokens: torch.Tensor,
    token_mask: Optional[torch.Tensor],
    mode: str = "normal",
    seed: int = 0,
) -> torch.Tensor:
    """对 S_token 施加阶段二光影消融模式：normal（不变）/ zero（全置零）/ shuffle（仅在粗 Mask 内部打乱）。"""
    mode = (mode or "normal").lower()
    if mode == "normal":
        return shading_tokens
    if mode == "zero":
        return torch.zeros_like(shading_tokens)
    if mode != "shuffle":
        raise ValueError(f"Unsupported sca_shading_mode={mode!r} (expected normal|zero|shuffle)")
    if token_mask is None:
        raise ValueError("token_mask is required for sca_shading_mode='shuffle'")

    out = shading_tokens.clone()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    for b in range(out.shape[0]):
        fg_idx = torch.nonzero(token_mask[b, :, 0].detach().cpu() > 0.0, as_tuple=False).squeeze(-1)
        if fg_idx.numel() > 1:
            perm = torch.randperm(fg_idx.numel(), generator=gen)
            shuffled_idx = fg_idx[perm].to(device=out.device)
            out[b, fg_idx.to(device=out.device), :] = out[b, shuffled_idx, :]
    return out


def pool_coarse_mask_to_tokens(mask_or_fill: torch.Tensor, patchify_fn=None) -> torch.Tensor:
    """将粗掩码（或 80 通道 fill_condition 中的 mask_64）池化并打包为与图像 Token 网格一一对应的 [B, N, 1] 覆盖率。"""
    if mask_or_fill.ndim != 4:
        raise ValueError(f"Expected 4D tensor for mask_or_fill, got shape={tuple(mask_or_fill.shape)}")

    if mask_or_fill.shape[1] >= 80:
        # fill_condition[:, 16:80] 是每个 8x8 latent cell 打包后的 64 通道二值 mask
        mask_latent = mask_or_fill[:, 16:80, :, :].float().mean(dim=1, keepdim=True)
    elif mask_or_fill.shape[1] == 64:
        mask_latent = mask_or_fill.float().mean(dim=1, keepdim=True)
    elif mask_or_fill.shape[1] == 1:
        mask_latent = mask_or_fill.float()
    else:
        raise ValueError(f"Unsupported channel count {mask_or_fill.shape[1]} for mask_or_fill")

    if patchify_fn is not None:
        # 复用 FluxDiT.patchify 确保任意长宽比下 Token 排列顺序 100% 一致
        packed = patchify_fn(mask_latent)  # (B, H_tok * W_tok, 4)
        return packed.mean(dim=-1, keepdim=True)

    if mask_latent.shape[-2] % 2 != 0 or mask_latent.shape[-1] % 2 != 0:
        raise ValueError(f"Latent mask spatial shape must be divisible by 2, got {tuple(mask_latent.shape[-2:])}")
    pooled = F.avg_pool2d(mask_latent, kernel_size=2, stride=2)
    return pooled.flatten(2).transpose(1, 2)  # (B, H_tok * W_tok, 1)


class SpatialColorXEmbedder(nn.Module):
    """在现有 x_embedder 投影之后注入粗掩码加权的连续 Lab 颜色残差。

    - V1 (in_dim=3): F' = F + m * MLP(c)[:, None, :]
    - V2 (in_dim=4): F' = F + m * MLP([c_bcast, S_token])  (Shading-aware, 按位置相对明度动态生成特征)
    """

    def __init__(self, base_embedder: nn.Module, hidden_dim: Optional[int] = None, in_dim: int = 3):
        super().__init__()
        if in_dim not in (3, 4):
            raise ValueError(f"SpatialColorXEmbedder supports in_dim in (3, 4), got {in_dim}")
        self.base_embedder = base_embedder
        if hidden_dim is None:
            hidden_dim = getattr(base_embedder, "out_features", 3072)
        self.hidden_dim = int(hidden_dim)
        self.in_dim = int(in_dim)
        self.color_mlp = nn.Sequential(
            nn.Linear(self.in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, self.hidden_dim),
        )
        nn.init.zeros_(self.color_mlp[-1].weight)
        nn.init.zeros_(self.color_mlp[-1].bias)
        self._active_color_vec: Optional[torch.Tensor] = None
        self._active_token_mask: Optional[torch.Tensor] = None
        self._active_shading_tokens: Optional[torch.Tensor] = None

    def set_active_cond(
        self,
        color_vec: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor],
        shading_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        self._active_color_vec = color_vec
        self._active_token_mask = token_mask
        self._active_shading_tokens = shading_tokens

    def clear_active_cond(self) -> None:
        self._active_color_vec = None
        self._active_token_mask = None
        self._active_shading_tokens = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_embedder(x)
        color_vec = self._active_color_vec
        token_mask = self._active_token_mask
        if color_vec is None or token_mask is None:
            return out

        w = self.color_mlp[0].weight
        B, N_tok, _ = out.shape

        m = token_mask.to(device=out.device, dtype=out.dtype)
        if m.shape[0] == 1 and B > 1:
            m = m.expand(B, -1, -1)
        elif m.shape[0] != B:
            raise ValueError(f"Batch size mismatch: token_mask={m.shape[0]} vs x={B}")
        if m.shape[1] != N_tok:
            raise ValueError(f"Token length mismatch: token_mask={m.shape[1]} vs x={N_tok}")

        c = color_vec.to(device=w.device, dtype=w.dtype)
        if c.shape[0] == 1 and B > 1:
            c = c.expand(B, -1)
        elif c.shape[0] != B:
            raise ValueError(f"Batch size mismatch: color_vec={c.shape[0]} vs x={B}")

        if self.in_dim == 3:
            e_c = self.color_mlp(c)  # (B, D)
            return out + m * e_c.to(device=out.device, dtype=out.dtype).unsqueeze(1)

        shading_tokens = self._active_shading_tokens
        if shading_tokens is None:
            raise ValueError("SCA-V2 (in_dim=4) requires active spatial_shading_tokens (S_token).")
        s = shading_tokens.to(device=w.device, dtype=w.dtype)
        if s.shape[0] == 1 and B > 1:
            s = s.expand(B, -1, -1)
        elif s.shape[0] != B:
            raise ValueError(f"Batch size mismatch: shading_tokens={s.shape[0]} vs x={B}")
        if s.shape[1] != N_tok or s.shape[2] != 1:
            raise ValueError(f"Expected shading_tokens shape (B, {N_tok}, 1), got {tuple(s.shape)}")

        c_bcast = c.unsqueeze(1).expand(B, N_tok, 3)
        color_input = torch.cat([c_bcast, s], dim=-1)  # (B, N_tok, 4)
        color_features = self.color_mlp(color_input)    # (B, N_tok, D)
        return out + m * color_features.to(device=out.device, dtype=out.dtype)


# ---------------------------------------------------------------------------
# DiffSynth Pipeline Units（用于在线训练、数据预缓存和推理）
# ---------------------------------------------------------------------------

class PartEditColorUnit(PipelineUnit):
    """解析 prompt 中的目标 #HEX 写入 inputs_shared['target_color_vec']。"""

    def __init__(self):
        super().__init__(take_over=True)

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("target_color_vec") is None:
            prompt = inputs_posi.get("prompt", "") if isinstance(inputs_posi, dict) else ""
            inputs_shared["target_color_vec"] = hex_to_color_vec(prompt)
        return inputs_shared, inputs_posi, inputs_nega


class PartEditSpatialColorUnit(PipelineUnit):
    """SCA 颜色提取单元：将 prompt 中的 #HEX 转为 3 维 CIELAB 向量写入 inputs_posi['spatial_color_vec']。"""

    def __init__(self, strict: bool = True):
        super().__init__(take_over=True)
        self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        override_vec = getattr(pipe, "sca_override_color_vec", None)
        if override_vec is not None:
            if isinstance(inputs_posi, dict):
                inputs_posi["spatial_color_vec"] = override_vec
            return inputs_shared, inputs_posi, inputs_nega

        if isinstance(inputs_posi, dict) and "spatial_color_vec" not in inputs_posi:
            prompt = inputs_posi.get("prompt", "")
            lab_vec = hex_to_lab_vec(prompt, strict=self.strict)
            if lab_vec is not None:
                inputs_posi["spatial_color_vec"] = lab_vec
        return inputs_shared, inputs_posi, inputs_nega


class PartEditSpatialShadingUnit(PipelineUnit):
    """SCA-V2 光影提取单元：从原图 flux_fill_image 与粗掩码 flux_fill_mask 提取 S_token 并支持 Stage 2 消融。"""

    def __init__(self):
        super().__init__(take_over=True)

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        override_s = getattr(pipe, "sca_override_shading_tokens", None)
        if override_s is not None:
            inputs_shared["spatial_shading_tokens"] = override_s
            return inputs_shared, inputs_posi, inputs_nega

        s_tok = inputs_shared.get("spatial_shading_tokens")
        if s_tok is None:
            src = inputs_shared.get("flux_fill_image")
            msk = inputs_shared.get("flux_fill_mask")
            h = inputs_shared.get("height")
            w = inputs_shared.get("width")
            if src is None or msk is None:
                return inputs_shared, inputs_posi, inputs_nega
            if not h or not w:
                w, h = src.size
            s_tok = extract_spatial_shading_tokens(src, msk, width=int(w), height=int(h))

        mode = getattr(pipe, "sca_shading_mode", "normal") or "normal"
        if mode.lower() != "normal":
            token_mask = None
            fc = inputs_shared.get("fill_condition")
            if fc is not None and fc.shape[1] >= 80:
                patchify_fn = getattr(getattr(pipe, "dit", None), "patchify", None)
                token_mask = pool_coarse_mask_to_tokens(fc, patchify_fn=patchify_fn)
            elif inputs_shared.get("flux_fill_mask") is not None and inputs_shared.get("width") and inputs_shared.get("height"):
                msk = inputs_shared["flux_fill_mask"].convert("L").resize(
                    (int(inputs_shared["width"]), int(inputs_shared["height"])), resample=Image.LANCZOS
                )
                m_bin = (np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5
                m_t = torch.from_numpy(m_bin.astype(np.float32))[None, None]
                token_mask = F.avg_pool2d(m_t, kernel_size=16, stride=16).flatten(2).transpose(1, 2).contiguous()
            seed = int(getattr(pipe, "sca_shading_shuffle_seed", 0))
            s_tok = apply_shading_ablation_mode(s_tok, token_mask, mode=mode, seed=seed)

        inputs_shared["spatial_shading_tokens"] = s_tok
        return inputs_shared, inputs_posi, inputs_nega


class PartEditShadingUnit(PipelineUnit):
    """提取粗掩码内去色居中后的黑白光影素描图，并用冻结 Flux VAE 编码为 16 通道 shading_latents。"""

    def __init__(self, feather_radius: float = 2.0):
        super().__init__(
            input_params=("flux_fill_image", "flux_fill_mask", "height", "width", "tiled", "tile_size", "tile_stride", "shading_latents"),
            output_params=("shading_latents",),
            onload_model_names=("vae_encoder",),
        )
        self.feather_radius = feather_radius

    def process(
        self,
        pipe,
        flux_fill_image=None,
        flux_fill_mask=None,
        height=None,
        width=None,
        tiled=False,
        tile_size=128,
        tile_stride=64,
        shading_latents=None,
    ):
        if shading_latents is not None:
            return {"shading_latents": shading_latents}
        if flux_fill_image is None or flux_fill_mask is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        shading_img = extract_grayscale_shading_image(
            flux_fill_image, flux_fill_mask, width=width, height=height, feather_radius=self.feather_radius
        )
        shading_t = pipe.preprocess_image(shading_img).to(device=pipe.device, dtype=pipe.torch_dtype)
        lat = pipe.vae_encoder(shading_t, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        return {"shading_latents": lat}


class PartEditBoundaryWeightUnit(PipelineUnit):
    """仅训练/预缓存阶段使用：根据 (input_image, flux_fill_image, flux_fill_mask) 生成潜空间三区域权重图。"""

    def __init__(self, w_gt_base: float = 5.0, w_gt_max: float = 8.0, w_ring: float = 4.0, w_bg: float = 1.0):
        super().__init__(take_over=True)
        self.w_gt_base = w_gt_base
        self.w_gt_max = w_gt_max
        self.w_ring = w_ring
        self.w_bg = w_bg

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("loss_weight_map") is None:
            tgt = inputs_shared.get("input_image")
            src = inputs_shared.get("flux_fill_image")
            msk = inputs_shared.get("flux_fill_mask")
            h = inputs_shared.get("height")
            w = inputs_shared.get("width")
            if tgt is not None and src is not None and msk is not None and h and w:
                inputs_shared["loss_weight_map"] = build_boundary_loss_weight_map(
                    tgt, src, msk, width=w, height=h,
                    w_gt_base=self.w_gt_base, w_gt_max=self.w_gt_max, w_ring=self.w_ring, w_bg=self.w_bg,
                )
        return inputs_shared, inputs_posi, inputs_nega


# ---------------------------------------------------------------------------
# Model Forward Wrapper & Boundary-Weighted FlowMatchSFTLoss
# ---------------------------------------------------------------------------

def wrap_flux_model_fn(orig_model_fn):
    """包装 FluxImagePipeline.model_fn，按需注入颜色色卡 Token/AdaLN、SCA 空间颜色残差与光影素描潜变量。"""

    def _wrapped_model_fn(
        dit,
        *args,
        fill_condition=None,
        prompt_emb=None,
        pooled_prompt_emb=None,
        text_ids=None,
        target_color_vec=None,
        implicit_color_vec=None,
        spatial_color_vec=None,
        spatial_color_mask=None,
        spatial_shading_tokens=None,
        shading_latents=None,
        swatch_latents=None,
        ctrl_color_latents=None,
        controlnet=None,
        controlnet_conditionings=None,
        **kwargs,
    ):
        # 模块 1：显式颜色色卡 Token + AdaLN 色彩残差
        color_adapter = getattr(dit, "part_edit_color_adapter", None)
        if color_adapter is not None and target_color_vec is not None and prompt_emb is not None:
            color_tokens, delta_pooled = color_adapter(target_color_vec)
            color_tokens = color_tokens.to(device=prompt_emb.device, dtype=prompt_emb.dtype)
            if color_tokens.shape[0] != prompt_emb.shape[0]:
                color_tokens = color_tokens.expand(prompt_emb.shape[0], -1, -1)
            prompt_emb = torch.cat([prompt_emb, color_tokens], dim=1)
            if text_ids is not None:
                extra_ids = torch.zeros(
                    (text_ids.shape[0], color_tokens.shape[1], text_ids.shape[2]),
                    device=text_ids.device,
                    dtype=text_ids.dtype,
                )
                text_ids = torch.cat([text_ids, extra_ids], dim=1)
            if pooled_prompt_emb is not None:
                dp = delta_pooled.to(device=pooled_prompt_emb.device, dtype=pooled_prompt_emb.dtype)
                if dp.shape[0] != pooled_prompt_emb.shape[0]:
                    dp = dp.expand(pooled_prompt_emb.shape[0], -1)
                pooled_prompt_emb = pooled_prompt_emb + dp

        # Exp 4：隐式 Color Token 序列拼接（严格不修改 pooled_prompt_emb，无 Fourier）
        implicit_adapter = getattr(dit, "part_edit_implicit_color_token", None)
        if implicit_adapter is not None and implicit_color_vec is not None and prompt_emb is not None:
            color_tokens = implicit_adapter(implicit_color_vec)
            color_tokens = color_tokens.to(device=prompt_emb.device, dtype=prompt_emb.dtype)
            if color_tokens.shape[0] != prompt_emb.shape[0]:
                color_tokens = color_tokens.expand(prompt_emb.shape[0], -1, -1)
            prompt_emb = torch.cat([prompt_emb, color_tokens], dim=1)
            if text_ids is not None:
                extra_ids = torch.zeros(
                    (text_ids.shape[0], color_tokens.shape[1], text_ids.shape[2]),
                    device=text_ids.device,
                    dtype=text_ids.dtype,
                )
                text_ids = torch.cat([text_ids, extra_ids], dim=1)

        # 模块 2 / Exp 6：拼接 16 通道潜变量至 fill_condition (80 -> 96 通道)
        import baseline_modules as _bm
        if isinstance(dit.x_embedder, _bm.SwatchXEmbedder) and fill_condition is not None:
            if swatch_latents is None:
                swatch_latents = torch.zeros(
                    (fill_condition.shape[0], 16, fill_condition.shape[2], fill_condition.shape[3]),
                    device=fill_condition.device,
                    dtype=fill_condition.dtype,
                )
            else:
                swatch_latents = swatch_latents.to(device=fill_condition.device, dtype=fill_condition.dtype)
            fill_condition = torch.cat([fill_condition, swatch_latents], dim=1)
            if fill_condition.shape[1] != 96:
                raise RuntimeError(f"Expected 96-channel fill_condition for SwatchXEmbedder, got {fill_condition.shape[1]}")
        elif isinstance(dit.x_embedder, ExpandedXEmbedder) and fill_condition is not None:
            if shading_latents is None:
                shading_latents = torch.zeros(
                    (fill_condition.shape[0], 16, fill_condition.shape[2], fill_condition.shape[3]),
                    device=fill_condition.device,
                    dtype=fill_condition.dtype,
                )
            else:
                shading_latents = shading_latents.to(device=fill_condition.device, dtype=fill_condition.dtype)
            fill_condition = torch.cat([fill_condition, shading_latents], dim=1)

        # Exp 5：轻量 2 层并行 Color ControlNet（通过 DiffSynth 原生 controlnet 钩子注入前 2 个 Joint Block）
        color_controlnet = getattr(dit, "part_edit_color_controlnet", None)
        if color_controlnet is not None and ctrl_color_latents is not None and fill_condition is not None and controlnet is None:
            noisy_latents = kwargs.get("latents")
            timestep = kwargs.get("timestep")
            if noisy_latents is not None and timestep is not None:
                res_stack = color_controlnet(
                    dit,
                    noisy_latents=noisy_latents,
                    fill_condition=fill_condition,
                    ctrl_color_latents=ctrl_color_latents,
                    timestep=timestep,
                    prompt_emb=prompt_emb,
                    pooled_prompt_emb=pooled_prompt_emb,
                    guidance=kwargs.get("guidance"),
                    text_ids=text_ids,
                    image_ids=kwargs.get("image_ids"),
                    use_gradient_checkpointing=bool(kwargs.get("use_gradient_checkpointing", False)),
                    use_gradient_checkpointing_offload=bool(kwargs.get("use_gradient_checkpointing_offload", False)),
                )
                controlnet = _bm._PrecomputedControlNet(res_stack)
                controlnet_conditionings = [ctrl_color_latents]

        # 模块 SCA：根据 fill_condition 中的粗掩码或显式 mask 计算 Token 覆盖率并注入 x_embedder 残差
        spatial_x_embedder = dit.x_embedder if isinstance(dit.x_embedder, SpatialColorXEmbedder) else None
        active_token_mask = None
        if spatial_x_embedder is not None and spatial_color_vec is not None:
            patchify_fn = getattr(dit, "patchify", None)
            if spatial_color_mask is not None:
                active_token_mask = pool_coarse_mask_to_tokens(spatial_color_mask, patchify_fn=patchify_fn)
            elif fill_condition is not None and fill_condition.shape[1] >= 80:
                active_token_mask = pool_coarse_mask_to_tokens(fill_condition, patchify_fn=patchify_fn)

        try:
            if spatial_x_embedder is not None:
                if active_token_mask is not None and spatial_color_vec is not None:
                    s_tok = spatial_shading_tokens if spatial_x_embedder.in_dim == 4 else None
                    spatial_x_embedder.set_active_cond(spatial_color_vec, active_token_mask, shading_tokens=s_tok)
                else:
                    spatial_x_embedder.clear_active_cond()

            call_kwargs = dict(kwargs)
            if controlnet is not None:
                call_kwargs["controlnet"] = controlnet
            if controlnet_conditionings is not None:
                call_kwargs["controlnet_conditionings"] = controlnet_conditionings

            return orig_model_fn(
                dit,
                *args,
                fill_condition=fill_condition,
                prompt_emb=prompt_emb,
                pooled_prompt_emb=pooled_prompt_emb,
                text_ids=text_ids,
                **call_kwargs,
            )
        finally:
            if spatial_x_embedder is not None:
                spatial_x_embedder.clear_active_cond()

    return _wrapped_model_fn


def PartEditFlowMatchSFTLoss(pipe, **inputs):
    """模块 3：支持三区域边界权重图 (loss_weight_map) 的 FlowMatchSFTLoss。"""
    if "lora" in inputs:
        pipe.clear_lora(verbose=0)
        pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    per_elem = F.mse_loss(noise_pred.float(), training_target.float(), reduction="none")
    loss_weight_map = inputs.get("loss_weight_map", None)
    if loss_weight_map is not None:
        w = loss_weight_map.to(device=per_elem.device, dtype=per_elem.dtype)
        loss = (per_elem * w).mean()
    else:
        loss = per_elem.mean()

    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


# ---------------------------------------------------------------------------
# 统一挂载 & 权重加载接口（训练和推理共用）
# ---------------------------------------------------------------------------

def attach_modules_to_pipe(
    pipe,
    *,
    use_color_cond: bool = False,
    use_implicit_color_token: bool = False,
    use_spatial_color_cond: bool = False,
    use_spatial_color_v2: bool = False,
    use_shading_cond: bool = False,
    use_swatch_cond: bool = False,
    use_color_controlnet: bool = False,
    use_boundary_loss: bool = False,
    color_num_tokens: int = 4,
    color_num_freqs: int = 10,
    implicit_color_num_tokens: int = 4,
    implicit_color_hidden_dim: int = 256,
    controlnet_num_blocks: int = 2,
    w_gt_base: float = 5.0,
    w_gt_max: float = 8.0,
    w_ring: float = 4.0,
    w_bg: float = 1.0,
    add_preprocess_units: bool = True,
    trainable: bool = True,
    strict_spatial_hex: bool = True,
) -> Dict[str, Any]:
    """按开关将改进模块挂载到 FluxImagePipeline（同时支持训练与推理）。"""
    import baseline_modules as _bm

    if use_spatial_color_cond and use_spatial_color_v2:
        raise ValueError("use_spatial_color_cond (V1) and use_spatial_color_v2 (V2) are mutually exclusive.")
    if (use_spatial_color_cond or use_spatial_color_v2) and (
        use_color_cond or use_implicit_color_token or use_shading_cond or use_swatch_cond or use_color_controlnet or use_boundary_loss
    ):
        raise ValueError("SCA (V1/V2) cannot be combined with other color/shading/swatch/controlnet/boundary modules.")
    if use_color_cond and use_implicit_color_token:
        raise ValueError("use_color_cond and use_implicit_color_token are mutually exclusive.")
    if use_shading_cond and use_swatch_cond:
        raise ValueError("use_shading_cond and use_swatch_cond are mutually exclusive.")

    info: Dict[str, Any] = {
        "use_color_cond": use_color_cond,
        "use_implicit_color_token": use_implicit_color_token,
        "use_spatial_color_cond": use_spatial_color_cond,
        "use_spatial_color_v2": use_spatial_color_v2,
        "use_shading_cond": use_shading_cond,
        "use_swatch_cond": use_swatch_cond,
        "use_color_controlnet": use_color_controlnet,
        "use_boundary_loss": use_boundary_loss,
    }

    has_dit = getattr(pipe, "dit", None) is not None
    need_wrap = (
        use_color_cond
        or use_implicit_color_token
        or use_spatial_color_cond
        or use_spatial_color_v2
        or use_shading_cond
        or use_swatch_cond
        or use_color_controlnet
    )

    if need_wrap and has_dit:
        if not getattr(pipe, "_part_edit_model_fn_wrapped", False):
            pipe.model_fn = wrap_flux_model_fn(pipe.model_fn)
            pipe._part_edit_model_fn_wrapped = True

    if use_color_cond:
        if has_dit and not hasattr(pipe.dit, "part_edit_color_adapter"):
            adapter = PartEditColorAdapter(num_tokens=color_num_tokens, num_freqs=color_num_freqs)
            adapter.to(device=pipe.device, dtype=pipe.torch_dtype)
            adapter.requires_grad_(trainable)
            pipe.dit.part_edit_color_adapter = adapter
        if add_preprocess_units:
            pipe.units.append(PartEditColorUnit())

    if use_implicit_color_token:
        if has_dit and not hasattr(pipe.dit, "part_edit_implicit_color_token"):
            adapter = _bm.ImplicitColorTokenAdapter(
                num_tokens=implicit_color_num_tokens,
                hidden_dim=implicit_color_hidden_dim,
            )
            adapter.to(device=pipe.device, dtype=pipe.torch_dtype)
            adapter.requires_grad_(trainable)
            pipe.dit.part_edit_implicit_color_token = adapter
        if add_preprocess_units:
            pipe.units.append(_bm.PartEditImplicitColorUnit(hex_to_lab_vec, strict=strict_spatial_hex))

    if use_spatial_color_cond or use_spatial_color_v2:
        sca_in_dim = 4 if use_spatial_color_v2 else 3
        if has_dit:
            if isinstance(pipe.dit.x_embedder, SpatialColorXEmbedder):
                if pipe.dit.x_embedder.in_dim != sca_in_dim:
                    raise ValueError(
                        f"Existing SpatialColorXEmbedder has in_dim={pipe.dit.x_embedder.in_dim}, requested {sca_in_dim}."
                    )
            else:
                out_dim = getattr(pipe.dit.x_embedder, "out_features", 3072)
                spatial_x = SpatialColorXEmbedder(pipe.dit.x_embedder, hidden_dim=out_dim, in_dim=sca_in_dim)
                spatial_x.base_embedder.requires_grad_(False)
                spatial_x.color_mlp.to(device=pipe.device, dtype=pipe.torch_dtype)
                spatial_x.color_mlp.requires_grad_(trainable)
                pipe.dit.x_embedder = spatial_x
        if add_preprocess_units:
            pipe.units.append(PartEditSpatialColorUnit(strict=strict_spatial_hex))
            if use_spatial_color_v2:
                pipe.units.append(PartEditSpatialShadingUnit())

    if use_shading_cond:
        if has_dit and not isinstance(pipe.dit.x_embedder, ExpandedXEmbedder):
            out_dim = getattr(pipe.dit.x_embedder, "out_features", 3072)
            expanded = ExpandedXEmbedder(pipe.dit.x_embedder, extra_in_dim=64, out_dim=out_dim)
            expanded.base_embedder.requires_grad_(False)
            expanded.extra_proj.to(device=pipe.device, dtype=pipe.torch_dtype)
            expanded.extra_proj.requires_grad_(trainable)
            pipe.dit.x_embedder = expanded
        if add_preprocess_units:
            pipe.units.append(PartEditShadingUnit())

    if use_swatch_cond:
        if has_dit and not isinstance(pipe.dit.x_embedder, _bm.SwatchXEmbedder):
            out_dim = getattr(pipe.dit.x_embedder, "out_features", 3072)
            swatch_x = _bm.SwatchXEmbedder(pipe.dit.x_embedder, extra_in_dim=64, out_dim=out_dim)
            swatch_x.base_embedder.requires_grad_(False)
            swatch_x.swatch_proj.to(device=pipe.device, dtype=pipe.torch_dtype)
            swatch_x.swatch_proj.requires_grad_(trainable)
            pipe.dit.x_embedder = swatch_x
        if add_preprocess_units:
            pipe.units.append(_bm.PartEditSwatchUnit(strict=strict_spatial_hex))

    if use_color_controlnet:
        if has_dit and not hasattr(pipe.dit, "part_edit_color_controlnet"):
            out_dim = getattr(pipe.dit.x_embedder, "out_features", 3072)
            ctrl = _bm.FluxColorControlNet(
                pipe.dit,
                num_blocks=controlnet_num_blocks,
                out_dim=out_dim,
                dtype=pipe.torch_dtype,
            )
            ctrl.to(device=pipe.device, dtype=pipe.torch_dtype)
            ctrl.requires_grad_(trainable)
            pipe.dit.part_edit_color_controlnet = ctrl
        if add_preprocess_units:
            pipe.units.append(_bm.PartEditControlNetColorUnit(strict=strict_spatial_hex))

    if use_boundary_loss and add_preprocess_units:
        pipe.units.append(
            PartEditBoundaryWeightUnit(
                w_gt_base=w_gt_base, w_gt_max=w_gt_max, w_ring=w_ring, w_bg=w_bg
            )
        )

    return info


def inspect_checkpoint_modules(ckpt_path: str) -> Dict[str, Any]:
    """自动检测 safetensors 权重中是否包含颜色色卡、SCA V1/V2、隐式 Token、色卡通道或 ControlNet 模块。"""
    from safetensors import safe_open

    has_color = False
    has_implicit_color_token = False
    has_spatial_color_v1 = False
    has_spatial_color_v2 = False
    has_shading = False
    has_swatch = False
    has_color_controlnet = False
    color_num_tokens = 4
    color_num_freqs = 10
    implicit_color_num_tokens = 4
    implicit_color_hidden_dim = 256
    controlnet_block_ids = set()

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for k in keys:
            if "part_edit_color_adapter." in k:
                has_color = True
                if k.endswith("part_edit_color_adapter.token_proj.weight"):
                    shape = f.get_slice(k).get_shape()
                    color_num_tokens = max(1, int(shape[0]) // 4096)
                elif k.endswith("part_edit_color_adapter.backbone.0.weight"):
                    shape = f.get_slice(k).get_shape()
                    color_num_freqs = max(1, (int(shape[1]) // 6 - 1) // 2)
            if "part_edit_implicit_color_token." in k:
                has_implicit_color_token = True
                if k.endswith("part_edit_implicit_color_token.mlp.0.weight"):
                    shape = f.get_slice(k).get_shape()
                    implicit_color_hidden_dim = int(shape[0])
                elif k.endswith("part_edit_implicit_color_token.mlp.2.weight"):
                    shape = f.get_slice(k).get_shape()
                    implicit_color_num_tokens = max(1, int(shape[0]) // 4096)
            if "x_embedder.color_mlp." in k:
                if k.endswith("x_embedder.color_mlp.0.weight"):
                    shape = f.get_slice(k).get_shape()
                    if int(shape[1]) == 4:
                        has_spatial_color_v2 = True
                    else:
                        has_spatial_color_v1 = True
                elif not (has_spatial_color_v1 or has_spatial_color_v2):
                    has_spatial_color_v1 = True
            if "x_embedder.extra_proj.weight" in k:
                has_shading = True
            if "x_embedder.swatch_proj.weight" in k:
                has_swatch = True
            if "part_edit_color_controlnet." in k:
                has_color_controlnet = True
                m_zc = re.search(r"part_edit_color_controlnet\.zero_convs\.(\d+)\.", k)
                if m_zc:
                    controlnet_block_ids.add(int(m_zc.group(1)))

    if has_spatial_color_v2:
        has_spatial_color_v1 = False

    return {
        "has_color_cond": has_color,
        "has_implicit_color_token": has_implicit_color_token,
        "has_spatial_color_cond": has_spatial_color_v1,
        "has_spatial_color_v2": has_spatial_color_v2,
        "spatial_color_version": "v2" if has_spatial_color_v2 else ("v1" if has_spatial_color_v1 else None),
        "has_shading_cond": has_shading,
        "has_swatch_cond": has_swatch,
        "has_color_controlnet": has_color_controlnet,
        "color_num_tokens": color_num_tokens,
        "color_num_freqs": color_num_freqs,
        "implicit_color_num_tokens": implicit_color_num_tokens,
        "implicit_color_hidden_dim": implicit_color_hidden_dim,
        "controlnet_num_blocks": max(1, len(controlnet_block_ids)) if has_color_controlnet else 2,
    }


def _is_extra_module_key(clean_k: str) -> bool:
    return (
        clean_k.startswith("part_edit_color_adapter.")
        or clean_k.startswith("part_edit_implicit_color_token.")
        or clean_k.startswith("x_embedder.extra_proj.")
        or clean_k.startswith("x_embedder.swatch_proj.")
        or clean_k.startswith("x_embedder.color_mlp.")
        or clean_k.startswith("part_edit_color_controlnet.")
    )


def load_part_edit_checkpoint(pipe, ckpt_path: str, alpha: float = 1.0) -> Dict[str, Any]:
    """推理/续训加载器：分离加载 LoRA 权重与新增模块权重（color_adapter / color_mlp / extra_proj）。"""
    from safetensors.torch import load_file

    raw_sd = load_file(ckpt_path, device="cpu")
    lora_sd: Dict[str, torch.Tensor] = {}
    extra_sd: Dict[str, torch.Tensor] = {}

    for k, v in raw_sd.items():
        clean_k = k[len("pipe.dit."):] if k.startswith("pipe.dit.") else k
        if _is_extra_module_key(clean_k):
            extra_sd[clean_k] = v
        else:
            lora_sd[k] = v

    if lora_sd:
        pipe.load_lora(pipe.dit, state_dict=lora_sd, alpha=alpha)

    loaded_extra = []
    if extra_sd:
        missing, unexpected = pipe.dit.load_state_dict(extra_sd, strict=False)
        loaded_extra = sorted(extra_sd.keys())
        if unexpected:
            raise RuntimeError(f"Unexpected PartEdit module keys in {ckpt_path}: {unexpected}")

    return {"lora_keys": len(lora_sd), "extra_keys": loaded_extra}


def load_extra_module_weights(pipe, ckpt_path: str) -> list[str]:
    """仅从 checkpoint 中恢复新增模块权重（供 train.py --resume_from_checkpoint 使用）。"""
    from safetensors.torch import load_file

    raw_sd = load_file(ckpt_path, device="cpu")
    extra_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        clean_k = k[len("pipe.dit."):] if k.startswith("pipe.dit.") else k
        if _is_extra_module_key(clean_k):
            extra_sd[clean_k] = v
    if extra_sd and getattr(pipe, "dit", None) is not None:
        pipe.dit.load_state_dict(extra_sd, strict=False)
    return sorted(extra_sd.keys())
