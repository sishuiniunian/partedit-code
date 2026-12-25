"""Active nn.Module adapters, DiffSynth PipelineUnits, model_fn wrapper, and text-LoRA helpers."""
from __future__ import annotations

from functools import wraps
import hashlib, json, os, random, re, shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffsynth.diffusion.base_pipeline import PipelineUnit

HEX_RE = re.compile(r"#([0-9a-fA-F]{6})(?![0-9a-fA-F])")
TAGGED_HEX_RE = re.compile(r"<\s*color\s*>\s*#([0-9a-fA-F]{6})\s*<\s*/\s*color\s*>", re.IGNORECASE)
EXTRA_KEY_PREFIXES = ("part_edit_implicit_color_token.", "x_embedder.swatch_proj.", "x_embedder.color_mlp.", "part_edit_color_controlnet.")


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _lab_f(t: np.ndarray) -> np.ndarray:
    d = 6.0 / 29.0
    return np.where(t > d ** 3, np.cbrt(np.maximum(t, 0.0)), t / (3.0 * d ** 2) + 4.0 / 29.0)


def parse_hex_rgb(prompt: str, strict: bool = True) -> Optional[Tuple[int, int, int]]:
    m = HEX_RE.search(prompt or "")
    if not m:
        if strict:
            raise ValueError(f"Missing or invalid #RRGGBB in prompt: {prompt!r}")
        return None
    h = m.group(1)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def hex_to_rgb_vec(prompt: str, strict: bool = True) -> Optional[torch.Tensor]:
    rgb_i = parse_hex_rgb(prompt, strict=strict)
    if rgb_i is None:
        return None
    return torch.tensor([[rgb_i[0] / 255.0, rgb_i[1] / 255.0, rgb_i[2] / 255.0]], dtype=torch.float32)


def hex_to_lab_vec(prompt: str, strict: bool = True) -> Optional[torch.Tensor]:
    rgb_i = parse_hex_rgb(prompt, strict=strict)
    if rgb_i is None:
        return None
    lin = _srgb_to_linear(np.array([v / 255.0 for v in rgb_i], dtype=np.float64))
    x = 0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]
    y = 0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]
    z = 0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]
    fx, fy, fz = _lab_f(x / 0.95047), _lab_f(y), _lab_f(z / 1.08883)
    L, a, b_ch = 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)
    return torch.tensor([[float(np.clip(L / 100.0, 0.0, 1.0)), float(np.clip(a / 128.0, -1.0, 1.0)), float(np.clip(b_ch / 128.0, -1.0, 1.0))]], dtype=torch.float32)


_SRGB_LUT_F32: Optional[torch.Tensor] = None


def _srgb_lut_f32() -> torch.Tensor:
    global _SRGB_LUT_F32
    if _SRGB_LUT_F32 is None:
        c = torch.arange(256, dtype=torch.float64) / 255.0
        _SRGB_LUT_F32 = torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4)).float()
    return _SRGB_LUT_F32


def extract_spatial_shading_tokens(source_image: Image.Image, coarse_mask: Image.Image, width: int, height: int, eps: float = 1e-6) -> torch.Tensor:
    if width <= 0 or height <= 0 or width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"Expected positive multiples of 16, got ({width}, {height})")
    src = source_image.convert("RGB")
    src = src.resize((width, height), resample=Image.LANCZOS) if src.size != (width, height) else src
    msk = coarse_mask.convert("L")
    msk = msk.resize((width, height), resample=Image.LANCZOS) if msk.size != (width, height) else msk
    lin = _srgb_lut_f32()[torch.from_numpy(np.asarray(src, dtype=np.uint8).copy()).long()]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    d = 6.0 / 29.0
    f_y = torch.where(y > d ** 3, torch.pow(y.clamp_min(1e-12), 1.0 / 3.0), y / (3.0 * d ** 2) + 4.0 / 29.0)
    L_src = (116.0 * f_y - 16.0).float()
    mask_bin = torch.from_numpy(((np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5).copy())
    L_base = float(np.median(L_src[mask_bin].numpy())) if bool(mask_bin.any()) else 50.0
    S_t = ((L_src - L_base) / 100.0)[None, None]
    M_t = mask_bin.float()[None, None]
    num = (S_t * M_t).view(1, 1, height // 16, 16, width // 16, 16).mean(dim=(3, 5))
    den = M_t.view(1, 1, height // 16, 16, width // 16, 16).mean(dim=(3, 5))
    return torch.where(den > 0.0, num / (den + eps), torch.zeros_like(num)).flatten(2).transpose(1, 2).contiguous()


def pool_coarse_mask_to_tokens(mask_or_fill: torch.Tensor, patchify_fn=None) -> torch.Tensor:
    if mask_or_fill.ndim != 4:
        raise ValueError(f"Expected 4D tensor, got {tuple(mask_or_fill.shape)}")
    ch = mask_or_fill.shape[1]
    mask_lat = mask_or_fill[:, 16:80].float().mean(1, keepdim=True) if ch >= 80 else (mask_or_fill.float().mean(1, keepdim=True) if ch == 64 else mask_or_fill.float())
    if patchify_fn is not None:
        return patchify_fn(mask_lat).mean(dim=-1, keepdim=True)
    return F.avg_pool2d(mask_lat, 2, 2).flatten(2).transpose(1, 2)


class SpatialColorXEmbedder(nn.Module):
    def __init__(self, base_embedder: nn.Module, hidden_dim: Optional[int] = None, in_dim: int = 3):
        super().__init__()
        if in_dim not in (3, 4):
            raise ValueError(f"in_dim must be 3 or 4, got {in_dim}")
        self.base_embedder = base_embedder
        self.hidden_dim, self.in_dim = int(hidden_dim or getattr(base_embedder, "out_features", 3072)), int(in_dim)
        self.color_mlp = nn.Sequential(nn.Linear(self.in_dim, 128), nn.SiLU(), nn.Linear(128, self.hidden_dim))
        nn.init.zeros_(self.color_mlp[-1].weight); nn.init.zeros_(self.color_mlp[-1].bias)
        self._active_color_vec = self._active_token_mask = self._active_shading_tokens = None

    def set_active_cond(self, color_vec, token_mask, shading_tokens=None) -> None:
        self._active_color_vec, self._active_token_mask, self._active_shading_tokens = color_vec, token_mask, shading_tokens

    def clear_active_cond(self) -> None:
        self._active_color_vec = self._active_token_mask = self._active_shading_tokens = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_embedder(x)
        if self._active_color_vec is None or self._active_token_mask is None:
            return out
        w, (B, N, _) = self.color_mlp[0].weight, out.shape
        m = self._active_token_mask.to(device=out.device, dtype=out.dtype)
        m = m.expand(B, -1, -1) if m.shape[0] == 1 and B > 1 else m
        c = self._active_color_vec.to(device=w.device, dtype=w.dtype)
        c = c.expand(B, -1) if c.shape[0] == 1 and B > 1 else c
        if self.in_dim == 3:
            return out + m * self.color_mlp(c).to(device=out.device, dtype=out.dtype).unsqueeze(1)
        if self._active_shading_tokens is None:
            raise ValueError("SCA-V2 requires active spatial_shading_tokens")
        s = self._active_shading_tokens.to(device=w.device, dtype=w.dtype)
        s = s.expand(B, -1, -1) if s.shape[0] == 1 and B > 1 else s
        return out + m * self.color_mlp(torch.cat([c.unsqueeze(1).expand(B, N, 3), s], dim=-1)).to(device=out.device, dtype=out.dtype)


class PartEditSpatialColorUnit(PipelineUnit):
    def __init__(self, strict: bool = True):
        super().__init__(take_over=True); self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if isinstance(inputs_posi, dict) and "spatial_color_vec" not in inputs_posi:
            lab = hex_to_lab_vec(inputs_posi.get("prompt", ""), strict=self.strict)
            if lab is not None:
                inputs_posi["spatial_color_vec"] = lab
        return inputs_shared, inputs_posi, inputs_nega


class PartEditSpatialShadingUnit(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("spatial_shading_tokens") is None and inputs_shared.get("flux_fill_image") is not None and inputs_shared.get("flux_fill_mask") is not None:
            src, msk = inputs_shared["flux_fill_image"], inputs_shared["flux_fill_mask"]
            inputs_shared["spatial_shading_tokens"] = extract_spatial_shading_tokens(src, msk, int(inputs_shared.get("width") or src.size[0]), int(inputs_shared.get("height") or src.size[1]))
        return inputs_shared, inputs_posi, inputs_nega


class ImplicitColorTokenAdapter(nn.Module):
    def __init__(self, num_tokens: int = 4, hidden_dim: int = 256, out_dim: int = 4096, arch: str = "mlp"):
        super().__init__()
        self.num_tokens, self.hidden_dim, self.out_dim = int(num_tokens), int(hidden_dim), int(out_dim)
        self.arch = str(arch).lower()
        if self.arch == "mlp":
            self.mlp = nn.Sequential(nn.Linear(3, self.hidden_dim), nn.SiLU(), nn.Linear(self.hidden_dim, self.num_tokens * self.out_dim))
        elif self.arch == "linear":
            self.mlp = nn.Sequential(nn.Linear(3, self.num_tokens * self.out_dim))
        elif self.arch == "mlp_linear":
            self.mlp = nn.Sequential(nn.Linear(3, self.hidden_dim), nn.Linear(self.hidden_dim, self.num_tokens * self.out_dim))
        else:
            raise ValueError(f"Unknown ImplicitColorTokenAdapter arch={arch!r}")
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, lab_vec: torch.Tensor) -> torch.Tensor:
        w = self.mlp[0].weight
        x = lab_vec.to(device=w.device, dtype=w.dtype)
        return self.mlp(x).view(x.shape[0], self.num_tokens, self.out_dim)


class PartEditImplicitColorUnit(PipelineUnit):
    def __init__(self, strict: bool = True, color_space: str = "lab"):
        super().__init__(take_over=True)
        self.strict = strict
        self.color_space = str(color_space).lower()
        if self.color_space not in ("lab", "rgb"):
            raise ValueError(f"Unknown color_space={color_space!r}; expected 'lab' or 'rgb'")

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if isinstance(inputs_posi, dict) and "implicit_color_vec" not in inputs_posi:
            fn = hex_to_lab_vec if self.color_space == "lab" else hex_to_rgb_vec
            vec = fn(inputs_posi.get("prompt", ""), strict=self.strict)
            if vec is not None:
                inputs_posi["implicit_color_vec"] = vec
        return inputs_shared, inputs_posi, inputs_nega


def build_swatch_image(prompt: str, width: int, height: int, strict: bool = True) -> Image.Image:
    return Image.new("RGB", (int(width), int(height)), parse_hex_rgb(prompt, strict=strict) or (128, 128, 128))


class SwatchXEmbedder(nn.Module):
    def __init__(self, base_embedder: nn.Module, extra_in_dim: int = 64, out_dim: int = 3072):
        super().__init__()
        self.base_embedder, self.extra_in_dim = base_embedder, int(extra_in_dim)
        self.swatch_proj = nn.Linear(self.extra_in_dim, int(out_dim), bias=False)
        nn.init.zeros_(self.swatch_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_embedder(x[..., : -self.extra_in_dim])
        extra = self.swatch_proj(x[..., -self.extra_in_dim :].to(device=self.swatch_proj.weight.device, dtype=self.swatch_proj.weight.dtype))
        return out + extra.to(dtype=out.dtype)


class PartEditSwatchUnit(PipelineUnit):
    def __init__(self, strict: bool = True):
        super().__init__(take_over=True); self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("swatch_latents") is not None:
            return inputs_shared, inputs_posi, inputs_nega
        h, w = inputs_shared.get("height"), inputs_shared.get("width")
        if (not h or not w) and inputs_shared.get("flux_fill_image") is not None:
            w, h = inputs_shared["flux_fill_image"].size
        if h and w:
            pipe.load_models_to_device(("vae_encoder",))
            t = pipe.preprocess_image(build_swatch_image(inputs_posi.get("prompt", "") if isinstance(inputs_posi, dict) else "", int(w), int(h), self.strict)).to(pipe.device, pipe.torch_dtype)
            with torch.no_grad():
                inputs_shared["swatch_latents"] = pipe.vae_encoder(t, tiled=bool(inputs_shared.get("tiled", False)), tile_size=int(inputs_shared.get("tile_size", 128)), tile_stride=int(inputs_shared.get("tile_stride", 64)))
        return inputs_shared, inputs_posi, inputs_nega


def build_masked_color_image(prompt: str, coarse_mask: Image.Image, width: int, height: int, strict: bool = True) -> Image.Image:
    rgb = parse_hex_rgb(prompt, strict=strict) or (0, 0, 0)
    msk = coarse_mask.convert("L")
    msk = msk.resize((int(width), int(height)), resample=Image.LANCZOS) if msk.size != (int(width), int(height)) else msk
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    canvas[(np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5] = np.asarray(rgb, dtype=np.uint8)
    return Image.fromarray(canvas, mode="RGB")


class PartEditControlNetColorUnit(PipelineUnit):
    def __init__(self, strict: bool = True):
        super().__init__(take_over=True); self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("ctrl_color_latents") is not None or inputs_shared.get("flux_fill_mask") is None:
            return inputs_shared, inputs_posi, inputs_nega
        msk = inputs_shared["flux_fill_mask"]
        h, w = inputs_shared.get("height"), inputs_shared.get("width")
        if not h or not w:
            w, h = inputs_shared["flux_fill_image"].size if inputs_shared.get("flux_fill_image") else msk.size
        pipe.load_models_to_device(("vae_encoder",))
        t = pipe.preprocess_image(build_masked_color_image(inputs_posi.get("prompt", "") if isinstance(inputs_posi, dict) else "", msk, int(w), int(h), self.strict)).to(pipe.device, pipe.torch_dtype)
        with torch.no_grad():
            inputs_shared["ctrl_color_latents"] = pipe.vae_encoder(t, tiled=bool(inputs_shared.get("tiled", False)), tile_size=int(inputs_shared.get("tile_size", 128)), tile_stride=int(inputs_shared.get("tile_stride", 64)))
        return inputs_shared, inputs_posi, inputs_nega


class _PrecomputedControlNet:
    def __init__(self, res_stack: List[Any]):
        self.res_stack = res_stack

    def __call__(self, controlnet_conditionings, **kwargs):
        return self.res_stack, None


def _extract_clean_block_state_dict(src_block: nn.Module, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    clean: Dict[str, torch.Tensor] = {}
    for mod_name, mod in src_block.named_modules():
        if mod_name and hasattr(mod, "base_layer") and isinstance(mod.base_layer, nn.Module):
            for k in ("weight", "bias"):
                v = getattr(mod.base_layer, k, None)
                if v is not None:
                    clean[f"{mod_name}.{k}"] = v.detach().to("cpu", dtype).clone()
    for name, p in src_block.named_parameters():
        if ".lora_" not in name and ".base_layer." not in name:
            clean.setdefault(name.replace(".module.", "."), p.detach().to("cpu", dtype).clone())
    return clean


class FluxColorControlNet(nn.Module):
    def __init__(self, base_dit: nn.Module, num_blocks: int = 2, out_dim: int = 3072, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from diffsynth.models.flux_dit import FluxJointTransformerBlock
        self.num_blocks, self.out_dim = int(num_blocks), int(out_dim)
        num_heads = int(getattr(getattr(base_dit.blocks[0], "attn", None), "num_heads", 24))
        self.control_x_embedder = nn.Linear(384, self.out_dim)
        self.blocks = nn.ModuleList()
        for idx in range(self.num_blocks):
            blk = FluxJointTransformerBlock(self.out_dim, num_heads)
            miss, unexp = blk.load_state_dict(_extract_clean_block_state_dict(base_dit.blocks[idx], dtype), strict=False)
            if miss or unexp:
                raise RuntimeError(f"ControlNet block {idx} mismatch: missing={miss}, unexpected={unexp}")
            self.blocks.append(blk)
        self.zero_convs = nn.ModuleList([nn.Linear(self.out_dim, self.out_dim) for _ in range(self.num_blocks)])
        for zc in self.zero_convs:
            nn.init.zeros_(zc.weight); nn.init.zeros_(zc.bias)

    def forward(self, dit, noisy_latents, fill_condition, ctrl_color_latents, timestep, prompt_emb, pooled_prompt_emb,
                guidance=None, text_ids=None, image_ids=None, use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):
        from diffsynth.pipelines.flux_image import gradient_checkpoint_forward
        w_dev, w_dt = self.control_x_embedder.weight.device, self.control_x_embedder.weight.dtype
        ctrl_in = torch.cat([dit.patchify(noisy_latents), dit.patchify(ctrl_color_latents.to(noisy_latents.device, noisy_latents.dtype)), dit.patchify(fill_condition[:, 16:80])], dim=-1)
        with torch.no_grad():
            img_ids = dit.prepare_image_ids(noisy_latents) if image_ids is None else image_ids
            cond = dit.time_embedder(timestep, noisy_latents.dtype) + dit.pooled_text_embedder(pooled_prompt_emb)
            if dit.guidance_embedder is not None and guidance is not None:
                cond = cond + dit.guidance_embedder(guidance * 1000, noisy_latents.dtype)
            txt_h, rot = dit.context_embedder(prompt_emb), dit.pos_embedder(torch.cat((text_ids, img_ids), dim=1))
        h, txt_h, cond, rot = self.control_x_embedder(ctrl_in.to(w_dev, w_dt)), txt_h.to(w_dev, w_dt), cond.to(w_dev, w_dt), rot.to(w_dev)
        res_stack: List[Any] = []
        for blk, zc in zip(self.blocks, self.zero_convs):
            h, txt_h = gradient_checkpoint_forward(blk, use_gradient_checkpointing, use_gradient_checkpointing_offload, h, txt_h, cond, rot, None)
            res_stack.append(zc(h).to(noisy_latents.device, noisy_latents.dtype))
        return res_stack + [0] * max(0, len(dit.blocks) - len(res_stack))


def format_paint_anything_prompt(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Prompt must be non-empty: {prompt!r}")
    if TAGGED_HEX_RE.findall(prompt):
        return TAGGED_HEX_RE.sub(lambda m: f"<color> #{m.group(1).upper()} </color>", prompt)
    if len(HEX_RE.findall(prompt)) != 1:
        raise ValueError(f"Expected 1 #RRGGBB code: {prompt!r}")
    return HEX_RE.sub(lambda m: f"<color> #{m.group(1).upper()} </color>", prompt, count=1)


def sample_anchor_pair(rng: random.Random, min_rgb_dist: float = 30.0, max_attempts: int = 1024):
    tgt, thr_sq = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)), float(min_rgb_dist) ** 2
    for _ in range(max_attempts):
        src = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if sum((a - b) ** 2 for a, b in zip(src, tgt)) > thr_sq:
            return src, tgt
    raise RuntimeError(f"Failed to sample anchor pair with dist > {min_rgb_dist}")


class PaintAnythingFlowMatchSFTLoss:
    def __init__(self, anchor_sigma_min: float = 0.8, min_anchor_latent_diff: float = 0.1):
        self.anchor_sigma_min, self.min_anchor_latent_diff = float(anchor_sigma_min), float(min_anchor_latent_diff)

    def __call__(self, pipe, **inputs) -> torch.Tensor:
        sigmas = pipe.scheduler.sigmas
        high_ids = torch.nonzero(sigmas.float() >= self.anchor_sigma_min, as_tuple=False).squeeze(-1)
        if inputs.pop("_is_paint_anything_anchor", False):
            fc = inputs.get("fill_condition")
            if fc is not None and fc.shape[1] >= 16 and float((inputs["input_latents"].float() - fc[:, :16].float()).abs().mean()) <= self.min_anchor_latent_diff:
                raise RuntimeError("Anchor anti-shortcut violated")
            pick = int(torch.randint(0, high_ids.numel(), (1,)).item())
            tid = high_ids[pick : pick + 1]
        else:
            lo = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
            hi = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
            tid = torch.randint(lo, hi, (1,))
        ts = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)
        noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
        inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, ts)
        target = pipe.scheduler.training_target(inputs["input_latents"], noise, ts)
        pred = pipe.model_fn(**{n: getattr(pipe, n) for n in pipe.in_iteration_models}, **inputs, timestep=ts)
        return F.mse_loss(pred.float(), target.float()) * pipe.scheduler.training_weight(ts)


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(w)
        return F.linear(x, w.to(x.device, x.dtype), None if b is None else b.to(x.device, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        (w,) = ctx.saved_tensors
        return (F.linear(grad, w.to(grad.device, grad.dtype).t()) if ctx.needs_input_grad[0] else None), None, None


class CPUFrozenLinear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().cpu(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().cpu(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FrozenLinear.apply(x, self.weight, self.bias)


def _attach_text_adapter(model: nn.Module, targets: list[str], rank: int, device, blocks, gpu_resident_blocks: int = 0):
    from peft import LoraConfig, inject_adapter_in_model
    base_dtype = next(model.parameters()).dtype
    model.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=targets, lora_dropout=0.0, bias="none"), model)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=base_dtype)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if isinstance(getattr(m, "dropout", None), float):
            m.dropout = 0.0
    resident_ids = {id(m) for blk in list(blocks)[:max(0, int(gpu_resident_blocks))] for m in blk.modules()}
    for name, child in list(model.named_modules()):
        if isinstance(child, nn.Linear) and not child.weight.requires_grad and id(child) not in resident_ids:
            model.set_submodule(name, CPUFrozenLinear(child))
    frozen_ids = {id(p) for m in model.modules() if isinstance(m, CPUFrozenLinear) for p in m.parameters()}
    for p in model.parameters():
        if id(p) not in frozen_ids:
            p.data = p.data.to(device)
    for parent in model.modules():
        for bname, buf in parent.named_buffers(recurse=False):
            parent._buffers[bname] = buf.to(device)
    for blk in blocks:
        if not hasattr(blk, "_pe_orig_fwd"):
            orig = blk.forward
            @wraps(orig)
            def _fwd(*args, _orig=orig, **kwargs):
                return checkpoint(_orig, *args, use_reentrant=False, **kwargs) if torch.is_grad_enabled() else _orig(*args, **kwargs)
            blk._pe_orig_fwd, blk.forward = orig, _fwd


class OnlineTextLoRA(nn.Module):
    def __init__(self, clip, t5, tok1, tok2, rank: int = 16, device="cuda", gpu_resident_t5_blocks: int = 0):
        super().__init__()
        self.clip, self.t5, self.tokenizer_1, self.tokenizer_2 = clip, t5, tok1, tok2
        self.device, self.rank = torch.device(device), int(rank)
        _attach_text_adapter(clip, ["to_q", "to_k", "to_v", "to_out"], rank, device, clip.encoders)
        _attach_text_adapter(t5, ["q", "k", "v", "o"], rank, device, t5.encoder.block, gpu_resident_t5_blocks)

    def forward(self, prompt, sequence_length: int = 512):
        c_ids = self.tokenizer_1(prompt, return_tensors="pt", padding="max_length", max_length=77, truncation=True).input_ids.to(self.device)
        t_ids = self.tokenizer_2(prompt, return_tensors="pt", padding="max_length", max_length=sequence_length, truncation=True).input_ids.to(self.device)
        pooled, _ = self.clip(c_ids)
        prompt_emb = self.t5(t_ids)
        return {"prompt_emb": prompt_emb, "pooled_prompt_emb": pooled,
                "text_ids": torch.zeros(prompt_emb.shape[0], sequence_length, 3, device=self.device, dtype=prompt_emb.dtype)}


class OnlinePromptUnit(PipelineUnit):
    def __init__(self):
        super().__init__(seperate_cfg=True, input_params_posi={"prompt": "prompt", "positive": "positive"},
                         input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
                         input_params=("t5_sequence_length",), output_params=("prompt_emb", "pooled_prompt_emb", "text_ids"))

    def process(self, pipe, prompt, t5_sequence_length, positive):
        return pipe.text_lora(prompt, sequence_length=t5_sequence_length)


def load_online_text(model_root: Path, rank: int = 16, device="cuda", gpu_resident_t5_blocks: int = 0) -> OnlineTextLoRA:
    from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig
    base = Path(model_root) / "black-forest-labs/FLUX.1-dev"
    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cpu",
        model_configs=[ModelConfig(path=str(base / "text_encoder/model.safetensors")),
                       ModelConfig(path=[str(base / "text_encoder_2/model-00001-of-00002.safetensors"),
                                         str(base / "text_encoder_2/model-00002-of-00002.safetensors")])],
        tokenizer_1_config=ModelConfig(path=str(base / "tokenizer")), tokenizer_2_config=ModelConfig(path=str(base / "tokenizer_2")),
    )
    return OnlineTextLoRA(pipe.text_encoder_1, pipe.text_encoder_2, pipe.tokenizer_1, pipe.tokenizer_2, rank, device, gpu_resident_t5_blocks)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_text_bundle(model, path: Path, convert_lora_fn) -> None:
    from safetensors.torch import save_file
    path, tmp = Path(path), Path(path).with_name(f".{Path(path).name}.{os.getpid()}.tmp")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    groups: Dict[str, Dict[str, torch.Tensor]] = {"dit": {}, "clip": {}, "t5": {}}
    for name, p in model.named_parameters():
        if p.requires_grad:
            for k, pref in (("dit", "flux.pipe.dit."), ("clip", "text.clip."), ("t5", "text.t5.")):
                if name.startswith(pref):
                    groups[k][name.removeprefix(pref)] = p.detach().cpu().clone()
    groups["dit"] = convert_lora_fn(groups["dit"])
    manifest = {"schema_version": 1, "method": "text_lora", "text_rank": model.text.rank, "dit_rank": model.dit_rank, "text_precision": "bf16", "files": {}}
    for name, sd in groups.items():
        fn = f"{name}.safetensors"; save_file(sd, str(tmp / fn))
        manifest["files"][name] = {"path": fn, "sha256": _sha256(tmp / fn), "tensors": len(sd)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(path, ignore_errors=True); tmp.rename(path)


def inspect_text_bundle(path: Path) -> dict[str, Any]:
    path = Path(path)
    data = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if data.get("method") != "text_lora" or set(data.get("files", {})) != {"dit", "clip", "t5"}:
        raise ValueError(f"Invalid text_lora bundle: {path}")
    for name, spec in data["files"].items():
        if _sha256(path / spec["path"]) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch in text_lora bundle: {name}")
    return data


def load_text_weights(text: OnlineTextLoRA, path: Path) -> dict[str, Any]:
    from safetensors.torch import load_file
    data = inspect_text_bundle(path)
    for name in ("clip", "t5"):
        params = {n: p for n, p in getattr(text, name).named_parameters() if p.requires_grad}
        weights = load_file(str(Path(path) / data["files"][name]["path"]))
        if weights.keys() != params.keys():
            raise ValueError(f"{name} adapter key mismatch")
        with torch.no_grad():
            for k, v in weights.items():
                params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))
    return data


def wrap_flux_model_fn(orig_model_fn):
    def _wrapped(dit, *args, fill_condition=None, prompt_emb=None, pooled_prompt_emb=None, text_ids=None,
                 implicit_color_vec=None, spatial_color_vec=None, spatial_color_mask=None, spatial_shading_tokens=None,
                 swatch_latents=None, ctrl_color_latents=None, controlnet=None, controlnet_conditionings=None, **kwargs):
        imp = getattr(dit, "part_edit_implicit_color_token", None)
        if imp is not None and implicit_color_vec is not None and prompt_emb is not None:
            tok = imp(implicit_color_vec).to(prompt_emb.device, prompt_emb.dtype)
            tok = tok.expand(prompt_emb.shape[0], -1, -1) if tok.shape[0] != prompt_emb.shape[0] else tok
            prompt_emb = torch.cat([prompt_emb, tok], dim=1)
            if text_ids is not None:
                text_ids = torch.cat([text_ids, torch.zeros((text_ids.shape[0], tok.shape[1], text_ids.shape[2]), device=text_ids.device, dtype=text_ids.dtype)], dim=1)
        if isinstance(dit.x_embedder, SwatchXEmbedder) and fill_condition is not None:
            sw = (torch.zeros((fill_condition.shape[0], 16, fill_condition.shape[2], fill_condition.shape[3]), device=fill_condition.device, dtype=fill_condition.dtype)
                  if swatch_latents is None else swatch_latents.to(fill_condition.device, fill_condition.dtype))
            fill_condition = torch.cat([fill_condition, sw], dim=1)
        ctrl = getattr(dit, "part_edit_color_controlnet", None)
        if ctrl is not None and ctrl_color_latents is not None and fill_condition is not None and controlnet is None and kwargs.get("latents") is not None and kwargs.get("timestep") is not None:
            res_stack = ctrl(dit, kwargs["latents"], fill_condition, ctrl_color_latents, kwargs["timestep"], prompt_emb, pooled_prompt_emb,
                             kwargs.get("guidance"), text_ids, kwargs.get("image_ids"),
                             bool(kwargs.get("use_gradient_checkpointing", False)), bool(kwargs.get("use_gradient_checkpointing_offload", False)))
            controlnet, controlnet_conditionings = _PrecomputedControlNet(res_stack), [ctrl_color_latents]
        sca = dit.x_embedder if isinstance(dit.x_embedder, SpatialColorXEmbedder) else None
        t_mask = None
        if sca is not None and spatial_color_vec is not None:
            pfn = getattr(dit, "patchify", None)
            src_m = spatial_color_mask if spatial_color_mask is not None else (fill_condition if (fill_condition is not None and fill_condition.shape[1] >= 80) else None)
            if src_m is not None:
                t_mask = pool_coarse_mask_to_tokens(src_m, patchify_fn=pfn)
        try:
            if sca is not None:
                if t_mask is not None and spatial_color_vec is not None:
                    sca.set_active_cond(spatial_color_vec, t_mask, spatial_shading_tokens if sca.in_dim == 4 else None)
                else:
                    sca.clear_active_cond()
            ckw = dict(kwargs)
            if controlnet is not None:
                ckw.update(controlnet=controlnet, controlnet_conditionings=controlnet_conditionings)
            return orig_model_fn(dit, *args, fill_condition=fill_condition, prompt_emb=prompt_emb, pooled_prompt_emb=pooled_prompt_emb, text_ids=text_ids, **ckw)
        finally:
            if sca is not None:
                sca.clear_active_cond()
    return _wrapped


def load_part_edit_checkpoint(pipe, ckpt_path: str, alpha: float = 1.0) -> Dict[str, Any]:
    from safetensors.torch import load_file
    lora_sd, extra_sd = {}, {}
    for k, v in load_file(ckpt_path, device="cpu").items():
        ck = k.removeprefix("pipe.dit.")
        (extra_sd if ck.startswith(EXTRA_KEY_PREFIXES) else lora_sd)[ck if ck.startswith(EXTRA_KEY_PREFIXES) else k] = v
    if lora_sd:
        pipe.load_lora(pipe.dit, state_dict=lora_sd, alpha=alpha)
    if extra_sd:
        _, unexp = pipe.dit.load_state_dict(extra_sd, strict=False)
        if unexp:
            raise RuntimeError(f"Unexpected extra keys in {ckpt_path}: {unexp}")
    return {"lora_keys": len(lora_sd), "extra_keys": sorted(extra_sd.keys())}


def install_checkpoint_policy(dit, uncheckpointed_single_blocks: int = 0) -> None:
    import diffsynth.pipelines.flux_image as flux
    if not 0 <= uncheckpointed_single_blocks <= len(dit.single_blocks):
        raise ValueError(f"Invalid uncheckpointed_single_blocks={uncheckpointed_single_blocks}")
    if not hasattr(flux, "_pe_orig_gc"):
        flux._pe_orig_gc = flux.gradient_checkpoint_forward
        @wraps(flux._pe_orig_gc)
        def _dispatch(block, use_gc, use_offload, *args, **kwargs):
            return flux._pe_orig_gc(block, False if getattr(block, "_pe_retain_act", False) else use_gc,
                                    False if getattr(block, "_pe_retain_act", False) else use_offload, *args, **kwargs)
        flux.gradient_checkpoint_forward = _dispatch
    n = len(dit.single_blocks)
    for i, blk in enumerate(dit.single_blocks):
        blk._pe_retain_act = i >= n - uncheckpointed_single_blocks
