"""Controlled baseline modules for Part_Edit_Experiments (Exp 3, Exp 4, Exp 5, Exp 6).

Design guarantees:
- Zero modifications to vendor/DiffSynth-Studio source files.
- Strict zero-initialization for all newly added residual adapters (Exp 4, Exp 5, Exp 6),
  guaranteeing exact Step-0 equivalence with base FLUX.1-Fill-dev.
- Strict isolation of experimental variables:
  * Exp 3 (Paint-Anything-inspired): 0 added parameters; explicit `<color> #RRGGBB </color>`
    prompt wrapping + high-noise solid-color anchor mixing with anti-shortcut rule
    (||src_rgb - tgt_rgb||_2 > 30) and dynamic sigma >= 0.8 verification.
  * Exp 4 (Implicit Color Token): 3D normalized CIELAB -> MLP(3 -> H -> K*4096) concatenated
    to prompt_emb; strictly NO pooled_proj (AdaLN) and NO Fourier features.
  * Exp 5 (Lightweight Color ControlNet): 2-block parallel FluxJointTransformerBlock copy
    (dequantized cleanly to trainable bf16 without FP8/LoRA wrappers), 384-dim input
    (noisy_64 + ctrl_color_64 + coarse_mask_256 to eliminate #000000 ambiguity), zero-init
    output linear projections injected into the first 2 Joint Blocks.
  * Exp 6 (VAE Swatch Channel Concat): pure target-color RGB swatch encoded by frozen FLUX
    VAE into 16 latent channels concatenated to fill_condition (80 -> 96 ch), projected by
    dedicated zero-init SwatchXEmbedder (distinct key `x_embedder.swatch_proj.weight`).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from diffsynth.diffusion.base_pipeline import PipelineUnit

HEX_RE = re.compile(r"#([0-9a-fA-F]{6})(?![0-9a-fA-F])")
TAGGED_HEX_RE = re.compile(
    r"<\s*color\s*>\s*#([0-9a-fA-F]{6})\s*<\s*/\s*color\s*>",
    re.IGNORECASE,
)


def parse_hex_rgb(prompt: str, strict: bool = True) -> Optional[Tuple[int, int, int]]:
    """Parse #RRGGBB from prompt into an integer RGB tuple (0..255)."""
    m = HEX_RE.search(prompt or "")
    if not m:
        if strict:
            raise ValueError(f"Missing or invalid #RRGGBB hex color in prompt: {prompt!r}")
        return None
    h = m.group(1)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ---------------------------------------------------------------------------
# Exp 3: Paint-Anything-inspired prompt wrapping + high-noise solid anchors
# ---------------------------------------------------------------------------

def format_paint_anything_prompt(prompt: str) -> str:
    """Wrap the unique #RRGGBB code inside `<color> #RRGGBB </color>` (idempotent)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Prompt must be a non-empty string, got {prompt!r}")
    tagged = TAGGED_HEX_RE.findall(prompt)
    if tagged:
        if len(tagged) != 1:
            raise ValueError(f"Expected exactly one color tag in prompt: {prompt!r}")
        return TAGGED_HEX_RE.sub(lambda m: f"<color> #{m.group(1).upper()} </color>", prompt)
    matches = HEX_RE.findall(prompt)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one #RRGGBB hex code in prompt: {prompt!r}")
    return HEX_RE.sub(lambda m: f"<color> #{m.group(1).upper()} </color>", prompt, count=1)


def sample_anchor_pair(
    rng: random.Random,
    min_rgb_dist: float = 30.0,
    max_attempts: int = 1024,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Sample distinct (src_rgb, tgt_rgb) with Euclidean distance > min_rgb_dist.

    Enforces the keep_source anti-shortcut invariant: source_image must NEVER equal
    target_image on solid-color anchors, forcing the model to read the prompt color.
    """
    tgt = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
    thr_sq = float(min_rgb_dist) ** 2
    for _ in range(max_attempts):
        src = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        dist_sq = (src[0] - tgt[0]) ** 2 + (src[1] - tgt[1]) ** 2 + (src[2] - tgt[2]) ** 2
        if dist_sq > thr_sq:
            return src, tgt
    raise RuntimeError(f"Failed to sample anchor pair with RGB distance > {min_rgb_dist}")


def select_high_noise_timestep_ids(sigmas: torch.Tensor, sigma_min: float = 0.8) -> torch.Tensor:
    """Return all scheduler indices whose sigma >= sigma_min (ordering-agnostic)."""
    if sigmas is None or sigmas.numel() == 0:
        raise ValueError("Scheduler sigmas tensor is empty.")
    ids = torch.nonzero(sigmas.float() >= float(sigma_min), as_tuple=False).squeeze(-1)
    if ids.numel() == 0:
        raise ValueError(
            f"No scheduler timesteps satisfy sigma >= {sigma_min} "
            f"(min={float(sigmas.min()):.4f}, max={float(sigmas.max()):.4f})."
        )
    return ids


class PaintAnythingAnchorDataset(torch.utils.data.Dataset):
    """Wraps a base dataset (online or cached) to mix solid-color anchors at rate anchor_prob.

    In multi-GPU DDP, `anchor_prob` decisions can be synchronized by step index so all
    ranks run 512x512 anchor batches together (zero straggler stall), while each rank picks
    a distinct anchor sample.
    """

    def __init__(
        self,
        base_dataset,
        *,
        anchor_prob: float = 0.15,
        anchor_pool_dir: Optional[str] = None,
        anchor_resolution: int = 512,
        anchor_min_rgb_dist: float = 30.0,
        seed: int = 42,
        cached_mode: bool = False,
    ):
        if not 0.0 <= float(anchor_prob) <= 1.0:
            raise ValueError(f"anchor_prob must be in [0, 1], got {anchor_prob}")
        self.base_dataset = base_dataset
        self.load_from_cache = getattr(base_dataset, "load_from_cache", bool(cached_mode))
        self.anchor_prob = float(anchor_prob)
        self.anchor_resolution = int(anchor_resolution)
        self.anchor_min_rgb_dist = float(anchor_min_rgb_dist)
        self.seed = int(seed)
        self.cached_mode = bool(cached_mode)
        self.anchor_files: List[str] = []
        if anchor_pool_dir:
            pool = Path(anchor_pool_dir)
            if not pool.is_dir():
                raise FileNotFoundError(f"Anchor pool directory not found: {pool}")
            self.anchor_files = sorted(str(p) for p in pool.rglob("*.pth"))
            if not self.anchor_files:
                raise ValueError(f"No .pth anchor files found in {pool}")
        elif self.cached_mode and self.anchor_prob > 0:
            raise ValueError("Cached Paint-Anything training requires --anchor_pool_dir when anchor_prob > 0.")

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _is_anchor_index(self, idx: int) -> bool:
        if self.anchor_prob <= 0.0:
            return False
        if self.anchor_prob >= 1.0:
            return True
        # Deterministic per-dataset-index draw; epoch-level shuffle in DataLoader varies ordering.
        rng = random.Random(self.seed * 1000003 + int(idx) * 9176 + 17)
        return rng.random() < self.anchor_prob

    def __getitem__(self, idx: int):
        if self._is_anchor_index(idx):
            if self.cached_mode:
                rng = random.Random(self.seed * 7919 + int(idx) * 104729 + os.getpid())
                chosen = self.anchor_files[rng.randrange(len(self.anchor_files))]
                shared, posi, nega = torch.load(chosen, map_location="cpu", weights_only=False)
                shared = dict(shared)
                posi = dict(posi)
                shared["_is_paint_anything_anchor"] = True
                return (shared, posi, nega)
            rng = random.Random(self.seed * 7919 + int(idx) * 104729 + os.getpid())
            src_rgb, tgt_rgb = sample_anchor_pair(rng, min_rgb_dist=self.anchor_min_rgb_dist)
            res = self.anchor_resolution
            tgt_hex = f"#{tgt_rgb[0]:02X}{tgt_rgb[1]:02X}{tgt_rgb[2]:02X}"
            return {
                "image": Image.new("RGB", (res, res), tgt_rgb),
                "flux_fill_image": Image.new("RGB", (res, res), src_rgb),
                "flux_fill_mask": Image.new("L", (res, res), 255),
                "prompt": f"Recolor the part in the masked region to <color> {tgt_hex} </color>.",
                "_is_paint_anything_anchor": True,
                "_anchor_src_rgb": src_rgb,
                "_anchor_tgt_rgb": tgt_rgb,
            }

        item = self.base_dataset[idx]
        if self.cached_mode:
            shared, posi, nega = item
            shared = dict(shared)
            shared["_is_paint_anything_anchor"] = False
            return (shared, posi, nega)
        item = dict(item)
        item["prompt"] = format_paint_anything_prompt(item["prompt"])
        item["_is_paint_anything_anchor"] = False
        return item


class PaintAnythingFlowMatchSFTLoss:
    """Flow Matching SFT loss with high-noise gating (sigma >= 0.8) for solid-color anchors."""

    def __init__(self, anchor_sigma_min: float = 0.8, min_anchor_latent_diff: float = 0.1):
        self.anchor_sigma_min = float(anchor_sigma_min)
        self.min_anchor_latent_diff = float(min_anchor_latent_diff)
        self.anchor_steps = 0
        self.normal_steps = 0
        self.anchor_sigma_min_seen: Optional[float] = None
        self.normal_sigma_min_seen: Optional[float] = None
        self._schedule_verified = False

    def _verify_schedule(self, sigmas: torch.Tensor) -> torch.Tensor:
        high_ids = select_high_noise_timestep_ids(sigmas, sigma_min=self.anchor_sigma_min)
        if not self._schedule_verified:
            if float(sigmas.min()) >= 0.2:
                raise RuntimeError(
                    f"Expected normal FlowMatch schedule to include low-noise sigma < 0.2, got min={float(sigmas.min()):.4f}"
                )
            self._schedule_verified = True
        return high_ids

    def __call__(self, pipe, **inputs) -> torch.Tensor:
        if "lora" in inputs:
            pipe.clear_lora(verbose=0)
            pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

        sigmas = pipe.scheduler.sigmas
        high_ids = self._verify_schedule(sigmas)
        is_anchor = bool(inputs.pop("_is_paint_anything_anchor", False))
        inputs.pop("_anchor_src_rgb", None)
        inputs.pop("_anchor_tgt_rgb", None)

        if is_anchor:
            fc = inputs.get("fill_condition")
            if fc is not None and fc.shape[1] >= 16:
                latent_diff = float((inputs["input_latents"].float() - fc[:, :16].float()).abs().mean())
                if latent_diff <= self.min_anchor_latent_diff:
                    raise RuntimeError(
                        f"Paint-Anything anchor anti-shortcut violated: mean|tgt-src|={latent_diff:.4f} <= {self.min_anchor_latent_diff}"
                    )
            pick = int(torch.randint(0, high_ids.numel(), (1,)).item())
            timestep_id = high_ids[pick : pick + 1]
            sigma_val = float(sigmas[timestep_id].item())
            if sigma_val < self.anchor_sigma_min:
                raise RuntimeError(f"Anchor sampled sigma={sigma_val:.4f} < {self.anchor_sigma_min}")
            self.anchor_steps += 1
            self.anchor_sigma_min_seen = (
                sigma_val if self.anchor_sigma_min_seen is None else min(self.anchor_sigma_min_seen, sigma_val)
            )
        else:
            max_b = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
            min_b = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
            timestep_id = torch.randint(min_b, max_b, (1,))
            sigma_val = float(sigmas[timestep_id].item())
            self.normal_steps += 1
            self.normal_sigma_min_seen = (
                sigma_val if self.normal_sigma_min_seen is None else min(self.normal_sigma_min_seen, sigma_val)
            )

        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
        noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
        inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
        training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
        loss = F.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * pipe.scheduler.training_weight(timestep)
        return loss


# ---------------------------------------------------------------------------
# Exp 4: Implicit Color Token Sequence Concatenation (No AdaLN, No Fourier)
# ---------------------------------------------------------------------------

class ImplicitColorTokenAdapter(nn.Module):
    """3D normalized CIELAB -> K x 4096 tokens appended to prompt_emb (zero-init, no pooled_proj)."""

    def __init__(self, num_tokens: int = 4, hidden_dim: int = 256, out_dim: int = 4096):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_tokens * self.out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, lab_vec: torch.Tensor) -> torch.Tensor:
        w = self.mlp[0].weight
        x = lab_vec.to(device=w.device, dtype=w.dtype)
        out = self.mlp(x)
        return out.view(x.shape[0], self.num_tokens, self.out_dim)


class PartEditImplicitColorUnit(PipelineUnit):
    """Parse #RRGGBB -> 3D normalized CIELAB into inputs_posi['implicit_color_vec']."""

    def __init__(self, hex_to_lab_fn, strict: bool = True):
        super().__init__(take_over=True)
        self.hex_to_lab_fn = hex_to_lab_fn
        self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if isinstance(inputs_posi, dict) and "implicit_color_vec" not in inputs_posi:
            prompt = inputs_posi.get("prompt", "")
            vec = self.hex_to_lab_fn(prompt, strict=self.strict)
            if vec is not None:
                inputs_posi["implicit_color_vec"] = vec
        return inputs_shared, inputs_posi, inputs_nega


# ---------------------------------------------------------------------------
# Exp 6: Pure Color Reference Swatch VAE Channel Concat (80 -> 96 channels)
# ---------------------------------------------------------------------------

def build_swatch_image(prompt: str, width: int, height: int, strict: bool = True) -> Image.Image:
    """Create a solid target-color RGB PIL image at (width, height)."""
    rgb = parse_hex_rgb(prompt, strict=strict)
    if rgb is None:
        rgb = (128, 128, 128)
    return Image.new("RGB", (int(width), int(height)), rgb)


class SwatchXEmbedder(nn.Module):
    """Zero-init 64-dim latent swatch channel extension with unambiguous weight key `swatch_proj`."""

    def __init__(self, base_embedder: nn.Module, extra_in_dim: int = 64, out_dim: int = 3072):
        super().__init__()
        self.base_embedder = base_embedder
        self.extra_in_dim = int(extra_in_dim)
        self.swatch_proj = nn.Linear(self.extra_in_dim, int(out_dim), bias=False)
        nn.init.zeros_(self.swatch_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_x = x[..., : -self.extra_in_dim]
        extra_x = x[..., -self.extra_in_dim :]
        out = self.base_embedder(base_x)
        extra_out = self.swatch_proj(
            extra_x.to(device=self.swatch_proj.weight.device, dtype=self.swatch_proj.weight.dtype)
        )
        return out + extra_out.to(dtype=out.dtype)


class PartEditSwatchUnit(PipelineUnit):
    """Encode a solid target-color swatch image via frozen FLUX VAE into swatch_latents (16 ch)."""

    def __init__(self, strict: bool = True):
        super().__init__(take_over=True)
        self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("swatch_latents") is not None:
            return inputs_shared, inputs_posi, inputs_nega
        prompt = inputs_posi.get("prompt", "") if isinstance(inputs_posi, dict) else ""
        h = inputs_shared.get("height")
        w = inputs_shared.get("width")
        if (not h or not w) and inputs_shared.get("flux_fill_image") is not None:
            w, h = inputs_shared["flux_fill_image"].size
        if not h or not w:
            return inputs_shared, inputs_posi, inputs_nega
        pipe.load_models_to_device(("vae_encoder",))
        swatch_img = build_swatch_image(prompt, width=int(w), height=int(h), strict=self.strict)
        swatch_t = pipe.preprocess_image(swatch_img).to(device=pipe.device, dtype=pipe.torch_dtype)
        with torch.no_grad():
            lat = pipe.vae_encoder(
                swatch_t,
                tiled=bool(inputs_shared.get("tiled", False)),
                tile_size=int(inputs_shared.get("tile_size", 128)),
                tile_stride=int(inputs_shared.get("tile_stride", 64)),
            )
        inputs_shared["swatch_latents"] = lat
        return inputs_shared, inputs_posi, inputs_nega


# ---------------------------------------------------------------------------
# Exp 5: Lightweight 2-Block Parallel Color ControlNet
# ---------------------------------------------------------------------------

def build_masked_color_image(
    prompt: str,
    coarse_mask: Image.Image,
    width: int,
    height: int,
    strict: bool = True,
) -> Image.Image:
    """Build I_ctrl = M * C_tgt (target RGB inside coarse mask, black outside)."""
    rgb = parse_hex_rgb(prompt, strict=strict)
    if rgb is None:
        rgb = (0, 0, 0)
    msk = coarse_mask.convert("L")
    if msk.size != (int(width), int(height)):
        msk = msk.resize((int(width), int(height)), resample=Image.LANCZOS)
    m_bin = (np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    canvas[m_bin] = np.asarray(rgb, dtype=np.uint8)
    return Image.fromarray(canvas, mode="RGB")


class PartEditControlNetColorUnit(PipelineUnit):
    """Encode I_ctrl = M * C_tgt via frozen FLUX VAE into ctrl_color_latents (16 ch)."""

    def __init__(self, strict: bool = True):
        super().__init__(take_over=True)
        self.strict = strict

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        if inputs_shared.get("ctrl_color_latents") is not None:
            return inputs_shared, inputs_posi, inputs_nega
        msk = inputs_shared.get("flux_fill_mask")
        if msk is None:
            return inputs_shared, inputs_posi, inputs_nega
        prompt = inputs_posi.get("prompt", "") if isinstance(inputs_posi, dict) else ""
        h = inputs_shared.get("height")
        w = inputs_shared.get("width")
        if (not h or not w) and inputs_shared.get("flux_fill_image") is not None:
            w, h = inputs_shared["flux_fill_image"].size
        if not h or not w:
            w, h = msk.size
        pipe.load_models_to_device(("vae_encoder",))
        ctrl_img = build_masked_color_image(prompt, msk, width=int(w), height=int(h), strict=self.strict)
        ctrl_t = pipe.preprocess_image(ctrl_img).to(device=pipe.device, dtype=pipe.torch_dtype)
        with torch.no_grad():
            lat = pipe.vae_encoder(
                ctrl_t,
                tiled=bool(inputs_shared.get("tiled", False)),
                tile_size=int(inputs_shared.get("tile_size", 128)),
                tile_stride=int(inputs_shared.get("tile_stride", 64)),
            )
        inputs_shared["ctrl_color_latents"] = lat
        return inputs_shared, inputs_posi, inputs_nega


def _extract_clean_block_state_dict(src_block: nn.Module, target_dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """Extract base weights from a (possibly FP8-wrapped and/or LoRA-wrapped) FluxJointTransformerBlock."""
    clean: Dict[str, torch.Tensor] = {}
    for mod_name, mod in src_block.named_modules():
        if not mod_name:
            continue
        # Unwrap PEFT LoRA wrapper if present so we copy only pretrained base linear weights.
        if hasattr(mod, "base_layer") and isinstance(mod.base_layer, nn.Module):
            base = mod.base_layer
            if hasattr(base, "weight") and base.weight is not None:
                clean[f"{mod_name}.weight"] = base.weight.detach().to(device="cpu", dtype=target_dtype).clone()
            if hasattr(base, "bias") and base.bias is not None:
                clean[f"{mod_name}.bias"] = base.bias.detach().to(device="cpu", dtype=target_dtype).clone()
    # Fill remaining non-LoRA submodules (RMSNorm, LayerNorm, unwrapped Linears, etc.)
    for param_name, param in src_block.named_parameters():
        if ".lora_" in param_name or ".base_layer." in param_name:
            continue
        clean_name = param_name.replace(".module.", ".")
        if clean_name not in clean:
            clean[clean_name] = param.detach().to(device="cpu", dtype=target_dtype).clone()
    return clean


class _PrecomputedControlNet:
    """Thin adapter handed to DiffSynth's native model_fn_flux_image controlnet hook."""

    def __init__(self, res_stack: List[Any]):
        self.res_stack = res_stack

    def __call__(self, controlnet_conditionings, **kwargs):
        return self.res_stack, None


class FluxColorControlNet(nn.Module):
    """Lightweight parallel ControlNet copying the first `num_blocks` Joint Blocks.

    Input channels before control_x_embedder (384 dims):
      noisy_packed (64) + ctrl_color_packed (64) + coarse_mask_packed (256)
    explicitly preserves coarse mask boundaries even when target color is pure black #000000.
    All output residual projections (`zero_convs`) are strictly zero-initialized.
    """

    def __init__(
        self,
        base_dit: nn.Module,
        num_blocks: int = 2,
        out_dim: int = 3072,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        from diffsynth.models.flux_dit import FluxJointTransformerBlock

        if num_blocks < 1 or num_blocks > len(base_dit.blocks):
            raise ValueError(f"num_blocks must be in [1, {len(base_dit.blocks)}], got {num_blocks}")
        self.num_blocks = int(num_blocks)
        self.out_dim = int(out_dim)
        self.total_dit_blocks = len(base_dit.blocks)

        num_heads = getattr(getattr(base_dit.blocks[0], "attn", None), "num_heads", 24)
        self.control_x_embedder = nn.Linear(384, self.out_dim)
        blocks = []
        for idx in range(self.num_blocks):
            blk = FluxJointTransformerBlock(self.out_dim, int(num_heads))
            sd = _extract_clean_block_state_dict(base_dit.blocks[idx], target_dtype=dtype)
            missing, unexpected = blk.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"ControlNet block {idx} weight copy mismatch: missing={missing}, unexpected={unexpected}"
                )
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)
        self.zero_convs = nn.ModuleList([nn.Linear(self.out_dim, self.out_dim) for _ in range(self.num_blocks)])
        for zc in self.zero_convs:
            nn.init.zeros_(zc.weight)
            nn.init.zeros_(zc.bias)

    def forward(
        self,
        dit: nn.Module,
        noisy_latents: torch.Tensor,
        fill_condition: torch.Tensor,
        ctrl_color_latents: torch.Tensor,
        timestep: torch.Tensor,
        prompt_emb: torch.Tensor,
        pooled_prompt_emb: torch.Tensor,
        guidance: Optional[torch.Tensor] = None,
        text_ids: Optional[torch.Tensor] = None,
        image_ids: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ) -> List[Any]:
        from diffsynth.pipelines.flux_image import gradient_checkpoint_forward

        if fill_condition.shape[1] < 80:
            raise ValueError(f"Expected fill_condition with >= 80 channels, got {fill_condition.shape[1]}")

        w_device = self.control_x_embedder.weight.device
        w_dtype = self.control_x_embedder.weight.dtype

        noisy_packed = dit.patchify(noisy_latents)                                  # (B, N, 64)
        ctrl_packed = dit.patchify(ctrl_color_latents.to(device=noisy_latents.device, dtype=noisy_latents.dtype))  # (B, N, 64)
        mask_packed = dit.patchify(fill_condition[:, 16:80, :, :])                  # (B, N, 256)
        ctrl_in = torch.cat([noisy_packed, ctrl_packed, mask_packed], dim=-1)       # (B, N, 384)
        if ctrl_in.shape[-1] != 384:
            raise RuntimeError(f"Expected 384-dim ControlNet input, got {ctrl_in.shape[-1]}")

        with torch.no_grad():
            if image_ids is None:
                image_ids = dit.prepare_image_ids(noisy_latents)
            conditioning = dit.time_embedder(timestep, noisy_latents.dtype) + dit.pooled_text_embedder(pooled_prompt_emb)
            if dit.guidance_embedder is not None and guidance is not None:
                conditioning = conditioning + dit.guidance_embedder(guidance * 1000, noisy_latents.dtype)
            txt_hidden = dit.context_embedder(prompt_emb)
            image_rotary_emb = dit.pos_embedder(torch.cat((text_ids, image_ids), dim=1))

        h = self.control_x_embedder(ctrl_in.to(device=w_device, dtype=w_dtype))
        txt_h = txt_hidden.to(device=w_device, dtype=w_dtype)
        cond = conditioning.to(device=w_device, dtype=w_dtype)
        rot = image_rotary_emb.to(device=w_device)

        res_stack: List[Any] = []
        for blk, zc in zip(self.blocks, self.zero_convs):
            h, txt_h = gradient_checkpoint_forward(
                blk,
                use_gradient_checkpointing,
                use_gradient_checkpointing_offload,
                h,
                txt_h,
                cond,
                rot,
                None,
            )
            res_stack.append(zc(h).to(device=noisy_latents.device, dtype=noisy_latents.dtype))

        # Pad remaining Joint Blocks with scalar 0 (zero extra VRAM overhead).
        pad_len = max(0, len(dit.blocks) - len(res_stack))
        res_stack.extend([0] * pad_len)
        return res_stack
