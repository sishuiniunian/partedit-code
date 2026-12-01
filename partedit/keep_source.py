"""Runtime patch for FLUX.1-Fill FillCondition to preserve full source image (keep_source)."""
from __future__ import annotations

import numpy as np
from PIL import Image
import torch

from diffsynth.pipelines.flux_image import FluxImageUnit_FillCondition


def _patched_process(self, pipe, flux_fill_image, flux_fill_mask, height, width, tiled, tile_size, tile_stride):
    if flux_fill_image is None or flux_fill_mask is None:
        if getattr(pipe.dit, "input_dim", 64) == 384:
            lh, lw = height // 8, width // 8
            zeros = torch.zeros((1, 16, lh, lw), device=pipe.device, dtype=pipe.torch_dtype)
            ones = torch.ones((1, 64, lh, lw), device=pipe.device, dtype=pipe.torch_dtype)
            return {"fill_condition": torch.cat([zeros, ones], dim=1)}
        return {}
    pipe.load_models_to_device(["vae_encoder"])
    img = flux_fill_image.convert("RGB").resize((width, height), resample=Image.LANCZOS)
    img_t = pipe.preprocess_image(img).to(device=pipe.device, dtype=pipe.torch_dtype)
    msk = flux_fill_mask.convert("L").resize((width, height), resample=Image.LANCZOS)
    msk_t = torch.from_numpy(np.array(msk, dtype=np.float32) / 255.0)[None, None].to(
        device=pipe.device, dtype=pipe.torch_dtype
    )
    msk_t = (msk_t >= 0.5).to(dtype=pipe.torch_dtype)
    masked = img_t if getattr(pipe, "flux_fill_keep_source", False) else img_t * (1 - msk_t)
    lat = pipe.vae_encoder(masked, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
    lh, lw = height // 8, width // 8
    mask_64 = msk_t[:, 0].view(1, lh, 8, lw, 8).permute(0, 2, 4, 1, 3).reshape(1, 64, lh, lw).to(dtype=pipe.torch_dtype)
    return {"fill_condition": torch.cat([lat, mask_64], dim=1)}


def apply() -> None:
    FluxImageUnit_FillCondition.process = _patched_process
