"""运行时补丁：让 FLUX.1-Fill 的 FillCondition 单元支持「保留完整原图」（不挖空 mask 区域）。

原理：FLUX.1-Fill 预训练时学的是「mask 通道定位置、masked_image 通道保背景」。
本补丁把 masked_image 从 image*(1-mask) 改为 image，即把完整原图当条件传入，
使 mask 退化为「粗略位置提示」，配合 LoRA 微调做掩码引导的部件改色。

用法：训练脚本里 `import patch_keep_source; patch_keep_source.apply()`，
并设置 `pipe.flux_fill_keep_source = True`。

不修改 DiffSynth-Studio 任何原始文件。
"""
import numpy as np
import torch
from PIL import Image

from diffsynth.pipelines.flux_image import FluxImageUnit_FillCondition


def _patched_process(self, pipe, flux_fill_image, flux_fill_mask, height, width, tiled, tile_size, tile_stride):
    if flux_fill_image is None or flux_fill_mask is None:
        if getattr(pipe.dit, "input_dim", 64) == 384:
            latent_h, latent_w = height // 8, width // 8
            masked_image_latents = torch.zeros((1, 16, latent_h, latent_w), device=pipe.device, dtype=pipe.torch_dtype)
            mask_64 = torch.ones((1, 64, latent_h, latent_w), device=pipe.device, dtype=pipe.torch_dtype)
            return {"fill_condition": torch.cat([masked_image_latents, mask_64], dim=1)}
        return {}
    pipe.load_models_to_device(["vae_encoder"])
    image_resized = flux_fill_image.convert("RGB").resize((width, height), resample=Image.LANCZOS)
    image_tensor = pipe.preprocess_image(image_resized).to(device=pipe.device, dtype=pipe.torch_dtype)
    mask_resized = flux_fill_mask.convert("L").resize((width, height), resample=Image.LANCZOS)
    mask_np = np.array(mask_resized, dtype=np.float32) / 255.0
    mask_tensor = torch.from_numpy(mask_np)[None, None].to(device=pipe.device, dtype=pipe.torch_dtype)
    mask_tensor = (mask_tensor >= 0.5).to(dtype=pipe.torch_dtype)

    # 关键改动：keep_source 时保留完整原图，不挖空 mask 区域
    if getattr(pipe, "flux_fill_keep_source", False):
        masked_image = image_tensor
    else:
        masked_image = image_tensor * (1 - mask_tensor)

    masked_image_latents = pipe.vae_encoder(
        masked_image, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
    )
    latent_h, latent_w = height // 8, width // 8
    mask_64 = mask_tensor[:, 0, :, :].view(1, latent_h, 8, latent_w, 8)
    mask_64 = mask_64.permute(0, 2, 4, 1, 3).reshape(1, 64, latent_h, latent_w)
    mask_64 = mask_64.to(dtype=pipe.torch_dtype)
    fill_condition = torch.cat([masked_image_latents, mask_64], dim=1)  # (1, 80, latent_h, latent_w)
    return {"fill_condition": fill_condition}


def apply():
    FluxImageUnit_FillCondition.process = _patched_process
