"""Registry of all 8 Part_Edit experimental methods."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from PIL import Image

from partedit.config import precolor_image
from partedit.keep_source import apply as apply_keep_source
from partedit.modules import (
    FluxColorControlNet,
    ImplicitColorTokenAdapter,
    PaintAnythingFlowMatchSFTLoss,
    PartEditControlNetColorUnit,
    PartEditImplicitColorUnit,
    PartEditSpatialColorUnit,
    PartEditSpatialShadingUnit,
    PartEditSwatchUnit,
    SpatialColorXEmbedder,
    SwatchXEmbedder,
    format_paint_anything_prompt,
    parse_hex_rgb,
    wrap_flux_model_fn,
)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    sidecar_mode: Optional[str] = None
    find_unused_parameters: bool = False
    uses_text_trainer: bool = False
    has_extra_modules: bool = False

    def attach(self, pipe, cfg: dict[str, Any], *, train: bool) -> None:
        apply_keep_source()
        pipe.flux_fill_keep_source = bool(cfg.get("keep_source", True))
        strict_hex = train
        dit = getattr(pipe, "dit", None)
        if self.has_extra_modules and dit is not None and not getattr(pipe, "_pe_wrapped", False):
            pipe.model_fn = wrap_flux_model_fn(pipe.model_fn)
            pipe._pe_wrapped = True

        if self.name in ("sca_v1", "sca_v2"):
            in_dim = 4 if self.name == "sca_v2" else 3
            if dit is not None and not isinstance(dit.x_embedder, SpatialColorXEmbedder):
                out_dim = getattr(dit.x_embedder, "out_features", 3072)
                sca = SpatialColorXEmbedder(dit.x_embedder, hidden_dim=out_dim, in_dim=in_dim)
                sca.base_embedder.requires_grad_(False)
                sca.color_mlp.to(device=pipe.device, dtype=pipe.torch_dtype).requires_grad_(train)
                dit.x_embedder = sca
            pipe.units.append(PartEditSpatialColorUnit(strict=strict_hex))
            if self.name == "sca_v2" and not train:
                pipe.units.append(PartEditSpatialShadingUnit())

        elif self.name == "implicit_color_token":
            sub = cfg.get("implicit_color_token", {})
            if dit is not None and not hasattr(dit, "part_edit_implicit_color_token"):
                ad = ImplicitColorTokenAdapter(
                    num_tokens=int(sub.get("num_tokens", 4)),
                    hidden_dim=int(sub.get("hidden_dim", 256)),
                    arch=str(sub.get("arch", "mlp")),
                )
                ad.to(device=pipe.device, dtype=pipe.torch_dtype).requires_grad_(train)
                dit.part_edit_implicit_color_token = ad
            pipe.units.append(
                PartEditImplicitColorUnit(
                    strict=strict_hex,
                    color_space=str(sub.get("color_space", "lab")),
                )
            )

        elif self.name == "vae_swatch":
            if dit is not None and not isinstance(dit.x_embedder, SwatchXEmbedder):
                out_dim = getattr(dit.x_embedder, "out_features", 3072)
                sw = SwatchXEmbedder(dit.x_embedder, extra_in_dim=64, out_dim=out_dim)
                sw.base_embedder.requires_grad_(False)
                sw.swatch_proj.to(device=pipe.device, dtype=pipe.torch_dtype).requires_grad_(train)
                dit.x_embedder = sw
            if not train:
                pipe.units.append(PartEditSwatchUnit(strict=strict_hex))

        elif self.name == "color_controlnet":
            sub = cfg.get("color_controlnet", {})
            if dit is not None and not hasattr(dit, "part_edit_color_controlnet"):
                out_dim = getattr(dit.x_embedder, "out_features", 3072)
                ctrl = FluxColorControlNet(
                    dit, num_blocks=int(sub.get("num_blocks", 2)), out_dim=out_dim, dtype=pipe.torch_dtype
                )
                ctrl.to(device=pipe.device, dtype=pipe.torch_dtype).requires_grad_(train)
                dit.part_edit_color_controlnet = ctrl
            if not train:
                pipe.units.append(PartEditControlNetColorUnit(strict=strict_hex))

    def attach_loss(self, model, cfg: dict[str, Any]) -> None:
        if self.name == "paint_anything":
            sigma_min = float(cfg.get("paint_anything", {}).get("anchor_sigma_min", 0.8))
            pa_loss = PaintAnythingFlowMatchSFTLoss(anchor_sigma_min=sigma_min)
            model.task_to_loss["sft"] = lambda p, sh, po, ne: pa_loss(p, **sh, **po)
            model.task_to_loss["sft:train"] = lambda p, sh, po, ne: pa_loss(p, **sh, **po)

    def apply_sidecar(self, shared: dict[str, Any], posi: dict[str, Any], sidecar: dict[str, Any], rel: str) -> None:
        m = self.sidecar_mode
        if m == "shading":
            if (int(shared["height"]), int(shared["width"])) != (int(sidecar["height"]), int(sidecar["width"])):
                raise ValueError(f"Shading sidecar size mismatch for {rel}")
            if posi.get("prompt") != sidecar.get("prompt"):
                raise ValueError(f"Shading sidecar prompt mismatch for {rel}")
            shared["spatial_shading_tokens"] = sidecar["spatial_shading_tokens"]
        elif m == "precolor":
            fc = shared["fill_condition"].clone()
            src_lat = sidecar["fill_source_latents"].to(dtype=fc.dtype)
            if src_lat.shape != fc[:, :16].shape:
                raise ValueError(f"Precolor sidecar shape mismatch for {rel}")
            fc[:, :16] = src_lat
            shared["fill_condition"] = fc
        elif m == "swatch":
            shared["swatch_latents"] = sidecar["swatch_latents"]
        elif m == "ctrl":
            shared["ctrl_color_latents"] = sidecar["ctrl_color_latents"]
        elif m == "paint_anything_prompt":
            for k in ("prompt", "prompt_emb", "pooled_prompt_emb", "text_ids"):
                posi[k] = sidecar[k]

    def prepare_infer_inputs(
        self, prompt: str, src_img: Image.Image, mask_img: Image.Image, cfg: dict[str, Any]
    ) -> tuple[str, Image.Image, Image.Image]:
        if self.name == "rgb_precolor":
            rgb = parse_hex_rgb(prompt, strict=True)
            src_img = precolor_image(src_img, mask_img, rgb, mode=cfg.get("precolor_mode", "rgb_replace"))
        elif self.name == "paint_anything":
            prompt = format_paint_anything_prompt(prompt)
        return prompt, src_img, mask_img


METHODS: dict[str, MethodSpec] = {
    "sca_v1": MethodSpec("sca_v1", has_extra_modules=True),
    "sca_v2": MethodSpec("sca_v2", sidecar_mode="shading", has_extra_modules=True),
    "rgb_precolor": MethodSpec("rgb_precolor", sidecar_mode="precolor"),
    "implicit_color_token": MethodSpec("implicit_color_token", has_extra_modules=True),
    "vae_swatch": MethodSpec("vae_swatch", sidecar_mode="swatch", has_extra_modules=True),
    "paint_anything": MethodSpec("paint_anything", sidecar_mode="paint_anything_prompt"),
    "color_controlnet": MethodSpec("color_controlnet", sidecar_mode="ctrl", find_unused_parameters=True, has_extra_modules=True),
    "text_lora": MethodSpec("text_lora", uses_text_trainer=True),
    "dit_lora_only": MethodSpec("dit_lora_only"),
}


def get_method(name: str) -> MethodSpec:
    if name not in METHODS:
        raise KeyError(f"Unknown method {name!r}; expected one of {sorted(METHODS)}")
    return METHODS[name]
