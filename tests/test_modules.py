"""Unit tests for all 8 method modules: zero-init equivalence, shapes, and legacy numerical match."""
from __future__ import annotations

from pathlib import Path
import random
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from partedit import bootstrap_diffsynth

bootstrap_diffsynth()
from diffsynth.diffusion.base_pipeline import PipelineUnitRunner
from diffsynth.models.flux_dit import FluxJointTransformerBlock
from partedit.config import load_exp_config, precolor_image
from partedit.methods import METHODS, get_method
from partedit.modules import (
    FluxColorControlNet,
    ImplicitColorTokenAdapter,
    PartEditControlNetColorUnit,
    PartEditImplicitColorUnit,
    PartEditSpatialColorUnit,
    PartEditSpatialShadingUnit,
    PartEditSwatchUnit,
    SpatialColorXEmbedder,
    SwatchXEmbedder,
    build_masked_color_image,
    build_swatch_image,
    extract_spatial_shading_tokens,
    format_paint_anything_prompt,
    hex_to_lab_vec,
    pool_coarse_mask_to_tokens,
    sample_anchor_pair,
    wrap_flux_model_fn,
)


def _dummy_base_fn(dit, *args, fill_condition=None, prompt_emb=None, pooled_prompt_emb=None,
                   text_ids=None, controlnet=None, controlnet_conditionings=None, **kwargs):
    h = dit.x_embedder(kwargs["x"])
    if controlnet is not None:
        res_stack, _ = controlnet(controlnet_conditionings)
        h = h + res_stack[0]
    return h.sum() + (prompt_emb.sum() if prompt_emb is not None else 0.0)


class ModulesTest(unittest.TestCase):
    def test_all_8_methods_registered_and_configs_valid(self):
        expected = {"sca_v1", "sca_v2", "rgb_precolor", "implicit_color_token",
                    "vae_swatch", "paint_anything", "color_controlnet", "text_lora", "dit_lora_only"}
        self.assertEqual(set(METHODS.keys()), expected)
        for exp in ("exp01_rgb_precolor", "exp02_text_lora", "exp03_paint_anything", "exp04_color_token",
                    "exp05_controlnet", "exp06_vae_swatch", "exp07_sca_v1", "exp08_sca_v2"):
            cfg = load_exp_config(exp)
            self.assertEqual(get_method(cfg["method"]).name, cfg["method"])
            self.assertEqual(cfg["training"]["epochs"], 5)

    def test_zero_init_equivalence_all_adapters(self):
        torch.manual_seed(0)
        B, N, D_in, D_out = 1, 16, 384, 64
        base_emb = nn.Linear(D_in, D_out)
        x = torch.randn(B, N, D_in)
        base_out = base_emb(x)
        lab = hex_to_lab_vec("Recolor to #E63946")
        mask = torch.ones(B, N, 1)
        s_tok = torch.randn(B, N, 1)

        sca1 = SpatialColorXEmbedder(base_emb, hidden_dim=D_out, in_dim=3)
        sca1.set_active_cond(lab, mask)
        self.assertTrue(torch.allclose(sca1(x), base_out, atol=1e-6))

        sca2 = SpatialColorXEmbedder(base_emb, hidden_dim=D_out, in_dim=4)
        sca2.set_active_cond(lab, mask, shading_tokens=s_tok)
        self.assertTrue(torch.allclose(sca2(x), base_out, atol=1e-6))

        imp = ImplicitColorTokenAdapter(num_tokens=4, hidden_dim=32, out_dim=64)
        self.assertTrue(torch.allclose(imp(lab), torch.zeros(1, 4, 64), atol=1e-6))

        sw = SwatchXEmbedder(base_emb, extra_in_dim=64, out_dim=D_out)
        x_sw = torch.cat([x, torch.randn(B, N, 64)], dim=-1)
        self.assertTrue(torch.allclose(sw(x_sw), base_out, atol=1e-6))

        dim, heads = 64, 4

        class _MiniDiT(nn.Module):
            def __init__(self):
                super().__init__()
                self.x_embedder = nn.Linear(384, dim)
                self.blocks = nn.ModuleList([FluxJointTransformerBlock(dim, heads) for _ in range(3)])
                self.time_embedder = lambda t, dt: torch.zeros(1, dim, dtype=dt)
                self.pooled_text_embedder = lambda p: torch.zeros(1, dim, dtype=p.dtype)
                self.guidance_embedder = None
                self.context_embedder = nn.Linear(64, dim)
                self.pos_embedder = lambda ids: torch.zeros(1, 1, ids.shape[1], dim // heads // 2, 2, 2)

            def patchify(self, t):
                B_, C_, H_, W_ = t.shape
                return t.view(B_, C_, H_ // 2, 2, W_ // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(B_, (H_ // 2) * (W_ // 2), C_ * 4)

            def prepare_image_ids(self, lat):
                return torch.zeros(lat.shape[0], (lat.shape[2] // 2) * (lat.shape[3] // 2), 3)

        dit = _MiniDiT()
        ctrl = FluxColorControlNet(dit, num_blocks=2, out_dim=dim, dtype=torch.float32)
        lat, fc, cl = torch.randn(1, 16, 4, 4), torch.randn(1, 80, 4, 4), torch.randn(1, 16, 4, 4)
        res = ctrl(dit, lat, fc, cl, torch.tensor([500.0]), torch.randn(1, 8, 64), torch.randn(1, 64),
                   text_ids=torch.zeros(1, 8, 3))
        self.assertEqual(len(res), 3)
        self.assertEqual(res[2], 0)
        self.assertTrue(torch.allclose(res[0], torch.zeros_like(res[0]), atol=1e-6))
        self.assertTrue(torch.allclose(res[1], torch.zeros_like(res[1]), atol=1e-6))

        dit.part_edit_color_controlnet = ctrl
        wrapped = wrap_flux_model_fn(_dummy_base_fn)
        x4, p_emb = torch.randn(1, 4, 384), torch.randn(1, 8, 64)
        out_ctrl = wrapped(dit, x=x4, fill_condition=fc, prompt_emb=p_emb, pooled_prompt_emb=torch.randn(1, 64),
                           text_ids=torch.zeros(1, 8, 3), ctrl_color_latents=cl, latents=lat, timestep=torch.tensor([500.0]))
        out_base = _dummy_base_fn(dit, x=x4, prompt_emb=p_emb)
        self.assertTrue(torch.allclose(out_ctrl, out_base, atol=1e-5))

    def test_paint_anything_helpers(self):
        self.assertEqual(format_paint_anything_prompt("Recolor to #e63946"), "Recolor to <color> #E63946 </color>")
        self.assertEqual(format_paint_anything_prompt("Recolor to <color> #e63946 </color>"), "Recolor to <color> #E63946 </color>")
        src, tgt = sample_anchor_pair(random.Random(7), min_rgb_dist=30.0)
        self.assertGreater(sum((a - b) ** 2 for a, b in zip(src, tgt)), 900.0)

    def test_pipeline_unit_runner_keyword_signatures(self):
        runner = PipelineUnitRunner()
        src = Image.new("RGB", (64, 64), (100, 120, 140))
        msk = Image.new("L", (64, 64), 255)
        po = {"prompt": "Recolor the part in the masked region to #E63946"}
        sh = {"height": 64, "width": 64, "flux_fill_image": src, "flux_fill_mask": msk}
        sh, po, ne = runner(PartEditSpatialColorUnit(strict=True), None, sh, dict(po), {})
        self.assertIn("spatial_color_vec", po)
        sh, po, ne = runner(PartEditSpatialShadingUnit(), None, sh, po, ne)
        self.assertIn("spatial_shading_tokens", sh)
        sh, po, ne = runner(PartEditImplicitColorUnit(strict=True), None, sh, po, ne)
        self.assertIn("implicit_color_vec", po)
        # Swatch & ControlNet units when latents already cached (no VAE needed)
        sh_pre = dict(sh, swatch_latents=torch.zeros(1, 16, 8, 8), ctrl_color_latents=torch.zeros(1, 16, 8, 8))
        sh_out, _, _ = runner(PartEditSwatchUnit(strict=True), None, sh_pre, po, {})
        self.assertIn("swatch_latents", sh_out)
        sh_out, _, _ = runner(PartEditControlNetColorUnit(strict=True), None, sh_pre, po, {})
        self.assertIn("ctrl_color_latents", sh_out)

    @unittest.skipUnless(Path("/tmp/partedit_ref_tensors.pt").is_file(), "Legacy reference tensors not present")
    def test_numerical_equivalence_against_legacy(self):
        ref = torch.load("/tmp/partedit_ref_tensors.pt", map_location="cpu", weights_only=False)
        for p, expected in ref["lab_vecs"].items():
            self.assertTrue(torch.allclose(hex_to_lab_vec(p, strict=True), expected, atol=1e-6))
            self.assertEqual(format_paint_anything_prompt(p), ref["pa_prompts"][p])

        src_img, msk_img = Image.fromarray(ref["src_arr"], "RGB"), Image.fromarray(ref["msk_arr"], "L")
        self.assertTrue(torch.allclose(extract_spatial_shading_tokens(src_img, msk_img, 192, 128), ref["s_tok"], atol=1e-6))
        self.assertTrue(np.array_equal(np.asarray(precolor_image(src_img, msk_img, [230, 57, 70], "rgb_replace")), ref["precolored_rgb"]))
        self.assertTrue(np.array_equal(np.asarray(build_swatch_image(ref["prompts"][0], 192, 128)), ref["swatch_arr"]))
        self.assertTrue(np.array_equal(np.asarray(build_masked_color_image(ref["prompts"][0], msk_img, 192, 128)), ref["ctrl_arr"]))
        self.assertTrue(torch.allclose(pool_coarse_mask_to_tokens(ref["fill_cond"]), ref["pooled_mask"], atol=1e-6))

        base_emb = nn.Linear(384, 64)
        base_emb.load_state_dict(ref["base_sd"])

        sca1 = SpatialColorXEmbedder(base_emb, hidden_dim=64, in_dim=3)
        sca1.set_active_cond(ref["lab_vecs"][ref["prompts"][0]], ref["pooled_mask"])
        self.assertTrue(torch.allclose(sca1(ref["x_in"]), ref["sca_v1_zero"], atol=1e-6))
        sca1.color_mlp.load_state_dict(ref["sca_v1_sd"])
        self.assertTrue(torch.allclose(sca1(ref["x_in"]), ref["sca_v1_out"], atol=1e-6))

        sca2 = SpatialColorXEmbedder(base_emb, hidden_dim=64, in_dim=4)
        sca2.set_active_cond(ref["lab_vecs"][ref["prompts"][0]], ref["pooled_mask"], ref["s_tok"])
        self.assertTrue(torch.allclose(sca2(ref["x_in"]), ref["sca_v2_zero"], atol=1e-6))
        sca2.color_mlp.load_state_dict(ref["sca_v2_sd"])
        self.assertTrue(torch.allclose(sca2(ref["x_in"]), ref["sca_v2_out"], atol=1e-6))

        imp = ImplicitColorTokenAdapter(num_tokens=4, hidden_dim=32, out_dim=64)
        self.assertTrue(torch.allclose(imp(ref["lab_vecs"][ref["prompts"][0]]), ref["imp_zero"], atol=1e-6))
        imp.load_state_dict(ref["imp_sd"])
        self.assertTrue(torch.allclose(imp(ref["lab_vecs"][ref["prompts"][0]]), ref["imp_out"], atol=1e-6))

        sw = SwatchXEmbedder(base_emb, extra_in_dim=64, out_dim=64)
        self.assertTrue(torch.allclose(sw(ref["x_sw"]), ref["sw_zero"], atol=1e-6))
        sw.swatch_proj.load_state_dict(ref["sw_sd"])
        self.assertTrue(torch.allclose(sw(ref["x_sw"]), ref["sw_out"], atol=1e-6))

        for i, expected_pair in enumerate(ref["pa_pairs"]):
            self.assertEqual(sample_anchor_pair(random.Random(100 + i), 30.0), expected_pair)


if __name__ == "__main__":
    unittest.main()
