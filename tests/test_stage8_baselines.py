"""Unit and architectural invariant tests for Stage 8 baselines (Exp 3-6) and suite runner."""

import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts"))

import baseline_modules as bm
import patch_part_edit_modules as pem
import pipeline
import launch
import run_suite


class _TinyDummyDiT(nn.Module):
    """Minimal FluxDiT stand-in for CPU unit testing of Exp 4/5/6 zero-init & gradients."""

    def __init__(self, num_blocks: int = 3, dim: int = 64, num_heads: int = 4):
        super().__init__()
        from diffsynth.models.flux_dit import FluxJointTransformerBlock

        self.dim = dim
        self.x_embedder = nn.Linear(384, dim)
        self.context_embedder = nn.Linear(4096, dim)
        self.time_embedder = lambda t, dt: torch.zeros(t.shape[0], dim, dtype=dt)
        self.pooled_text_embedder = nn.Linear(768, dim)
        self.guidance_embedder = None
        self.blocks = nn.ModuleList([FluxJointTransformerBlock(dim, num_heads) for _ in range(num_blocks)])

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        return x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)

    def prepare_image_ids(self, latents: torch.Tensor) -> torch.Tensor:
        b, _, h, w = latents.shape
        return torch.zeros(b, (h // 2) * (w // 2), 3, dtype=latents.dtype, device=latents.device)

    def pos_embedder(self, ids: torch.Tensor) -> torch.Tensor:
        # RoPE shape expected by FluxJointAttention: (B, seq, head_dim//2, 2) or broadcastable
        b, seq, _ = ids.shape
        head_dim = self.dim // 4
        rope = torch.zeros(b, 1, seq, head_dim // 2, 2, 2, dtype=torch.float32, device=ids.device)
        rope[..., 0, 0] = 1.0
        rope[..., 1, 1] = 1.0
        return rope


class TestStage8Baselines(unittest.TestCase):
    # ---- Exp 3: Paint-Anything ----
    def test_exp03_prompt_formatting_idempotent(self):
        p = "Recolor the part in the masked region to #8a3a7c."
        wrapped = bm.format_paint_anything_prompt(p)
        self.assertEqual(wrapped, "Recolor the part in the masked region to <color> #8A3A7C </color>.")
        self.assertEqual(bm.format_paint_anything_prompt(wrapped), wrapped)
        with self.assertRaises(ValueError):
            bm.format_paint_anything_prompt("Recolor without hex")

    def test_exp03_anchor_pair_never_identical(self):
        rng = random.Random(42)
        for _ in range(200):
            src, tgt = bm.sample_anchor_pair(rng, min_rgb_dist=30.0)
            dist = sum((a - b) ** 2 for a, b in zip(src, tgt)) ** 0.5
            self.assertGreater(dist, 30.0)
            self.assertNotEqual(src, tgt)

    def test_exp03_high_noise_sigma_selection_order_agnostic(self):
        # Descending (Flux default) and ascending schedules must select identical sigma >= 0.8 set.
        desc = torch.linspace(1.0, 0.003, 1000)
        asc = torch.flip(desc, dims=[0])
        ids_d = bm.select_high_noise_timestep_ids(desc, sigma_min=0.8)
        ids_a = bm.select_high_noise_timestep_ids(asc, sigma_min=0.8)
        self.assertTrue(torch.all(desc[ids_d] >= 0.8))
        self.assertTrue(torch.all(asc[ids_a] >= 0.8))
        self.assertEqual(ids_d.numel(), ids_a.numel())
        # Verify descending puts high-noise at the front (low indices)
        self.assertEqual(int(ids_d[0].item()), 0)

    def test_exp03_loss_rejects_shortcut_anchor(self):
        class _FakeSched:
            sigmas = torch.linspace(1.0, 0.01, 100)
            timesteps = sigmas * 1000.0

            def add_noise(self, x, n, t):
                return x + n

            def training_target(self, x, n, t):
                return n - x

            def training_weight(self, t):
                return torch.ones_like(t)

        class _FakePipe:
            scheduler = _FakeSched()
            torch_dtype = torch.float32
            device = torch.device("cpu")
            in_iteration_models = ()

            def model_fn(self, **kwargs):
                return torch.zeros_like(kwargs["input_latents"])

        loss_fn = bm.PaintAnythingFlowMatchSFTLoss(anchor_sigma_min=0.8, min_anchor_latent_diff=0.1)
        x = torch.ones(1, 16, 4, 4)
        # Shortcut: source_latents == target_latents -> must raise RuntimeError
        fc_same = torch.cat([x.clone(), torch.ones(1, 64, 4, 4)], dim=1)
        with self.assertRaisesRegex(RuntimeError, "anti-shortcut"):
            loss_fn(_FakePipe(), input_latents=x, fill_condition=fc_same, _is_paint_anything_anchor=True)

        # Distinct source & target -> succeeds and enforces sigma >= 0.8
        fc_diff = torch.cat([x * -1.0, torch.ones(1, 64, 4, 4)], dim=1)
        val = loss_fn(_FakePipe(), input_latents=x, fill_condition=fc_diff, _is_paint_anything_anchor=True)
        self.assertTrue(torch.isfinite(val))
        self.assertEqual(loss_fn.anchor_steps, 1)
        self.assertGreaterEqual(loss_fn.anchor_sigma_min_seen, 0.8)

    # ---- Exp 4: Implicit Color Token ----
    def test_exp04_implicit_color_token_zero_init_no_pooled_mod(self):
        adapter = bm.ImplicitColorTokenAdapter(num_tokens=4, hidden_dim=256, out_dim=4096)
        lab = torch.tensor([[0.5, 0.2, -0.3]], dtype=torch.float32)
        out = adapter(lab)
        self.assertEqual(tuple(out.shape), (1, 4, 4096))
        self.assertEqual(float(out.abs().max()), 0.0)
        # Verify parameter count (~4.21M) and no pooled_proj attribute
        n_params = sum(p.numel() for p in adapter.parameters())
        self.assertEqual(n_params, 3 * 256 + 256 + 256 * (4 * 4096) + 4 * 4096)
        self.assertFalse(hasattr(adapter, "pooled_proj"))

        # Backward step produces non-zero gradient on output projection
        target = torch.ones_like(out)
        ((out - target) ** 2).mean().backward()
        self.assertGreater(float(adapter.mlp[-1].weight.grad.abs().sum()), 0.0)

    def test_exp04_wrap_model_fn_leaves_pooled_untouched(self):
        captured = {}

        def base_fn(dit, **kwargs):
            captured["prompt_emb"] = kwargs["prompt_emb"]
            captured["pooled_prompt_emb"] = kwargs["pooled_prompt_emb"]
            captured["text_ids"] = kwargs["text_ids"]
            return kwargs["prompt_emb"].sum()

        class _Dit(nn.Module):
            def __init__(self):
                super().__init__()
                self.x_embedder = nn.Linear(16, 16)
                self.part_edit_implicit_color_token = bm.ImplicitColorTokenAdapter(num_tokens=4, hidden_dim=32, out_dim=4096)

        dit = _Dit()
        wrapped = pem.wrap_flux_model_fn(base_fn)
        pe = torch.randn(1, 10, 4096)
        pooled = torch.randn(1, 768)
        tids = torch.ones(1, 10, 3)
        wrapped(
            dit,
            prompt_emb=pe,
            pooled_prompt_emb=pooled.clone(),
            text_ids=tids,
            implicit_color_vec=torch.tensor([[0.5, 0.1, -0.1]]),
        )
        self.assertEqual(tuple(captured["prompt_emb"].shape), (1, 14, 4096))
        self.assertEqual(tuple(captured["text_ids"].shape), (1, 14, 3))
        self.assertEqual(float(captured["text_ids"][:, 10:, :].abs().max()), 0.0)
        self.assertTrue(torch.equal(captured["pooled_prompt_emb"], pooled))

    # ---- Exp 6: VAE Swatch ----
    def test_exp06_swatch_x_embedder_zero_init_and_96ch(self):
        base = nn.Linear(384, 64)
        swatch_emb = bm.SwatchXEmbedder(base, extra_in_dim=64, out_dim=64)
        x_base = torch.randn(1, 16, 384)
        x_extra = torch.randn(1, 16, 64)
        x_full = torch.cat([x_base, x_extra], dim=-1)
        y_base = base(x_base)
        y_full = swatch_emb(x_full)
        self.assertTrue(torch.allclose(y_base, y_full, atol=1e-6))
        # Gradient check on swatch_proj
        (y_full.sum()).backward()
        self.assertGreater(float(swatch_emb.swatch_proj.weight.grad.abs().sum()), 0.0)

        # Verify wrap_flux_model_fn expands fill_condition 80 -> 96
        seen_ch = {}

        def fake_model_fn(dit, fill_condition=None, **kwargs):
            seen_ch["ch"] = fill_condition.shape[1]
            return fill_condition

        class _Dit(nn.Module):
            def __init__(self):
                super().__init__()
                self.x_embedder = swatch_emb

        wrapped = pem.wrap_flux_model_fn(fake_model_fn)
        wrapped(
            _Dit(),
            fill_condition=torch.zeros(1, 80, 4, 4),
            swatch_latents=torch.ones(1, 16, 4, 4),
        )
        self.assertEqual(seen_ch["ch"], 96)

    # ---- Exp 5: ControlNet ----
    def test_exp05_masked_color_image_and_controlnet_zero_init(self):
        mask = Image.new("L", (16, 16), 0)
        for y in range(4, 12):
            for x in range(4, 12):
                mask.putpixel((x, y), 255)
        img = bm.build_masked_color_image("Recolor to #112233", mask, width=16, height=16)
        arr = np.asarray(img)
        self.assertTrue(np.all(arr[0:4, :] == 0))
        self.assertTrue(np.all(arr[4:12, 4:12] == np.array([0x11, 0x22, 0x33])))

        # Pure black target still has non-zero coarse mask packed into 384-dim input
        dit = _TinyDummyDiT(num_blocks=3, dim=64, num_heads=4)
        ctrl = bm.FluxColorControlNet(dit, num_blocks=2, out_dim=64, dtype=torch.float32)
        noisy = torch.randn(1, 16, 4, 4)
        mask_64 = torch.ones(1, 64, 4, 4)
        fc = torch.cat([torch.zeros(1, 16, 4, 4), mask_64], dim=1)
        ctrl_lat = torch.zeros(1, 16, 4, 4)  # simulates #000000 black
        res_stack = ctrl(
            dit,
            noisy_latents=noisy,
            fill_condition=fc,
            ctrl_color_latents=ctrl_lat,
            timestep=torch.tensor([500.0]),
            prompt_emb=torch.randn(1, 6, 4096),
            pooled_prompt_emb=torch.randn(1, 768),
            text_ids=torch.zeros(1, 6, 3),
        )
        self.assertEqual(len(res_stack), 3)
        self.assertEqual(float(res_stack[0].abs().max()), 0.0)
        self.assertEqual(float(res_stack[1].abs().max()), 0.0)
        self.assertEqual(res_stack[2], 0)
        # Backward produces non-zero gradient on zero_convs
        loss = (res_stack[0] ** 2).sum() + (res_stack[1] ** 2).sum() + (res_stack[0].sum() + res_stack[1].sum())
        loss.backward()
        self.assertGreater(float(ctrl.zero_convs[0].bias.grad.abs().sum()), 0.0)

    # ---- Checkpoint auto-inspection isolation ----
    def test_checkpoint_inspection_unambiguous_across_all_methods(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Exp 4
            p4 = tdir / "exp04.safetensors"
            save_file(
                {
                    "part_edit_implicit_color_token.mlp.0.weight": torch.zeros(256, 3),
                    "part_edit_implicit_color_token.mlp.2.weight": torch.zeros(4 * 4096, 256),
                },
                str(p4),
            )
            i4 = pem.inspect_checkpoint_modules(str(p4))
            self.assertTrue(i4["has_implicit_color_token"])
            self.assertFalse(i4["has_color_cond"])
            self.assertEqual(i4["implicit_color_num_tokens"], 4)
            self.assertEqual(i4["implicit_color_hidden_dim"], 256)

            # Exp 5
            p5 = tdir / "exp05.safetensors"
            save_file(
                {
                    "part_edit_color_controlnet.zero_convs.0.weight": torch.zeros(3072, 3072),
                    "part_edit_color_controlnet.zero_convs.1.weight": torch.zeros(3072, 3072),
                },
                str(p5),
            )
            i5 = pem.inspect_checkpoint_modules(str(p5))
            self.assertTrue(i5["has_color_controlnet"])
            self.assertEqual(i5["controlnet_num_blocks"], 2)

            # Exp 6 (must NOT be misidentified as shading!)
            p6 = tdir / "exp06.safetensors"
            save_file({"x_embedder.swatch_proj.weight": torch.zeros(3072, 64)}, str(p6))
            i6 = pem.inspect_checkpoint_modules(str(p6))
            self.assertTrue(i6["has_swatch_cond"])
            self.assertFalse(i6["has_shading_cond"])

    # ---- Launcher + Pipeline + Suite Summary ----
    def test_launch_run_all_and_all_8_experiments_registered(self):
        self.assertEqual(len(run_suite.DEFAULT_EXPERIMENTS), 8)
        self.assertIn("exp08_sca_v2", run_suite.DEFAULT_EXPERIMENTS)
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp) / "resources"
            args = launch.parser().parse_args(
                ["run-all", "--resources", str(res), "--gpus", "0,1,2,3,4,5,6,7", "--suite-id", "s1", "--dry-run"]
            )
            cmd = launch.docker_command(args)
            self.assertIn("scripts/run_suite.py", cmd)
            self.assertIn("exp08_sca_v2", cmd)
            self.assertIn("--processes", cmd)
            self.assertEqual(cmd[cmd.index("--processes") + 1], "8")
            self.assertIn('"device=0,1,2,3,4,5,6,7"', cmd)

    def test_suite_summary_writer_outputs_csv_and_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            state = {
                "suite_id": "test_suite",
                "created_at": "2026-11-27T00:00:00Z",
                "updated_at": "2026-11-27T00:05:00Z",
                "processes": 8,
                "epochs": 20,
                "limit": None,
                "experiments_order": ["exp07_sca_v1", "exp01_rgb_precolor"],
                "experiments": {
                    "exp07_sca_v1": {
                        "method": "sca_v1",
                        "status": "completed",
                        "timings": {"train_sec": 120.5, "infer_sec": 30.2, "eval_sec": 10.1},
                        "train_perf": {"peak_vram_gb": 16.4},
                        "metrics": {"cases": 980, "deltaE00_target": 8.67, "SSIM_L_target": 0.9545, "PSNR_target_dB": 24.1},
                        "checkpoint": "outputs/x/lora/epoch-19.safetensors",
                    }
                },
            }
            run_suite.write_suite_summaries(sdir, state)
            self.assertTrue((sdir / "suite_summary.csv").is_file())
            md = (sdir / "suite_summary.md").read_text(encoding="utf-8")
            self.assertIn("exp07_sca_v1", md)
            self.assertIn("8.67", md)

    def test_ours_lite_color_extractor_resists_shadow_and_specular(self):
        from common.color_extractor import extract_diffuse_color_with_diagnostics, _ciede2000_single
        from skimage.color import rgb2lab

        base = np.array([200, 42, 58], dtype=np.float64)
        H, W = 96, 96
        yy, xx = np.mgrid[0:H, 0:W]
        mask = ((xx - 48) ** 2 + (yy - 48) ** 2) <= 36 ** 2
        img = np.zeros((H, W, 3), dtype=np.float64)
        shade = np.clip(0.35 + 0.72 * ((xx - 12) / 72.0), 0.25, 1.02)
        img[mask] = base[None, :] * shade[mask, None]
        spec = (((xx - 66) ** 2 + (yy - 34) ** 2) <= 12 ** 2) & mask
        img[spec] = np.clip(img[spec] * 0.2 + 255.0 * 0.8, 0, 255)
        diag = extract_diffuse_color_with_diagnostics(np.clip(img, 0, 255).astype(np.uint8), mask)
        base_lab = rgb2lab(base.reshape(1, 1, 3) / 255.0).reshape(3)
        de = _ciede2000_single(np.asarray(diag["lab"]), base_lab)
        self.assertLess(de, 8.0)
        self.assertGreater(diag["specular_dropped"], 0)
        self.assertLess(diag["de_band"], 5.0)



    def test_unified_vram_configs_and_launcher_respects_yaml(self):
        import yaml

        expected_unckpt = {
            "exp01_rgb_precolor": 6,
            "exp02_text_lora": 5,
            "exp03_paint_anything": 6,
            "exp04_color_token": 6,
            "exp05_controlnet": 0,
            "exp06_vae_swatch": 6,
            "exp07_sca_v1": 6,
            "exp08_sca_v2": 6,
        }
        for exp_name, exp_u in expected_unckpt.items():
            cfg = yaml.safe_load((ROOT / "configs/experiments" / f"{exp_name}.yaml").read_text(encoding="utf-8"))
            self.assertEqual(float(cfg["training"]["memory_budget_gib"]), 22.0, exp_name)
            self.assertEqual(int(cfg["training"]["uncheckpointed_single_blocks"]), exp_u, exp_name)

        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp) / "resources"
            args = launch.parser().parse_args(
                ["run-all", "--resources", str(res), "--gpus", "0,1,2,3,4,5,6,7", "--suite-id", "s_vram", "--dry-run"]
            )
            cmd = launch.docker_command(args)
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", cmd)
            # Default run-all must NOT inject a hardcoded --memory-budget-gib override
            self.assertNotIn("--memory-budget-gib", cmd)

            # Explicit override must still be forwarded
            args_ov = launch.parser().parse_args(
                ["run-all", "--resources", str(res), "--gpus", "6,7", "--suite-id", "s_ov", "--memory-budget-gib", "21.5", "--dry-run"]
            )
            cmd_ov = launch.docker_command(args_ov)
            self.assertEqual(cmd_ov[cmd_ov.index("--memory-budget-gib") + 1], "21.5")


    def test_resplit_object_level_parse_source_ids_groups_square_and_bulk(self):
        from scripts.resplit_object_level import parse_source_ids, to_en_prompt

        b1, a1, r1, c1 = parse_source_ids("square__chair_40012__pair_0")
        b2, a2, r2, c2 = parse_source_ids("bulk__chair_40012__pair_3")
        self.assertEqual((b1, a1, r1, c1), ("square", "square__chair_40012", "chair_40012", "chair"))
        self.assertEqual((b2, a2, r2, c2), ("bulk", "bulk__chair_40012", "chair_40012", "chair"))
        self.assertEqual(r1, r2)
        self.assertEqual(c1, c2)
        self.assertNotEqual(a1, a2)

        b3, a3, r3, c3 = parse_source_ids("square__storagefurniture_12345__pair_1")
        self.assertEqual((b3, r3, c3), ("square", "storagefurniture_12345", "storagefurniture"))
        self.assertEqual(to_en_prompt("#ab12cd"), "Recolor the part in the masked region to #AB12CD")

        with self.assertRaises(ValueError):
            parse_source_ids("other__chair_1__pair_0")
        with self.assertRaises(ValueError):
            parse_source_ids("square_no_double_underscore")


if __name__ == "__main__":
    unittest.main()
