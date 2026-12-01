"""Unit tests for keep_source FillCondition behavior."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image
import torch

from partedit import bootstrap_diffsynth

bootstrap_diffsynth()
from diffsynth.pipelines.flux_image import FluxImageUnit_FillCondition
from partedit.keep_source import apply as apply_keep_source


class _DummyPipe:
    device = torch.device("cpu")
    torch_dtype = torch.float32
    flux_fill_keep_source = True
    dit = type("D", (), {"input_dim": 384})()

    def load_models_to_device(self, names):
        pass

    def preprocess_image(self, img):
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)[None]

    def vae_encoder(self, x, **kwargs):
        self.last_vae_input = x.clone()
        return torch.zeros((x.shape[0], 16, x.shape[2] // 8, x.shape[3] // 8), dtype=x.dtype)


class KeepSourceTest(unittest.TestCase):
    def test_keep_source_preserves_pixels_inside_mask(self):
        apply_keep_source()
        unit = FluxImageUnit_FillCondition()
        src = Image.new("RGB", (64, 64), (200, 100, 50))
        msk = Image.new("L", (64, 64), 0)
        for y in range(16, 48):
            for x in range(16, 48):
                msk.putpixel((x, y), 255)

        pipe_keep = _DummyPipe()
        pipe_keep.flux_fill_keep_source = True
        out_keep = unit.process(pipe_keep, src, msk, 64, 64, False, 128, 64)["fill_condition"]
        self.assertEqual(tuple(out_keep.shape), (1, 80, 8, 8))
        self.assertTrue(torch.allclose(pipe_keep.last_vae_input, pipe_keep.preprocess_image(src)))

        pipe_cut = _DummyPipe()
        pipe_cut.flux_fill_keep_source = False
        unit.process(pipe_cut, src, msk, 64, 64, False, 128, 64)
        self.assertTrue(torch.allclose(pipe_cut.last_vae_input[:, :, 16:48, 16:48], torch.zeros(1, 3, 32, 32)))


if __name__ == "__main__":
    unittest.main()
