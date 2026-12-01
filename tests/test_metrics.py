"""Unit tests for CIEDE2000 (34 Sharma reference pairs), scope/COR, MeanShift, SSIM, and suite summary."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from partedit import metrics_core as core
from partedit.evaluate import write_suite_summary


class MetricsTest(unittest.TestCase):
    def test_sharma_34_reference_pairs(self):
        pairs = [
            ([50, 2.6772, -79.7751], [50, 0, -82.7485], 2.0425),
            ([50, 3.1571, -77.2803], [50, 0, -82.7485], 2.8615),
            ([50, 2.8361, -74.0200], [50, 0, -82.7485], 3.4412),
            ([50, -1.3802, -84.2814], [50, 0, -82.7485], 1.0),
            ([50, -1.1848, -84.8006], [50, 0, -82.7485], 1.0),
            ([50, -0.9009, -85.5211], [50, 0, -82.7485], 1.0),
            ([50, 0, 0], [50, -1, 2], 2.3669), ([50, -1, 2], [50, 0, 0], 2.3669),
            ([50, 2.49, -0.001], [50, -2.49, 0.0009], 7.1792),
            ([50, 2.49, -0.001], [50, -2.49, 0.001], 7.1792),
            ([50, 2.49, -0.001], [50, -2.49, 0.0011], 7.2195),
            ([50, 2.49, -0.001], [50, -2.49, 0.0012], 7.2195),
            ([50, -0.001, 2.49], [50, 0.0009, -2.49], 4.8045),
            ([50, -0.001, 2.49], [50, 0.001, -2.49], 4.8045),
            ([50, -0.001, 2.49], [50, 0.0011, -2.49], 4.7461),
            ([50, 2.5, 0], [50, 0, -2.5], 4.3065), ([50, 2.5, 0], [73, 25, -18], 27.1492),
            ([50, 2.5, 0], [61, -5, 29], 22.8977), ([50, 2.5, 0], [56, -27, -3], 31.9030),
            ([50, 2.5, 0], [58, 24, 15], 19.4535), ([50, 2.5, 0], [50, 3.1736, 0.5854], 1.0),
            ([50, 2.5, 0], [50, 3.2972, 0], 1.0), ([50, 2.5, 0], [50, 1.8634, 0.5757], 1.0),
            ([50, 2.5, 0], [50, 3.2592, 0.3350], 1.0),
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
            ([63.0109, -31.0961, -5.8663], [62.8187, -29.7946, -4.0864], 1.2630),
            ([61.2901, 3.7196, -5.3901], [61.4292, 2.2480, -4.9620], 1.8731),
            ([35.0831, -44.1164, 3.7933], [35.0232, -40.0716, 1.5901], 1.8645),
            ([22.7233, 20.0904, -46.6940], [23.0331, 14.9730, -42.5619], 2.0373),
            ([36.4612, 47.8580, 18.3852], [36.2715, 50.5065, 21.2231], 1.4146),
            ([90.8027, -2.0831, 1.4410], [91.1528, -1.6435, 0.0447], 1.4441),
            ([90.9257, -0.5406, -0.9208], [88.6381, -0.8985, -0.7239], 1.5381),
            ([6.7747, -0.2908, -2.4247], [5.8714, -0.0985, -2.2286], 0.6377),
            ([2.0776, 0.0795, -1.1350], [0.9033, -0.0636, -0.5514], 0.9082),
        ]
        err = max(abs(float(core.delta(np.array(a), np.array(b))) - exp) for a, b, exp in pairs)
        self.assertLess(err, 1e-4)

    def test_scope_meanshift_and_ssim(self):
        gt = np.zeros((32, 32), bool)
        gt[8:24, 8:24] = True
        sc = core.scope_scores(gt, gt)
        self.assertEqual(sc["iou"], 1.0)
        self.assertEqual(sc["COR"], 0.0)
        leaky = gt.copy()
        leaky[0:4, 0:8] = True
        self.assertAlmostEqual(core.scope_scores(leaky, gt)["COR"], 32.0 / 256.0, places=9)

        img = np.full((32, 32, 3), (220, 40, 80), dtype=np.uint8)
        rep, ratio, k = core.cluster_part_color(img, gt)
        self.assertEqual((rep, ratio, k), ((220, 40, 80), 1.0, 1))

        a = np.zeros((32, 32, 3), dtype=np.float32)
        a[:, :, 0] = 50.0
        score, n = core.local_ssim(a, a, gt)
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertGreater(n, 0)

    def test_write_suite_summary(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            mdir = sdir / "exp07_sca_v1" / "metrics"
            mdir.mkdir(parents=True)
            (mdir / "summary.json").write_text(json.dumps({"cases": 10, "deltaE00_target": 2.5, "iou": 0.85}))
            (sdir / "exp01_rgb_precolor").mkdir(parents=True)
            (sdir / "exp01_rgb_precolor" / "FAILED").write_text("boom")
            write_suite_summary(sdir)
            md = (sdir / "summary.md").read_text()
            self.assertIn("exp07_sca_v1 | done | 10 | 2.5000", md)
            self.assertIn("exp01_rgb_precolor | failed", md)


if __name__ == "__main__":
    unittest.main()
