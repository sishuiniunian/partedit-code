"""Unit tests for CIEDE2000 (34 Sharma reference pairs), scope/COR, MeanShift, SSIM, and suite summary."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from partedit import metrics_core as core
from partedit.evaluate import MAIN, summarize, write_multiepoch_summary, write_suite_summary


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
        import csv
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            mdir = sdir / "exp07_sca_v1" / "metrics"
            mdir.mkdir(parents=True)
            # Legacy summary.json without median/pass-rate fields + sibling per_case.csv
            (mdir / "summary.json").write_text(json.dumps({
                "cases": 4, "deltaE00_target": 2.5, "deltaE00_reference": 4.2,
                "deltaE00_target_hex": 3.1, "iou": 0.85,
            }))
            with (mdir / "per_case.csv").open("w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=["sample_id", "deltaE00_target", "deltaE00_reference", "deltaE00_target_hex", "iou"])
                w.writeheader()
                for i, (dt, dr, dh) in enumerate([(1.0, 2.0, 1.5), (1.8, 4.0, 2.5), (3.2, 6.0, 4.0), (4.0, 4.8, 4.4)]):
                    w.writerow({"sample_id": f"s{i}", "deltaE00_target": dt, "deltaE00_reference": dr, "deltaE00_target_hex": dh, "iou": 0.85})
            (sdir / "exp01_rgb_precolor").mkdir(parents=True)
            (sdir / "exp01_rgb_precolor" / "FAILED").write_text("boom")
            write_suite_summary(sdir)
            md = (sdir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("exp07_sca_v1 | done | 4 | 2.5000", md)
            self.assertIn("deltaE00_reference", md)
            self.assertIn("4.2000", md)
            self.assertIn("exp01_rgb_precolor | failed", md)
            with (sdir / "summary.csv").open("r", encoding="utf-8") as f:
                rows = {r["experiment"]: r for r in csv.DictReader(f)}
            for m in MAIN:
                self.assertIn(m, rows["exp07_sca_v1"])
            self.assertEqual(float(rows["exp07_sca_v1"]["deltaE00_target_lt2_pct"]), 50.0)
            self.assertEqual(float(rows["exp07_sca_v1"]["deltaE00_target_lt5_pct"]), 100.0)
            self.assertAlmostEqual(float(rows["exp07_sca_v1"]["deltaE00_target_median"]), 2.5, places=5)

    def test_summarize_and_multiepoch_summary(self):
        import csv
        rows = [
            {"deltaE00_target": 1.5, "deltaE00_reference": 3.0, "deltaE00_target_hex": 2.0, "iou": 0.70, "PSNR_target_dB": 22.0},
            {"deltaE00_target": 4.5, "deltaE00_reference": 6.0, "deltaE00_target_hex": 5.5, "iou": 0.74, "PSNR_target_dB": 24.0},
            {"deltaE00_target": 12.0, "deltaE00_reference": 11.0, "deltaE00_target_hex": 13.0, "iou": 0.72, "PSNR_target_dB": 20.0},
        ]
        s = summarize(rows, seed=42, n_boot=200)
        self.assertAlmostEqual(s["deltaE00_target"], 6.0, places=6)
        self.assertAlmostEqual(s["deltaE00_target_median"], 4.5, places=6)
        self.assertAlmostEqual(s["deltaE00_target_lt2_pct"], 100.0 / 3.0, places=4)
        self.assertAlmostEqual(s["deltaE00_target_lt5_pct"], 200.0 / 3.0, places=4)
        self.assertAlmostEqual(s["deltaE00_target_lt10_pct"], 200.0 / 3.0, places=4)

        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            # ep4 stored in legacy main_5ep metrics/ dir (fallback test)
            ep4_dir = sdir / "exp08_sca_v2" / "metrics"
            ep4_dir.mkdir(parents=True)
            (ep4_dir / "summary.json").write_text(json.dumps(s))
            # ep19 stored in eval_ep19/metrics/
            ep19_dir = sdir / "exp08_sca_v2" / "eval_ep19" / "metrics"
            ep19_dir.mkdir(parents=True)
            s19 = dict(s, deltaE00_target=2.1, deltaE00_reference=3.4, PSNR_target_dB=27.5)
            (ep19_dir / "summary.json").write_text(json.dumps(s19))

            write_multiepoch_summary(sdir, exps=["exp08_sca_v2", "exp07_sca_v1"], eval_epochs=[0, 4, 19])
            with (sdir / "summary_20ep.csv").open("r", encoding="utf-8") as f:
                out_rows = list(csv.DictReader(f))
            self.assertEqual(len(out_rows), 6)
            by_key = {(r["experiment"], int(r["epoch_idx"])): r for r in out_rows}
            self.assertEqual(by_key[("exp08_sca_v2", 0)]["status"], "pending")
            self.assertEqual(by_key[("exp08_sca_v2", 4)]["status"], "done")
            self.assertEqual(int(by_key[("exp08_sca_v2", 4)]["epoch"]), 5)
            self.assertAlmostEqual(float(by_key[("exp08_sca_v2", 19)]["deltaE00_target"]), 2.1, places=5)
            self.assertAlmostEqual(float(by_key[("exp08_sca_v2", 19)]["deltaE00_reference"]), 3.4, places=5)
            jdata = json.loads((sdir / "summary_20ep.json").read_text(encoding="utf-8"))
            self.assertEqual(len(jdata["records"]), 6)


if __name__ == "__main__":
    unittest.main()
