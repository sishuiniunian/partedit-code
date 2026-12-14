import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from partedit.real_bench import discover, launch


class RealBench(unittest.TestCase):
    def test_one_based_stride_and_bundle(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            d = base / "exp04_color_token/lora"
            d.mkdir(parents=True)
            for i in range(20):
                (d / f"epoch-{i}.safetensors").touch()
            (d / "final.safetensors").touch()
            bundle = base / "exp02_text_lora/lora/epoch-3"
            bundle.mkdir(parents=True)
            (bundle / "manifest.json").touch()
            jobs = discover(base, 4)
            self.assertEqual(jobs[0][2], bundle)
            self.assertEqual([ep for _, ep, _ in jobs[1:]], [4, 8, 12, 16, 20])
            self.assertEqual(discover(base, 4, [5], ["exp04_color_token"])[0][2].name,
                             "epoch-4.safetensors")

    @patch("partedit.real_bench.subprocess.Popen")
    def test_eight_workers(self, popen):
        popen.return_value.wait.return_value = 0
        popen.return_value.poll.return_value = 0
        devices = list("76543210")
        launch([], "dummy", devices, 186)
        shards = popen.call_args_list
        self.assertEqual([s.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for s in shards], devices)
        self.assertEqual([s.args[0][-1] for s in shards], [f"{i}/8" for i in range(8)])
        popen.return_value.wait.return_value = 1
        with self.assertRaises(RuntimeError):
            launch([], "dummy", devices, 2)

    def test_tables_resume_and_cleanup(self):
        from partedit.real_bench import clean_temporary, publish, score_checkpoint
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            (out / "preds").mkdir()
            old = out / "preds/old.png"
            old.touch()
            clean_temporary(out, [old])
            self.assertTrue(old.exists())
            (out / ".temporary_predictions").touch()
            new = out / "preds/new.png"
            new.touch()
            (out / "metrics").mkdir()
            (out / "metrics/per_case.csv").write_text("sample_id\nnew")
            (out / "metrics/summary.json").write_text('{"cases": 1, "iou": 0.72}')
            publish(out, [dict(experiment="exp04", epoch=4, cases=1, iou=0.72)])
            clean_temporary(out, [new])
            self.assertTrue(old.exists())
            self.assertFalse(new.exists())
            self.assertFalse((out / "index.html").exists())
            self.assertFalse((out / "inputs").exists())
            self.assertNotIn("preds", (out / "summary.csv").read_text())
            with patch("partedit.real_bench.launch", side_effect=AssertionError):
                self.assertEqual(score_checkpoint(out, [new], [], None, ["0"], False)["iou"], 0.72)

    def test_estimates_do_not_use_cached_predictions(self):
        from partedit.bench_progress import estimate
        self.assertEqual(estimate(0, 150, 80, 2, [], "inference"), (None, None))
        self.assertEqual(estimate(10, 40, 20, 2, [90, 110], "inference"), (60, 260))
        self.assertEqual(estimate(10, 40, 20, 2, [], "inference"), (60, 220))

    def test_bad_weights_never_reach_gpu(self):
        from partedit.bench_weights import check_checkpoint, expected_shapes
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "lora/epoch-3.safetensors"
            p.parent.mkdir()
            save_file({"x_embedder.color_mlp.0.weight": torch.ones(128, 4)}, p)
            with self.assertRaisesRegex(ValueError, "Weight mismatch"):
                check_checkpoint("exp07_sca_v1", p)
        self.assertEqual(expected_shapes("exp08_sca_v2")["x_embedder.color_mlp.0.weight"], (128, 4))
        self.assertEqual(expected_shapes("exp10b_attn_leak_dice"), expected_shapes("exp04_color_token"))
