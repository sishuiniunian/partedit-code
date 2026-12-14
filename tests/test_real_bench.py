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
