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

    def test_visible_card_selection(self):
        from partedit.real_bench import select_gpus
        for count in (2, 4, 8):
            self.assertEqual(select_gpus(count, None), list(map(str, range(count))))
            self.assertEqual(select_gpus(8, None, count), list(map(str, range(count))))
        self.assertEqual(select_gpus(4, "6,7,2,3", 2), ["6", "7"])
        self.assertEqual(select_gpus(4, "6,7,2,3", ids="7,3"), ["7", "3"])
        self.assertEqual(select_gpus(2, "GPU-ab,GPU-cd"), ["GPU-ab", "GPU-cd"])
        self.assertEqual(select_gpus(0, None, 4, dry_run=True), list("0123"))
        for args in [(4, None, 8), (0, None), (2, "6,7", None, "0,1"),
                     (4, None, None, "0,0"), (4, None, 0)]:
            with self.assertRaises(ValueError):
                select_gpus(*args)

    @patch("partedit.real_bench.subprocess.Popen")
    def test_resume_with_changed_gpu_count(self, popen):
        import json
        from partedit.real_bench import score_checkpoint

        def simulate(common, ckpt, gpus, count, progress):
            ids = json.loads(Path(common[common.index("--pending-ids")+1]).read_text())
            self.assertEqual(len(ids), count)
            self.assertEqual(ids, [str(i) for i in range(186) if i % old])
            shards = [ids[i::new] for i in range(new)]
            self.assertLessEqual(max(map(len, shards)) - min(map(len, shards)), 1)
            for pending in shards:
                for sid in pending:
                    with (dest / "preds" / (sid+".png")).open("x"):
                        pass
            (dest / "metrics").mkdir()
            (dest / "metrics/per_case.csv").touch()
            (dest / "metrics/summary.json").write_text('{"cases":186}')

        worker = popen.return_value.__enter__.return_value
        worker.poll.return_value = worker.returncode = 0
        for old, new in ((8, 4), (4, 2), (2, 8)):
            with tempfile.TemporaryDirectory() as work, patch("partedit.real_bench.launch", simulate):
                dest = Path(work)
                (dest / "preds").mkdir()
                files = [dest / "preds" / f"{i}.png" for i in range(186)]
                for path in files[::old]:
                    path.touch()
                score_checkpoint(dest, files, [], None, list(map(str, range(new))), False)
                self.assertTrue(all(p.exists() for p in files))
                self.assertFalse((dest / "pending_ids.json").exists())


    def test_real_bench_prepare_config_and_extract(self):
        import hashlib, json, tarfile
        from partedit.config import load_base_config
        from partedit.prepare import run_prepare_real_bench

        rb_cfg = load_base_config()["resources"]["real_bench"]
        self.assertEqual(rb_cfg["repo_id"], "ZiYu1510/partedit")
        self.assertEqual(len(rb_cfg["revision"]), 40)
        self.assertEqual(len(rb_cfg["index_sha256"]), 64)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "res"
            src = Path(work) / "src"
            src.mkdir()
            sample = src / "human_coarse_manifest.jsonl"
            sample.write_text('{"sample_id": "s1"}\n', encoding="utf-8")
            tar_path = Path(work) / "real_bench_pairs.tar"
            with tarfile.open(tar_path, "w:") as tar:
                tar.add(sample, arcname="human_coarse_manifest.jsonl")
            tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            sample_sha = hashlib.sha256(sample.read_bytes()).hexdigest()
            index = {
                "schema_version": 1,
                "kind": "tar_resource_bundle",
                "dataset_name": "real_bench_pairs",
                "subset": False,
                "shards": [{
                    "path": "real_bench_pairs.tar",
                    "bytes": tar_path.stat().st_size,
                    "sha256": tar_sha,
                    "files": [{"path": "human_coarse_manifest.jsonl", "bytes": sample.stat().st_size, "sha256": sample_sha}],
                }],
            }
            idx_bytes = (json.dumps(index) + "\n").encode("utf-8")
            idx_sha = hashlib.sha256(idx_bytes).hexdigest()
            fake_base = {
                "resources": {
                    "real_bench_install_subdir": "datasets/real_bench_pairs",
                    "real_bench_bundle_index": "real_bench/bundle_index.json",
                    "real_bench": {
                        "repo_id": "ZiYu1510/partedit",
                        "revision": "0" * 40,
                        "repo_type": "dataset",
                        "index_sha256": idx_sha,
                    },
                }
            }
            calls = []
            def fake_fetch(repo_id, revision, remote, dest, sha, repo_type="dataset", label=""):
                calls.append(remote)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(idx_bytes if remote.endswith("bundle_index.json") else tar_path.read_bytes())

            with patch("partedit.prepare.load_base_config", return_value=fake_base),                  patch("partedit.prepare._fetch_hf", side_effect=fake_fetch):
                dest = run_prepare_real_bench(root)
                self.assertTrue((dest / "human_coarse_manifest.jsonl").is_file())
                self.assertEqual(len(calls), 2)
                # Second call must skip via receipt without re-fetching
                dest2 = run_prepare_real_bench(root)
                self.assertEqual(dest2, dest)
                self.assertEqual(len(calls), 2)
