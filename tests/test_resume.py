"""Unit tests for atomic checkpoint save/resume, crash recovery, and deterministic sampling."""
from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import torch
import torch.nn as nn

from partedit.train import (
    epoch_order,
    load_atomic_checkpoint,
    recover_latest_dir,
    save_atomic_checkpoint,
)


class ResumeStateTest(unittest.TestCase):
    def test_atomic_save_resume_exact_continuity(self):
        torch.manual_seed(42)
        random.seed(42)
        with tempfile.TemporaryDirectory() as td:
            ckpt_root = Path(td) / "ckpt"

            # Continuous 6-step run
            torch.manual_seed(99)
            m_cont = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
            init_sd = {k: v.clone() for k, v in m_cont.state_dict().items()}
            opt_cont = torch.optim.AdamW(m_cont.parameters(), lr=1e-2)
            xs = [torch.randn(2, 8) for _ in range(6)]
            for x in xs:
                opt_cont.zero_grad()
                m_cont(x).pow(2).mean().backward()
                opt_cont.step()

            # Interrupted at step 3 then resumed
            m_res = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
            m_res.load_state_dict(init_sd)
            opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-2)
            for s in range(3):
                opt_res.zero_grad()
                m_res(xs[s]).pow(2).mean().backward()
                opt_res.step()

            save_atomic_checkpoint(
                ckpt_root, m_res, opt_res, epoch=0, step_in_epoch=3, global_step=3,
                rank=0, world=1, dist_gather_fn=lambda a, b: None, barrier_fn=lambda: None,
            )

            # Simulate crash right after latest -> .latest_old rename
            (ckpt_root / "latest").rename(ckpt_root / ".latest_old")
            recovered = recover_latest_dir(ckpt_root)
            self.assertIsNotNone(recovered)

            m_new = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
            opt_new = torch.optim.AdamW(m_new.parameters(), lr=1e-2)
            meta = load_atomic_checkpoint(recovered, m_new, opt_new, rank=0)
            self.assertEqual((meta["epoch"], meta["step_in_epoch"], meta["global_step"]), (0, 3, 3))

            for s in range(3, 6):
                opt_new.zero_grad()
                m_new(xs[s]).pow(2).mean().backward()
                opt_new.step()

            for p1, p2 in zip(m_cont.parameters(), m_new.parameters()):
                self.assertTrue(torch.allclose(p1, p2, atol=1e-6))

    def test_epoch_order_deterministic_and_covers_all(self):
        o1 = epoch_order(count=10, world=4, epoch=2, seed=42)
        o2 = epoch_order(count=10, world=4, epoch=2, seed=42)
        self.assertEqual(o1, o2)
        self.assertEqual(len(o1), 12)
        self.assertEqual(set(o1), set(range(10)))

    def test_persistent_cache_superset_reuse(self):
        import json
        from partedit.prepare import _cache_complete
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            samples = []
            for i in range(10):
                fn = f"{i:05d}.pth"
                (cdir / fn).write_bytes(b"ok")
                samples.append({"index": i, "file": fn})
            (cdir / "cache_manifest.json").write_text(json.dumps({
                "status": "completed", "mode": "base",
                "source_manifest_sha256": "abc123", "samples": samples,
            }))
            # Full cache satisfies both full (10) and smaller debug LIMIT (4) without rebuilding
            self.assertTrue(_cache_complete(cdir, 10, "abc123", "base"))
            self.assertTrue(_cache_complete(cdir, 4, "abc123", "base"))
            # Requesting more than cached triggers incremental build
            self.assertFalse(_cache_complete(cdir, 12, "abc123", "base"))
            # Deleting one file within requested prefix invalidates completeness
            (cdir / "00002.pth").unlink()
            self.assertFalse(_cache_complete(cdir, 4, "abc123", "base"))


if __name__ == "__main__":
    unittest.main()
