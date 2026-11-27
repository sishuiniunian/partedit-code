import random
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'))
from checkpoints import save_state,restore_state,trainable_state


class TrainingStateTests(unittest.TestCase):
    def test_full_state_reproduces_continuation(self):
        def create(seed):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            m=torch.nn.Linear(3,2)
            o=torch.optim.AdamW(m.parameters(),lr=0.01)
            s=torch.optim.lr_scheduler.ConstantLR(o,factor=1.0,total_iters=1)
            return m,o,s
        def step(m,o,s):
            x=torch.randn(4,3)*random.random()*np.random.rand()
            loss=m(x).square().mean();o.zero_grad();loss.backward();o.step();s.step()
            return loss.item()
        contract={'base':'fixed','data':'fixed'}
        with tempfile.TemporaryDirectory() as d:
            m,o,s=create(42)
            for _ in range(3):step(m,o,s)
            path=Path(d)/'state.pt';save_state(path,m,o,s,3,contract)
            losses=[step(m,o,s) for _ in range(2)];expected=trainable_state(m)
            n,p,t=create(999)
            self.assertEqual(restore_state(path,n,p,t,contract),3)
            self.assertEqual(losses,[step(n,p,t) for _ in range(2)])
            for key,value in expected.items():self.assertTrue(torch.equal(value,trainable_state(n)[key]))
            with self.assertRaises(ValueError):restore_state(path,n,p,t,{'base':'changed'})


if __name__=='__main__':unittest.main()
