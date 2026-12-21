"""CPU tests for the memory policy, sampler, GPU telemetry and session filtering."""
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from runtime import ActivationBudget, GIB, MIB, batch_order, cap_gib, check_device, load_slots
from monitor import devices
from performance import summarize, stats


class RuntimeTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(cap_gib(22*GIB,21),20)
        self.assertEqual(cap_gib(48*GIB,21),21)
        for request in (22, 17, float('nan')):
            with self.assertRaises(ValueError):
                cap_gib(24*GIB,request)
        with self.assertRaises(RuntimeError):
            cap_gib(19*GIB,21)
        check_device(2*GIB,24*GIB)
        for free,total in [(GIB,24*GIB),(25*GIB,48*GIB),(900*MIB,23*GIB)]:
            with self.assertRaises(MemoryError):
                check_device(free,total)

    def test_activation(self):
        b=ActivationBudget(21,18)
        b.begin(8*GIB,14*GIB,warmup=True)
        self.assertFalse(b.retain(0,14*GIB))
        b.begin(8*GIB,14*GIB)
        self.assertTrue(b.retain(0,14*GIB))
        self.assertFalse(b.retain(0,18*GIB))
        self.assertTrue(b.feedback(20.2*GIB,20.4*GIB))
        self.assertEqual(b.target,17)
        b.disabled=True
        b.begin(8*GIB,14*GIB)
        self.assertFalse(b.retain(0,14*GIB))

    def test_checkpoint_gradients(self):
        import torch
        from unittest.mock import patch
        from copy import deepcopy
        from torch import nn
        torch.manual_seed(42)
        base=nn.Module()
        base.transformer_blocks=nn.ModuleList([nn.Linear(8,8) for _ in range(3)])
        switched=deepcopy(base)
        budget=ActivationBudget(21,17)
        budget.install(switched,'q21')
        budget.begin(9*GIB,13*GIB)
        def step(model):
            x=torch.arange(8,dtype=torch.float32)
            for block in model.transformer_blocks:
                x=block(input=x).tanh()
            x.sum().backward()
            return x
        with patch.object(torch.cuda,'memory_allocated',side_effect=[13*GIB,14*GIB,17*GIB,17*GIB]):
            torch.testing.assert_close(step(base),step(switched),atol=0,rtol=0)
        self.assertEqual((budget.kept,budget.recomputed),(1,2))
        for x,y in zip(base.parameters(),switched.parameters()):
            torch.testing.assert_close(x.grad,y.grad,atol=0,rtol=0)

    def test_loading(self):
        self.assertEqual([load_slots(x*GIB,8) for x in [48,128,192,256,512]],[1,1,2,3,4])
        self.assertEqual(load_slots(512*GIB,2),2)

    def test_sampling(self):
        padded=list(range(8343))+[0]
        shapes=['square']*4230+['bulk']*4113
        output=batch_order(padded,shapes,8,42)
        self.assertEqual(Counter(padded),Counter(output))
        self.assertEqual(output,batch_order(padded,shapes,8,42))
        self.assertNotEqual(output,batch_order(padded,shapes,8,43))
        mixed=sum(len({shapes[i] for i in output[j:j+8]})>1 for j in range(0,len(output),8))
        self.assertEqual(mixed,1)

    def test_telemetry(self):
        self.assertEqual(stats([1, 2])['p95'], 2)
        raw='0, GPU-abc, NVIDIA GeForce RTX 4090, 24564, 20480, 93, 42, 73, 331.2'
        card=next(devices(raw))
        self.assertEqual((card['uuid'],card['free_MiB'],card['util_pct']),('abc',4084,93))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            samples=[dict(session='now',gpus=[dict(card,event='loading',util_pct=0)]),
                     dict(session='now',gpus=[dict(card,event='training')])]
            (root/'devices.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))
            events=[dict(session=s,uuid='abc',event='training',seconds=i,avg_images_sec=2,
                         step_reserved_peak_MiB=18000) for i,s in enumerate(['old','now','now'])]
            (root/'rank0.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in events))
            d=summarize(root,'now')['ranks']['rank0']
            self.assertEqual(d['steps'],2)
            self.assertEqual(d['training_util_pct']['mean'],93)
            self.assertEqual(d['all_util_pct']['mean'],46.5)
            self.assertEqual(d['seconds']['n'],1)


if __name__=='__main__':
    unittest.main()
