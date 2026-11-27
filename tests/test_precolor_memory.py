from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'training'))
from common.precolor import precolor
from common.bootstrap import configure
configure()
from memory_policy import install_checkpoint_policy


class PrecolorMemoryTests(unittest.TestCase):
    def test_rgb_paint_is_exact_and_outside_is_unchanged(self):
        source=np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3)
        mask=np.zeros((8,8),np.uint8);mask[2:5,3:7]=255
        result=np.array(precolor(Image.fromarray(source),Image.fromarray(mask),[12,34,56]))
        self.assertTrue(np.array_equal(result[mask==0],source[mask==0]))
        self.assertTrue(np.all(result[mask!=0]==[12,34,56]))
        self.assertTrue(np.array_equal(source,np.arange(8*8*3,dtype=np.uint8).reshape(8,8,3)))

    def test_lab_variant_preserves_outside_and_approximate_lightness(self):
        from skimage.color import rgb2lab
        source=np.full((8,8,3),128,np.uint8)
        mask=np.zeros((8,8),np.uint8);mask[2:5,2:5]=255
        result=np.array(precolor(Image.fromarray(source),Image.fromarray(mask),[140,150,160],'lab_ab'))
        self.assertTrue(np.array_equal(result[mask==0],source[mask==0]))
        lightness=np.abs(rgb2lab(result)[...,0]-rgb2lab(source)[...,0])
        self.assertLess(float(lightness.max()),0.5)

    def test_invalid_geometry_and_rgb_are_rejected(self):
        image=Image.new('RGB',(8,8))
        with self.assertRaises(ValueError):precolor(image,Image.new('L',(7,8)),[1,2,3])
        with self.assertRaises(ValueError):precolor(image,Image.new('L',(8,8)),[1,2,999])

    def test_selective_checkpointing_keeps_forward_and_gradients(self):
        import diffsynth.pipelines.flux_image as flux
        from types import SimpleNamespace
        original=flux.gradient_checkpoint_forward
        marked=hasattr(flux,'_part_edit_original_checkpoint')
        self.assertFalse(marked)
        torch.manual_seed(21)
        blocks=torch.nn.ModuleList([torch.nn.Linear(4,4) for _ in range(3)])
        dit=SimpleNamespace(single_blocks=blocks,blocks=[])
        x=torch.randn(2,4,requires_grad=True)
        y=x
        for block in blocks:y=torch.tanh(block(y))
        y.sum().backward()
        expected=[p.grad.clone() for p in blocks.parameters()]
        for p in blocks.parameters():p.grad=None
        try:
            policy=install_checkpoint_policy(dit,1)
            self.assertEqual(policy['checkpointed_single_blocks'],2)
            z=x.detach().requires_grad_()
            for block in blocks:z=torch.tanh(flux.gradient_checkpoint_forward(block,True,False,z))
            z.sum().backward()
            self.assertTrue(torch.equal(z,y))
            for p,gradient in zip(blocks.parameters(),expected):self.assertTrue(torch.equal(p.grad,gradient))
            install_checkpoint_policy(dit,0)
            self.assertTrue(all(not b._part_edit_retain_activations for b in blocks))
            with self.assertRaises(ValueError):install_checkpoint_policy(dit,4)
        finally:
            flux.gradient_checkpoint_forward=original
            if hasattr(flux,'_part_edit_original_checkpoint'):del flux._part_edit_original_checkpoint
