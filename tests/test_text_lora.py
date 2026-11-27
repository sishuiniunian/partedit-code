import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.bootstrap import configure
configure()
import torch
from text_lora import CPUFrozenLinear, OnlineTextLoRA, online_inputs, digest, inspect_bundle, load_text_weights
from text_train import sample_index


class Tokenizer:
    def __call__(self, prompt, max_length, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[ord(c)%31 for c in (prompt+' ' * max_length)[:max_length]]]))


def tiny_text():
    from diffsynth.models.flux_text_encoder_clip import FluxTextEncoderClip
    from transformers import T5Config, T5EncoderModel
    class Encoder(T5EncoderModel):
        def forward(self, input_ids):
            return super().forward(input_ids=input_ids).last_hidden_state
    clip = FluxTextEncoderClip(embed_dim=32, vocab_size=32, num_encoder_layers=2, encoder_intermediate_size=64)
    t5 = Encoder(T5Config(vocab_size=32, d_model=32, d_ff=64, num_layers=2, num_heads=4, d_kv=8, dropout_rate=0.1))
    return OnlineTextLoRA(clip, t5, Tokenizer(), Tokenizer(), rank=2, device='cpu')


class TextLoRATests(unittest.TestCase):
    def test_frozen_offload_linear_matches_outputs_and_input_gradients(self):
        torch.manual_seed(21)
        linear = torch.nn.Linear(7, 5, dtype=torch.float64).requires_grad_(False)
        wrapped = CPUFrozenLinear(linear)
        x = torch.randn(2,3,7,dtype=torch.float64,requires_grad=True)
        y = x.detach().clone().requires_grad_()
        weight = torch.randn(2,3,5,dtype=torch.float64)
        a, b = linear(x), wrapped(y)
        (a*weight).sum().backward(); (b*weight).sum().backward()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
        self.assertIsNone(wrapped.weight.grad)
        with self.assertRaises(ValueError):CPUFrozenLinear(torch.nn.Linear(2,2))

    def test_online_text_ignores_poisoned_cache_and_both_adapters_get_gradients(self):
        torch.manual_seed(42)
        text = tiny_text().train()
        poisoned = torch.full((1,),float('nan'))
        cached = ({'t5_sequence_length':512,'fill_condition':torch.ones(1)},
                  {'prompt':'Recolor #A135F0','prompt_emb':poisoned,'pooled_prompt_emb':poisoned},
                  {'prompt_emb':poisoned})
        shared, positive, negative = online_inputs(cached,text)
        self.assertEqual(negative,{})
        self.assertTrue(torch.isfinite(positive['prompt_emb']).all())
        self.assertTrue(torch.isfinite(positive['pooled_prompt_emb']).all())
        self.assertTrue(positive['prompt_emb'].requires_grad)
        self.assertTrue(positive['pooled_prompt_emb'].requires_grad)
        repeated=text(cached[1]['prompt'])
        torch.testing.assert_close(positive['prompt_emb'],repeated['prompt_emb'],rtol=0,atol=0)
        torch.testing.assert_close(positive['pooled_prompt_emb'],repeated['pooled_prompt_emb'],rtol=0,atol=0)
        loss = (positive['prompt_emb']*torch.randn_like(positive['prompt_emb'])).mean()
        loss += (positive['pooled_prompt_emb']*torch.randn_like(positive['pooled_prompt_emb'])).mean()
        loss.backward()
        for model in (text.t5,text.clip):
            grads = [p.grad.abs().sum().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
            self.assertGreater(sum(grads),0)
            self.assertTrue(all(not p.requires_grad for m in model.modules() if isinstance(m,CPUFrozenLinear) for p in m.parameters()))
        self.assertTrue(torch.isnan(cached[1]['prompt_emb']).all())
        with self.assertRaises(ValueError):online_inputs(({}, {}, {}),text)

    def test_three_part_checkpoint_required_and_text_weights_reload(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);text=tiny_text()
            manifest={'schema_version':1,'method':'text_lora','text_precision':'bf16','text_rank':2,'files':{}}
            for name in ('dit','t5','clip'):
                weights={'dummy':torch.ones(1)} if name=='dit' else {n:p.detach().clone() for n,p in getattr(text,name).named_parameters() if p.requires_grad}
                save_file(weights,str(path/(name+'.safetensors')))
                manifest['files'][name]={'path':name+'.safetensors','sha256':digest(path/(name+'.safetensors'))}
            (path/'manifest.json').write_text(json.dumps(manifest))
            for parameter in text.parameters():
                if parameter.requires_grad:
                    with torch.no_grad():parameter.add_(1)
            load_text_weights(text,path)
            self.assertTrue(all(p.abs().max()==0 for n,p in text.named_parameters() if 'lora_B' in n))
            (path/'clip.safetensors').write_bytes(b'tampered')
            with self.assertRaises(ValueError):inspect_bundle(path)
            manifest['files'].pop('clip');(path/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):inspect_bundle(path)

    def test_distributed_sampler_is_reproducible_and_covers_real_examples(self):
        first=[sample_index(11,8,0,r,42) for r in range(8)]
        second=[sample_index(11,8,1,r,42) for r in range(8)]
        self.assertEqual(len(set(first)),8)
        self.assertEqual(set(first+second),set(range(11)))
        self.assertEqual(second,[sample_index(11,8,1,r,42) for r in range(8)])
        self.assertNotEqual(first,[sample_index(11,8,2,r,42) for r in range(8)])
        self.assertTrue(all(sample_index(1,8,0,r,42)==0 for r in range(8)))


if __name__=='__main__':unittest.main()
