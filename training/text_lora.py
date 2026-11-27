"""Online BF16 text LoRA with frozen linear weights kept on the CPU.

Frozen linear's backward reloads its weight rather than saving a GPU copy.
Only frozen weights use this function; the PEFT LoRA path remains ordinary
PyTorch autograd. Do not call .to(cuda) on the whole encoder after setup.
"""
from functools import wraps
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(weight)
        ctx.input_dtype = x.dtype
        return F.linear(x, weight.to(x.device, x.dtype), None if bias is None else bias.to(x.device, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        result = F.linear(grad, weight.to(grad.device, grad.dtype).t()) if ctx.needs_input_grad[0] else None
        return result, None, None


class CPUFrozenLinear(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        if linear.weight.requires_grad or (linear.bias is not None and linear.bias.requires_grad):
            raise ValueError('Only frozen linear layers may be CPU offloaded')
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = torch.nn.Parameter(linear.weight.detach().cpu(), requires_grad=False)
        self.bias = None if linear.bias is None else torch.nn.Parameter(linear.bias.detach().cpu(), requires_grad=False)

    def forward(self, x):
        return _FrozenLinear.apply(x, self.weight, self.bias)


def offload_frozen_linears(model, device):
    """Keep PEFT A/B on device, frozen linear matrices on CPU, small layers on device."""
    replaced = []
    for name, child in list(model.named_modules()):
        if isinstance(child, torch.nn.Linear) and not child.weight.requires_grad:
            if child.bias is not None and child.bias.requires_grad:
                raise ValueError('Mixed frozen/trainable linear unsupported')
            model.set_submodule(name, CPUFrozenLinear(child))
            replaced.append(name)
    frozen_ids = {id(p) for m in model.modules() if isinstance(m, CPUFrozenLinear) for p in m.parameters()}
    for p in model.parameters():
        if id(p) not in frozen_ids:
            p.data = p.data.to(device)
    for parent in model.modules():
        for name, buffer in parent.named_buffers(recurse=False):
            parent._buffers[name] = buffer.to(device)
    return replaced


def checkpoint_blocks(blocks):
    for block in blocks:
        if hasattr(block, '_part_edit_text_forward'):
            continue
        original = block.forward
        @wraps(original)
        def forward(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)
        block._part_edit_text_forward = original
        block.forward = forward


def attach_text_adapter(model, targets, rank, device, blocks):
    from peft import LoraConfig, inject_adapter_in_model
    base_dtype=next(model.parameters()).dtype
    model.requires_grad_(False)
    config = LoraConfig(r=rank, lora_alpha=rank, target_modules=targets, lora_dropout=0.0,
                        bias='none', init_lora_weights=True)
    inject_adapter_in_model(config, model)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data=parameter.data.to(dtype=base_dtype)
    matched = [n for n, _ in model.named_modules() if n.endswith('.lora_A.default')]
    if not matched:
        raise RuntimeError('No text LoRA target modules matched')
    # Stable conditions across train/inference: freeze stochastic base dropout.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        # T5Attention uses F.dropout with a scalar probability.
        if isinstance(getattr(module,'dropout',None),float):
            module.dropout=0.0
    count = offload_frozen_linears(model, device)
    checkpoint_blocks(blocks)
    return {'lora_layers': len(matched), 'offloaded_linear_layers': len(count),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'adapter_dtypes':sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})}


class OnlineTextLoRA(torch.nn.Module):
    def __init__(self, clip, t5, tokenizer_1, tokenizer_2, rank=16, device='cuda'):
        super().__init__()
        self.clip, self.t5 = clip, t5
        self.tokenizer_1, self.tokenizer_2 = tokenizer_1, tokenizer_2
        self.device = torch.device(device)
        self.rank = rank
        self.info = {
            'clip': attach_text_adapter(clip, ['to_q', 'to_k', 'to_v', 'to_out'], rank, device, clip.encoders),
            't5': attach_text_adapter(t5, ['q', 'k', 'v', 'o'], rank, device, t5.encoder.block),
            'precision': 'BF16 base and LoRA; frozen linear weights on CPU; BF16 GPU computation',
            'dropout': 0.0,
            't5_length': 512, 'clip_length': 77,
        }

    def forward(self, prompt, sequence_length=512):
        if sequence_length != 512:
            raise ValueError('Controlled text baseline fixes T5 sequence length at 512')
        clip_ids = self.tokenizer_1(prompt, return_tensors='pt', padding='max_length', max_length=77,
                                    truncation=True).input_ids.to(self.device)
        t5_ids = self.tokenizer_2(prompt, return_tensors='pt', padding='max_length', max_length=sequence_length,
                                truncation=True).input_ids.to(self.device)
        pooled, _ = self.clip(clip_ids)
        prompt_emb = self.t5(t5_ids)
        if torch.is_grad_enabled() and (not pooled.requires_grad or not prompt_emb.requires_grad):
            raise RuntimeError('Online text features are detached from trainable text adapters')
        return {'prompt_emb': prompt_emb, 'pooled_prompt_emb': pooled,
                'text_ids': torch.zeros(prompt_emb.shape[0], sequence_length, 3,
                                        device=self.device, dtype=prompt_emb.dtype)}


def load_online_text(model_root, rank=16, device='cuda'):
    from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig
    base = Path(model_root)/'black-forest-labs/FLUX.1-dev'
    pipe = FluxImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device='cpu',
        model_configs=[ModelConfig(path=str(base/'text_encoder/model.safetensors')),
                       ModelConfig(path=[str(base/'text_encoder_2/model-00001-of-00002.safetensors'),
                                         str(base/'text_encoder_2/model-00002-of-00002.safetensors')])],
        tokenizer_1_config=ModelConfig(path=str(base/'tokenizer')),
        tokenizer_2_config=ModelConfig(path=str(base/'tokenizer_2')))
    return OnlineTextLoRA(pipe.text_encoder_1, pipe.text_encoder_2, pipe.tokenizer_1, pipe.tokenizer_2,
                          rank=rank, device=device)


def online_inputs(cached, encoder):
    """Never allow previously cached text embeddings to enter this baseline."""
    shared, positive, _ = cached
    if not isinstance(positive.get('prompt'), str) or not positive['prompt'].strip():
        raise ValueError('A raw prompt string is required for online text training')
    shared = {k: v for k, v in shared.items() if k not in ('prompt_emb', 'pooled_prompt_emb', 'text_ids')}
    positive = {k: v for k, v in positive.items() if k not in ('prompt_emb', 'pooled_prompt_emb', 'text_ids')}
    positive.update(encoder(positive['prompt'], sequence_length=shared.get('t5_sequence_length', 512)))
    return shared, positive, {}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def export_bundle(model, path):
    from safetensors.torch import save_file
    from train import flux_train
    from checkpoints import trainable_state
    path = Path(path)
    if path.exists():
        raise ValueError('Checkpoint bundle already exists')
    temporary = path.with_name(path.name+'.partial')
    temporary.mkdir(parents=True)
    groups = {'dit': {}, 'clip': {}, 't5': {}}
    for name, tensor in trainable_state(model).items():
        if name.startswith('flux.pipe.dit.'):
            groups['dit'][name.removeprefix('flux.pipe.dit.')] = tensor
        elif name.startswith('text.clip.'):
            groups['clip'][name.removeprefix('text.clip.')] = tensor
        elif name.startswith('text.t5.'):
            groups['t5'][name.removeprefix('text.t5.')] = tensor
        else:
            raise ValueError(f'Unexpected trainable parameter: {name}')
    groups['dit'] = flux_train.convert_lora_format(groups['dit'])
    manifest = {'schema_version': 1, 'method': 'text_lora', 'text_rank': model.text.rank,
                'dit_rank': model.dit_rank, 'text_precision': 'bf16', 'files': {}}
    for name, state in groups.items():
        if not state:
            raise ValueError(f'Missing checkpoint group: {name}')
        filename = name+'.safetensors'
        save_file(state, str(temporary/filename))
        manifest['files'][name] = {'path': filename, 'sha256': digest(temporary/filename), 'tensors': len(state)}
    (temporary/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    temporary.rename(path)


def inspect_bundle(path):
    path = Path(path)
    data = json.loads((path/'manifest.json').read_text())
    if data.get('schema_version') != 1 or data.get('method') != 'text_lora' or data.get('text_precision') != 'bf16':
        raise ValueError('Not a BF16 text-LoRA checkpoint bundle')
    if set(data.get('files', {})) != {'dit', 'clip', 't5'}:
        raise ValueError('All three LoRA checkpoints are required')
    for name, spec in data['files'].items():
        if spec['path'] != name+'.safetensors' or digest(path/spec['path']) != spec['sha256']:
            raise ValueError(f'Checkpoint path/checksum mismatch: {name}')
    return data


def load_text_weights(text, path):
    from safetensors.torch import load_file
    data = inspect_bundle(path)
    if text.rank != data['text_rank']:
        raise ValueError('Text rank mismatch')
    for name in ('clip', 't5'):
        module = getattr(text, name)
        parameters = {n: p for n, p in module.named_parameters() if p.requires_grad}
        weights = load_file(str(Path(path)/data['files'][name]['path']))
        if weights.keys() != parameters.keys():
            raise ValueError(f'{name} adapter key mismatch')
        with torch.no_grad():
            for key, value in weights.items():
                parameter = parameters[key]
                if value.shape != parameter.shape or value.dtype != parameter.dtype:
                    raise ValueError(f'{name} adapter tensor mismatch: {key}')
                parameter.copy_(value.to(parameter.device))
    return data
