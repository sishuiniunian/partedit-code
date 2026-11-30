#!/usr/bin/env python3
"""Joint DiT/T5/CLIP LoRA training with verified image cache and online text."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.bootstrap import configure, configure_models
from common.progress import ProgressTracker
configure()
import numpy as np
import torch
import torch.distributed as dist
from accelerate.utils import set_seed
import train as existing
from checkpoints import trainable_state, cpu_tree
from text_lora import load_online_text, online_inputs, digest, export_bundle
from memory_policy import install_checkpoint_policy

TARGETS = 'a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp'


def sample_index(count, world, step, rank, seed):
    if count < 1 or world < 1 or not 0 <= rank < world:
        raise ValueError('Invalid sampler dimensions')
    steps = math.ceil(count/world)
    epoch, offset = divmod(step, steps)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    order = (order*math.ceil(steps*world/count))[:steps*world]
    return order[offset*world+rank]


class TextTrainingModel(torch.nn.Module):
    def __init__(self, model_root, device, dit_rank=32, text_rank=16, retained_blocks=0):
        super().__init__()
        spec = 'black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors'
        self.dit_rank = dit_rank
        self.flux = existing.flux_train.FluxTrainingModule(model_id_with_origin_paths=spec,
            tokenizer_1_path=str(model_root/'black-forest-labs/FLUX.1-dev/tokenizer'),
            tokenizer_2_path=str(model_root/'black-forest-labs/FLUX.1-dev/tokenizer_2'),
            lora_base_model='dit', lora_target_modules=TARGETS, lora_rank=dit_rank,
            use_gradient_checkpointing=True, fp8_models=spec, task='sft:train', device=device)
        self.flux.pipe.flux_fill_keep_source = True
        self.memory_policy = install_checkpoint_policy(self.flux.pipe.dit, retained_blocks)
        self.text = load_online_text(model_root, rank=text_rank, device=device)
        self.last_features = None

    def forward(self, cached):
        shared, positive, negative = online_inputs(cached, self.text)
        self.last_features = {k: positive[k] for k in ('prompt_emb', 'pooled_prompt_emb')}
        for value in self.last_features.values():
            value.retain_grad()
        shared.update(rand_device=self.flux.pipe.device, use_gradient_checkpointing=True,
                      use_gradient_checkpointing_offload=False)
        return self.flux({}, inputs=(shared, positive, negative))


def parameter_groups(model, dit_lr, text_lr):
    grouped = {'dit': [], 't5': [], 'clip': []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group = 'dit' if name.startswith('flux.pipe.dit.') else 't5' if name.startswith('text.t5.') else 'clip' if name.startswith('text.clip.') else None
        if group is None or 'lora_' not in name:
            raise ValueError(f'Unexpected trainable parameter: {name}')
        grouped[group].append(parameter)
    if any(not values for values in grouped.values()):
        raise ValueError('DiT, T5 and CLIP must all have trainable LoRA parameters')
    return [{'params': values, 'lr': dit_lr if name=='dit' else text_lr, 'name': name}
            for name, values in grouped.items()]


def local_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state()}


def save_training_state(path, model, optimizer, scheduler, step, contract, rank, world):
    states = [None]*world if rank == 0 else None
    if world > 1:
        dist.gather_object(local_rng(), states, dst=0)
    else:
        states = [local_rng()]
    if rank == 0:
        if path.exists():
            raise ValueError('Training checkpoint already exists')
        state = {'schema_version': 1, 'kind': 'joint_text_lora_training_state', 'step': step,
                 'contract': contract, 'model': trainable_state(model),
                 'parameter_order': [n for n,p in model.named_parameters() if p.requires_grad],
                 'optimizer': cpu_tree(optimizer.state_dict()), 'scheduler': scheduler.state_dict(),
                 'rng_by_rank': states}
        partial = path.with_suffix('.partial')
        torch.save(state, partial); partial.replace(path)
    if world > 1:
        dist.barrier()


def restore_training_state(path, model, optimizer, scheduler, contract, rank):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('kind') != 'joint_text_lora_training_state' or state.get('schema_version') != 1 or state['contract'] != contract:
        raise ValueError('Text training resume contract mismatch')
    parameters = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if list(parameters) != state['parameter_order'] or parameters.keys() != state['model'].keys():
        raise ValueError('Trainable layout mismatch')
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = state['model'][name]
            if value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError('Trainable tensor mismatch')
            parameter.copy_(value.to(parameter.device))
    optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
    rng = state['rng_by_rank'][rank]
    random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
    torch.cuda.set_rng_state(rng['cuda'])
    return int(state['step'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--metadata',type=Path,help='Expected ordered sample IDs and raw prompts; no images are decoded')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-updates', type=int)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--save-at', type=int, nargs='*', default=[])
    p.add_argument('--save-every', type=int, default=0)
    p.add_argument('--resume-state', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dit-rank', type=int, default=32)
    p.add_argument('--text-rank', type=int, default=16)
    p.add_argument('--dit-lr', type=float, default=1e-4)
    p.add_argument('--text-lr', type=float, default=5e-5)
    p.add_argument('--memory-budget-gib', type=float, default=22.0)
    p.add_argument('--uncheckpointed-single-blocks', type=int, default=0)
    args = p.parse_args()
    world = int(os.environ.get('WORLD_SIZE', '1')); rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if args.output.exists() or args.epochs<1 or (args.max_updates is not None and args.max_updates<1):
        raise ValueError('Use a new output directory and positive training budget')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    total = torch.cuda.get_device_properties(device).total_memory
    reserve = int((0.5 if total <= 26 * 1024**3 else 1.0) * 1024**3)
    budget = min(int(args.memory_budget_gib*1024**3), int(total * 0.94))
    if budget>=total or torch.cuda.mem_get_info(device)[0]<budget+reserve:
        raise RuntimeError('Insufficient free VRAM for requested budget plus reserve')
    torch.cuda.set_per_process_memory_fraction(budget/total, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if world>1:
        dist.init_process_group('nccl')
    set_seed(args.seed)
    model_root = configure_models()
    from common.paths import resolve_under
    provenance = json.loads((args.cache/'cache_manifest.json').read_text())
    if provenance.get('validation')!='vae_and_mask_verified' or provenance.get('method','sca_v1')!='sca_v1':
        raise ValueError('Text baseline requires verified, unpainted source-image cache')
    files = [resolve_under(args.cache, item['file']) for item in provenance['samples']]
    if not files:
        raise ValueError('Empty training cache')
    expected=None
    if args.metadata:
        expected=[json.loads(line) for line in args.metadata.read_text().splitlines() if line.strip()]
        if [item['sample_id'] for item in expected] != [item['sample_id'] for item in provenance['samples']]:
            raise ValueError('Cache and training manifest IDs/order differ')
    # Hash once on rank zero; all ranks receive the same immutable-data contract.
    payload = [None]
    if rank==0:
        try:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(files)))) as pool:
                hashes = list(pool.map(digest, files))
            if hashes != [item['sha256'] for item in provenance['samples']]:
                raise ValueError('Cache checksum mismatch')
            base = model_root/'black-forest-labs'
            names = ['FLUX.1-Fill-dev/flux1-fill-dev.safetensors', 'FLUX.1-dev/text_encoder/model.safetensors',
                     'FLUX.1-dev/text_encoder_2/model-00001-of-00002.safetensors',
                     'FLUX.1-dev/text_encoder_2/model-00002-of-00002.safetensors']
            print('Hashing frozen DiT, CLIP and T5 bases...', flush=True)
            payload[0] = {'cache_hashes': hashes, 'base_hashes': {name:digest(base/name) for name in names}}
        except Exception as exc:
            payload[0] = {'error': repr(exc)}
    if world>1:
        dist.broadcast_object_list(payload, src=0)
    if 'error' in payload[0]:
        raise ValueError(payload[0]['error'])
    contract = dict(payload[0], method='text_lora', seed=args.seed, world_size=world, dit_rank=args.dit_rank,
                    text_rank=args.text_rank, dit_lr=args.dit_lr, text_lr=args.text_lr, dropout=0.0,
                    text_precision='bf16', text_length=512, image_cache_only=True,
                    data_order='seeded_epoch_shuffle_padded_to_world_size',
                    retained_blocks=args.uncheckpointed_single_blocks, torch=torch.__version__,
                    metadata_sha256=digest(args.metadata) if args.metadata else None,
                    code_hashes={name:digest(ROOT/name) for name in ('training/text_lora.py','training/text_train.py')})
    model = TextTrainingModel(model_root, device, args.dit_rank, args.text_rank, args.uncheckpointed_single_blocks)
    model.train()
    groups = parameter_groups(model, args.dit_lr, args.text_lr)
    counts = {group['name']:sum(p.numel() for p in group['params']) for group in groups}
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=1)
    wrapped = model
    if world>1:
        model._ddp_params_and_buffers_to_ignore = [n for n,p in model.named_parameters() if not p.requires_grad]
        model._ddp_params_and_buffers_to_ignore += [n for n,_ in model.named_buffers()]
        wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                    broadcast_buffers=False, gradient_as_bucket_view=True)
    set_seed(args.seed+rank)
    step = restore_training_state(args.resume_state, model, optimizer, scheduler, contract, rank) if args.resume_state else 0
    maximum = args.max_updates or args.epochs*math.ceil(len(files)/world)
    if step>=maximum:
        raise ValueError('Resume step must be below target')
    if rank==0:
        args.output.mkdir(parents=True)
    if world>1:
        dist.barrier()
    before = {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n}
    torch.cuda.reset_peak_memory_stats()
    progress = ProgressTracker(
        total_units=maximum,
        stage_name='train_text_lora',
        progress_file=(args.output / 'progress.json') if rank == 0 else None,
        completed_offset=step,
        extra={'world_size': world, 'epochs': args.epochs},
    )
    logs = []; started = time.monotonic()
    while step<maximum:
        index = sample_index(len(files), world, step, rank, args.seed)
        cached = torch.load(files[index], map_location='cpu', weights_only=False)
        if expected is not None and cached[1].get('prompt')!=expected[index]['prompt']:
            raise ValueError('Cached raw prompt differs from training manifest')
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); tick = time.monotonic()
        loss = wrapped(copy.deepcopy(cached))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        torch.cuda.synchronize(); forward_seconds = time.monotonic()-tick; tick = time.monotonic()
        loss.backward()
        norms = {}
        for group in groups:
            values = [p.grad.float().square().sum() for p in group['params'] if p.grad is not None]
            norm = torch.stack(values).sum().sqrt().item() if values else 0.0
            if not 0<norm<float('inf'):
                raise RuntimeError(f'{group["name"]} LoRA gradients are zero/nonfinite')
            norms[group['name']] = norm
        feature_norms = {name:float(value.grad.float().norm()) if value.grad is not None else 0.0
                         for name,value in model.last_features.items()}
        if any(not 0<v<float('inf') for v in feature_norms.values()):
            raise RuntimeError('Loss failed to reach online text features')
        torch.cuda.synchronize(); backward_seconds = time.monotonic()-tick; tick = time.monotonic()
        optimizer.step(); scheduler.step(); step+=1
        torch.cuda.synchronize()
        item = {'step':step, 'rank':rank, 'sample_index':index, 'loss':float(loss.detach()),
                'gradient_norms':norms, 'feature_gradient_norms':feature_norms,
                'learning_rates':{g['name']:g['lr'] for g in optimizer.param_groups},
                'forward_seconds':forward_seconds, 'backward_seconds':backward_seconds,
                'optimizer_seconds':time.monotonic()-tick, 'cached_text_embeddings_ignored':True}
        logs.append(item)
        with (args.output/f'loss-rank-{rank}.jsonl').open('a') as handle:
            handle.write(json.dumps(item)+'\n')
        if rank==0:
            snap = progress.update(step, extra={'loss': item['loss']})
            item.update(progress_pct=snap['progress_pct'], elapsed_human=snap['elapsed_human'],
                        eta_seconds=snap['eta_seconds'], eta_human=snap['eta_human'])
            print(json.dumps(item), flush=True)
            if step == 1 or step % 10 == 0 or step == maximum:
                print(progress.format_line(snap), flush=True)
        if step in args.save_at or (args.save_every and step%args.save_every==0) or step==maximum:
            save_training_state(args.output/f'state-{step}.pt', model, optimizer, scheduler, step, contract, rank, world)
            if rank==0:
                export_bundle(model, args.output/f'step-{step}')
            if world>1:
                dist.barrier()
    changed = {}
    parameters = dict(model.named_parameters())
    for name,prefix in (('dit','flux.pipe.dit.'), ('t5','text.t5.'), ('clip','text.clip.')):
        changed[name] = any(not torch.equal(value, parameters[key].detach().cpu()) for key,value in before.items() if key.startswith(prefix))
    if not all(changed.values()):
        raise RuntimeError(f'LoRA B parameters failed to update: {changed}')
    report = {'status':'passed', 'method':'text_lora', 'completed_updates':step, 'updates_this_process':len(logs),
              'world_size':world, 'rank':rank, 'trainable_parameters':counts, 'weights_changed':changed,
              'text_info':model.text.info, 'memory_policy':model.memory_policy,
              'memory_budget_gib':args.memory_budget_gib, 'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
              'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3, 'seconds':time.monotonic()-started,
              'contract':contract, 'losses':[item['loss'] for item in logs], 'cached_text_embeddings_ignored':True}
    (args.output/f'training_report_rank_{rank}.json').write_text(json.dumps(report, indent=2)+'\n')
    if world>1:
        dist.barrier(); dist.destroy_process_group()
    if rank==0:
        progress.update(step, status='completed')
        print(json.dumps({'status':'passed','completed_updates':step,'parameters':counts}), flush=True)


if __name__=='__main__':
    main()
