#!/usr/bin/env python3
"""Plan or run all 7 controlled baseline experiments using standard manifests."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.manifests import load_records, write_records
from common.paths import resource_paths, resolve_under

EXPERIMENTS = (
    'exp07_sca_v1',
    'exp08_sca_v2',
    'exp01_rgb_precolor',
    'exp02_text_lora',
    'exp03_paint_anything',
    'exp04_color_token',
    'exp05_controlnet',
    'exp06_vae_swatch',
)

MODEL_SPECS = (
    'black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors,'
    'black-forest-labs/FLUX.1-dev:text_encoder/model.safetensors,'
    'black-forest-labs/FLUX.1-dev:text_encoder_2/*.safetensors,'
    'black-forest-labs/FLUX.1-dev:ae.safetensors'
)
DIT_ONLY_SPEC = 'black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors'
FP8 = (
    'black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors,'
    'black-forest-labs/FLUX.1-dev:text_encoder_2/*.safetensors'
)
TARGETS = (
    'a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,'
    'a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp'
)


def plan(args):
    if args.exp not in EXPERIMENTS:
        raise ValueError(f'Unknown experiment {args.exp!r}. Implemented: {", ".join(EXPERIMENTS)}')
    import yaml

    config = yaml.safe_load((ROOT / 'configs/experiments' / f'{args.exp}.yaml').read_text(encoding='utf-8'))
    paths = resource_paths(args.resources)
    purpose = args.task if args.action == 'plan' else args.action
    split = args.split or ('train' if purpose == 'train' else 'test')
    dataset = paths['datasets'] / config['dataset']
    manifest = dataset / 'manifests' / f'{split}.jsonl'
    rows = load_records(manifest, dataset, purpose, args.limit)
    if args.processes < 1:
        raise ValueError('processes must be positive')
    epochs = args.epochs if args.epochs is not None else config['training']['epochs']
    if epochs < 1:
        raise ValueError('epochs must be positive')
    conversion = dataset / 'metadata/conversion_report.json'
    dataset_subset = json.loads(conversion.read_text()).get('subset') if conversion.exists() else None
    if purpose == 'train' and config['training']['micro_batch_size'] != 1:
        raise ValueError('The current backend supports micro_batch_size=1 only')

    method = config['method']
    checkpoint = None
    if purpose == 'infer':
        if not args.checkpoint:
            raise ValueError('Specify --checkpoint relative to the resource root')
        checkpoint = resolve_under(paths['root'], args.checkpoint)
        if method == 'text_lora':
            from training.text_lora import inspect_bundle
            inspect_bundle(checkpoint)
        elif not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    cache_dir_arg = getattr(args, 'cache_dir', None)
    sidecar_dir_arg = getattr(args, 'sidecar_dir', None)
    anchor_pool_arg = getattr(args, 'anchor_pool_dir', None)
    start_epoch = int(getattr(args, 'start_epoch', 0) or 0)
    resume_ckpt_arg = getattr(args, 'resume_ckpt', None)

    image_cache = None
    sidecar_cache = None
    anchor_pool = None
    resume_state = None
    resume_ckpt = None

    if purpose == 'train' and method == 'text_lora':
        cache_rel = cache_dir_arg or config['image_cache']
        image_cache = resolve_under(paths['root'], cache_rel)
        cache_index = image_cache / 'cache_manifest.json'
        if args.action != 'plan':
            provenance = json.loads(cache_index.read_text(encoding='utf-8'))
            if provenance.get('validation') != 'vae_and_mask_verified' or provenance.get('method', 'sca_v1') != 'sca_v1':
                raise ValueError('Text baseline needs verified original-source image cache')
            if [item['sample_id'] for item in provenance['samples']] != [row['sample_id'] for row in rows]:
                raise ValueError('Image cache IDs/order must match this training manifest exactly')
        if getattr(args, 'resume_state', None):
            resume_state = resolve_under(paths['root'], args.resume_state)
            if not resume_state.is_file():
                raise FileNotFoundError(resume_state)
    else:
        if getattr(args, 'resume_state', None):
            raise ValueError('--resume-state is currently supported by exp02_text_lora only')
        if purpose == 'train' and cache_dir_arg:
            image_cache = resolve_under(paths['root'], cache_dir_arg)
            if args.action != 'plan' and not (image_cache / 'cache_manifest.json').is_file():
                raise FileNotFoundError(image_cache / 'cache_manifest.json')
        if purpose == 'train' and sidecar_dir_arg:
            sidecar_cache = resolve_under(paths['root'], sidecar_dir_arg)
            if args.action != 'plan' and not sidecar_cache.is_dir():
                raise FileNotFoundError(sidecar_cache)
        if purpose == 'train' and anchor_pool_arg:
            anchor_pool = resolve_under(paths['root'], anchor_pool_arg)
            if args.action != 'plan' and not anchor_pool.is_dir():
                raise FileNotFoundError(anchor_pool)
        if purpose == 'train' and resume_ckpt_arg:
            resume_ckpt = resolve_under(paths['root'], resume_ckpt_arg)
            if args.action != 'plan' and not resume_ckpt.is_file():
                raise FileNotFoundError(resume_ckpt)

    predictions = None
    if purpose == 'eval':
        if not args.predictions:
            raise ValueError('Specify --predictions relative to the resource root')
        predictions = resolve_under(paths['root'], args.predictions)
        for row in rows:
            if not (predictions / (row['sample_id'] + '.png')).is_file():
                raise FileNotFoundError(f'Missing prediction: {row["sample_id"]}')

    # Check necessary model/metric resources before any execution metadata is written.
    if args.action != 'plan':
        if purpose in ('train', 'infer'):
            from common.bootstrap import configure_models
            import os
            os.environ['PART_EDIT_RESOURCES'] = str(paths['root'])
            configure_models()
        elif not args.no_lpips:
            for name in ('alexnet-owt-7be5be79.pth', 'lpips_alex_lin.pth'):
                if not (paths['models'] / 'metrics' / name).is_file():
                    raise FileNotFoundError(name)

    run_id = args.run_id or args.exp + '_' + purpose + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Invalid run ID')
    out = paths['outputs'] / run_id
    if out.exists():
        raise ValueError(f'Output already exists; use a new --run-id: {run_id}')
    fill_manifest = out / 'inputs/fill.jsonl'

    use_cached_train = purpose == 'train' and method != 'text_lora' and image_cache is not None
    precolor_report = None
    if purpose == 'train' and method == 'rgb_precolor':
        from common.precolor import precolor
        precolor_report = {
            'mode': config['precolor_mode'],
            'files': len(rows),
            'generated': (args.action != 'plan') and not use_cached_train,
            'cached_sidecar': str(sidecar_cache) if sidecar_cache else None,
        }
        if not use_cached_train:
            condition_dir = out / 'conditions'
            for row in rows:
                source = row['flux_fill_image']
                destination = condition_dir / (row['sample_id'] + '.png')
                if args.action != 'plan':
                    from PIL import Image
                    with Image.open(resolve_under(dataset, source)) as a, Image.open(resolve_under(dataset, row['flux_fill_mask'])) as b:
                        color = re.search(r'#[0-9A-Fa-f]{6}', row['prompt']).group()
                        rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
                        condition_dir.mkdir(parents=True, exist_ok=True)
                        precolor(a, b, rgb, config['precolor_mode']).save(destination)
                row['flux_fill_image'] = str(destination)
    write_records(rows, fill_manifest)

    training = config['training']
    batch = args.processes * training['gradient_accumulation_steps']
    mem_budget = args.memory_budget_gib if getattr(args, 'memory_budget_gib', None) is not None else training.get('memory_budget_gib', 22.4)
    command = [sys.executable]

    if purpose == 'train':
        if args.processes > 1:
            command = [
                'accelerate', 'launch', '--multi_gpu', '--num_processes', str(args.processes),
                '--mixed_precision', 'bf16', '--main_process_port', str(args.port),
            ]
        if method == 'text_lora':
            command += [
                'training/text_train.py', '--cache', str(image_cache), '--output', str(out / 'lora'),
                '--metadata', str(fill_manifest), '--epochs', str(epochs),
                '--dit-rank', str(training['lora_rank']), '--text-rank', str(training['text_lora_rank']),
                '--dit-lr', str(training['learning_rate']), '--text-lr', str(training['text_learning_rate']),
                '--seed', str(training['seed']), '--save-every', str(math.ceil(len(rows) / args.processes)),
            ]
            if resume_state:
                command += ['--resume-state', str(resume_state)]
        else:
            task_mode = 'sft:train' if use_cached_train else 'sft'
            model_specs = DIT_ONLY_SPEC if use_cached_train else MODEL_SPECS
            fp8_specs = DIT_ONLY_SPEC if use_cached_train else FP8
            command += [
                'training/train.py',
                '--dataset_base_path', str(image_cache if use_cached_train else dataset),
                '--task', task_mode,
                '--data_file_keys', 'image,flux_fill_image,flux_fill_mask',
                '--extra_inputs', 'flux_fill_image,flux_fill_mask',
                '--model_id_with_origin_paths', model_specs,
                '--fp8_models', fp8_specs,
                '--output_path', str(out / 'lora'),
                '--num_epochs', str(epochs),
                '--start_epoch', str(start_epoch),
                '--learning_rate', str(training['learning_rate']),
                '--lora_base_model', 'dit',
                '--lora_target_modules', TARGETS,
                '--lora_rank', str(training['lora_rank']),
                '--seed', str(training['seed']),
                '--gradient_accumulation_steps', str(training['gradient_accumulation_steps']),
                '--max_pixels', str(training['max_pixels']),
                '--dataset_num_workers', str(training['workers']),
                '--keep_source', '--use_gradient_checkpointing',
                '--exclude_frozen_ddp', '--align_to_opensource_format', '--enable_csv_log',
            ]
            if not use_cached_train:
                command += ['--dataset_metadata_path', str(fill_manifest)]
            if resume_ckpt is not None:
                command += ['--lora_checkpoint', str(resume_ckpt)]

            # Experiment-specific switches & sidecars
            if method == 'sca_v1':
                command.append('--use_spatial_color_cond')
            elif method == 'sca_v2':
                command.append('--use_spatial_color_v2')
                if sidecar_cache is not None:
                    command += ['--shading_cache_dir', str(sidecar_cache)]
            elif method == 'rgb_precolor' and sidecar_cache is not None:
                command += ['--sidecar_cache_dir', str(sidecar_cache), '--sidecar_mode', 'precolor']
            elif method == 'implicit_color_token':
                ict = config.get('implicit_color_token') or {}
                command += [
                    '--use_implicit_color_token',
                    '--implicit_color_num_tokens', str(ict.get('num_tokens', 4)),
                    '--implicit_color_hidden_dim', str(ict.get('hidden_dim', 256)),
                ]
            elif method == 'vae_swatch':
                command.append('--use_swatch_cond')
                if sidecar_cache is not None:
                    command += ['--sidecar_cache_dir', str(sidecar_cache), '--sidecar_mode', 'swatch']
            elif method == 'color_controlnet':
                cn = config.get('color_controlnet') or {}
                command += ['--use_color_controlnet', '--controlnet_num_blocks', str(cn.get('num_blocks', 2))]
                if sidecar_cache is not None:
                    command += ['--sidecar_cache_dir', str(sidecar_cache), '--sidecar_mode', 'ctrl']
            elif method == 'paint_anything':
                pa = config.get('paint_anything') or {}
                command += [
                    '--use_paint_anything',
                    '--anchor_prob', str(pa.get('anchor_prob', 0.15)),
                    '--anchor_sigma_min', str(pa.get('anchor_sigma_min', 0.8)),
                    '--anchor_resolution', str(pa.get('anchor_resolution', 512)),
                    '--anchor_min_rgb_dist', str(pa.get('anchor_min_rgb_dist', 30.0)),
                ]
                if sidecar_cache is not None:
                    command += ['--sidecar_cache_dir', str(sidecar_cache), '--sidecar_mode', 'paint_anything_prompt']
                if anchor_pool is not None:
                    command += ['--anchor_pool_dir', str(anchor_pool)]

        command += [
            '--memory-budget-gib', str(mem_budget),
            '--uncheckpointed-single-blocks', str(training.get('uncheckpointed_single_blocks', 0)),
        ]

    elif purpose == 'infer':
        inference = config['inference']
        worker_script = 'evaluation/infer_text_lora.py' if method == 'text_lora' else 'evaluation/infer.py'
        worker_args = [
            '--base', str(dataset),
            '--steps', str(inference['steps']),
            '--guidance', str(inference['guidance']),
            '--seed', str(inference['seed']),
        ]
        if method == 'text_lora':
            worker_args += ['--checkpoint', str(checkpoint)]
        else:
            worker_args += ['--lora', str(checkpoint), '--keep_source', '--cpu_offload']
            if method == 'sca_v1':
                worker_args.append('--use_spatial_color_cond')
            elif method == 'sca_v2':
                worker_args.append('--use_spatial_color_v2')
            elif method == 'rgb_precolor':
                worker_args += ['--precolor-mode', config['precolor_mode']]
            elif method == 'implicit_color_token':
                worker_args.append('--use_implicit_color_token')
            elif method == 'vae_swatch':
                worker_args.append('--use_swatch_cond')
            elif method == 'color_controlnet':
                worker_args.append('--use_color_controlnet')
            elif method == 'paint_anything':
                worker_args.append('--paint_anything_prompt')
        if getattr(args, 'memory_budget_gib', None) is not None:
            worker_args += ['--memory-budget-gib', str(args.memory_budget_gib)]

        if args.processes > 1:
            command += [
                'scripts/infer_sharded.py',
                '--num-shards', str(args.processes),
                '--out', str(out / 'eval'),
                '--jsonl', str(fill_manifest),
                '--worker-script', worker_script,
                '--', *worker_args,
            ]
        else:
            command += [worker_script, '--jsonl', str(fill_manifest), '--out', str(out / 'eval'), *worker_args]

    else:
        command += [
            'evaluation/evaluate.py', '--jsonl', str(fill_manifest), '--base', str(dataset),
            '--pred_dir', str(predictions), '--out', str(out / 'metrics'),
            '--gt_mask_dir', str(dataset / 'exact_masks'), '--require_gt',
            '--device', 'cuda' if args.use_gpu else 'cpu',
        ]
        if args.use_gpu and args.processes > 1:
            gpu_csv = ','.join(str(i) for i in range(args.processes))
            command += ['--gpus', gpu_csv, '--workers', str(min(16, args.processes * 2))]
        if args.no_lpips:
            command.append('--no_lpips')

    report = {
        'status': 'planned',
        'action': purpose,
        'execution_requested': args.action != 'plan',
        'experiment': args.exp,
        'method': method,
        'run_id': run_id,
        'samples': len(rows),
        'split': split,
        'subset_requested': args.limit is not None,
        'dataset_is_subset': dataset_subset,
        'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'resolved_config': config,
        'command': command,
        'working_directory': str(ROOT),
        'training_budget': {
            'epochs': epochs,
            'start_epoch': start_epoch,
            'processes': args.processes,
            'effective_global_batch': batch,
            'optimizer_updates_estimate': epochs * math.ceil(math.ceil(len(rows) / args.processes) / training['gradient_accumulation_steps']),
        },
        'budget_note': 'Estimated for current sharded loader; matched across all 7 experiments.',
        'metrics_lpips_enabled': purpose == 'eval' and not args.no_lpips,
        'resume_supported': True,
        'precolor': precolor_report,
        'image_cache': str(image_cache) if image_cache else None,
        'sidecar_cache': str(sidecar_cache) if sidecar_cache else None,
        'anchor_pool': str(anchor_pool) if anchor_pool else None,
        'text_embeddings': 'online_BF16_with_gradients' if method == 'text_lora' else 'frozen',
        'requested_world_size': 8,
        'hardware_schedule': 'one_experiment_all_8_gpus_then_next',
        'target_process_resident_peak_gib': [22, 23],
    }
    from common.hardware import host_memory
    report['host_memory'] = host_memory()
    (out / 'run_meta.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'train', 'infer', 'eval'])
    parser.add_argument('--task', choices=['train', 'infer', 'eval'], default='train', help='Task to plan without executing')
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--exp', default='exp07_sca_v1')
    parser.add_argument('--split', choices=['train', 'val', 'test'])
    parser.add_argument('--run-id')
    parser.add_argument('--checkpoint')
    parser.add_argument('--predictions')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--start-epoch', type=int, default=0)
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--port', type=int, default=29501)
    parser.add_argument('--use-gpu', action='store_true')
    parser.add_argument('--no-lpips', action='store_true')
    parser.add_argument('--memory-budget-gib', type=float)
    parser.add_argument('--resume-state', help='Full text training state, relative to resource root')
    parser.add_argument('--resume-ckpt', help='Epoch checkpoint for DiT training resume, relative to resource root')
    parser.add_argument('--cache-dir', help='Verified base cache directory relative to resource root')
    parser.add_argument('--sidecar-dir', help='Experiment sidecar cache directory relative to resource root')
    parser.add_argument('--anchor-pool-dir', help='Paint-Anything anchor pool directory relative to resource root')
    args = parser.parse_args()
    report, out = plan(args)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.action != 'plan':
        result = subprocess.run(report['command'], cwd=ROOT)
        report.update(status='completed' if result.returncode == 0 else 'failed', exit_code=result.returncode)
        (out / 'run_meta.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
