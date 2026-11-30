#!/usr/bin/env python3
"""Host-side standard-library launcher; Docker owns the ML environment."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.paths import resource_paths

ALL_EXPERIMENTS = [
    'exp07_sca_v1',
    'exp08_sca_v2',
    'exp01_rgb_precolor',
    'exp04_color_token',
    'exp06_vae_swatch',
    'exp03_paint_anything',
    'exp05_controlnet',
    'exp02_text_lora',
]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='action', required=True)
    for action in ('build', 'check', 'smoke', 'smoke-train', 'prepare', 'plan', 'train', 'infer', 'eval', 'run-all', 'list', 'status'):
        c = commands.add_parser(action)
        c.add_argument('--image', default=os.environ.get('PART_EDIT_IMAGE', 'part-edit-experiments:stage8'))
        c.add_argument('--resources', default=os.environ.get('PART_EDIT_RESOURCES'))
        c.add_argument('--gpus', help='Physical GPU indices, e.g. 0 or 0,1,2,3,4,5,6,7; omitted means CPU')
        c.add_argument('--dry-run', action='store_true', help='Print Docker command only; do not execute or write files')
        c.add_argument('--base-models', type=Path, help='Optional existing black-forest-labs directory, mounted read-only')
        c.add_argument('--metric-weights', type=Path, help='Optional existing LPIPS weight directory, mounted read-only')
        c.add_argument('--detach', action='store_true')
        c.add_argument('--container-name')
        c.add_argument('--monitor', action='store_true', help='Background PID-attributed GPU memory monitor; requires --detach')
        if action == 'status':
            c.add_argument('--container', required=True)
        if action == 'smoke-train':
            c.add_argument('--cache-source', type=Path, required=True)
            c.add_argument('--cache-files', nargs='+', required=True)
            c.add_argument('--run-id', default='sca_v1_full_smoke')
            c.add_argument('--memory-budget-gib', type=float, default=22.0)
            c.add_argument('--exp', choices=['exp07_sca_v1', 'exp01_rgb_precolor', 'exp02_text_lora'], default='exp07_sca_v1')
            c.add_argument('--uncheckpointed-single-blocks', type=int, help='Default: RGB=6, Text-LoRA=5, SCA=6 (unified ~21 GiB NVML profiles)')
        if action == 'check':
            c.add_argument('--scope', choices=['runtime', 'data', 'models', 'all'], default='runtime')
        if action == 'prepare':
            c.add_argument('--only', choices=['dataset', 'models', 'metrics', 'all'], default='dataset')
            c.add_argument('--config', type=Path, default=ROOT / 'configs/resources.json')
            c.add_argument('--bundle', type=Path)
            c.add_argument('--offline', action='store_true')
        if action in ('plan', 'train', 'infer', 'eval'):
            c.add_argument('--exp', default='exp07_sca_v1')
            c.add_argument('--split', choices=['train', 'val', 'test'])
            c.add_argument('--run-id')
            c.add_argument('--checkpoint', help='Path relative to resource root')
            c.add_argument('--predictions', help='Directory relative to resource root')
            c.add_argument('--limit', type=int)
            c.add_argument('--epochs', type=int)
            c.add_argument('--start-epoch', type=int)
            c.add_argument('--resume-state')
            c.add_argument('--resume-ckpt')
            c.add_argument('--cache-dir')
            c.add_argument('--sidecar-dir')
            c.add_argument('--anchor-pool-dir')
            c.add_argument('--memory-budget-gib', type=float)
            c.add_argument('--port', type=int, default=29501)
            c.add_argument('--no-lpips', action='store_true')
            if action == 'plan':
                c.add_argument('--task', choices=['train', 'infer', 'eval'], default='train')
        if action == 'run-all':
            c.add_argument('--suite-id', default='full_7exp_8x4090')
            c.add_argument('--exps', nargs='+', default=ALL_EXPERIMENTS)
            c.add_argument('--epochs', type=int)
            c.add_argument('--limit', type=int)
            c.add_argument('--port', type=int, default=29501)
            c.add_argument('--memory-budget-gib', type=float, default=None, help='Optional override for per-experiment YAML memory_budget_gib (default: 22.0)')
            c.add_argument('--no-lpips', action='store_true')
            c.add_argument('--prune-sidecars', action='store_true')
            c.add_argument('--stop-on-error', action='store_true')
    return p


def docker_command(args):
    if args.action == 'status':
        return ['docker', 'inspect', '--format', '{{json .State}}', args.container]
    if args.action == 'build':
        return ['docker', 'build', '-f', str(ROOT / 'docker/Dockerfile'), '-t', args.image, str(ROOT)]
    gpu_ids = []
    if args.gpus:
        if not re.fullmatch(r'\d+(,\d+)*', args.gpus):
            raise ValueError('Use comma-separated GPU indices')
        gpu_ids = args.gpus.split(',')
        if len(gpu_ids) != len(set(gpu_ids)):
            raise ValueError('Duplicate GPUs are not allowed')
    if args.action in ('train', 'infer', 'smoke-train', 'run-all') and not gpu_ids:
        raise ValueError('Specify --gpus for training, inference, or run-all')
    if args.action == 'smoke-train' and len(gpu_ids) != 1:
        raise ValueError('smoke-train requires exactly one GPU')
    need_resources = args.action in ('prepare', 'plan', 'train', 'infer', 'eval', 'smoke-train', 'run-all') or (
        args.action == 'check' and args.scope != 'runtime'
    )
    resource = resource_paths(args.resources)['root'] if need_resources or args.resources else None
    uid_gid = f'{os.getuid()}:{os.getgid()}' if hasattr(os, 'getuid') else '0:0'
    cmd = [
        'docker', 'run', '--init', '--shm-size=16g',
        '--network', 'bridge' if args.action == 'prepare' and not args.offline else 'none',
        '--user', uid_gid, '-e', 'HOME=/tmp',
        '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
    ]
    if args.detach:
        if args.action not in ('train', 'infer', 'eval', 'smoke-train', 'run-all'):
            raise ValueError('Detached mode is for execution tasks')
        default_suffix = getattr(args, 'suite_id', None) or getattr(args, 'run_id', None) or args.action
        name = args.container_name or ('part-edit-' + default_suffix)
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            raise ValueError('Invalid container name')
        cmd += ['--detach', '--name', name, '--log-opt', 'max-size=10m', '--log-opt', 'max-file=3']
    else:
        cmd.append('--rm')
    if gpu_ids:
        # Docker's --gpus value itself is parsed as CSV; quote the multi-device value.
        cmd += ['--gpus', '"device=' + ','.join(gpu_ids) + '"']
    if resource:
        if ',' in str(resource):
            raise ValueError('Docker bind source cannot contain commas')
        cmd += ['--mount', f'type=bind,src={resource},dst=/resources', '-e', 'PART_EDIT_RESOURCES=/resources']
    for source, target in (
        (args.base_models, '/resources/models/black-forest-labs'),
        (args.metric_weights, '/resources/models/metrics'),
    ):
        if source is not None:
            if resource is None:
                raise ValueError('External weights require --resources')
            source = source.resolve()
            if not source.is_dir() or ',' in str(source):
                raise ValueError('Invalid external weight directory')
            if args.action == 'prepare':
                raise ValueError('prepare cannot write into read-only external weight mounts')
            cmd += ['--mount', f'type=bind,src={source},dst={target},readonly']

    inner = []
    if args.action == 'check':
        inner = ['python', 'scripts/preflight.py', '--scope', args.scope]
        if resource:
            inner += ['--resources', '/resources']
        if gpu_ids:
            inner += ['--require-gpu']
    elif args.action == 'smoke':
        inner = ['python', 'scripts/check_runtime.py']
        if gpu_ids:
            inner += ['--require-gpu']
    elif args.action == 'smoke-train':
        cache = args.cache_source.resolve()
        if not cache.is_dir() or ',' in str(cache):
            raise ValueError('Invalid cache source')
        cmd += ['--mount', f'type=bind,src={cache},dst=/input-cache,readonly']
        inner = [
            'python',
            'scripts/full_text_smoke.py' if args.exp == 'exp02_text_lora' else 'scripts/full_smoke.py',
            '--resources', '/resources', '--cache-source', '/input-cache',
            '--cache-files', *args.cache_files, '--run-id', args.run_id,
            '--memory-budget-gib', str(args.memory_budget_gib),
            '--uncheckpointed-single-blocks',
            str(
                args.uncheckpointed_single_blocks
                if args.uncheckpointed_single_blocks is not None
                else (6 if args.exp == 'exp01_rgb_precolor' else 5 if args.exp == 'exp02_text_lora' else 6)
            ),
        ]
        if args.exp != 'exp02_text_lora':
            inner += ['--exp', args.exp]
    elif args.action == 'prepare':
        config = args.config.resolve()
        if not config.is_file():
            raise FileNotFoundError(config)
        cmd += ['--mount', f'type=bind,src={config},dst=/input-config/resources.json,readonly']
        inner = ['python', 'scripts/prepare_resources.py', '--resources', '/resources', '--config', '/input-config/resources.json', '--only', args.only]
        if args.bundle:
            bundle = args.bundle.resolve()
            if not bundle.is_file():
                raise FileNotFoundError(bundle)
            cmd += ['--mount', f'type=bind,src={bundle.parent},dst=/input-bundle,readonly']
            inner += ['--bundle', '/input-bundle/' + bundle.name]
        if args.offline:
            inner += ['--offline']
        if os.environ.get('HF_TOKEN'):
            cmd += ['-e', 'HF_TOKEN']
    elif args.action == 'run-all':
        inner = [
            'python', 'scripts/run_suite.py',
            '--resources', '/resources',
            '--suite-id', args.suite_id,
            '--processes', str(len(gpu_ids)),
            '--port', str(args.port),
            '--exps', *args.exps,
        ]
        if args.memory_budget_gib is not None:
            inner += ['--memory-budget-gib', str(args.memory_budget_gib)]
        if args.epochs is not None:
            inner += ['--epochs', str(args.epochs)]
        if args.limit is not None:
            inner += ['--limit', str(args.limit)]
        if args.no_lpips:
            inner.append('--no-lpips')
        if args.prune_sidecars:
            inner.append('--prune-sidecars')
        if args.stop_on_error:
            inner.append('--stop-on-error')
    else:
        inner = [
            'python', 'scripts/pipeline.py', args.action,
            '--resources', '/resources', '--exp', args.exp,
            '--processes', str(len(gpu_ids) or 1), '--port', str(args.port),
        ]
        for key in (
            'split', 'run_id', 'checkpoint', 'predictions', 'limit', 'epochs',
            'start_epoch', 'resume_state', 'resume_ckpt', 'cache_dir',
            'sidecar_dir', 'anchor_pool_dir', 'memory_budget_gib',
        ):
            value = getattr(args, key, None)
            if value is not None:
                inner += ['--' + key.replace('_', '-'), str(value)]
        if args.action == 'plan':
            inner += ['--task', args.task]
        if args.no_lpips:
            inner += ['--no-lpips']
        if gpu_ids:
            inner += ['--use-gpu']
    return cmd + [args.image] + inner


def main():
    args = parser().parse_args()
    if args.action == 'list':
        print(
            json.dumps(
                {
                    'available': ALL_EXPERIMENTS,
                    'not_implemented': [],
                    'suite_command': 'bash run.sh run-all --resources $PART_EDIT_RESOURCES --gpus 0,1,2,3,4,5,6,7 --suite-id full_7exp_20ep --detach --monitor',
                },
                indent=2,
            )
        )
        return
    command = docker_command(args)
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'command': command}, ensure_ascii=False, indent=2))
        return
    if args.monitor and (not args.detach or not args.resources):
        raise ValueError('--monitor requires --detach and --resources')
    if args.action == 'status':
        raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)
    if args.resources:
        paths = resource_paths(args.resources)
        paths['root'].mkdir(parents=True, exist_ok=True)
        for source, name in ((args.base_models, 'black-forest-labs'), (args.metric_weights, 'metrics')):
            if source is not None:
                (paths['models'] / name).mkdir(parents=True, exist_ok=True)
    if args.action != 'build':
        result = subprocess.run(['docker', 'image', 'inspect', args.image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode:
            subprocess.run(['docker', 'build', '-f', str(ROOT / 'docker/Dockerfile'), '-t', args.image, str(ROOT)], check=True)
    if args.detach:
        container = subprocess.check_output(command, cwd=ROOT, text=True).strip()
        result = {'container_id': container, 'container_name': command[command.index('--name') + 1]}
        if args.monitor:
            destination = resource_paths(args.resources)['outputs'] / (result['container_name'] + '_memory.local.json')
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.with_suffix('.log').open('w') as log:
                monitor = subprocess.Popen(
                    [sys.executable, str(ROOT / 'scripts/monitor_gpu_job.py'), '--container', container, '--output', str(destination)],
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            result.update(memory_report=str(destination), monitor_pid=monitor.pid)
        print(json.dumps(result, indent=2))
        return
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
