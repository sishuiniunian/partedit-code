#!/usr/bin/env python3
"""Read-only source audit. No GPU/network use or binary deserialization.

Writes reports only inside this independent project. Large files are stat'ed,
not hashed; small manifests and source files receive SHA256 fingerprints.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inspect(path):
    path = Path(path)
    result = {'source_path': str(path), 'resolved_path': str(path.resolve()),
              'exists': path.exists(), 'files': 0, 'bytes': 0, 'nested_symlinks': []}
    if not path.exists():
        return result
    if path.is_file():
        result.update(files=1, bytes=path.stat().st_size)
        return result
    for base, dirs, files in os.walk(path.resolve(), followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {'.git', '__pycache__', '.cache', '._____temp'})
        for name in dirs + sorted(files):
            p = Path(base) / name
            if p.is_symlink():
                result['nested_symlinks'].append(str(p))
            elif p.is_file():
                result['files'] += 1
                result['bytes'] += p.stat().st_size
    return result


def check_split(manifest, dataset_root):
    result = {'manifest': str(manifest), 'rows': 0, 'missing_paths': [],
              'invalid_rows': [], 'absolute_paths': 0, 'sha256': None}
    if not manifest.exists():
        result['missing_paths'].append(str(manifest))
        return result
    result['sha256'] = digest(manifest)
    for number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        result['rows'] += 1
        try:
            row = json.loads(line)
            for key in ('image', 'flux_fill_image', 'flux_fill_mask'):
                path = Path(row[key])
                result['absolute_paths'] += int(path.is_absolute())
                if not (dataset_root / path).is_file():
                    result['missing_paths'].append({'line': number, 'field': key, 'path': str(path)})
        except (ValueError, KeyError, TypeError) as exc:
            result['invalid_rows'].append({'line': number, 'error': str(exc)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_project.resolve()
    if source == ROOT or source in ROOT.parents or ROOT in source.parents:
        parser.error('Source and independent project must be separate directory trees.')
    dataset = (source / 'data/3Ddata').resolve()
    model = (source / 'models').resolve() / 'black-forest-labs'
    definitions = [
        ('dataset_images', dataset / 'images', 'hf_dataset', 'required'),
        ('dataset_provenance', dataset, 'local_audit_only', 'reference'),
        ('split_metadata', source / 'data', 'hf_dataset', 'select_manifests_only'),
        ('exact_masks', source / 'data/gt_masks', 'hf_dataset', 'evaluation'),
        ('base_cache', args.cache_root / 'train_en_keep_source', 'hf_dataset', 'optional_acceleration'),
        ('shading_cache', args.cache_root / 'train_en_keep_source_stoken', 'hf_dataset', 'optional_sca_v2'),
        ('flux_fill', model / 'FLUX.1-Fill-dev/flux1-fill-dev.safetensors', 'official_model', 'required'),
        ('vae', model / 'FLUX.1-dev/ae.safetensors', 'official_model', 'required'),
        ('clip', model / 'FLUX.1-dev/text_encoder', 'official_model', 'required'),
        ('t5', model / 'FLUX.1-dev/text_encoder_2', 'official_model', 'required'),
        ('clip_tokenizer', model / 'FLUX.1-dev/tokenizer', 'official_model', 'required'),
        ('t5_tokenizer', model / 'FLUX.1-dev/tokenizer_2', 'official_model', 'required'),
        ('metric_weights', source / 'assets', 'resource_download', 'evaluation'),
        ('reference_checkpoint', source / 'runs/r32_en_sca_v2_ep20/lora/epoch-19.safetensors', 'hf_model', 'reference'),
        ('reference_metrics', source / 'runs/r32_en_sca_v2_ep20/eval_epoch19/lora/metrics', 'github', 'reference'),
        ('framework', source / 'third_party/DiffSynth-Studio', 'github', 'required'),
    ]
    resources = []
    for name, path, destination, role in definitions:
        resources.append({'id': name, 'destination': destination, 'role': role, **inspect(path)})
    splits = {split: check_split(source / 'data' / f'{split}_en.jsonl', dataset)
              for split in ('train', 'val', 'test')}
    fingerprints = {}
    for rel in ('paths.env', '04_training/train.py', '04_training/patch_keep_source.py',
                '04_training/patch_part_edit_modules.py', '05_inference_eval/metrics_core.py',
                '05_inference_eval/evaluate.py', '08_different_baseline/part_edit.md'):
        p = source / rel
        fingerprints[rel] = digest(p) if p.is_file() else None
    code_hash = hashlib.sha256()
    code_files = 0
    framework = source / 'third_party/DiffSynth-Studio'
    for p in sorted(framework.rglob('*.py')):
        if '.git' in p.parts or '__pycache__' in p.parts:
            continue
        code_hash.update(str(p.relative_to(framework)).encode() + b'\0' + bytes.fromhex(digest(p)))
        code_files += 1
    report = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'scan_policy': 'metadata only for large binaries; SHA256 for manifests and selected code; no tensor validation',
              'resources': resources, 'splits': splits, 'source_fingerprints': fingerprints,
              'framework_python_tree': {'files': code_files, 'sha256': code_hash.hexdigest()},
              'not_validated': ['binary integrity', 'cached tensor schema and sample alignment',
                                'exact-mask ID coverage', 'GPU/Docker execution', 'HF remote availability']}
    reports = ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'resource_inventory.local.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 本机资源盘点（自动生成，不提交 Git）', '',
             '容量为逻辑文件大小；表中有重叠目录，不应直接求和。未读取大权重和缓存内容。', '',
             '| 资源 | 文件数 | GiB | 存在 | 去向 |', '|---|---:|---:|---|---|']
    for r in resources:
        lines.append(f"| {r['id']} | {r['files']} | {r['bytes']/1024**3:.3f} | {r['exists']} | {r['destination']} |")
    lines += ['', '## 数据清单路径核查', '']
    for split, result in splits.items():
        lines.append(f"- {split}: {result['rows']} 条，缺失路径 {len(result['missing_paths'])}，非法行 {len(result['invalid_rows'])}，绝对路径 {result['absolute_paths']}。")
    lines += ['', '## 尚未验证', ''] + [f'- {x}' for x in report['not_validated']]
    (reports / 'resource_inventory.local.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    failed = any(not r['exists'] for r in resources if r['role'] == 'required')
    failed |= any(r['missing_paths'] or r['invalid_rows'] for r in splits.values())
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
