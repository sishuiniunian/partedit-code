#!/usr/bin/env python3
"""Convert old Fill manifests into portable manifests and a local packaging plan.

Reads the old project; writes only to a new, nonexisting output directory.
No images, masks or model weights are copied or modified.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import relative_path, resolve_under


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def convert(source, output, require_exact=('test',), limit=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f'Refusing to overwrite output: {output}')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Output must be separate from the old project.')
    if limit is not None and limit <= 0:
        raise ValueError('limit must be positive')
    dataset = (source / 'data/3Ddata').resolve()
    gt_root = (source / 'data/gt_masks').resolve()
    manifests, files, seen = {}, {}, set()
    asset_splits = {}
    report = {'schema_version': 1, 'dataset_name': 'blender', 'subset': limit is not None,
              'limit_per_split': limit, 'splits': {}, 'input_manifest_sha256': {},
              'path_base': 'dataset root; independent of manifest directory',
              'exact_mask_policy': 'null when absent; required for specified evaluation splits',
              'image_content_validated': False}

    def add_file(path, destination):
        relative_path(destination)
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        item = {'source': str(path), 'path': destination, 'bytes': stat.st_size,
                'mtime_ns': stat.st_mtime_ns}
        if destination in files and files[destination] != item:
            raise ValueError(f'Conflicting destinations: {destination}')
        files[destination] = item

    for split in ('train', 'val', 'test'):
        english = source / 'data' / f'{split}_en.jsonl'
        original = dataset / f'{split}.jsonl'
        report['input_manifest_sha256'][english.name] = sha256(english)
        report['input_manifest_sha256']['original_' + original.name] = sha256(original)
        originals = {}
        for row in read_rows(original):
            if row['image'] in originals:
                raise ValueError(f'Duplicate source in original {split}: {row["image"]}')
            originals[row['image']] = row
        inputs = read_rows(english)
        if limit is not None:
            inputs = inputs[:limit]
        rows, exact_count = [], 0
        for row in inputs:
            sid_match = re.fullmatch(r'(\d+)_image\.png', Path(row['flux_fill_image']).name)
            if not sid_match:
                raise ValueError(f'Unrecognized sample filename: {row["flux_fill_image"]}')
            sid = sid_match.group(1)
            if sid in seen:
                raise ValueError(f'Duplicate sample ID across splits: {sid}')
            seen.add(sid)
            original_row = originals[row['flux_fill_image']]
            if row['image'] != original_row['edit_image'] or row['flux_fill_mask'] != original_row['mask']:
                raise ValueError(f'English/original image mapping mismatch: {sid}')
            colors = re.findall(r'#[0-9a-fA-F]{6}(?![0-9a-fA-F])', row['prompt'])
            if len(colors) != 1 or colors[0].upper() != original_row['color'].upper():
                raise ValueError(f'Conflicting or missing target color: {sid}')
            color = colors[0].upper()
            image_fields = {'source_image': row['flux_fill_image'],
                            'coarse_mask': row['flux_fill_mask'], 'target_image': row['image']}
            for value in image_fields.values():
                add_file(resolve_under(dataset, value), value)
            exact = f'exact_masks/{sid}.png' if (gt_root / f'{sid}.png').is_file() else None
            if exact is not None:
                add_file(gt_root / f'{sid}.png', exact)
                exact_count += 1
            elif split in require_exact:
                raise ValueError(f'Missing required exact mask for {split}/{sid}')
            asset = re.sub(r'__pair_\d+$', '', original_row['source'])
            asset_splits.setdefault(asset, set()).add(split)
            rows.append({'sample_id': sid, **image_fields, 'exact_mask': exact,
                         'target_rgb': [int(color[i:i+2], 16) for i in (1, 3, 5)],
                         'target_hex': color, 'prompt': row['prompt'],
                         'object_name': None, 'part_name': original_row.get('part'),
                         'meta': {'domain': 'blender', 'split': split,
                                  'source_id': original_row['source'], 'asset_id': asset,
                                  'asset_id_basis': 'source identifier with trailing __pair_N removed',
                                  'mask_area': original_row.get('mask_area')}})
        manifests[split] = rows
        report['splits'][split] = {'samples': len(rows), 'exact_masks': exact_count,
                                    'missing_exact_masks': len(rows)-exact_count}
    overlapping = {k: sorted(v) for k, v in asset_splits.items() if len(v) > 1}
    report['asset_overlap_count'] = len(overlapping)
    report['asset_overlap_by_split_set'] = dict(Counter(','.join(v) for v in overlapping.values()))
    report['warnings'] = ['Asset IDs are derived from metadata, not verified geometry identities.']
    if overlapping:
        report['warnings'].append('Original sample split contains asset identifiers shared across splits; no resplitting performed.')
    if any(s['missing_exact_masks'] for s in report['splits'].values()):
        report['warnings'].append('Missing train/val exact masks remain null; coarse masks are never substituted.')
    output.mkdir(parents=True)
    (output / 'manifests').mkdir()
    for split, rows in manifests.items():
        path = output / 'manifests' / f'{split}.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
        add_file(path, f'manifests/{split}.jsonl')
    (output / 'metadata').mkdir()
    path = output / 'metadata/conversion_report.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    add_file(path, 'metadata/conversion_report.json')
    plan = {'schema_version': 1, 'kind': 'local_pack_plan', 'dataset_name': 'blender',
            'subset': limit is not None, 'files': [files[k] for k in sorted(files)]}
    (output / 'bundle_sources.local.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
    return report, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--require-exact-splits', nargs='*', choices=['train', 'val', 'test'], default=['test'])
    parser.add_argument('--limit-per-split', type=int)
    args = parser.parse_args()
    report, plan = convert(args.source_project, args.output, args.require_exact_splits, args.limit_per_split)
    print(json.dumps({'splits': report['splits'], 'unique_files': len(plan['files']),
                      'payload_bytes': sum(f['bytes'] for f in plan['files']),
                      'asset_overlap_count': report['asset_overlap_count'],
                      'warnings': report['warnings']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
