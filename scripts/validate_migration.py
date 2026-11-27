#!/usr/bin/env python3
"""Reproduce stage-2 checks on real data without writing to the old project."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

from bundle_resources import digest, extract, pack, verify
from convert_manifests import convert

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.paths import resolve_under


def png_size(path):
    with path.open('rb') as f:
        header = f.read(24)
    if header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
        raise ValueError(f'Invalid PNG header: {path}')
    return struct.unpack('>II', header[16:24])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-project', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if work.exists():
        raise ValueError('Use a fresh work directory')
    source = args.source_project.resolve()
    provenance = json.loads((ROOT/'provenance/source_fingerprints.json').read_text())
    before = {rel: digest(source/rel) for rel in provenance['source_files']}
    if before != provenance['source_files']:
        raise ValueError('Old source changed since inventory; review provenance before continuing.')
    test = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                          cwd=ROOT, capture_output=True, text=True, check=True)
    full, plan = convert(source, work/'full_manifests')
    convert(source, work/'smoke_manifests', limit=2)
    index_path = pack(work/'smoke_manifests/bundle_sources.local.json', work/'smoke_bundle', 4*1024**2)
    index = verify(index_path)
    restored = work/'relocated/datasets/blender'
    extract(index_path, restored)
    samples = 0
    for split in ('train', 'val', 'test'):
        for line in (restored/'manifests'/f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            sizes = [png_size(resolve_under(restored, row[key]))
                     for key in ('source_image', 'target_image', 'coarse_mask', 'exact_mask') if row[key]]
            if len(set(sizes)) != 1:
                raise ValueError(f'PNG dimension mismatch: {row["sample_id"]}')
            samples += 1
    after = {rel: digest(source/rel) for rel in before}
    if before != after:
        raise ValueError('Old source files changed during validation')
    report = {'status': 'passed', 'full_dataset': full,
              'planned_files': len(plan['files']), 'planned_payload_bytes': sum(f['bytes'] for f in plan['files']),
              'real_smoke_samples': samples, 'smoke_shards': len(index['shards']),
              'smoke_files': sum(len(s['files']) for s in index['shards']),
              'smoke_tar_bytes': sum(s['bytes'] for s in index['shards']),
              'png_header_dimensions': 'matched on real smoke subset; full image decoding not performed',
              'unit_test_output': test.stdout + test.stderr, 'old_source_fingerprints_unchanged': True,
              'scope': 'data portability only; no uploads, full-data packing, GPU or Docker execution'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','planned_files','real_smoke_samples','smoke_shards',
                                          'smoke_files','old_source_fingerprints_unchanged')}, indent=2))


if __name__ == '__main__':
    main()
