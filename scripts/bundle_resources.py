#!/usr/bin/env python3
"""Pack/verify/extract resource shards using only the Python standard library.

Shard target size counts payload bytes; tar headers add overhead. Files are
never split. Pack output and extraction destination must not already exist.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import relative_path, resolve_under


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


class HashReader:
    def __init__(self, stream):
        self.stream, self.hash = stream, hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def pack(plan_path, output, shard_bytes):
    if shard_bytes <= 0:
        raise ValueError('shard_bytes must be positive')
    plan = json.loads(Path(plan_path).read_text())
    if plan.get('schema_version') != 1 or plan.get('kind') != 'local_pack_plan':
        raise ValueError('Unsupported plan schema')
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f'Refusing to overwrite output: {output}')
    names, items = set(), plan['files']
    if not items:
        raise ValueError('Cannot pack an empty plan')
    for item in items:
        relative_path(item['path'])
        if item['path'] in names:
            raise ValueError('Duplicate bundle path')
        names.add(item['path'])
        p = Path(item['source'])
        if not p.is_absolute() or not p.is_file():
            raise ValueError(f'Missing absolute source file: {p}')
        if p.resolve().is_relative_to(output):
            raise ValueError('Bundle output cannot contain source files')
        stat = p.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item['bytes'], item['mtime_ns']):
            raise ValueError(f'Source changed since planning: {p}')
    output.mkdir(parents=True)
    groups, current, size = [], [], 0
    for item in sorted(items, key=lambda f: f['path']):
        if current and size + item['bytes'] > shard_bytes:
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += item['bytes']
    if current:
        groups.append(current)
    index = {'schema_version': 1, 'kind': 'tar_resource_bundle',
             'dataset_name': plan.get('dataset_name'), 'subset': plan.get('subset', False),
             'shard_target_payload_bytes': shard_bytes, 'shards': []}
    for number, group in enumerate(groups):
        name = f'data-{number:05d}.tar'
        partial = output / (name + '.partial')
        entries = []
        with tarfile.open(partial, 'w', format=tarfile.PAX_FORMAT) as archive:
            for item in group:
                path = Path(item['source'])
                info = tarfile.TarInfo(item['path'])
                info.size, info.mode, info.mtime = item['bytes'], 0o644, 0
                with path.open('rb') as f:
                    stream = HashReader(f)
                    archive.addfile(info, stream)
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (item['bytes'], item['mtime_ns']):
                    raise ValueError(f'Source changed during packing: {path}')
                entries.append({'path': item['path'], 'bytes': item['bytes'],
                                'sha256': stream.hash.hexdigest()})
        shard = output / name
        partial.rename(shard)
        index['shards'].append({'path': name, 'bytes': shard.stat().st_size,
                                'sha256': digest(shard), 'files': entries})
    index_path = output / 'bundle_index.json'
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2)+'\n')
    return index_path


def verify(index_path):
    index_path = Path(index_path).resolve()
    index = json.loads(index_path.read_text())
    if index.get('schema_version') != 1 or index.get('kind') != 'tar_resource_bundle' or not index.get('shards'):
        raise ValueError('Unsupported or empty bundle index')
    all_names, shard_names = set(), set()
    for entry in index['shards']:
        shard_name = relative_path(entry['path']).as_posix()
        if shard_name in shard_names:
            raise ValueError('Duplicate shard path')
        shard_names.add(shard_name)
        shard = resolve_under(index_path.parent, shard_name)
        if shard.stat().st_size != entry['bytes'] or digest(shard) != entry['sha256']:
            raise ValueError(f'Shard checksum mismatch: {shard_name}')
        expected = {}
        for item in entry['files']:
            name = relative_path(item['path']).as_posix()
            if name in all_names:
                raise ValueError(f'Duplicate member: {name}')
            all_names.add(name)
            expected[name] = item
        seen = set()
        with tarfile.open(shard, 'r:') as archive:
            for member in archive:
                name = relative_path(member.name).as_posix()
                if not member.isfile() or name not in expected or name in seen:
                    raise ValueError(f'Unexpected member or link: {name}')
                item = expected[name]
                if member.size != item['bytes']:
                    raise ValueError(f'Member size mismatch: {name}')
                with archive.extractfile(member) as f:
                    h = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024*1024), b''):
                        h.update(chunk)
                if h.hexdigest() != item['sha256']:
                    raise ValueError(f'Member checksum mismatch: {name}')
                seen.add(name)
        if seen != expected.keys():
            raise ValueError(f'Missing archive members in {shard_name}')
    return index


def extract(index_path, output):
    index_path, output = Path(index_path).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Extraction destination must not exist')
    index = verify(index_path)
    output.mkdir(parents=True)
    for shard in index['shards']:
        expected = {item['path']: item for item in shard['files']}
        with tarfile.open(resolve_under(index_path.parent, shard['path']), 'r:') as archive:
            for member in archive:
                name = relative_path(member.name).as_posix()
                if not member.isfile() or name not in expected:
                    raise ValueError(f'Unexpected extraction member: {name}')
                target = resolve_under(output, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                if digest(target) != expected[name]['sha256']:
                    raise ValueError(f'Extracted file checksum mismatch: {name}')
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('pack')
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--shard-mib', type=int, default=2048)
    for name in ('verify', 'extract'):
        p = commands.add_parser(name)
        p.add_argument('--index', required=True, type=Path)
        if name == 'extract':
            p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'pack':
        print(pack(args.plan, args.output, args.shard_mib * 1024**2))
    else:
        index = verify(args.index) if args.command == 'verify' else extract(args.index, args.output)
        print(json.dumps({'verified_shards': len(index['shards']),
                          'verified_files': sum(len(s['files']) for s in index['shards'])}))


if __name__ == '__main__':
    main()
