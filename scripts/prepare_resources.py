#!/usr/bin/env python3
"""Prepare only explicitly configured local bundles or pinned HF files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.paths import relative_path, resolve_under, resource_paths
from bundle_resources import digest, extract


def fetch_file(repo, revision, remote, destination, expected_sha, offline=False, fetcher=None):
    if not isinstance(revision,str) or not re.fullmatch(r'[0-9a-f]{40}',revision):
        raise ValueError('Configure an immutable 40-character HF commit, not a moving branch/tag.')
    if not isinstance(expected_sha,str) or not re.fullmatch(r'[0-9a-f]{64}',expected_sha):
        raise ValueError(f'Configure SHA256 for {remote}')
    relative_path(remote)
    destination = Path(destination)
    if destination.exists():
        if not destination.is_file() or digest(destination) != expected_sha:
            raise ValueError(f'Existing resource checksum mismatch: {destination.name}')
        return 'verified_existing'
    if offline: raise FileNotFoundError(f'Offline resource missing: {destination.name}')
    if not repo.get('repo_id'): raise ValueError('Configure HF repo_id before downloading.')
    if fetcher is None:
        from huggingface_hub import hf_hub_download
        fetcher = hf_hub_download
    import os
    destination.parent.mkdir(parents=True,exist_ok=True)
    downloaded = Path(fetcher(repo_id=repo['repo_id'],repo_type=repo.get('repo_type','model'),
                              revision=revision,filename=remote,token=os.environ.get('HF_TOKEN'),
                              cache_dir=str(destination.parent/'.hf_download_cache')))
    if digest(downloaded) != expected_sha:
        raise ValueError(f'Download checksum mismatch: {remote}')
    # Atomically install a real file rather than a cache symlink.
    with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.install-',delete=False) as tmp:
        partial = Path(tmp.name)
        with downloaded.open('rb') as src: shutil.copyfileobj(src,tmp)
    try:
        if destination.exists(): raise ValueError(f'Concurrent installation: {destination.name}')
        partial.replace(destination)
    finally:
        if partial.exists(): partial.unlink()
    return 'downloaded_and_verified'


def install_bundle(index_path, destination):
    index_path, destination = Path(index_path).resolve(), Path(destination).resolve()
    index = json.loads(index_path.read_text())
    signature = digest(index_path)
    receipt_name = '.resource_receipt.json'
    if destination.exists():
        receipt = destination/receipt_name
        if not receipt.is_file() or json.loads(receipt.read_text()).get('bundle_index_sha256') != signature:
            raise ValueError('Dataset destination exists without the matching bundle receipt; choose a new resource root.')
        for shard in index['shards']:
            for item in shard['files']:
                path = resolve_under(destination,item['path'])
                if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                    raise ValueError(f'Installed dataset checksum mismatch: {item["path"]}')
        return {'status':'verified_existing','subset':index.get('subset',False)}
    # Reserve the receipt path; never overwrite an archive member with metadata.
    for shard in index.get('shards',[]):
        for item in shard['files']:
            if item['path'] == receipt_name: raise ValueError('Reserved receipt path in bundle')
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.dataset-install-',dir=destination.parent))
    payload = staging/'payload'
    try:
        extract(index_path,payload)
        (payload/receipt_name).write_text(json.dumps({'bundle_index_sha256':signature,'subset':index.get('subset',False)})+'\n')
        if destination.exists(): raise ValueError('Concurrent dataset installation')
        payload.rename(destination)
    finally:
        shutil.rmtree(staging)
    return {'status':'installed_and_verified','subset':index.get('subset',False)}


def prepare(config, root, only, bundle=None, offline=False):
    paths = resource_paths(root)
    config = json.loads(Path(config).read_text())
    result = {}
    if only in ('all','dataset'):
        dataset = config['dataset']
        if bundle is None:
            remote = config.get('dataset_bundle_index','bundle_index.json')
            revision = dataset.get('revision')
            # Validate before making cache directories or accessing the network.
            if not dataset.get('repo_id') or not revision or not dataset.get('index_sha256'):
                raise ValueError('HF dataset is not published/configured yet: set repo_id, revision and index_sha256, or pass --bundle.')
            local = paths['root']/'.downloads'/f'dataset-{revision}'
            index_path = resolve_under(local,remote)
            fetch_file(dataset,revision,remote,index_path,dataset['index_sha256'],offline)
            index = json.loads(index_path.read_text())
            for shard in index['shards']:
                remote_prefix = Path(remote).parent
                remote_shard = (remote_prefix / shard['path']).as_posix() if str(remote_prefix) not in ('', '.') else shard['path']
                fetch_file(dataset,revision,remote_shard,resolve_under(index_path.parent,shard['path']),shard['sha256'],offline)
        else: index_path = Path(bundle)
        destination = resolve_under(paths['root'],config['dataset_install_subdir'])
        result['dataset'] = install_bundle(index_path,destination)
    groups = []
    if only in ('all','models'):
        groups.extend((group,resolve_under(paths['models'],group['repo_id'])) for group in config['official_models'])
    if only in ('all','metrics'):
        groups.append((config['metric_weights'],paths['models']/'metrics'))
    for group, directory in groups:
        for item in group['files']:
            if not isinstance(item,dict): raise ValueError('Resource files must include path, remote_path and sha256.')
            result[str(directory.name)+'/'+item['path']] = fetch_file(
                group,group.get('revision'),item['remote_path'],resolve_under(directory,item['path']),item.get('sha256'),offline)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/resources.json')
    parser.add_argument('--resources',required=True,type=Path)
    parser.add_argument('--only',choices=['all','dataset','models','metrics'],default='dataset')
    parser.add_argument('--bundle',type=Path)
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    print(json.dumps(prepare(args.config,args.resources,args.only,args.bundle,args.offline),ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
