"""Adapt standard records without leaking supervision into inference inputs."""
import json
from pathlib import Path
import re
from common.paths import resolve_under


def load_records(manifest, dataset_root, purpose, limit=None):
    if purpose not in ('train','infer','eval'):
        raise ValueError('Unknown manifest purpose')
    if limit is not None and limit <= 0:
        raise ValueError('limit must be positive')
    records, seen = [], set()
    for number, line in enumerate(Path(manifest).read_text().splitlines(),1):
        if not line.strip(): continue
        row = json.loads(line)
        sid = row['sample_id']
        if not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',sid):
            raise ValueError(f'Invalid sample ID at line {number}')
        if sid in seen: raise ValueError(f'Duplicate sample ID: {sid}')
        seen.add(sid)
        color = row['target_hex']
        if not isinstance(color,str) or not re.fullmatch(r'#[0-9A-Fa-f]{6}',color):
            raise ValueError(f'Invalid color: {sid}')
        rgb = [int(color[i:i+2],16) for i in (1,3,5)]
        if row.get('target_rgb') != rgb: raise ValueError(f'RGB/HEX disagreement: {sid}')
        prompt = row.get('prompt') or f'Recolor the part in the masked region to {color.upper()}'
        colors = re.findall(r'#[0-9A-Fa-f]{6}(?![0-9A-Fa-f])',prompt)
        if len(colors) != 1 or colors[0].upper() != color.upper():
            raise ValueError(f'Prompt color mismatch: {sid}')
        keys = ['source_image','coarse_mask']
        if purpose in ('train','eval'): keys.append('target_image')
        if purpose == 'eval': keys.append('exact_mask')
        for key in keys:
            if not row.get(key): raise ValueError(f'Missing {key}: {sid}')
            if not resolve_under(dataset_root,row[key]).is_file():
                raise FileNotFoundError(f'{key}: {sid}')
        # Inference intentionally does not inspect or resolve target/exact paths.
        result = {'sample_id':sid,'flux_fill_image':row['source_image'],
                  'flux_fill_mask':row['coarse_mask'],'prompt':prompt,
                  'image':row['target_image'] if purpose in ('train','eval') else None}
        if purpose == 'eval': result['exact_mask'] = row['exact_mask']
        records.append(result)
        if limit is not None and len(records) >= limit: break
    if not records: raise ValueError('Empty manifest')
    return records


def write_records(rows, destination):
    destination = Path(destination)
    if destination.exists(): raise ValueError(f'Refusing to overwrite metadata: {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
