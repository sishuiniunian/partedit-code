#!/usr/bin/env python3
"""Diagnostic reference only: GT part pixels with unchanged source background.

Uses exact masks as evaluation supervision; never a model or baseline output.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.paths import resource_paths, resolve_under
from common.manifests import load_records


def composite(source,target,mask):
    if source.shape!=target.shape or mask.shape!=source.shape[:2] or mask.dtype!=np.bool_:
        raise ValueError('Oracle shape or mask dtype mismatch')
    if not mask.any():raise ValueError('Empty oracle mask')
    result=source.copy()
    result[mask]=target[mask]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources',type=Path,required=True)
    parser.add_argument('--destination',default='outputs/oracle_predictions')
    args=parser.parse_args()
    paths=resource_paths(args.resources)
    dataset=paths['datasets']/'blender'
    output=resolve_under(paths['root'],args.destination)
    if output.exists():raise ValueError('Oracle destination exists')
    rows=load_records(dataset/'manifests/test.jsonl',dataset,'eval')
    output.mkdir(parents=True)
    for row in rows:
        with Image.open(resolve_under(dataset,row['flux_fill_image'])) as im:source=np.array(im.convert('RGB'))
        with Image.open(resolve_under(dataset,row['image'])) as im:target=np.array(im.convert('RGB'))
        with Image.open(resolve_under(dataset,row['exact_mask'])) as im:mask=np.array(im.convert('L'))>127
        Image.fromarray(composite(source,target,mask)).save(output/(row['sample_id']+'.png'))
    print(json.dumps({'status':'generated','samples':len(rows),'kind':'diagnostic_composite_oracle_not_model_prediction'}))


if __name__=='__main__':main()
