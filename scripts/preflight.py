#!/usr/bin/env python3
"""Explicit checks; never downloads resources or loads full model weights."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.paths import resource_paths
from common.manifests import load_records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope',choices=['runtime','data','models','all'],default='runtime')
    parser.add_argument('--resources',type=Path)
    parser.add_argument('--require-gpu',action='store_true')
    args=parser.parse_args()
    report={'status':'passed','scope':args.scope,'downloads':False,'full_models_loaded':False}
    from common.hardware import host_memory
    report['host_memory']=host_memory()
    if args.scope in ('runtime','all'):
        from common.bootstrap import configure
        configure()
        import torch, diffsynth
        if not Path(diffsynth.__file__).resolve().is_relative_to(ROOT/'vendor'):
            raise RuntimeError('External framework import')
        report.update(torch=torch.__version__,cuda_available=torch.cuda.is_available())
    if args.require_gpu:
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        if torch.ones(1,device='cuda').item()!=1: raise RuntimeError('CUDA calculation failed')
        report['visible_gpus']=torch.cuda.device_count()
    if args.scope in ('data','all'):
        dataset=resource_paths(args.resources)['datasets']/'blender'
        report['splits']={}
        for split in ('train','val','test'):
            purpose='eval' if split=='test' else 'train'
            report['splits'][split]=len(load_records(dataset/'manifests'/f'{split}.jsonl',dataset,purpose))
        metadata=dataset/'metadata/conversion_report.json'
        report['subset']=json.loads(metadata.read_text())['subset'] if metadata.exists() else None
    if args.scope in ('models','all'):
        import os
        from common.bootstrap import configure_models
        os.environ['PART_EDIT_RESOURCES']=str(resource_paths(args.resources)['root'])
        configure_models()
        report['model_check']='file presence only; not content or loading validation'
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
