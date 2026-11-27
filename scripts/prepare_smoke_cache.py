#!/usr/bin/env python3
"""Verify explicit local cache samples against raw images, masks and frozen VAE."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.bootstrap import configure, configure_models
from common.paths import resolve_under,resource_paths
configure()
import torch
from diffsynth.pipelines.flux_image import FluxImagePipeline,ModelConfig
from common.manifests import load_records


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources',type=Path,required=True)
    parser.add_argument('--cache-source',type=Path,required=True)
    parser.add_argument('--cache-files',nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--memory-budget-gib',type=float,default=22)
    parser.add_argument("--method",choices=["sca_v1","rgb_precolor"],default="sca_v1")
    parser.add_argument("--precolor-mode",choices=["rgb_replace","lab_ab"],default="rgb_replace")
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Cache output already exists')
    paths=resource_paths(args.resources)
    os.environ['PART_EDIT_RESOURCES']=str(paths['root'])
    model_root=configure_models()
    dataset=paths['datasets']/'blender'
    rows=load_records(dataset/'manifests/train.jsonl',dataset,'train',len(args.cache_files))
    if len(rows)!=len(args.cache_files):raise ValueError('Cache sample count mismatch')
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.memory_budget_gib*1024**3/total)
    torch.cuda.reset_peak_memory_stats()
    pipe=FluxImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device='cuda',
        model_configs=[ModelConfig(path=str(model_root/'black-forest-labs/FLUX.1-dev/ae.safetensors'))],
        tokenizer_1_config=None,tokenizer_2_config=None)
    pipe.vae_encoder.eval()
    report={'schema_version':1,'validation':'vae_and_mask_verified','samples':[],
            'method':args.method,'precolor_mode':args.precolor_mode if args.method=='rgb_precolor' else None,
            'scope':'source/target VAE latents, coarse mask, prompt and resolution; text embeddings inherited from original cache'}
    args.output.mkdir(parents=True)
    for i,(row,rel) in enumerate(zip(rows,args.cache_files)):
        source=resolve_under(args.cache_source,rel)
        shared,posi,nega=torch.load(source,map_location='cpu',weights_only=False)
        if posi['prompt']!=row['prompt']:raise ValueError('Cached prompt mismatch')
        with Image.open(resolve_under(dataset,row['flux_fill_image'])) as im:original=im.convert('RGB')
        with Image.open(resolve_under(dataset,row['image'])) as im:target=im.convert('RGB')
        width,height=original.size
        if (width,height)!=(shared['width'],shared['height']) or target.size!=original.size:
            raise ValueError('Cache resolution differs from images')
        with Image.open(resolve_under(dataset,row['flux_fill_mask'])) as im:mask=np.asarray(im.convert('L'))>=128
        packed=torch.from_numpy(mask.copy()).view(1,height//8,8,width//8,8).permute(0,2,4,1,3).reshape(1,64,height//8,width//8)
        if not torch.equal(packed,shared['fill_condition'][:,16:].bool()):raise ValueError('Cached coarse mask mismatch')
        errors={}
        with torch.no_grad():
            for label,image,expected in [('source',original,shared['fill_condition'][:,:16]),('target',target,shared['input_latents'])]:
                tensor=pipe.preprocess_image(image).to('cuda',torch.bfloat16)
                actual=pipe.vae_encoder(tensor,tiled=False).float().cpu()
                errors[label]=float((actual-expected.float()).abs().max())
                if not torch.allclose(actual,expected.float(),atol=0.02,rtol=0.002):
                    raise ValueError(f'Cached {label} VAE mismatch: {errors[label]}')
                del actual,tensor
        destination=args.output/f'{i:05d}.pth'
        if args.method=='rgb_precolor':
            from common.precolor import precolor
            import re
            color=re.search(r'#[0-9A-Fa-f]{6}',row['prompt']).group()
            rgb=[int(color[j:j+2],16) for j in (1,3,5)]
            painted=precolor(original,Image.fromarray(mask.astype(np.uint8)*255),rgb,args.precolor_mode)
            changed=np.array(painted)!=np.array(original)
            if changed[~mask].any():raise RuntimeError('Precolor modified pixels outside coarse mask')
            with torch.no_grad():
                encoded=pipe.vae_encoder(pipe.preprocess_image(painted).to('cuda',torch.bfloat16),tiled=False).cpu()
            shared['fill_condition'][:,:16]=encoded.to(shared['fill_condition'].dtype)
            torch.save((shared,posi,nega),destination)
            condition_dir=args.output/'conditions';condition_dir.mkdir(exist_ok=True)
            painted.save(condition_dir/(row['sample_id']+'.png'))
        else:shutil.copyfile(source,destination)
        report['samples'].append({'file':destination.name,'sample_id':row['sample_id'],
                                   'sha256':digest(destination),'max_abs_vae_error':errors})
        print(json.dumps(report['samples'][-1]),flush=True)
    report['peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
    (args.output/'cache_manifest.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
