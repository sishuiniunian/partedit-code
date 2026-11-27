#!/usr/bin/env python3
"""Real five-step text/DiT training, full-state replay and three-LoRA inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.paths import resource_paths


def equal_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resources',type=Path,required=True)
    p.add_argument('--cache-source',type=Path,required=True)
    p.add_argument('--cache-files',nargs='+',required=True)
    p.add_argument('--run-id',default='text_lora_full_smoke')
    p.add_argument('--memory-budget-gib',type=float,default=22.4)
    p.add_argument('--uncheckpointed-single-blocks',type=int,default=7)
    args=p.parse_args()
    if not args.run_id.replace('_','').replace('-','').isalnum():raise ValueError('Invalid run ID')
    paths=resource_paths(args.resources);out=paths['outputs']/args.run_id
    if out.exists():raise ValueError('Use a fresh smoke run ID')
    out.mkdir(parents=True);stages=[]
    def run(name,command):
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        stages.append({'stage':name,'exit_code':result.returncode})
        (out/'progress.json').write_text(json.dumps(stages,indent=2)+'\n')
        if result.returncode:
            print((out/(name+'.log')).read_text()[-7000:],flush=True)
            raise RuntimeError('Text smoke stage failed: '+name)
        print('PASS',name,flush=True)
    cache=out/'verified_cache'
    run('cache_validation',['scripts/prepare_smoke_cache.py','--resources',str(paths['root']),
        '--cache-source',str(args.cache_source),'--cache-files',*args.cache_files,'--output',str(cache),
        '--method','sca_v1','--memory-budget-gib',str(args.memory_budget_gib)])
    common=['training/text_train.py','--cache',str(cache),'--max-updates','5',
            '--memory-budget-gib',str(args.memory_budget_gib),
            '--uncheckpointed-single-blocks',str(args.uncheckpointed_single_blocks)]
    run('continuous',common+['--output',str(out/'continuous'),'--save-at','3'])
    run('resumed',common+['--output',str(out/'resumed'),'--resume-state',str(out/'continuous/state-3.pt')])
    a=torch.load(out/'continuous/state-5.pt',map_location='cpu',weights_only=False)
    b=torch.load(out/'resumed/state-5.pt',map_location='cpu',weights_only=False)
    max_diff=max(float((a['model'][k].float()-b['model'][k].float()).abs().max()) for k in a['model'])
    if max_diff!=0 or not equal_tree(a['optimizer'],b['optimizer']) or not equal_tree(a['scheduler'],b['scheduler']):
        raise RuntimeError('Continuous/resumed training states differ')
    training=json.loads((out/'continuous/training_report_rank_0.json').read_text())
    resumed=json.loads((out/'resumed/training_report_rank_0.json').read_text())
    if training['losses'][3:]!=resumed['losses']:raise RuntimeError('Resume loss sequence differs')
    bundle=out/'continuous/step-5'
    for name in ('dit','clip','t5'):
        from hashlib import sha256
        if sha256((bundle/(name+'.safetensors')).read_bytes()).digest()!=sha256((out/'resumed/step-5'/(name+'.safetensors')).read_bytes()).digest():
            raise RuntimeError('Exported inference weights differ')
    run('inference',['scripts/pipeline.py','infer','--resources',str(paths['root']),
        '--exp','exp02_text_lora','--checkpoint',str(bundle.relative_to(paths['root'])),
        '--run-id',args.run_id+'_infer','--limit','2','--memory-budget-gib',str(args.memory_budget_gib)])
    run('evaluation',['scripts/pipeline.py','eval','--resources',str(paths['root']),
        '--exp','exp02_text_lora','--predictions',f'outputs/{args.run_id}_infer/eval/preds',
        '--run-id',args.run_id+'_eval','--limit','2'])
    metrics=json.loads((paths['outputs']/(args.run_id+'_eval')/'metrics/summary.json').read_text())
    if metrics['cases']!=2:raise RuntimeError('Expected two evaluated predictions')
    report={'status':'passed','experiment':'exp02_text_lora','training_updates':5,'resume_start':3,
        'max_resume_parameter_difference':max_diff,'optimizer_state_equal':True,'scheduler_equal':True,
        'resumed_losses_equal':True,'inference_bundles_equal':True,'training':training,'resumed':resumed,
        'inferred_and_evaluated_images':2,'metrics':metrics,'stages':stages,
        'scope':'single GPU, two verified 1024-square training samples; engineering smoke only',
        'physical_24gib_gpu_validated':False,'eight_gpu_validated':False}
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'passed','resume_max_diff':max_diff,'images':2}),flush=True)


if __name__=='__main__':main()
