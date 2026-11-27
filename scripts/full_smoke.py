#!/usr/bin/env python3
"""Five real updates, 3->5 state replay, two image edits and metrics. No long run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.paths import resource_paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources',type=Path,required=True)
    parser.add_argument('--cache-source',type=Path,required=True)
    parser.add_argument('--cache-files',nargs='+',required=True)
    parser.add_argument('--run-id',default='sca_v1_full_smoke')
    parser.add_argument('--memory-budget-gib',type=float,default=22.4)
    parser.add_argument('--exp',choices=['exp07_sca_v1','exp01_rgb_precolor'],default='exp07_sca_v1')
    parser.add_argument('--uncheckpointed-single-blocks',type=int)
    args=parser.parse_args()
    method='rgb_precolor' if args.exp=='exp01_rgb_precolor' else 'sca_v1'
    if args.uncheckpointed_single_blocks is None:args.uncheckpointed_single_blocks=8 if method=='rgb_precolor' else 0
    if not args.run_id.replace('_','').replace('-','').isalnum():raise ValueError('Invalid smoke run ID')
    paths=resource_paths(args.resources)
    out=paths['outputs']/args.run_id
    if out.exists():raise ValueError('Use a fresh smoke run ID')
    out.mkdir(parents=True)
    stages=[]

    def run(name,command):
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        stages.append({'stage':name,'exit_code':result.returncode})
        (out/'progress.json').write_text(json.dumps(stages,indent=2)+'\n')
        if result.returncode:
            print((out/(name+'.log')).read_text()[-6000:],flush=True)
            raise RuntimeError(f'Smoke stage failed: {name}; see log')
        print('PASS',name,flush=True)

    cache=out/'verified_cache'
    run('cache_validation',['scripts/prepare_smoke_cache.py','--resources',str(paths['root']),
        '--cache-source',str(args.cache_source),'--cache-files',*args.cache_files,'--output',str(cache),
        '--memory-budget-gib',str(args.memory_budget_gib),'--method',method])
    common=['training/cached_train.py','--cache',str(cache),'--max-updates','5',
            '--memory-budget-gib',str(args.memory_budget_gib),'--method',method,
            '--uncheckpointed-single-blocks',str(args.uncheckpointed_single_blocks)]
    run('continuous',common+['--output',str(out/'continuous'),'--save-at','3'])
    run('resumed',common+['--output',str(out/'resumed'),'--resume-state',str(out/'continuous/state-3.pt')])
    a=torch.load(out/'continuous/state-5.pt',map_location='cpu',weights_only=False)
    b=torch.load(out/'resumed/state-5.pt',map_location='cpu',weights_only=False)
    differences={key:float((a['model'][key].float()-b['model'][key].float()).abs().max()) for key in a['model']}
    max_diff=max(differences.values())
    if max_diff!=0:raise RuntimeError(f'Resume weights differ from continuous run: {max_diff}')
    if a['scheduler']!=b['scheduler'] or a['step']!=5 or b['step']!=5:raise RuntimeError('Resume scheduler/step mismatch')
    for key,state in a['optimizer']['state'].items():
        for name,value in state.items():
            other=b['optimizer']['state'][key][name]
            if isinstance(value,torch.Tensor) and not torch.equal(value,other):raise RuntimeError('Optimizer state mismatch')
    training=json.loads((out/'continuous/training_report.json').read_text())
    resumed=json.loads((out/'resumed/training_report.json').read_text())
    if training['losses'][3:]!=resumed['losses']:raise RuntimeError('Resumed loss sequence mismatch')
    run('inference',['scripts/pipeline.py','infer','--resources',str(paths['root']),'--exp',args.exp,
        '--checkpoint',str((out/'continuous/step-5.safetensors').relative_to(paths['root'])),
        '--run-id',args.run_id+'_infer','--limit','2','--memory-budget-gib',str(args.memory_budget_gib)])
    run('evaluation',['scripts/pipeline.py','eval','--resources',str(paths['root']),
        '--exp',args.exp,'--predictions',f'outputs/{args.run_id}_infer/eval/preds','--run-id',args.run_id+'_eval','--limit','2'])
    metrics=json.loads((paths['outputs']/(args.run_id+'_eval')/'metrics/summary.json').read_text())
    if metrics['cases']!=2:raise RuntimeError('Expected two evaluated predictions')
    report={'status':'passed','experiment':args.exp,'training_updates':5,'resume_start':3,'resumed_updates':2,
            'max_resume_parameter_difference':max_diff,'optimizer_state_equal':True,'resumed_losses_equal':True,
            'inferred_and_evaluated_images':metrics['cases'],'training':training,'resumed':resumed,
            'metrics':metrics,'stages':stages,
            'scope':'single GPU, verified two-sample cache, real 1024 resolution; not a quality benchmark or multi-GPU test',
            'physical_24gib_gpu_validated':False}
    (out/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','training_updates','max_resume_parameter_difference','inferred_and_evaluated_images')},indent=2))


if __name__=='__main__':main()
