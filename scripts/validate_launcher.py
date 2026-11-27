#!/usr/bin/env python3
"""Exercise the Bash launcher with a real local subset, never training FLUX."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',default='part-edit-experiments:stage4')
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--base-models',type=Path)
    parser.add_argument('--metric-weights',type=Path)
    args=parser.parse_args()
    out=args.report_dir.resolve()
    if out.exists():raise ValueError('Use a new report directory')
    out.mkdir(parents=True)
    resources=out/'resources'
    logs=[]

    def call(command,expected=0):
        full=['bash',str(ROOT/'run.sh'),*command,'--image',args.image]
        result=subprocess.run(full,cwd=ROOT,capture_output=True,text=True)
        logs.append({'command':command,'exit_code':result.returncode,
                     'stdout_tail':result.stdout[-6000:],'stderr_tail':result.stderr[-2000:]})
        (out/'commands.local.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2)+'\n')
        if (expected==0 and result.returncode!=0) or (expected!=0 and result.returncode==0):
            raise RuntimeError(f'Unexpected command result: {command}\n{result.stdout}\n{result.stderr}')
        print('PASS',command[0],flush=True)
        return result

    call(['list'])
    call(['check'])
    call(['smoke'])
    common=['--resources',str(resources)]
    prepared=call(['prepare',*common,'--bundle',str(args.bundle.resolve()),'--only','dataset','--offline'])
    if 'installed_and_verified' not in prepared.stdout:raise RuntimeError('Dataset not installed')
    repeated=call(['prepare',*common,'--bundle',str(args.bundle.resolve()),'--only','dataset','--offline'])
    if 'verified_existing' not in repeated.stdout:raise RuntimeError('Repeat preparation not verified')
    data=call(['check',*common,'--scope','data'])
    if not json.loads(data.stdout).get('subset'):raise RuntimeError('Smoke data is not labeled as a subset')
    call(['plan',*common,'--run-id','plan_only','--limit','2'])
    plan=json.loads((resources/'outputs/plan_only/run_meta.json').read_text())
    if plan['execution_requested'] or not plan['dataset_is_subset']:raise RuntimeError('Plan status incorrect')
    dataset=resources/'datasets/blender'
    oracle_command=['docker','run','--rm','--network','none','--user',f'{os.getuid()}:{os.getgid()}',
                    '--mount',f'type=bind,src={resources},dst=/resources',args.image,
                    'python','scripts/make_oracle.py','--resources','/resources']
    oracle=subprocess.run(oracle_command,capture_output=True,text=True,check=True)
    logs.append({'command':['diagnostic_composite_oracle'],'exit_code':0,'stdout_tail':oracle.stdout,'stderr_tail':oracle.stderr})
    evaluate=['eval',*common,'--predictions','outputs/oracle_predictions','--run-id','oracle_eval']
    if args.metric_weights:evaluate+=['--metric-weights',str(args.metric_weights.resolve())]
    else:evaluate+=['--no-lpips']
    call(evaluate)
    summary=json.loads((resources/'outputs/oracle_eval/metrics/summary.json').read_text())
    if summary['cases']!=2 or summary['deltaE00_target']>1e-6 or summary['PSNR_exact_matches']!=2:
        raise RuntimeError('Oracle metric self-check failed')
    if args.metric_weights and summary['LPIPS_non_target']>1e-6:raise RuntimeError('Oracle LPIPS mismatch')
    unavailable=call(['prepare','--resources',str(out/'unpublished'),'--offline'],expected=2)
    if 'not published/configured' not in unavailable.stderr:raise RuntimeError('Unpublished HF failure unclear')
    missing=call(['train',*common,'--run-id','must_not_train','--gpus','0'],expected=1)
    if (resources/'outputs/must_not_train').exists() or 'missing files' not in missing.stderr:
        raise RuntimeError('Missing-model training did not fail before output creation')
    if args.base_models:
        call(['check',*common,'--scope','models','--base-models',str(args.base_models.resolve())])
    image_id=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',args.image],text=True).strip()
    report={'status':'passed','image':args.image,'image_id':image_id,'commands':len(logs),
            'dataset_samples':{'train':2,'val':2,'test':2},'data_is_subset':True,
            'local_bundle_prepare_and_repeat':'passed','plan_did_not_execute':True,
            'oracle_eval_cases':summary['cases'],'oracle_deltaE00_target':summary['deltaE00_target'],
            'oracle_lpips':summary['LPIPS_non_target'],'missing_model_train_blocked':True,
            'oracle_definition':'GT inside exact mask, source outside; diagnostic only, not a model prediction',
            'unpublished_hf_error':'passed','base_model_presence_checked':bool(args.base_models),
            'not_validated':['live HF download (repos not created)','full FLUX model loading','real training',
                             'full training resume','multi-GPU communication','24GiB VRAM budget']}
    (out/'validation.local.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
