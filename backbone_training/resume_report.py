"""Capture previous job evidence before the next phase overwrites live.json."""
from pathlib import Path
import json,os,sys,datetime
root=Path(os.environ['ROOT'])
logs=root/'logs'
def read(p):
    try:return json.loads(p.read_text())
    except (ValueError,OSError):return {}
def fields(d,names):return {k:d[k] for k in names.split() if k in d}
def inspect(root):
    live=read(root/'logs/live.json')
    report=dict(previous=fields(live,'job mode phase sample_time phase_s ram_free_GiB disk_free_GiB warnings'),
                last_phase=fields(read(root/'logs/phase.json'),'job mode phase time detail'),
                devices=[fields(g,'index used_MiB free_MiB util_pct avg60_pct event') for g in live.get('gpus',[])],
                jobs={})
    for mode in ['smoke','full']:
        for p in sorted((root/'native'/mode).glob('*')):
            if not p.is_dir():continue
            state=dict(complete=(p/('complete_b966' if mode=='full' else 'complete')).is_file(),
                       checkpoint=(p/'latest.pt').is_file(),
                       ranks=[fields(read(q),'local_rank time stage event step done total error_type') for q in sorted((p/'logs').glob('status*.json'))])
            report['jobs'][mode+'/'+p.name]=state
    return report
if __name__=='__main__':
    r=inspect(root)
    path=logs/('resume-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'.json')
    path.write_text(json.dumps(r,indent=2,ensure_ascii=False))
    print('Previous run:',r['last_phase'],'diagnostics:',path,flush=True)
    for key,v in r['jobs'].items():print(key,'complete=',v['complete'],'checkpoint=',v['checkpoint'])
    for key,v in r['jobs'].items():
        if key.startswith('full/') and not v['complete'] and not v['checkpoint']:
            p=root/'native'/key
            if any(p.glob('ep*.safetensors')) or (p/'complete').exists() or any(x.get('stage')=='train' and (x.get('step') or 0)>=200 for x in v['ranks']):
                sys.exit(f'{p}: earlier training detected but latest.pt is missing. Refusing to restart from zero.')
