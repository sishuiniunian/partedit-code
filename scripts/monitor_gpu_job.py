#!/usr/bin/env python3
"""Host monitor: attribute NVML resident memory only to this container's PIDs."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def output(args):
    return subprocess.run(args,capture_output=True,text=True,check=True).stdout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=0.5)
    parser.add_argument('--max-seconds',type=int,default=604800)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={'container':args.container,'status':'monitoring','samples':0,'training_samples':0,
            'process_resident_peak_gib':{},'training_process_resident_peak_gib':{},
            'source':'nvidia-smi per-process used_memory, filtered by docker top host PIDs',
            'target_gib':[20.0,23.0],'excludes_other_containers':True}
    started=time.time()
    while time.time()-started<args.max_seconds:
        state=json.loads(output(['docker','inspect','--format','{{json .State}}',args.container]))
        if not state['Running']:
            report.update(status='completed' if state['ExitCode']==0 else 'failed',exit_code=state['ExitCode'],oom_killed=state['OOMKilled'])
            break
        try:
            lines=output(['docker','top',args.container,'-eo','pid,args']).splitlines()[1:]
            processes={int(line.strip().split(None,1)[0]):line for line in lines if line.strip()}
            train_pids={pid for pid,line in processes.items() if 'training/cached_train.py' in line or 'training/train.py' in line or 'training/text_train.py' in line}
            memory=output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'])
            total={};training={}
            for line in memory.splitlines():
                fields=[v.strip() for v in line.split(',')]
                if len(fields)!=3:continue
                gpu,pid,used=fields
                if not pid.isdigit() or int(pid) not in processes:continue
                try:gib=float(used)/1024
                except ValueError:continue
                total[gpu]=total.get(gpu,0)+gib
                if int(pid) in train_pids:training[gpu]=training.get(gpu,0)+gib
            for key,values in (('process_resident_peak_gib',total),('training_process_resident_peak_gib',training)):
                for gpu,used in values.items():report[key][gpu]=max(report[key].get(gpu,0),used)
            report['samples']+=1
            report['training_samples']+=bool(training)
        except subprocess.CalledProcessError as exc:
            report['last_sample_error']=f'process sample exit {exc.returncode}'
        report['elapsed_seconds']=round(time.time()-started,2)
        temp=args.output.with_suffix('.partial')
        temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(args.output)
        time.sleep(args.interval)
    else:report['status']='monitor_timeout_job_not_terminated'
    report['elapsed_seconds']=round(time.time()-started,2)
    peaks=report['training_process_resident_peak_gib']
    report['training_target_observed']=bool(peaks) and all(20.0<=v<=23.0 for v in peaks.values())
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
