"""One NVSMI poll per host, tagged with the active job and torchrun stage."""
import csv
import datetime
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict, deque

from runtime import GIB, host_available

FIELDS = 'index,uuid,name,memory.total,memory.used,utilization.gpu,utilization.memory,temperature.gpu,power.draw'


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def snapshot(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False)+'\n')
    tmp.replace(path)


def append(path, record):
    with path.open('a') as f:
        print(json.dumps(record, ensure_ascii=False), file=f)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def phase(root, session, name, job, mode, detail):
    logs = root/'logs'
    now = time.time()
    prev = read_json(logs/'phase.json')
    item = dict(time=stamp(), start=now, session=session, phase=name, job=job, mode=mode,
                tag=os.getenv('TAG','default'), detail=detail,
                position=os.getenv('QUEUE_INDEX','1'),count=os.getenv('QUEUE_TOTAL','1'),
                next_job=os.getenv('QUEUE_NEXT','end'))
    if prev.get('session') == session:
        item.update(previous=prev['phase'], previous_s=round(now-prev['start'],2))
    snapshot(logs/'phase.json',item)
    append(logs/'phases.jsonl',item)


def number(value):
    try:
        return int(value)
    except ValueError:
        return None


def devices(output):
    for row in csv.reader(output.splitlines(),skipinitialspace=True):
        if len(row)!=9:
            raise ValueError('Unexpected nvidia-smi output')
        index,uid,name,total,used,util,mem_util,temp,power = row
        total,used = int(total),int(used)
        yield dict(index=int(index),uuid=uid.removeprefix('GPU-'),name=name,total_MiB=total,
                   used_MiB=used,free_MiB=total-used,util_pct=number(util),memory_util_pct=number(mem_util),
                   temperature_C=number(temp),power_W=power)


def monitor(root,session):
    parent = os.getppid()
    logs = root/'logs'
    interval = 2
    next_report = 0
    previous = None
    windows = defaultdict(deque)
    peaks = defaultdict(int)
    with (logs/'gpus.csv').open('a', buffering=1) as f:
        if not f.tell():
            print('timestamp,'+FIELDS,file=f)
        while os.getppid()==parent:
            try:
                raw = subprocess.check_output(['nvidia-smi','--query-gpu='+FIELDS,
                    '--format=csv,noheader,nounits'],text=True,timeout=6)
                now,ts = time.time(),stamp()
                for line in raw.splitlines():
                    print(ts+','+line,file=f)
                info = read_json(logs/'phase.json')
                if info.get('session')!=session:
                    break
                run = root/info['tag']/info['mode']/info['job']/'logs'
                ranks = {}
                if info['phase'] in ('train','encode'):
                    for path in run.glob('status*.json'):
                        d = read_json(path)
                        if d.get('session')==session and d.get('stage')==info['phase']:
                            ranks[d['uuid']]=d
                if previous!=info['start']:
                    windows.clear()
                    peaks.clear()
                    next_report=0
                    previous=info['start']
                cards = list(devices(raw))
                flags = []
                for gpu in cards:
                    uid = gpu['uuid']
                    rank = ranks.get(uid,{})
                    event = rank.get('event','-')
                    workload = {'checkpoint':'training'}.get(event,event)
                    group = (uid,workload)
                    gpu.update(rank=rank.get('local_rank'),event=event,step=rank.get('step'),
                               done=rank.get('done'),total=rank.get('total'),eta_min=rank.get('eta_minutes'))
                    peaks[uid]=max(peaks[uid],gpu['used_MiB'])
                    gpu['phase_peak_MiB']=peaks[uid]
                    window=windows[group]
                    if gpu['util_pct'] is not None:
                        window.append((now,gpu['util_pct']))
                    while window and now-window[0][0]>60:
                        window.popleft()
                    gpu['avg60_pct']=round(statistics.mean(x[1] for x in window),1) if window else None
                    if workload=='training' and len(window)>=20 and now-window[0][0]>=50 and gpu['avg60_pct']<70:
                        flags.append(f"GPU{gpu['index']} training utilization {gpu['avg60_pct']}%")
                    if gpu['free_MiB']<=1536 or gpu['used_MiB']>=22528:
                        flags.append(f"GPU{gpu['index']} memory {gpu['used_MiB']} MiB")
                record = dict(info, sample_time=ts, phase_s=round(now-info['start'],1),gpus=cards,
                              ram_free_GiB=round(host_available()/GIB,1),
                              disk_free_GiB=round(shutil.disk_usage(root).free/GIB,1),warnings=flags)
                snapshot(logs/'live.json',record)
                if run.is_dir():
                    append(run/'devices.jsonl',record)
                if now>=next_report:
                    progress=[]
                    for rank in sorted(ranks.values(),key=lambda d:d['local_rank']):
                        if 'step' in rank and 'total_steps' in rank:
                            progress.append(f"ep{rank['epoch']}/{rank['epochs']} step={rank['step']}/{rank['total_steps']} "
                                            f"loss={rank['loss']:.5g} avg={rank['avg_images_sec']}img/s ETA={rank['eta_minutes']}min")
                        elif 'done' in rank:
                            progress.append(f"{rank.get('split','')} {rank['done']}/{rank['total']} ETA={rank['eta_minutes']}min")
                    summary=' '.join(f"g{g['index']}={g['event']}:{g['util_pct']}%/{g['used_MiB']}MiB" for g in cards)
                    line=(f"{ts} HEARTBEAT [{info['position']}/{info['count']}] {info['mode']}/{info['job']} {info['phase']} "
                          f"{record['phase_s']}s RAM_free={record['ram_free_GiB']}GiB "
                          f"disk_free={record['disk_free_GiB']}GiB {summary}")
                    if progress:line+=' ranks='+' | '.join(progress)
                    print(line,flush=True)
                    if flags:print(ts,'WARNING',*flags,flush=True)
                    next_report=now+30
            except Exception as exc:
                print(stamp(),'telemetry error',repr(exc),flush=True)
            time.sleep(interval)


if __name__=='__main__':
    root=Path(sys.argv[1])
    session=os.environ['RUN_SESSION']
    if len(sys.argv)>2:
        phase(root,session,*sys.argv[2:])
    else:
        monitor(root,session)
