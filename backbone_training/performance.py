"""Summarize a single torchrun session without counting warmup or earlier attempts twice."""
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path
from monitor import snapshot


def events(path, session):
    if not path.exists():
        return
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # interrupted last record
            if event.get('session') == session:
                yield event


def stats(values):
    if not values:
        return None
    values = sorted(values)
    return dict(n=len(values), mean=round(statistics.mean(values), 3),
                p50=round(statistics.median(values), 3), p95=values[math.ceil(.95*len(values))-1], max=values[-1])


def summarize(logs, session):
    devices = defaultdict(lambda: defaultdict(list))
    for item in events(logs/'devices.jsonl', session):
        for card in item['gpus']:
            samples = devices[card['uuid']]
            samples['device_used_MiB'].append(card['used_MiB'])
            if card['util_pct'] is None:
                continue
            samples['all_util_pct'].append(card['util_pct'])
            if card['event'] in ('training', 'checkpoint'):
                samples['training_util_pct'].append(card['util_pct'])
    ranks = {}
    for path in sorted(logs.glob('rank*.jsonl')):
        fields = defaultdict(list)
        steps = retries = 0
        uid = None
        for row in events(path, session):
            uid = row['uuid']
            event = row['event']
            if event=='loaded':
                fields[row['stage']+'_load_s'].append(row['load_s'])
            elif event=='loading':
                fields[row['stage']+'_wait_s'].append(row['wait_s'])
            elif event=='checkpoint':
                fields['checkpoint_write_s'].append(row['write_s'])
            elif event=='retry_checkpointed':
                retries+=1
            elif event=='training':
                steps+=1
                fields['step_reserved_peak_MiB'].append(row['step_reserved_peak_MiB'])
                if steps>1:
                    for key in ('seconds','input_wait_ms','forward_backward_ms','sync_ms','optimizer_ms','kept_blocks'):
                        if key in row:
                            fields[key].append(row[key])
                if path.stem=='rank0':
                    fields['avg_images_sec']=[row['avg_images_sec']]
        if uid is None:
            continue
        fields.update(devices[uid])
        ranks[path.stem] = dict(uuid=uid,steps=steps,retries=retries,**{k:stats(v) for k,v in fields.items()})
    return dict(session=session,ranks=ranks)


if __name__=='__main__':
    logs=Path(os.environ['RUN'])/'logs'
    report=summarize(logs,os.environ['RUN_SESSION'])
    snapshot(logs/'performance.json',report)
    for name,d in report['ranks'].items():
        def get(field,stat):
            return d.get(field,{}).get(stat,'n/a')
        print(f"PERF {name} steps={d['steps']} retries={d['retries']} "
              f"training_util_mean={get('training_util_pct','mean')}% "
              f"max_device_sample={get('device_used_MiB','max')}MiB "
              f"step_p50={get('seconds','p50')}s sync_p95={get('sync_ms','p95')}ms "
              f"input_wait_p95={get('input_wait_ms','p95')}ms")
