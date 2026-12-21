#!/usr/bin/env python3
"""Human- and AI-friendly live progress dashboard for backbone_training runs."""
from __future__ import annotations
import csv, json, os, time
from monitor import read_json
from pathlib import Path

root = Path(os.environ.get("ROOT", Path.home() / ("partedit_sd_runs" if os.getenv("PROFILE")=="local" else "partedit_base_runs")))
now = time.time()

print(f"=== ROOT: {root} ===")
phase = read_json(root/'logs/phase.json')
live = read_json(root/'logs/live.json')
if phase:
    print(f"Queue {phase.get('position','?')}/{phase.get('count','?')}   next={phase.get('next_job','?')}")
    print(f"{phase['time']}  {phase['tag']}/{phase['mode']}/{phase['job']}  "
          f"{phase['phase']} {phase['detail']}  session={phase['session']}")
    if 'previous_s' in phase:
        print(f"Previous {phase['previous']} took {phase['previous_s']:.1f}s")
if live and live.get('session')==phase.get('session') and live.get('start')==phase.get('start'):
    age=int(now-(root/'logs/live.json').stat().st_mtime)
    print(f"Sample age {age}s  phase {live['phase_s']}s  host RAM free {live['ram_free_GiB']} GiB  "
          f"disk free {live['disk_free_GiB']} GiB")
    if age>15:
        print("STALE GPU sample. Check docker ps and container.log.")
    print("GPU  rank   util   avg60   used/total MiB  free MiB   peak*  temp C  power W  event")
    for gpu in live['gpus']:
        print(f"{gpu['index']:>3}  {str(gpu['rank']):>4} {str(gpu['util_pct']):>5}% "
              f"{str(gpu['avg60_pct']):>6}% {gpu['used_MiB']:>6}/{gpu['total_MiB']:<6} "
              f"{gpu['free_MiB']:>8} {gpu['phase_peak_MiB']:>7} {str(gpu['temperature_C']):>7}"
              f" {gpu['power_W']:>8}  {gpu['event']}")
    print("* Highest device memory sampled during this phase (MiB).")
    for warning in live['warnings']:
        print('WARNING',warning)
status_files = sorted(root.glob("*/*/*/logs/status*.json"))
if not status_files:
    print("No status*.json found yet.")
else:
    header = f"{'RUN':<28} {'GPU':>3} {'AGE':>5} {'STAGE':<7} {'EVENT':<12} {'PROG':<18} {'ETA(m)':>7} {'LOSS':>8} {'GRAD':>8} {'PEAK(MiB)':>9}"
    print(header)
    print("-" * len(header))
    for path in status_files:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        run_rel = str(path.parents[1].relative_to(root))
        age = f"{int(now - path.stat().st_mtime)}s"
        if "step" in d and "total_steps" in d:
            prog = f"ep{d.get('epoch','?')}/{d.get('epochs','?')} {d['step']}/{d['total_steps']}"
        elif "done" in d and "total" in d:
            prog = f"{d['done']}/{d['total']} ({d.get('percent', 0):.1f}%)"
        else:
            prog = "-"
        eta = f"{d['eta_minutes']:.1f}" if "eta_minutes" in d else "-"
        loss = f"{d['loss']:.4f}" if isinstance(d.get("loss"), (int, float)) else "-"
        gnorm = f"{d['grad_norm']:.4f}" if isinstance(d.get("grad_norm"), (int, float)) else "-"
        peak = str(d.get("peak_MiB", "-"))
        print(
            f"{run_rel:<28} {str(d.get('local_rank','?')):>3} {age:>5} "
            f"{str(d.get('stage','-')):<7} {str(d.get('event','-')):<12} {prog:<18} "
            f"{eta:>7} {loss:>8} {gnorm:>8} {peak:>9}"
        )

if phase:
    logs=root/phase['tag']/phase['mode']/phase['job']/'logs'
    for path in sorted(logs.glob('status*.json')):
        snap=read_json(path)
        if snap.get('session')!=phase['session']:
            continue
        if snap.get('event')=='error':
            print(path.name,snap['traceback'].strip().splitlines()[-1])
        if 'forward_backward_ms' in snap:
            timing=' '.join(f"{k}={snap[k]}" for k in ('input_wait_ms','forward_backward_ms','sync_ms',
                'optimizer_ms','avg_images_sec','kept_blocks','recomputed_blocks','step_reserved_peak_MiB') if k in snap)
            print(path.stem,timing)
    perf=read_json(logs/'performance.json')
    if perf.get('session')==phase['session']:
        for name,r in perf['ranks'].items():
            print(name,'steps',r['steps'],'training util avg %',r.get('training_util_pct',{}).get('mean','n/a'),
                  'max device MiB',r.get('device_used_MiB',{}).get('max','n/a'),
                  'sync p95 ms',r.get('sync_ms',{}).get('p95','n/a'),'retries',r['retries'])

metrics_csv = root / "all_metrics.csv"
if metrics_csv.exists():
    print("\n=== COMPLETED METRICS (all_metrics.csv) ===")
    with metrics_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        print(
            f"  {r.get('run',''):<26} {r.get('split',''):<4} N={r.get('N','?'):>3} | "
            f"BG={float(r['BG-PSNR']):5.2f} BGdE={float(r['BG-dE00']):5.2f} Bnd={float(r['Boundary-dE']):5.2f} | "
            f"Tgt={float(r['Target-dE']):5.2f} (<5:{float(r['Target_lt5_pct']):4.1f}%) "
            f"Cov10={float(r['GT-Cov@10']):5.1f}% InPSNR={float(r['In-PSNR']):5.2f} | "
            f"rL={float(r['Shading_r_L']):.4f} Grad={float(r['Grad-Sim']):.4f}"
        )
