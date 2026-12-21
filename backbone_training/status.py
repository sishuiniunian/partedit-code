#!/usr/bin/env python3
"""Human- and AI-friendly live progress dashboard for backbone_training runs."""
from __future__ import annotations
import csv, json, os, time
from pathlib import Path

root = Path(os.environ.get("ROOT", Path.home() / ("partedit_sd_runs" if os.getenv("PROFILE")=="local" else "partedit_base_runs")))
now = time.time()

print(f"=== ROOT: {root} ===")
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
