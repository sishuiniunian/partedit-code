#!/usr/bin/env python3
"""Launch data-parallel multi-GPU inference shards and merge manifests/progress."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.progress import ProgressTracker, atomic_write_json


def merge_shards(out_dir, num_shards):
    out_dir = Path(out_dir)
    merged_records = []
    for idx in range(num_shards):
        shard_manifest = out_dir / f"manifest.shard{idx}.jsonl"
        if shard_manifest.is_file():
            for line in shard_manifest.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    merged_records.append(json.loads(line))
    manifest_tmp = out_dir / "manifest.jsonl.tmp"
    manifest_tmp.write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in merged_records),
        encoding="utf-8",
    )
    manifest_tmp.replace(out_dir / "manifest.jsonl")

    shard_perfs = []
    for idx in range(num_shards):
        perf_path = out_dir / f"infer_perf.shard{idx}.json"
        if perf_path.is_file():
            shard_perfs.append(json.loads(perf_path.read_text(encoding="utf-8")))
    summary = {
        "status": "passed",
        "num_shards": num_shards,
        "total_images": len(merged_records),
        "shard_reports": shard_perfs,
    }
    atomic_write_json(out_dir / "infer_perf.json", summary)
    return summary


def count_jsonl_rows(path):
    return sum(1 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--worker-script", required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be positive")
    extra = list(args.worker_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    total_rows = count_jsonl_rows(args.jsonl)
    if total_rows < 1:
        raise ValueError("Empty inference manifest")
    effective_shards = min(args.num_shards, total_rows)
    (args.out / "preds").mkdir(parents=True, exist_ok=True)
    tracker = ProgressTracker(
        total_units=total_rows,
        stage_name=f"infer_{effective_shards}gpu",
        progress_file=args.out / "progress.json",
        extra={"num_shards": effective_shards},
    )

    procs = []
    for idx in range(effective_shards):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(idx)
        cmd = [
            sys.executable,
            args.worker_script,
            "--jsonl",
            str(args.jsonl),
            "--out",
            str(args.out),
            "--num-shards",
            str(effective_shards),
            "--shard-index",
            str(idx),
            *extra,
        ]
        log_path = args.out / f"infer_shard{idx}.log"
        log_handle = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        procs.append((idx, proc, log_handle, log_path))

    last_reported = -1
    try:
        while True:
            alive = [p for _, p, _, _ in procs if p.poll() is None]
            done_count = 0
            for idx in range(effective_shards):
                sp = args.out / f"progress.shard{idx}.json"
                if sp.is_file():
                    try:
                        done_count += int(json.loads(sp.read_text(encoding="utf-8")).get("completed", 0))
                    except (json.JSONDecodeError, OSError, ValueError):
                        pass
            if done_count != last_reported:
                snap = tracker.update(min(done_count, total_rows))
                print(tracker.format_line(snap), flush=True)
                last_reported = done_count
            if not alive:
                break
            time.sleep(2.0)
    finally:
        for _, _, handle, _ in procs:
            handle.close()

    failed = [(idx, p.returncode, str(lp)) for idx, p, _, lp in procs if p.returncode != 0]
    if failed:
        tracker.update(max(0, last_reported), status="failed", extra={"failed_shards": failed})
        for idx, code, lp in failed:
            print(f"[ERROR] Inference shard {idx} exited with code {code}; see {lp}", file=sys.stderr, flush=True)
        raise SystemExit(1)

    summary = merge_shards(args.out, effective_shards)
    tracker.update(total_rows, status="completed", extra={"merged_images": summary["total_images"]})
    print(f"[infer_sharded] merged {summary['total_images']} predictions across {effective_shards} GPUs", flush=True)


if __name__ == "__main__":
    main()
