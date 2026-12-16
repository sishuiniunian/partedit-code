"""Read-only checkpoint sweep on a real-photo manifest. One inference worker per GPU."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image
from partedit.bench_progress import Progress
from partedit.bench_weights import check_checkpoint, config_name
from partedit import configure_models, resource_paths
from partedit.log import atomic_write_json
from partedit.config import CONFIG_DIR, load_exp_config, load_records, resolve_under

DEFAULT = "human_coarse_manifest.jsonl"


def discover(folder, every, epochs=None, experiments=None):
    jobs = []
    for exp in sorted(folder.glob("exp*")):
        if not exp.is_dir() or (experiments and exp.name not in experiments):
            continue
        if not (CONFIG_DIR / (config_name(exp.name) + ".yaml")).is_file():
            print("No config, skipped:", exp.name)
            continue
        bundle = load_exp_config(config_name(exp.name))["method"] == "text_lora"
        found = []
        for path in (exp / "lora").glob("epoch-*"):
            match = re.fullmatch(r"epoch-(\d+)" + ("" if bundle else r"\.safetensors"), path.name)
            if not match:
                print("Unexpected checkpoint format:", path)
                continue
            ep = int(match[1]) + 1
            found.append(ep)
            selected = ep in epochs if epochs else ep % every == 0
            if selected:
                jobs.append((exp.name, ep, path))
        missing = set(epochs or range(every, max(found, default=0)+1, every)) - set(found)
        if missing or not found:
            print(exp.name, "missing epochs:", sorted(missing) if found else "no weights")
    return sorted(jobs)


def validate(manifest, limit):
    data = manifest.parent
    rows = load_records(manifest, data, "eval", limit)
    digest = hashlib.sha256(manifest.read_bytes())
    for row in rows:
        keys = ["flux_fill_image", "flux_fill_mask", "image", "exact_mask"]
        for key in keys:
            path = resolve_under(data, row[key])
            with Image.open(path) as im:
                if key == "flux_fill_image":
                    size = im.size
                    if any(d % 16 for d in size):
                        raise ValueError(f"Image must be aligned to 16 pixels: {path}")
                if im.size != size:
                    raise ValueError(f"Dimension mismatch: {path}")
                if "mask" in key and im.convert("L").getextrema()[1] < 128:
                    raise ValueError(f"Empty mask: {path}")
            digest.update(path.read_bytes())
    return rows, digest.hexdigest()[:12]


def select_gpus(visible_count, mask, ngpu=None, ids=None, dry_run=False):
    """Keep physical identifiers when re-masking each subprocess to one GPU."""
    if ngpu is not None and ngpu <= 0:
        raise ValueError("--ngpu must be positive")
    if not visible_count and not dry_run:
        raise ValueError("No visible CUDA devices. Check CUDA_VISIBLE_DEVICES and Docker --gpus.")
    def split(value):
        devices = [s.strip() for s in value.split(",")]
        if len(set(devices)) != len(devices) or any(
            not re.fullmatch(r"0|[1-9][0-9]*|(?:GPU|MIG)-[A-Za-z0-9_./-]+", x) for x in devices
        ):
            raise ValueError(f"Invalid or duplicate GPU IDs: {value}")
        return devices

    requested = split(ids) if ids and ids != "auto" else None
    if mask is not None:
        available = [] if mask.strip() in ("", "-1") else split(mask)
        if visible_count:
            available = available[:visible_count]
    elif not visible_count and dry_run:
        available = requested or list(map(str, range(ngpu or 0)))
    else:
        available = list(map(str, range(visible_count)))
    if requested:
        if not set(requested).issubset(available):
            raise ValueError(f"Requested GPU IDs {requested} outside visible set {available}")
        return requested
    if ngpu and ngpu > len(available):
        raise ValueError(f"Requested {ngpu} GPUs but only {len(available)} visible: {available}")
    return available[:ngpu]


def worker_env(gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
               NUMPY_MADVISE_HUGEPAGE="0", TOKENIZERS_PARALLELISM="false")
    env.pop("LIMIT", None)
    return env


def inventory(outputs):
    print("Suite / model | exported epochs (1-based) | path")
    for folder in sorted(outputs.glob("*/exp*/lora")):
        epochs = []
        for path in folder.glob("epoch-*"):
            match = re.fullmatch(r"epoch-(\d+)(?:\.safetensors)?", path.name)
            if match:
                epochs.append(int(match[1])+1)
        print(folder.parent.relative_to(outputs), sorted(epochs), folder, sep=" | ")


def launch(common, ckpt, gpus, count, progress=None):
    procs = []
    try:
        n = min(count, len(gpus))
        for i, gpu in enumerate(gpus[:n]):
            cmd = [sys.executable, "-m", "partedit.infer", *common, "--ckpt", str(ckpt),
                   "--shard", f"{i}/{n}"]
            procs.append(subprocess.Popen(cmd, env=worker_env([gpu])))
        if progress:
            progress.report("inference", force=True)
            while any(p.poll() is None for p in procs):
                time.sleep(1)
                progress.report("inference")
        failures = [i for i, p in enumerate(procs) if p.wait()]
        if failures:
            raise RuntimeError(f"Failed shards {failures} for {ckpt}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()


def publish(out, results):
    fields = ["experiment", "epoch", "cases", "deltaE00_target_hex", "deltaE00_target",
              "iou", "precision", "COR"]
    if any(row.get("LPIPS_non_target") is not None for row in results):
        fields.append("LPIPS_non_target")
    temp = out / ".summary.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    temp.replace(out / "summary.csv")


def print_table(results):
    def value(x):
        return "-" if x is None else f"{x:.4f}" if isinstance(x, float) else str(x)

    columns = ["experiment", "epoch", "cases", "deltaE00_target_hex", "deltaE00_target",
               "iou", "precision", "COR"]
    header = ["Model", "Ep", "N", "DE00_HEX", "DE00_ref", "IoU", "Precision", "COR"]
    if any(row.get("LPIPS_non_target") is not None for row in results):
        columns.append("LPIPS_non_target")
        header.append("LPIPS_nt")
    rows = [header] + [[value(row.get(k)) for k in columns] for row in results]
    widths = [max(map(len, col)) for col in zip(*rows)]
    for row in rows:
        print("  ".join(v.ljust(n) if i == 0 else v.rjust(n)
                        for i, (v, n) in enumerate(zip(row, widths))), flush=True)


def cached(dest, count, lpips):
    summary = dest / "metrics/summary.json"
    if not summary.is_file() or not (dest / "metrics/per_case.csv").is_file():
        return False
    metrics = json.loads(summary.read_text())
    return metrics.get("cases") == count and (not lpips or metrics.get("LPIPS_non_target") is not None)


def score_checkpoint(dest, files, common, ckpt, gpus, lpips, progress=None):
    summary = dest / "metrics/summary.json"
    details = dest / "metrics/per_case.csv"
    marker = dest / ".temporary_predictions"
    if not cached(dest, len(files), lpips):
        # Never mark a prediction directory from an earlier version for cleanup.
        if not (dest / "preds").exists():
            marker.touch()
        missing = [p.stem for p in files if not p.is_file()]
        if missing:
            # Snapshot once before spawning. All workers must shard the same list,
            # even when another worker already wrote images during startup.
            snapshot = dest / "pending_ids.json"
            atomic_write_json(snapshot, missing)
            workers = min(len(gpus), len(missing))
            if progress:
                counts = {gpu: len(missing[i::workers]) for i, gpu in enumerate(gpus[:workers])}
                progress.msg(f"SHARDS cached={len(files)-len(missing)} pending={len(missing)} images_per_gpu={counts}")
            launch([*common, "--pending-ids", str(snapshot)], ckpt, gpus, len(missing), progress)
        if not all(p.is_file() for p in files):
            raise RuntimeError(f"Incomplete predictions in {dest}")
        command = [sys.executable, "-m", "partedit.evaluate", *common,
                   "--workers", str(len(gpus)), *([] if lpips else ["--no-lpips"])]
        (dest / "pending_ids.json").unlink(missing_ok=True)
        if progress:
            (dest / "scored.json").unlink(missing_ok=True)
            progress.report("scoring", force=True)
        with subprocess.Popen(command, env=worker_env(gpus)) as worker:
            try:
                while worker.poll() is None:
                    time.sleep(1)
                    if progress:
                        progress.report("scoring")
                if worker.returncode:
                    raise subprocess.CalledProcessError(worker.returncode, command)
            finally:
                if worker.poll() is None:
                    worker.terminate()
        metrics = json.loads(summary.read_text())
        if metrics.get("cases") != len(files) or not details.is_file():
            raise RuntimeError(f"Incomplete evaluation in {dest}")
    return json.loads(summary.read_text())


def clean_temporary(dest, files):
    marker = dest / ".temporary_predictions"
    if marker.is_file() and not (dest / "preds").is_symlink():
        for path in files:
            path.unlink(missing_ok=True)
        marker.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resources", default=os.getenv("PART_EDIT_RESOURCES", "/resources"))
    ap.add_argument("--suite", default=os.getenv("SUITE", "main_5ep"))
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--exps", nargs="+", help="Default: every configured model in suite")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--epochs", type=int, nargs="+", help="Explicit 1-based epochs instead of stride")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--ngpu", type=int, help="Number of GPUs to use, in visible order (default: all visible)")
    group.add_argument("--gpus", help="Explicit list of visible GPU IDs, e.g. 2,3,6,7")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--inventory", action="store_true", help="List exported epochs across all suites, then exit")
    ap.add_argument("--log-interval", type=int, default=30, help="Aggregate heartbeat in seconds")
    args = ap.parse_args()
    if args.log_interval <= 0:
        ap.error("Use a positive log interval")
    if args.inventory:
        inventory(resource_paths(args.resources)["outputs"])
        return
    import torch
    visible = torch.cuda.device_count()
    try:
        gpus = select_gpus(visible, os.getenv("CUDA_VISIBLE_DEVICES"), args.ngpu, args.gpus, args.dry_run)
    except ValueError as exc:
        ap.error(str(exc))
    if not visible:
        print("CPU dry-run only. Planned GPU mapping is unverified.")
    print(f"CUDA visible={visible} selected={len(gpus)} GPU IDs={gpus}", flush=True)
    if args.every < 1 or min(args.epochs or [1]) < 1 or args.watch < 0:
        ap.error("Epoch numbers and stride start at 1, watch must be nonnegative")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.suite):
        ap.error("Invalid suite")
    paths = resource_paths(args.resources)
    folder = paths["outputs"] / args.suite
    if not folder.is_dir():
        ap.error(f"No checkpoint suite at {folder}")
    manifest = (args.manifest or paths["datasets"] / "real_bench_pairs" / DEFAULT).resolve()
    if not manifest.is_file():
        raise SystemExit(
            f"Manifest not found: {manifest}\n"
            f"Download real_bench_pairs from HuggingFace first:\n"
            f"  python -m partedit.prepare --real-bench --resources {paths['root']}"
        )
    rows, digest = validate(manifest, args.limit)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", manifest.stem)
    suite = f"real_bench/{args.suite}/{name}-{len(rows)}-{digest}"
    out = paths["outputs"] / suite
    print(f"Validated {len(rows)} samples · GPUs {gpus} · output {out}", flush=True)
    if not args.dry_run:
        configure_models(paths["root"])
        out.mkdir(parents=True, exist_ok=True)
        lock = (out / ".lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    published = set()
    while True:
        jobs = discover(folder, args.every, args.epochs, args.exps)
        if published and all((exp, ep) in published for exp, ep, _ in jobs):
            time.sleep(args.watch)
            continue
        if args.exps:
            for exp in sorted(set(args.exps) - {j[0] for j in jobs}):
                print("No matching checkpoint:", exp)
        print(f"{len(jobs)} checkpoints, {len(jobs)*len(rows)} predictions before resume")
        if not jobs and (args.dry_run or not args.watch):
            raise SystemExit("No matching checkpoints. Check --suite, --epochs and --exps")
        results, errors = [], []
        progress = None if args.dry_run else Progress(out, args.log_interval, len(jobs))
        emit = progress.msg if progress else lambda text: print(text, flush=True)
        emit(f"CHECK suite={args.suite} jobs={len(jobs)} samples={len(rows)} GPUs={gpus} manifest={manifest}")
        queue = []
        for index, (exp, ep, ckpt) in enumerate(jobs, 1):
            tag = f"ep{ep:03d}"
            dest = out / exp / f"eval_{tag}"
            try:
                audit = check_checkpoint(exp, ckpt)
                stat = (ckpt / "manifest.json" if ckpt.is_dir() else ckpt).stat()
                info = dict(path=str(ckpt), mtime_ns=stat.st_mtime_ns, size=stat.st_size)
                stamp = dest / "checkpoint.json"
                if stamp.exists():
                    old = json.loads(stamp.read_text())
                    if (old.get("sha256") != audit["sha256"] if "sha256" in old else old != info):
                        raise ValueError(f"Checkpoint replaced. Move old results aside: {dest}")
                info.update(audit)
                reuse = cached(dest, len(rows), args.lpips)
                emit(f"CHECK OK [{index}/{len(jobs)}] {exp} Ep{ep} {ckpt} {audit} cached={reuse}")
                queue.append((exp, ep, ckpt, tag, dest, info, reuse))
            except Exception as exc:
                emit(f"CHECK FAILED {exp} Ep{ep} {ckpt}: {exc!r}")
                errors.append((exp, ep))
        if progress:
            progress.failures = len(errors)
        remaining = sum(not job[-1] for job in queue)
        for index, (exp, ep, ckpt, tag, dest, info, reuse) in enumerate(queue, 1+len(errors)):
            if args.dry_run:
                continue
            files = [dest / "preds" / (r["sample_id"]+".png") for r in rows]
            remaining -= int(not reuse)
            progress.begin(index, exp, ep, files, remaining)
            common = ["--resources", str(paths["root"]), "--suite", suite, "--exp", config_name(exp),
                      "--eval-tag", tag, "--manifest", str(manifest), "--limit", str(len(rows))]
            try:
                dest.mkdir(parents=True, exist_ok=True)
                stat = (ckpt / "manifest.json" if ckpt.is_dir() else ckpt).stat()
                if (stat.st_mtime_ns, stat.st_size) != (info["mtime_ns"], info["size"]):
                    raise RuntimeError(f"Checkpoint changed after preflight: {ckpt}")
                atomic_write_json(dest / "checkpoint.json", info)
                metrics = score_checkpoint(dest, files, common, ckpt, gpus, args.lpips, progress)
                results.append(dict(metrics, experiment=exp, epoch=ep))
                publish(out, results)
                clean_temporary(dest, files)
                published.add((exp, ep))
                progress.report("cached" if reuse else "done", force=True)
            except Exception as exc:
                progress.report("failed", force=True)
                emit(f"FAILED {exp} Ep{ep}: {exc!r} | see {dest.parent / 'logs'}")
                errors.append((exp, ep))
        if results:
            print_table(results)
        emit(f"END checked={len(queue)} completed={len(results)} failed={errors}" +
             (f" table={out / 'summary.csv'}" if results else ""))
        if errors:
            raise SystemExit(f"Failed jobs: {errors}. Rerun to resume.")
        if args.dry_run or not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
