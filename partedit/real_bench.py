"""Read-only checkpoint sweep on a real-photo manifest. One inference worker per GPU."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from PIL import Image
from partedit import configure_models, resource_paths
from partedit.log import atomic_write_json
from partedit.config import CONFIG_DIR, load_exp_config, load_records, resolve_under

DEFAULT = "human_coarse_manifest.jsonl"


def discover(folder, every, epochs=None, experiments=None):
    jobs = []
    for exp in sorted(folder.glob("exp*")):
        if not exp.is_dir() or (experiments and exp.name not in experiments):
            continue
        if not (CONFIG_DIR / (exp.name + ".yaml")).is_file():
            print("No config, skipped:", exp.name)
            continue
        bundle = load_exp_config(exp.name)["method"] == "text_lora"
        found = []
        for path in (exp / "lora").glob("epoch-*"):
            match = re.fullmatch(r"epoch-(\d+)" + ("" if bundle else r"\.safetensors"), path.name)
            if not match or not (path / "manifest.json" if bundle else path).is_file():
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


def validate(manifest, limit, score):
    data = manifest.parent
    rows = load_records(manifest, data, "eval" if score else "infer", limit)
    digest = hashlib.sha256(manifest.read_bytes())
    for row in rows:
        keys = ["flux_fill_image", "flux_fill_mask"]
        if score:
            keys += ["image", "exact_mask"]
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


def worker_env(gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1",
               NUMPY_MADVISE_HUGEPAGE="0", TOKENIZERS_PARALLELISM="false")
    env.pop("LIMIT", None)
    return env


def launch(common, ckpt, gpus, count):
    procs = []
    try:
        n = min(count, len(gpus))
        for i, gpu in enumerate(gpus[:n]):
            cmd = [sys.executable, "-m", "partedit.infer", *common, "--ckpt", str(ckpt),
                   "--shard", f"{i}/{n}"]
            procs.append(subprocess.Popen(cmd, env=worker_env([gpu])))
        failures = [i for i, p in enumerate(procs) if p.wait()]
        if failures:
            raise RuntimeError(f"Failed shards {failures} for {ckpt}")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()


def publish(out, data, rows, results):
    # Portable side-by-side viewer, with no server or external URLs.
    assets = out / "inputs"
    assets.mkdir(exist_ok=True)
    for row in rows:
        for key in ("flux_fill_image", "flux_fill_mask", "image"):
            if row.get(key):
                dst = assets / (row["sample_id"] + "_" + key + ".png")
                if not dst.exists():
                    shutil.copyfile(resolve_under(data, row[key]), dst)
    fields = ["experiment", "epoch", "cases", "deltaE00_target_hex", "deltaE00_target",
              "iou", "precision", "COR", "LPIPS_non_target", "preds"]
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    with (out / "index.html").open("w", encoding="utf-8") as f:
        f.write("""<!doctype html><meta charset=utf-8><title>Part Edit · Real Bench</title>
<style>body{font:16px system-ui;margin:24px;background:#f4f6fb;color:#183049}
section{display:flex;overflow:auto;gap:12px}figure{margin:0;background:white;padding:10px}
img{width:280px;height:280px;object-fit:contain}h3{margin-top:36px}</style>
<h1>Part Edit · Real Bench</h1><a href="summary.csv">汇总 CSV</a>""")
        for row in rows:
            sid = row["sample_id"]
            color = "#%02X%02X%02X" % tuple(row["target_rgb"])
            f.write(f'<h3>{sid} · <span style="background:{color}">　　 </span> {color}</h3><section>')
            cells = [("原图", f"inputs/{sid}_flux_fill_image.png"), ("粗掩码", f"inputs/{sid}_flux_fill_mask.png")]
            if row.get("image"):
                cells.append(("参考图", f"inputs/{sid}_image.png"))
            cells += [(f"{r['experiment']} · Ep{r['epoch']}", f"{r['preds']}/{sid}.png") for r in results]
            for label, src in cells:
                f.write(f'<figure><a href="{html.escape(src)}"><img loading="lazy" src="{html.escape(src)}"></a><figcaption>{html.escape(label)}</figcaption></figure>')
            f.write("</section>")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resources", default=os.getenv("PART_EDIT_RESOURCES", "/resources"))
    ap.add_argument("--suite", default=os.getenv("SUITE", "main_5ep"))
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--exps", nargs="+", help="Default: every configured model in suite")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--epochs", type=int, nargs="+", help="Explicit 1-based epochs instead of stride")
    ap.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--infer-only", action="store_true")
    ap.add_argument("--lpips", action="store_true")
    args = ap.parse_args()
    gpus = [s.strip() for s in args.gpus.split(",")]
    if not all(gpus) or len(set(gpus)) != len(gpus):
        ap.error("Invalid GPU list")
    if args.every < 1 or min(args.epochs or [1]) < 1 or args.watch < 0:
        ap.error("Epoch numbers and stride start at 1, watch must be nonnegative")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.suite):
        ap.error("Invalid suite")
    paths = resource_paths(args.resources)
    folder = paths["outputs"] / args.suite
    if not folder.is_dir():
        ap.error(f"No checkpoint suite at {folder}")
    manifest = (args.manifest or paths["datasets"] / "real_bench_pairs" / DEFAULT).resolve()
    rows, digest = validate(manifest, args.limit, not args.infer_only)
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
        for exp, ep, ckpt in jobs:
            print(f"{exp} Ep{ep} <- {ckpt}", flush=True)
            if args.dry_run:
                continue
            tag = f"ep{ep:03d}"
            dest = out / exp / f"eval_{tag}"
            preds = dest / "preds"
            common = ["--resources", str(paths["root"]), "--suite", suite, "--exp", exp,
                      "--eval-tag", tag, "--manifest", str(manifest), "--limit", str(len(rows))]
            try:
                dest.mkdir(parents=True, exist_ok=True)
                stamp = dest / "checkpoint.json"
                stat = (ckpt / "manifest.json" if ckpt.is_dir() else ckpt).stat()
                info = dict(path=str(ckpt), mtime_ns=stat.st_mtime_ns, size=stat.st_size)
                if stamp.exists() and json.loads(stamp.read_text()) != info:
                    raise ValueError(f"Checkpoint replaced. Move old results aside: {dest}")
                if not stamp.exists():
                    atomic_write_json(stamp, info)
                files = [preds / (r["sample_id"]+".png") for r in rows]
                summary = dest / "metrics/summary.json"
                if not all(p.is_file() for p in files):
                    summary.unlink(missing_ok=True)
                    launch(common, ckpt, gpus, len(rows))
                if not all(p.is_file() for p in files):
                    raise RuntimeError(f"Incomplete predictions in {preds}")
                metrics = {}
                if not args.infer_only:
                    if not summary.exists() or (args.lpips and json.loads(summary.read_text()).get("LPIPS_non_target") is None):
                        subprocess.run([sys.executable, "-m", "partedit.evaluate", *common,
                                        "--workers", str(len(gpus)), *([] if args.lpips else ["--no-lpips"])],
                                       env=worker_env(gpus), check=True)
                    metrics = json.loads(summary.read_text())
                results.append(dict(metrics, experiment=exp, epoch=ep, cases=len(rows),
                                    preds=str(preds.relative_to(out))))
                if (exp, ep) not in published:
                    publish(out, manifest.parent, rows, results)
                    published.add((exp, ep))
            except Exception as exc:
                print(f"FAILED {exp} Ep{ep}: {exc}", file=sys.stderr, flush=True)
                errors.append((exp, ep))
        if results and args.watch and not errors:
            publish(out, manifest.parent, rows, results)
        if errors:
            raise SystemExit(f"Failed jobs: {errors}. Rerun to resume.")
        if args.dry_run or not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
