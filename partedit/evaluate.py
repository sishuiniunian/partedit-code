"""Evaluation (8 protocol metrics + diagnostics) and suite summary table generator."""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from partedit import resource_paths
from partedit.config import load_base_config, load_exp_config, load_records, resolve_under
from partedit.log import atomic_write_json, log, set_log_file, update_status
import partedit.metrics_core as core

HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")
PROTOCOL = ["deltaE00_target", "iou", "precision", "recall", "COR", "LPIPS_non_target", "SSIM_L_target", "PSNR_target_dB"]
EXTRA = [
    "deltaE00_target_hex", "deltaE00_reference", "initial_deltaE00_target", "color_error_reduction",
    "initial_deltaE00_target_hex", "color_error_reduction_hex", "changed_ratio", "iou_thr3", "iou_thr10",
    "psnr_full", "ssim_full", "LPIPS_target_inside",
]
MAIN = PROTOCOL + EXTRA
SUMMARY_MD_COLS = PROTOCOL + [
    "deltaE00_reference", "deltaE00_target_hex", "color_error_reduction",
    "LPIPS_target_inside", "psnr_full", "ssim_full",
]
DIST_METRICS = [
    "deltaE00_target", "deltaE00_reference", "deltaE00_target_hex", "color_error_reduction",
    "iou", "COR", "LPIPS_non_target", "LPIPS_target_inside", "SSIM_L_target", "PSNR_target_dB",
]
DE_METRICS = ("deltaE00_target", "deltaE00_reference", "deltaE00_target_hex")
DE_THRESHOLDS = (2.0, 5.0, 10.0)
DEFAULT_CONT_EXPS = ["exp08_sca_v2", "exp07_sca_v1", "exp04_color_token", "exp06_vae_swatch", "exp05_controlnet"]
DEFAULT_EVAL_EPOCHS = [0, 4, 9, 14, 19]
_CTX = {}


def _read_rgb(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _read_mask(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("L")) > 127


def _psnr_in_mask(pred: np.ndarray, expected: np.ndarray, mask: np.ndarray):
    diff = pred[mask].astype(np.float64) - expected[mask].astype(np.float64)
    mse = float(np.mean(diff ** 2))
    return (float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)), mse


def scalar_metrics(pred, orig, expected, gt, target_rgb, lp_net=None, threshold: float = 5.0):
    assert gt.any(), "Empty GT mask"
    pred_lab, orig_lab, exp_lab = core.lab(pred), core.lab(orig), core.lab(expected)
    r = dict.fromkeys(MAIN)
    pred_rep, _, _ = core.cluster_part_color(pred, gt)
    exp_rep, _, _ = core.cluster_part_color(expected, gt)
    orig_rep, _, _ = core.cluster_part_color(orig, gt)
    p_l = core.lab(np.asarray(pred_rep, dtype=np.uint8).reshape(1, 1, 3))
    e_l = core.lab(np.asarray(exp_rep, dtype=np.uint8).reshape(1, 1, 3))
    o_l = core.lab(np.asarray(orig_rep, dtype=np.uint8).reshape(1, 1, 3))
    r["deltaE00_target"] = float(core.delta(p_l, e_l)[0, 0])
    r["initial_deltaE00_target"] = float(core.delta(o_l, e_l)[0, 0])
    r["color_error_reduction"] = r["initial_deltaE00_target"] - r["deltaE00_target"]
    if target_rgb is not None:
        t_l = core.lab(np.asarray(target_rgb, dtype=np.uint8).reshape(1, 1, 3))
        r["deltaE00_target_hex"] = float(core.delta(p_l, t_l)[0, 0])
        r["initial_deltaE00_target_hex"] = float(core.delta(o_l, t_l)[0, 0])
        r["color_error_reduction_hex"] = r["initial_deltaE00_target_hex"] - r["deltaE00_target_hex"]
    r["deltaE00_reference"] = core.region_mean(core.delta(pred_lab, exp_lab), gt)
    change = core.delta(pred_lab, orig_lab)
    sc = core.scope_scores(change > threshold, gt)
    r["iou"], r["precision"], r["recall"], r["COR"] = sc["iou"], sc["precision"], sc["recall"], sc["COR"]
    r["iou_thr3"] = core.scope_scores(change > 3.0, gt)["iou"]
    r["iou_thr10"] = core.scope_scores(change > 10.0, gt)["iou"]
    r["changed_ratio"] = float(np.mean(change[gt] > threshold))
    r["SSIM_L_target"], _ = core.local_ssim(pred_lab, exp_lab, gt)
    r["PSNR_target_dB"], r["PSNR_target_MSE"] = _psnr_in_mask(pred, expected, gt)
    mse_f = float(np.mean((pred.astype(np.float64) - expected.astype(np.float64)) ** 2))
    r["psnr_full"] = float("inf") if mse_f == 0 else 10.0 * math.log10(255.0 ** 2 / mse_f)
    r["ssim_full"] = float(structural_similarity(pred, expected, channel_axis=2, data_range=255))
    if lp_net is not None:
        neutral = pred.copy()
        neutral[gt] = orig[gt]
        r["LPIPS_non_target"] = core.region_mean(lp_net.spatial(orig, neutral), ~gt)
        r["LPIPS_target_inside"] = core.region_mean(lp_net.spatial(orig, pred), gt)
    return r


def _add_dist_stats(s: dict, m: str, vals: np.ndarray) -> None:
    q25, med, q75, p90 = np.percentile(vals, [25.0, 50.0, 75.0, 90.0])
    s[m + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    s[m + "_median"], s[m + "_q25"], s[m + "_q75"], s[m + "_p90"] = float(med), float(q25), float(q75), float(p90)
    if m in DE_METRICS:
        for thr in DE_THRESHOLDS:
            s[f"{m}_lt{int(thr)}_pct"] = float(100.0 * np.mean(vals < thr))


def summarize(rows, seed: int = 42, n_boot: int = 2000):
    rng = np.random.default_rng(seed)
    s = {"cases": len(rows)}
    for m in MAIN:
        vals = np.asarray([r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])], dtype=np.float64)
        if len(vals) == 0:
            s[m] = None
            continue
        s[m] = float(vals.mean())
        boot = vals[rng.integers(0, len(vals), (n_boot, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        s[m + "_CI95_low"], s[m + "_CI95_high"], s[m + "_n"] = float(lo), float(hi), int(len(vals))
        _add_dist_stats(s, m, vals)
    return s


def _load_enriched_summary(metrics_dir: Path) -> dict:
    data = json.loads((metrics_dir / "summary.json").read_text(encoding="utf-8"))
    per_case = metrics_dir / "per_case.csv"
    if ("deltaE00_target_median" in data and "deltaE00_target_lt5_pct" in data) or not per_case.is_file():
        return data
    cols: dict[str, list[float]] = {m: [] for m in MAIN}
    with per_case.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for m in MAIN:
                raw = row.get(m, "")
                if raw != "":
                    try:
                        v = float(raw)
                        if math.isfinite(v):
                            cols[m].append(v)
                    except ValueError:
                        pass
    for m, arr in cols.items():
        if arr and f"{m}_median" not in data:
            _add_dist_stats(data, m, np.asarray(arr, dtype=np.float64))
    return data


def _csv_metric_fields() -> list[str]:
    fields = list(MAIN)
    fields += [f"{m}_{suf}" for m in MAIN for suf in ("CI95_low", "CI95_high")]
    fields += [f"{m}_{suf}" for m in DIST_METRICS for suf in ("std", "median", "q25", "q75", "p90")]
    fields += [f"{m}_lt{int(t)}_pct" for m in DE_METRICS for t in DE_THRESHOLDS]
    return fields


def _fmt_num(val, digits: int) -> str:
    return f"{val:.{digits}f}" if isinstance(val, (int, float)) and math.isfinite(val) else ""


def _init_worker(gpu_q, use_lpips, ds_root, pred_dir):
    dev = "cpu"
    if gpu_q is not None:
        dev = f"cuda:{gpu_q.get()}"
    lp = None
    if use_lpips:
        import torch
        from partedit.lpips_local import LPIPSAlex
        torch.set_num_threads(2)
        lp = LPIPSAlex(device=dev if torch.cuda.is_available() else "cpu")
    _CTX.update(lp=lp, ds_root=Path(ds_root), pred_dir=Path(pred_dir))


def _eval_one(row):
    sid = row["sample_id"]
    ds_root, pred_dir = _CTX["ds_root"], _CTX["pred_dir"]
    pred_path = pred_dir / f"{sid}.png"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing prediction: {pred_path}")
    orig = _read_rgb(resolve_under(ds_root, row["flux_fill_image"]))
    exp = _read_rgb(resolve_under(ds_root, row["image"]))
    pred = _read_rgb(pred_path)
    gt = _read_mask(resolve_under(ds_root, row["exact_mask"]))
    if pred.shape != exp.shape or orig.shape != exp.shape or gt.shape != exp.shape[:2]:
        raise ValueError(f"Dimension mismatch for {sid}")
    m = scalar_metrics(pred, orig, exp, gt, row.get("target_rgb"), _CTX["lp"])
    m["sample_id"] = sid
    return m


def write_suite_summary(suite_dir: Path) -> None:
    base = load_base_config()
    csv_metrics = _csv_metric_fields()
    rows_csv, rows_md, records_json = [], [], []
    for exp in base["suite_order"]:
        edir = suite_dir / exp
        mdir = edir / "metrics"
        if (mdir / "summary.json").is_file():
            data, status = _load_enriched_summary(mdir), "done"
        elif (edir / "FAILED").is_file():
            data, status = {}, "failed"
        else:
            data, status = {}, "pending"
        rec_csv = {"experiment": exp, "status": status, "cases": data.get("cases", "")}
        for k in csv_metrics:
            rec_csv[k] = _fmt_num(data.get(k), 6)
        rows_csv.append(rec_csv)
        rec_md = {"experiment": exp, "status": status, "cases": data.get("cases", "")}
        for k in SUMMARY_MD_COLS:
            rec_md[k] = _fmt_num(data.get(k), 4)
        rows_md.append(rec_md)
        records_json.append({"experiment": exp, "status": status, "summary": data})

    csv_fields = ["experiment", "status", "cases"] + csv_metrics
    with (suite_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(rows_csv)

    cols = ["experiment", "status", "cases"] + SUMMARY_MD_COLS
    md = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows_md:
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (suite_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    atomic_write_json(suite_dir / "summary.json", {"suite": suite_dir.name, "records": records_json})


def write_multiepoch_summary(
    suite_dir: Path,
    exps: list[str] | None = None,
    eval_epochs: list[int] | None = None,
    prefix: str = "summary_20ep",
) -> None:
    exps = exps or DEFAULT_CONT_EXPS
    eval_epochs = eval_epochs if eval_epochs is not None else DEFAULT_EVAL_EPOCHS
    csv_metrics = _csv_metric_fields()
    rows_csv, rows_md, records_json = [], [], []

    for exp in exps:
        edir = suite_dir / exp
        for ep_idx in eval_epochs:
            mdir = edir / f"eval_ep{ep_idx}" / "metrics"
            pdir = edir / f"eval_ep{ep_idx}" / "preds"
            if not (mdir / "summary.json").is_file() and ep_idx == 4 and (edir / "metrics" / "summary.json").is_file():
                mdir, pdir = edir / "metrics", edir / "preds"
            if (mdir / "summary.json").is_file():
                data, status = _load_enriched_summary(mdir), "done"
            elif (edir / "FAILED").is_file():
                data, status = {}, "failed"
            else:
                data, status = {}, "pending"

            meta = {"experiment": exp, "epoch": ep_idx + 1, "epoch_idx": ep_idx, "status": status, "cases": data.get("cases", "")}
            rec_csv = dict(meta)
            for k in csv_metrics:
                rec_csv[k] = _fmt_num(data.get(k), 6)
            rows_csv.append(rec_csv)

            rec_md = dict(meta)
            for k in SUMMARY_MD_COLS:
                rec_md[k] = _fmt_num(data.get(k), 4)
            rows_md.append(rec_md)

            records_json.append({
                "experiment": exp, "epoch": ep_idx + 1, "epoch_idx": ep_idx, "status": status,
                "metrics_dir": str(mdir) if (mdir / "summary.json").is_file() else "",
                "per_case_csv": str(mdir / "per_case.csv") if (mdir / "per_case.csv").is_file() else "",
                "preds_dir": str(pdir) if pdir.is_dir() else "",
                "summary": data,
            })

    csv_fields = ["experiment", "epoch", "epoch_idx", "status", "cases"] + csv_metrics
    with (suite_dir / f"{prefix}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(rows_csv)

    cols = ["experiment", "epoch", "epoch_idx", "status", "cases"] + SUMMARY_MD_COLS
    md = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows_md:
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (suite_dir / f"{prefix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    atomic_write_json(
        suite_dir / f"{prefix}.json",
        {"suite": suite_dir.name, "experiments": exps, "eval_epochs": eval_epochs, "records": records_json},
    )


def _parse_tokens(raw: str | None) -> list[str]:
    return [t for t in re.split(r"[\s,]+", (raw or "").strip()) if t]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None)
    ap.add_argument("--eval-tag", default=None)
    ap.add_argument("--summarize-suite", action="store_true")
    ap.add_argument("--summarize-multiepoch", action="store_true")
    ap.add_argument("--exps", default=None)
    ap.add_argument("--eval-epochs", default=None)
    ap.add_argument("--resources", default=(os.environ.get("PART_EDIT_RESOURCES") or os.environ.get("PARTEDIT_ROOT") or "/resources"))
    ap.add_argument("--suite", default=os.environ.get("SUITE", "main_5ep"))
    ap.add_argument("--limit", type=int, default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("EVAL_WORKERS", "8")))
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--manifest", type=Path, help="External JSONL with paths relative to its parent")
    args = ap.parse_args()

    paths = resource_paths(args.resources)
    os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    suite_dir = paths["outputs"] / args.suite

    if args.summarize_suite:
        write_suite_summary(suite_dir)
        print((suite_dir / "summary.md").read_text(encoding="utf-8"), flush=True)
        return

    if args.summarize_multiepoch:
        exps = _parse_tokens(args.exps) or DEFAULT_CONT_EXPS
        ep_toks = _parse_tokens(args.eval_epochs)
        eval_epochs = [int(x) for x in ep_toks] if ep_toks else DEFAULT_EVAL_EPOCHS
        write_multiepoch_summary(suite_dir, exps=exps, eval_epochs=eval_epochs)
        print((suite_dir / "summary_20ep.md").read_text(encoding="utf-8"), flush=True)
        return

    if not args.exp:
        raise ValueError("Pass --exp <name>, --summarize-suite, or --summarize-multiepoch")
    cfg = load_exp_config(args.exp)
    limit = args.limit if args.limit is not None else cfg.get("limit")
    ds_root = paths["datasets"] / cfg["dataset"]
    exp_dir = suite_dir / cfg["experiment"]
    eval_root = (exp_dir / f"eval_{args.eval_tag}") if args.eval_tag else exp_dir
    pred_dir, out_dir = eval_root / "preds", eval_root / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"eval_{args.eval_tag}.log" if args.eval_tag else "eval.log"
    set_log_file(exp_dir / "logs" / log_name)
    stage = f"{cfg['experiment']} | eval:{args.eval_tag}" if args.eval_tag else f"{cfg['experiment']} | eval"

    manifest = args.manifest or ds_root / "manifests/test.jsonl"
    if args.manifest:
        ds_root = manifest.resolve().parent
    rows = load_records(manifest, ds_root, "eval", limit=limit)
    log(stage, f"START scoring {len(rows)} predictions from {pred_dir}")
    t0 = time.monotonic()

    import torch
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_workers = min(max(1, args.workers), len(rows))
    results = []

    def record_scored(i):
        if args.manifest and (i == 1 or i % 10 == 0 or i == len(rows)):
            atomic_write_json(eval_root / "scored.json", {"count": i})

    if n_workers == 1:
        _init_worker(None, not args.no_lpips, ds_root, pred_dir)
        for i, row in enumerate(rows, 1):
            results.append(_eval_one(row))
            record_scored(i)
            if i % 100 == 0 or i == len(rows):
                log(stage, f"{i}/{len(rows)} scored ({time.monotonic() - t0:.1f}s)")
    else:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        ctx = mp.get_context("spawn")
        gpu_q = ctx.Queue() if ngpu > 0 else None
        if gpu_q is not None:
            for w in range(n_workers):
                gpu_q.put(w % ngpu)
        with ctx.Pool(n_workers, initializer=_init_worker, initargs=(gpu_q, not args.no_lpips, str(ds_root), str(pred_dir))) as pool:
            for i, m in enumerate(pool.imap(_eval_one, rows, chunksize=4), 1):
                results.append(m)
                record_scored(i)
                if i % 100 == 0 or i == len(rows):
                    pct = 100.0 * i / len(rows)
                    log(stage, f"{i}/{len(rows)} ({pct:.1f}%) scored in {time.monotonic() - t0:.1f}s")
                    update_status(suite_dir, experiment=cfg["experiment"], stage="eval", progress_pct=round(pct, 1))

    with (out_dir / "per_case.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id"] + MAIN + ["PSNR_target_MSE"], extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    summary = summarize(results)
    atomic_write_json(out_dir / "summary.json", summary)
    if not args.manifest:
        write_suite_summary(suite_dir)
    log_keys = PROTOCOL + ["deltaE00_reference", "deltaE00_target_hex"]
    main_str = " | ".join(f"{k}={summary[k]:.4f}" for k in log_keys if summary.get(k) is not None)
    log(stage, f"DONE ({summary['cases']} cases in {time.monotonic() - t0:.1f}s) | {main_str}")


if __name__ == "__main__":
    main()
