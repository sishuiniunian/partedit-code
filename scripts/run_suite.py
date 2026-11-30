#!/usr/bin/env python3
"""Unattended continuous 8x4090-24G full-suite orchestrator.

For each experiment in the suite, sequentially executes on ALL visible GPUs:
  1. Auto-build & verify shared base cache + experiment sidecar (skipped if already valid)
  2. Multi-GPU DDP training (with automatic epoch/state crash-resume)
  3. Immediate multi-GPU sharded test-set inference (all GPUs in parallel)
  4. Immediate multi-GPU evaluation (8 main metrics + diagnostics + LPIPS)
  5. Live update of suite_state.json, suite_summary.csv, and suite_summary.md
  6. Proceed automatically to the next experiment without stopping.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.manifests import load_records
from common.paths import resource_paths
from common.progress import atomic_write_json

DEFAULT_EXPERIMENTS = [
    "exp07_sca_v1",
    "exp08_sca_v2",
    "exp01_rgb_precolor",
    "exp04_color_token",
    "exp06_vae_swatch",
    "exp03_paint_anything",
    "exp05_controlnet",
    "exp02_text_lora",
]

SUMMARY_METRIC_COLS = [
    "deltaE00_target",
    "deltaE00_reference",
    "iou",
    "precision",
    "recall",
    "COR",
    "LPIPS_non_target",
    "SSIM_L_target",
    "PSNR_target_dB",
    "deltaE00_target_hex",
    "psnr_full",
    "ssim_full",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_step(cmd: List[str], log_path: Path, step_label: str) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[suite] >>> {step_label}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as logf:
        logf.write(f"\n===== {utc_now()} | {step_label} =====\n")
        logf.write("CMD: " + " ".join(cmd) + "\n")
        logf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
        code = proc.wait()
    dt = round(time.time() - t0, 2)
    if code != 0:
        raise RuntimeError(f"Step '{step_label}' failed with exit code {code} (see {log_path})")
    print(f"[suite] <<< {step_label} completed in {dt}s", flush=True)
    return dt


def find_latest_epoch_ckpt(lora_dir: Path) -> Optional[tuple[int, Path]]:
    if not lora_dir.is_dir():
        return None
    best_ep = -1
    best_path = None
    for p in lora_dir.glob("epoch-*.safetensors"):
        m = re.fullmatch(r"epoch-(\d+)\.safetensors", p.name)
        if m:
            ep = int(m.group(1))
            if ep > best_ep:
                best_ep = ep
                best_path = p
    return (best_ep, best_path) if best_path is not None else None


def find_latest_text_state(lora_dir: Path) -> Optional[tuple[int, Path]]:
    if not lora_dir.is_dir():
        return None
    best_step = -1
    best_path = None
    for p in lora_dir.glob("state-*.pt"):
        m = re.fullmatch(r"state-(\d+)\.pt", p.name)
        if m:
            st = int(m.group(1))
            if st > best_step:
                best_step = st
                best_path = p
    return (best_step, best_path) if best_path is not None else None


def find_latest_text_bundle(lora_dir: Path) -> Optional[tuple[int, Path]]:
    if not lora_dir.is_dir():
        return None
    best_step = -1
    best_path = None
    for p in lora_dir.glob("step-*"):
        m = re.fullmatch(r"step-(\d+)", p.name)
        if m and (p / "manifest.json").is_file():
            st = int(m.group(1))
            if st > best_step:
                best_step = st
                best_path = p
    return (best_step, best_path) if best_path is not None else None


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def write_suite_summaries(suite_dir: Path, state: Dict[str, Any]) -> None:
    atomic_write_json(suite_dir / "suite_state.json", state)

    rows = []
    for exp_name in state["experiments_order"]:
        rec = state["experiments"].get(exp_name, {})
        metrics = rec.get("metrics") or {}
        row = {
            "experiment": exp_name,
            "method": rec.get("method", ""),
            "status": rec.get("status", "pending"),
            "cases": metrics.get("cases", ""),
            "train_sec": rec.get("timings", {}).get("train_sec", ""),
            "infer_sec": rec.get("timings", {}).get("infer_sec", ""),
            "eval_sec": rec.get("timings", {}).get("eval_sec", ""),
            "peak_vram_gb": rec.get("train_perf", {}).get("peak_vram_gb", ""),
            "checkpoint": rec.get("checkpoint", ""),
            "error": rec.get("error", ""),
        }
        for col in SUMMARY_METRIC_COLS:
            val = metrics.get(col)
            row[col] = round(float(val), 4) if isinstance(val, (int, float)) and math.isfinite(val) else ""
        rows.append(row)

    csv_path = suite_dir / "suite_summary.csv"
    fieldnames = [
        "experiment", "method", "status", "cases",
        *SUMMARY_METRIC_COLS,
        "peak_vram_gb", "train_sec", "infer_sec", "eval_sec", "checkpoint", "error",
    ]
    tmp_csv = suite_dir / ".suite_summary.csv.tmp"
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, csv_path)

    md_lines = [
        f"# Part_Edit_Experiments Suite Summary (`{state['suite_id']}`)",
        "",
        f"- **Updated**: `{state['updated_at']}`",
        f"- **Processes (GPUs)**: `{state['processes']}` | **Epochs**: `{state['epochs']}` | **Limit**: `{state['limit']}`",
        "",
        "| Experiment | Method | Status | Cases | ΔE00_target↓ | ΔE00_ref↓ | IoU↑ | Precision↑ | Recall↑ | COR↓ | LPIPS_non↓ | SSIM_L↑ | PSNR(dB)↑ | Peak VRAM (GB) | Train(s) | Infer(s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['experiment']}` | `{r['method']}` | {r['status']} | {r['cases']} | "
            f"{r['deltaE00_target']} | {r['deltaE00_reference']} | {r['iou']} | {r['precision']} | "
            f"{r['recall']} | {r['COR']} | {r['LPIPS_non_target']} | {r['SSIM_L_target']} | "
            f"{r['PSNR_target_dB']} | {r['peak_vram_gb']} | {r['train_sec']} | {r['infer_sec']} |"
        )
    md_lines.append("")
    tmp_md = suite_dir / ".suite_summary.md.tmp"
    tmp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    os.replace(tmp_md, suite_dir / "suite_summary.md")


def ensure_caches_for_experiment(
    exp_cfg: Dict[str, Any],
    paths: Dict[str, Path],
    processes: int,
    limit: Optional[int],
    memory_budget_gib: float,
    log_dir: Path,
) -> Dict[str, Optional[Path]]:
    method = exp_cfg["method"]
    dataset = exp_cfg["dataset"]
    limit_suffix = f"_limit{limit}" if limit else ""
    base_cache_rel = exp_cfg.get("base_cache") or exp_cfg.get("image_cache") or f"cache/{dataset}/keep_source_verified"
    base_cache_dir = paths["root"] / (base_cache_rel + limit_suffix)

    base_cmd = [
        sys.executable,
        str(ROOT / "scripts/build_verified_cache.py"),
        "--mode", "base",
        "--resources", str(paths["root"]),
        "--dataset", dataset,
        "--split", "train",
        "--output", str(base_cache_dir),
        "--num-shards", str(processes),
        "--memory-budget-gib", str(memory_budget_gib),
    ]
    if limit is not None:
        base_cmd += ["--limit", str(limit)]
    run_step(base_cmd, log_dir / "cache_base.log", f"cache:base ({base_cache_dir.name})")

    sidecar_dir: Optional[Path] = None
    anchor_dir: Optional[Path] = None

    if method == "sca_v2":
        sidecar_dir = paths["root"] / f"cache/{dataset}/shading_sidecar{limit_suffix}"
        cmd = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "shading",
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--split", "train",
            "--output", str(sidecar_dir),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        run_step(cmd, log_dir / "cache_shading.log", "cache:shading (S_token)")

    elif method == "rgb_precolor":
        precolor_mode = exp_cfg.get("precolor_mode", "rgb_replace")
        sidecar_dir = paths["root"] / f"cache/{dataset}/precolor_{precolor_mode}_sidecar{limit_suffix}"
        cmd = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "precolor",
            "--precolor-mode", precolor_mode,
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--split", "train",
            "--output", str(sidecar_dir),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        run_step(cmd, log_dir / "cache_precolor.log", f"cache:precolor ({precolor_mode})")

    elif method == "vae_swatch":
        sidecar_dir = paths["root"] / f"cache/{dataset}/swatch_sidecar{limit_suffix}"
        cmd = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "swatch",
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--split", "train",
            "--output", str(sidecar_dir),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        run_step(cmd, log_dir / "cache_swatch.log", "cache:swatch")

    elif method == "color_controlnet":
        sidecar_dir = paths["root"] / f"cache/{dataset}/ctrl_color_sidecar{limit_suffix}"
        cmd = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "ctrl",
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--split", "train",
            "--output", str(sidecar_dir),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        if limit is not None:
            cmd += ["--limit", str(limit)]
        run_step(cmd, log_dir / "cache_ctrl.log", "cache:ctrl")

    elif method == "paint_anything":
        pa = exp_cfg.get("paint_anything") or {}
        sidecar_dir = paths["root"] / f"cache/{dataset}/paint_anything_prompt_sidecar{limit_suffix}"
        cmd_p = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "paint_anything_prompt",
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--split", "train",
            "--output", str(sidecar_dir),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        if limit is not None:
            cmd_p += ["--limit", str(limit)]
        run_step(cmd_p, log_dir / "cache_pa_prompt.log", "cache:paint_anything_prompt")

        pool_size = min(int(pa.get("anchor_pool_size", 4096)), max(8, limit * 2)) if limit else int(pa.get("anchor_pool_size", 4096))
        anchor_dir = paths["root"] / f"cache/{dataset}/paint_anything_anchors_{pool_size}"
        cmd_a = [
            sys.executable, str(ROOT / "scripts/build_verified_cache.py"),
            "--mode", "paint_anything_anchors",
            "--resources", str(paths["root"]),
            "--dataset", dataset,
            "--output", str(anchor_dir),
            "--anchor-pool-size", str(pool_size),
            "--anchor-resolution", str(pa.get("anchor_resolution", 512)),
            "--anchor-min-rgb-dist", str(pa.get("anchor_min_rgb_dist", 30.0)),
            "--seed", str(exp_cfg["training"].get("seed", 42)),
            "--num-shards", str(processes),
            "--memory-budget-gib", str(memory_budget_gib),
        ]
        run_step(cmd_a, log_dir / "cache_pa_anchors.log", f"cache:paint_anything_anchors ({pool_size})")

    return {"base_cache": base_cache_dir, "sidecar_cache": sidecar_dir, "anchor_pool": anchor_dir}


def run_single_experiment(
    exp_name: str,
    args,
    paths: Dict[str, Path],
    suite_dir: Path,
    state: Dict[str, Any],
) -> None:
    import yaml

    cfg_path = ROOT / "configs/experiments" / f"{exp_name}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Unknown experiment config: {cfg_path}")
    exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    method = exp_cfg["method"]
    dataset = exp_cfg["dataset"]
    epochs = int(args.epochs if args.epochs is not None else exp_cfg["training"]["epochs"])
    memory_budget = float(args.memory_budget_gib if args.memory_budget_gib is not None else exp_cfg["training"].get("memory_budget_gib", 22.0))

    exp_rec = state["experiments"].setdefault(
        exp_name,
        {
            "experiment": exp_name,
            "method": method,
            "status": "pending",
            "timings": {},
            "train_perf": {},
            "metrics": {},
            "checkpoint": None,
            "error": "",
        },
    )
    exp_rec["method"] = method
    exp_rec["error"] = ""

    train_run_id = f"{args.suite_id}_{exp_name}_train"
    infer_run_id = f"{args.suite_id}_{exp_name}_infer"
    eval_run_id = f"{args.suite_id}_{exp_name}_eval"
    train_out = paths["outputs"] / train_run_id
    infer_out = paths["outputs"] / infer_run_id
    eval_out = paths["outputs"] / eval_run_id
    log_dir = suite_dir / "logs" / exp_name
    log_dir.mkdir(parents=True, exist_ok=True)

    # Skip cleanly if already completed with valid summary.json
    eval_summary_path = eval_out / "metrics" / "summary.json"
    if exp_rec.get("status") == "completed" and eval_summary_path.is_file():
        print(f"[suite] Skipping already-completed experiment: {exp_name}", flush=True)
        return

    exp_rec["status"] = "running"
    state["updated_at"] = utc_now()
    write_suite_summaries(suite_dir, state)

    # 1. Auto-build & verify required caches
    t_cache = time.time()
    cache_info = ensure_caches_for_experiment(
        exp_cfg, paths, args.processes, args.limit, memory_budget, log_dir
    )
    exp_rec["timings"]["cache_sec"] = round(time.time() - t_cache, 2)

    # 2. Training (with automatic crash-resume)
    lora_dir = train_out / "lora"
    dataset_root = paths["datasets"] / dataset
    train_rows = load_records(dataset_root / "manifests/train.jsonl", dataset_root, "train", args.limit)
    test_rows = load_records(dataset_root / "manifests/test.jsonl", dataset_root, "eval", args.limit)
    steps_per_epoch = max(1, math.ceil(len(train_rows) / max(1, args.processes)))
    target_total_steps = epochs * steps_per_epoch

    checkpoint_rel: Optional[str] = None
    if method == "text_lora":
        latest_bundle = find_latest_text_bundle(lora_dir)
        if latest_bundle and latest_bundle[0] >= target_total_steps:
            checkpoint_rel = str(latest_bundle[1].relative_to(paths["root"]))
            print(f"[suite] Reusing completed text_lora bundle: {checkpoint_rel}", flush=True)
        else:
            resume_state_rel = None
            latest_state = find_latest_text_state(lora_dir)
            actual_train_run_id = train_run_id
            if latest_state is not None:
                resume_state_rel = str(latest_state[1].relative_to(paths["root"]))
                actual_train_run_id = f"{train_run_id}_resume_s{latest_state[0]}"
            elif train_out.exists():
                # Partial directory without usable state: archive before fresh retry
                shutil.move(str(train_out), str(paths["outputs"] / f"{train_run_id}_aborted_{int(time.time())}"))
            cmd = [
                sys.executable, str(ROOT / "scripts/pipeline.py"), "train",
                "--resources", str(paths["root"]),
                "--exp", exp_name,
                "--run-id", actual_train_run_id,
                "--epochs", str(epochs),
                "--processes", str(args.processes),
                "--port", str(args.port),
                "--cache-dir", str(cache_info["base_cache"].relative_to(paths["root"])),
                "--memory-budget-gib", str(memory_budget),
                "--use-gpu",
            ]
            if args.limit is not None:
                cmd += ["--limit", str(args.limit)]
            if resume_state_rel:
                cmd += ["--resume-state", resume_state_rel]
            dt = run_step(cmd, log_dir / "train.log", f"{exp_name}:train")
            exp_rec["timings"]["train_sec"] = round(exp_rec["timings"].get("train_sec", 0.0) + dt, 2)
            active_lora_dir = paths["outputs"] / actual_train_run_id / "lora"
            latest_bundle = find_latest_text_bundle(active_lora_dir)
            if not latest_bundle:
                raise RuntimeError(f"No exported step-* checkpoint bundle found in {active_lora_dir}")
            checkpoint_rel = str(latest_bundle[1].relative_to(paths["root"]))
            tp = _load_json_if_exists(active_lora_dir / "training_report_rank_0.json") or _load_json_if_exists(active_lora_dir / "training_report.json")
            if tp and "peak_vram_gb" not in tp and "peak_allocated_gib" in tp:
                tp["peak_vram_gb"] = round(float(tp["peak_allocated_gib"]), 3)
            if tp and "peak_reserved_gb" not in tp and "peak_reserved_gib" in tp:
                tp["peak_reserved_gb"] = round(float(tp["peak_reserved_gib"]), 3)
            exp_rec["train_perf"] = tp
    else:
        target_ckpt = lora_dir / f"epoch-{epochs - 1}.safetensors"
        if target_ckpt.is_file():
            checkpoint_rel = str(target_ckpt.relative_to(paths["root"]))
            print(f"[suite] Reusing completed checkpoint: {checkpoint_rel}", flush=True)
        else:
            latest = find_latest_epoch_ckpt(lora_dir)
            start_epoch = 0
            resume_ckpt_rel = None
            actual_train_run_id = train_run_id
            if latest is not None and latest[0] + 1 < epochs:
                start_epoch = latest[0] + 1
                resume_ckpt_rel = str(latest[1].relative_to(paths["root"]))
                actual_train_run_id = f"{train_run_id}_resume_ep{start_epoch}"
            elif train_out.exists():
                shutil.move(str(train_out), str(paths["outputs"] / f"{train_run_id}_aborted_{int(time.time())}"))

            remaining_epochs = epochs - start_epoch
            cmd = [
                sys.executable, str(ROOT / "scripts/pipeline.py"), "train",
                "--resources", str(paths["root"]),
                "--exp", exp_name,
                "--run-id", actual_train_run_id,
                "--epochs", str(remaining_epochs),
                "--start-epoch", str(start_epoch),
                "--processes", str(args.processes),
                "--port", str(args.port),
                "--cache-dir", str(cache_info["base_cache"].relative_to(paths["root"])),
                "--memory-budget-gib", str(memory_budget),
                "--use-gpu",
            ]
            if cache_info["sidecar_cache"] is not None:
                cmd += ["--sidecar-dir", str(cache_info["sidecar_cache"].relative_to(paths["root"]))]
            if cache_info["anchor_pool"] is not None:
                cmd += ["--anchor-pool-dir", str(cache_info["anchor_pool"].relative_to(paths["root"]))]
            if resume_ckpt_rel is not None:
                cmd += ["--resume-ckpt", resume_ckpt_rel]
            if args.limit is not None:
                cmd += ["--limit", str(args.limit)]
            dt = run_step(cmd, log_dir / "train.log", f"{exp_name}:train")
            exp_rec["timings"]["train_sec"] = round(exp_rec["timings"].get("train_sec", 0.0) + dt, 2)
            active_lora_dir = paths["outputs"] / actual_train_run_id / "lora"
            latest_after = find_latest_epoch_ckpt(active_lora_dir)
            if not latest_after:
                raise RuntimeError(f"No epoch-*.safetensors checkpoint found in {active_lora_dir}")
            checkpoint_rel = str(latest_after[1].relative_to(paths["root"]))
            exp_rec["train_perf"] = _load_json_if_exists(active_lora_dir / "train_perf.json")

    exp_rec["checkpoint"] = checkpoint_rel
    state["updated_at"] = utc_now()
    write_suite_summaries(suite_dir, state)

    # 3. Immediate Multi-GPU Sharded Inference on Test Split
    preds_dir = infer_out / "eval" / "preds"
    expected_preds_ready = preds_dir.is_dir() and all(
        (preds_dir / f"{r['sample_id']}.png").is_file() for r in test_rows
    )
    if expected_preds_ready:
        print(f"[suite] Reusing completed test predictions at {preds_dir}", flush=True)
    else:
        if infer_out.exists():
            shutil.move(str(infer_out), str(paths["outputs"] / f"{infer_run_id}_aborted_{int(time.time())}"))
        cmd_infer = [
            sys.executable, str(ROOT / "scripts/pipeline.py"), "infer",
            "--resources", str(paths["root"]),
            "--exp", exp_name,
            "--split", "test",
            "--checkpoint", checkpoint_rel,
            "--run-id", infer_run_id,
            "--processes", str(args.processes),
            "--memory-budget-gib", str(memory_budget),
            "--use-gpu",
        ]
        if args.limit is not None:
            cmd_infer += ["--limit", str(args.limit)]
        dt_inf = run_step(cmd_infer, log_dir / "infer.log", f"{exp_name}:infer ({args.processes} GPUs)")
        exp_rec["timings"]["infer_sec"] = dt_inf

    # 4. Immediate Evaluation (all metrics + LPIPS)
    if not eval_summary_path.is_file():
        if eval_out.exists():
            shutil.move(str(eval_out), str(paths["outputs"] / f"{eval_run_id}_aborted_{int(time.time())}"))
        cmd_eval = [
            sys.executable, str(ROOT / "scripts/pipeline.py"), "eval",
            "--resources", str(paths["root"]),
            "--exp", exp_name,
            "--split", "test",
            "--predictions", str(preds_dir.relative_to(paths["root"])),
            "--run-id", eval_run_id,
            "--processes", str(args.processes),
            "--use-gpu",
        ]
        if args.limit is not None:
            cmd_eval += ["--limit", str(args.limit)]
        if args.no_lpips:
            cmd_eval.append("--no-lpips")
        dt_ev = run_step(cmd_eval, log_dir / "eval.log", f"{exp_name}:eval")
        exp_rec["timings"]["eval_sec"] = dt_ev

    exp_rec["metrics"] = _load_json_if_exists(eval_summary_path)
    exp_rec["status"] = "completed"
    state["updated_at"] = utc_now()
    write_suite_summaries(suite_dir, state)

    # Optional sidecar cleanup to keep disk footprint bounded on rental machines
    if args.prune_sidecars:
        for key in ("sidecar_cache", "anchor_pool"):
            p = cache_info.get(key)
            if p is not None and p.is_dir():
                print(f"[suite] Pruning temporary sidecar cache: {p}", flush=True)
                shutil.rmtree(p, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resources", type=Path, required=True)
    p.add_argument("--suite-id", default="full_7exp_8x4090")
    p.add_argument("--exps", nargs="+", default=DEFAULT_EXPERIMENTS)
    p.add_argument("--processes", type=int, default=8, help="Number of visible GPUs to use per experiment")
    p.add_argument("--epochs", type=int, help="Override epochs for all experiments (default: per-YAML 20)")
    p.add_argument("--limit", type=int, help="Optional sample limit for fast end-to-end smoke verification")
    p.add_argument("--port", type=int, default=29501)
    p.add_argument("--memory-budget-gib", type=float, default=None, help="Optional override for per-experiment YAML memory_budget_gib (default: 22.0)")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--prune-sidecars", action="store_true", help="Remove per-exp sidecars after each exp completes")
    p.add_argument("--stop-on-error", action="store_true", help="Abort entire suite on first experiment failure")
    args = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.suite_id):
        raise ValueError(f"Invalid suite ID: {args.suite_id!r}")

    paths = resource_paths(args.resources)
    suite_dir = paths["outputs"] / args.suite_id
    suite_dir.mkdir(parents=True, exist_ok=True)
    state_path = suite_dir / "suite_state.json"

    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["experiments_order"] = list(args.exps)
        state["processes"] = args.processes
        state["updated_at"] = utc_now()
    else:
        state = {
            "suite_id": args.suite_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "processes": args.processes,
            "epochs": args.epochs or "yaml_default(20)",
            "limit": args.limit,
            "experiments_order": list(args.exps),
            "experiments": {},
        }
    write_suite_summaries(suite_dir, state)

    failures = []
    for idx, exp_name in enumerate(args.exps, 1):
        print(f"\n============================================================", flush=True)
        print(f"[suite] ({idx}/{len(args.exps)}) Starting {exp_name} at {utc_now()}", flush=True)
        print(f"============================================================", flush=True)
        try:
            run_single_experiment(exp_name, args, paths, suite_dir, state)
        except Exception as exc:
            msg = repr(exc)
            print(f"[suite] ERROR in {exp_name}: {msg}", file=sys.stderr, flush=True)
            rec = state["experiments"].setdefault(exp_name, {"experiment": exp_name})
            rec["status"] = "failed"
            rec["error"] = msg
            state["updated_at"] = utc_now()
            write_suite_summaries(suite_dir, state)
            failures.append((exp_name, msg))
            if args.stop_on_error:
                raise SystemExit(1)

    print("\n============================================================", flush=True)
    print(f"[suite] Finished queue ({len(args.exps) - len(failures)}/{len(args.exps)} passed).", flush=True)
    print(f"[suite] Summary table: {suite_dir / 'suite_summary.md'}", flush=True)
    print(f"[suite] Summary CSV:   {suite_dir / 'suite_summary.csv'}", flush=True)
    print("============================================================", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
