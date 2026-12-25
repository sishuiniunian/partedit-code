"""Unified single-GPU sharded inference worker for all 8 Part_Edit methods (GPU-resident, per-image resume)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback

from PIL import Image
import torch

from partedit import bootstrap_diffsynth, configure_models, resource_paths
from partedit.config import load_exp_config, load_records, resolve_under
from partedit.keep_source import apply as apply_keep_source
from partedit.log import atomic_write_json, fmt_eta, gpu_mem_str, log, query_nvml_stats, set_log_file
from partedit.methods import get_method
from partedit.modules import (
    OnlinePromptUnit,
    inspect_text_bundle,
    load_online_text,
    load_part_edit_checkpoint,
    load_text_weights,
)

FP8_RESIDENT = dict(offload_dtype=torch.float8_e4m3fn, offload_device="cuda", onload_dtype=torch.float8_e4m3fn,
                    onload_device="cuda", preparing_dtype=torch.float8_e4m3fn, preparing_device="cuda",
                    computation_dtype=torch.bfloat16, computation_device="cuda")


def _load_infer_pipe(cfg: dict, method, ckpt_path: Path, model_root: Path):
    from diffsynth.pipelines.flux_image import FluxImagePipeline, FluxImageUnit_PromptEmbedder, ModelConfig
    if method.uses_text_trainer:
        apply_keep_source()
        spec = inspect_text_bundle(ckpt_path)
        pipe = FluxImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device="cuda",
            model_configs=[ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-Fill-dev/flux1-fill-dev.safetensors"), **FP8_RESIDENT),
                           ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/ae.safetensors"))],
            tokenizer_1_config=None, tokenizer_2_config=None,
        )
        pipe.flux_fill_keep_source = True
        pipe.load_lora(pipe.dit, str(ckpt_path / "dit.safetensors"), alpha=1.0)
        pipe.text_lora = load_online_text(model_root, rank=int(spec["text_rank"]), device="cuda",
                                          gpu_resident_t5_blocks=int(cfg["inference"].get("gpu_resident_t5_blocks", 10)))
        load_text_weights(pipe.text_lora, ckpt_path); pipe.text_lora.eval()
        for i, u in enumerate(pipe.units):
            if isinstance(u, FluxImageUnit_PromptEmbedder): pipe.units[i] = OnlinePromptUnit(); break
        return pipe
    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(model_id="black-forest-labs/FLUX.1-Fill-dev", origin_file_pattern="flux1-fill-dev.safetensors", **FP8_RESIDENT),
                       ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="text_encoder/model.safetensors"),
                       ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="text_encoder_2/*.safetensors", **FP8_RESIDENT),
                       ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="ae.safetensors")],
    )
    method.attach(pipe, cfg, train=False)
    res = load_part_edit_checkpoint(pipe, str(ckpt_path), alpha=1.0)
    log(f"{cfg['experiment']} | infer", f"Loaded {ckpt_path.name} (lora={res['lora_keys']}, extra={len(res['extra_keys'])}) | {gpu_mem_str(0)}")
    return pipe


def main() -> None:
    bootstrap_diffsynth(offline=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ckpt", default=None); ap.add_argument("--eval-tag", default=None)
    ap.add_argument("--suite", default=os.environ.get("SUITE", "main_5ep"))
    ap.add_argument("--resources", default=(os.environ.get("PART_EDIT_RESOURCES") or os.environ.get("PARTEDIT_ROOT") or "/resources"))
    ap.add_argument("--limit", type=int, default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)
    ap.add_argument("--manifest", type=Path, help="External JSONL with paths relative to its parent")
    ap.add_argument("--pending-ids", type=Path, help="Shared resume snapshot from real_bench")
    args = ap.parse_args()
    shard_idx, num_shards = [int(x) for x in args.shard.split("/")]
    if num_shards < 1 or not (0 <= shard_idx < num_shards): raise ValueError(f"Invalid --shard {args.shard!r}")
    cfg = load_exp_config(args.exp)
    icfg, method, limit = cfg["inference"], get_method(cfg["method"]), (args.limit if args.limit is not None else cfg.get("limit"))
    paths = resource_paths(args.resources); os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    model_root, ds_root = configure_models(paths["root"]), paths["datasets"] / cfg["dataset"]
    exp_dir = paths["outputs"] / args.suite / cfg["experiment"]
    eval_root = (exp_dir / f"eval_{args.eval_tag}") if args.eval_tag else exp_dir
    preds_dir = eval_root / "preds"; preds_dir.mkdir(parents=True, exist_ok=True)
    log_name = f"infer_{args.eval_tag}_shard{shard_idx}.log" if args.eval_tag else f"infer_shard{shard_idx}.log"
    set_log_file(exp_dir / "logs" / log_name)
    stage = f"{cfg['experiment']} | infer:{args.eval_tag}" if args.eval_tag else f"{cfg['experiment']} | infer"
    if torch.cuda.is_available() and icfg.get("memory_budget_gib"):
        torch.cuda.set_per_process_memory_fraction(min(0.94, float(icfg["memory_budget_gib"]) * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    manifest = args.manifest or ds_root / "manifests/test.jsonl"
    if args.manifest:
        ds_root = manifest.resolve().parent
    rows = load_records(manifest, ds_root, "infer", limit=limit)
    if args.pending_ids:
        ids = json.loads(args.pending_ids.read_text())
        by_id = {r["sample_id"]: r for r in rows}
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or set(ids) - by_id.keys():
            raise ValueError("Invalid resume snapshot")
        rows = [by_id[sid] for sid in ids]
    rows = rows[shard_idx::num_shards]
    if not rows: log(stage, f"shard {shard_idx + 1}/{num_shards}: 0 images assigned, exiting"); return
    pending = [r for r in rows if not (preds_dir / f"{r['sample_id']}.png").is_file()]
    if not pending: log(stage, f"shard {shard_idx + 1}/{num_shards}: all {len(rows)} images already exist, SKIP"); return

    default_ckpt = exp_dir / "lora" / ("final" if method.uses_text_trainer else "final.safetensors")
    ckpt_path = Path(args.ckpt) if args.ckpt else default_ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    log(stage, f"shard {shard_idx + 1}/{num_shards}: loading GPU-resident pipeline from {ckpt_path.name} ({len(pending)}/{len(rows)} pending)...")
    load_start = time.monotonic()
    gpu = os.getenv("CUDA_VISIBLE_DEVICES", "default")
    log(stage, f"LOAD GPU={gpu} shard={args.shard} method={cfg['method']} checkpoint={ckpt_path}")
    try:
        pipe = _load_infer_pipe(cfg, method, ckpt_path, model_root)
        detail = ""
        audit = eval_root / "checkpoint.json"
        if args.manifest and audit.is_file():
            spec = json.loads(audit.read_text())
            if "lora_pairs" in spec:
                if Path(spec["path"]).resolve() != ckpt_path.resolve() or spec["method"] != cfg["method"]:
                    raise RuntimeError("Worker checkpoint or method differs from preflight")
                if getattr(pipe.dit, "vram_management_enabled", False):
                    attached = sum(len(getattr(m, "lora_A_weights", [])) for m in pipe.dit.modules())
                    attached_b = sum(len(getattr(m, "lora_B_weights", [])) for m in pipe.dit.modules())
                    if attached != spec["lora_pairs"] or attached_b != attached:
                        raise RuntimeError(f"LoRA attachment mismatch A={attached} B={attached_b}, expected {spec['lora_pairs']}")
                    detail = f"attached={attached} LoRA pairs"
                else:
                    detail = "fused LoRA (no hot-load counter)"
                detail += f" sha256={spec['sha256'][:12]}"
        log(stage, f"LOAD OK GPU={gpu} shard={args.shard} {detail} in {time.monotonic()-load_start:.1f}s | {gpu_mem_str(0)}")
    except Exception as exc:
        log(stage, f"LOAD FAILED GPU={gpu} {ckpt_path}: {exc!r}")
        raise
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    fail_path = eval_root / f"failures.shard{shard_idx}.jsonl"
    steps, guidance, seed = int(icfg["steps"]), float(icfg["guidance"]), int(icfg["seed"])
    n_new = n_fail = 0
    nvml_samples: list[float] = []
    t0 = time.monotonic()

    with fail_path.open("a", encoding="utf-8") as ff:
        for pos, row in enumerate(rows, 1):
            sid = row["sample_id"]
            pred_path = preds_dir / f"{sid}.png"
            if pred_path.is_file():
                continue
            t1 = time.monotonic()
            try:
                with Image.open(resolve_under(ds_root, row["flux_fill_image"])) as im:
                    src = im.convert("RGB")
                with Image.open(resolve_under(ds_root, row["flux_fill_mask"])) as im:
                    msk = im.convert("L")
                prompt, src, msk = method.prepare_infer_inputs(row["prompt"], src, msk, cfg)
                orig_w, orig_h = src.size
                w = max(16, int(round(orig_w / 16.0)) * 16)
                h = max(16, int(round(orig_h / 16.0)) * 16)
                in_src = src.resize((w, h), Image.LANCZOS) if (w, h) != (orig_w, orig_h) else src
                in_msk = msk.resize((w, h), Image.NEAREST) if (w, h) != (orig_w, orig_h) else msk
                out_img = pipe(
                    prompt=prompt, flux_fill_image=in_src, flux_fill_mask=in_msk,
                    height=h, width=w, seed=seed, embedded_guidance=guidance, num_inference_steps=steps,
                )
                if out_img.size != (orig_w, orig_h):
                    out_img = out_img.resize((orig_w, orig_h), Image.LANCZOS)
                tmp = pred_path.with_name(f".{sid}.{os.getpid()}.tmp.png")
                out_img.save(tmp)
                os.replace(tmp, pred_path)
                n_new += 1
                dt = time.monotonic() - t1
                rem = sum(1 for r in rows[pos:] if not (preds_dir / f"{r['sample_id']}.png").is_file())
                avg_t = (time.monotonic() - t0) / max(1, n_new)
                st = query_nvml_stats(0)
                nv = st[0] if st[0] is not None else st[1]
                if nv is not None:
                    nvml_samples.append(nv)
                log(stage, f"shard {shard_idx + 1}/{num_shards} img {pos}/{len(rows)} id={sid} {dt:.1f}s "
                           f"ETA {fmt_eta(rem * avg_t)} | {gpu_mem_str(0, st)}")
            except Exception as exc:
                n_fail += 1
                ff.write(json.dumps({"sample_id": sid, "error": repr(exc), "trace": traceback.format_exc()[-1000:]}) + "\n")
                ff.flush()
                log(stage, f"shard {shard_idx + 1}/{num_shards} FAIL id={sid}: {exc!r}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    wall = time.monotonic() - t0
    perf = {
        "shard": f"{shard_idx}/{num_shards}", "total": len(rows), "new": n_new, "failed": n_fail,
        "wall_sec": round(wall, 1), "avg_sec_per_image": round(wall / max(1, n_new), 2),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0.0,
        "peak_nvml_gib": round(max(nvml_samples), 3) if nvml_samples else 0.0,
        "steady_nvml_gib": round(sum(nvml_samples) / len(nvml_samples), 3) if nvml_samples else 0.0,
    }
    atomic_write_json(eval_root / f"infer_perf.shard{shard_idx}.json", perf)
    log(stage, f"shard {shard_idx + 1}/{num_shards} DONE | {perf}")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
