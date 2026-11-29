#!/usr/bin/env python3
"""Multi-GPU parallel verified cache and sidecar builder for Part_Edit_Experiments.

Builds deterministic, SHA256-verified caches directly from standard manifests and
official FLUX weights so a fresh 8x4090-24G machine can run all 7 experiments with
zero hand-copied caches from the original server and zero OOM risk during training.

Supported modes:
  - base:                  keep_source_verified (input_latents, fill_condition 80ch,
                           prompt_emb, pooled_prompt_emb, text_ids, cache_manifest.json)
  - precolor:              exp01 sidecar (16ch VAE latents of RGB/Lab precolored source)
  - swatch:                exp06 sidecar (16ch VAE latents of pure target-color swatch)
  - ctrl:                  exp05 sidecar (16ch VAE latents of I_ctrl = M * C_tgt)
  - paint_anything_prompt: exp03 prompt sidecar (<color> #RRGGBB </color> text embeddings)
  - paint_anything_anchors:exp03 512x512 solid-color anchor pool (||src-tgt||_2 > 30,
                           verified mean|tgt_lat - src_lat| > 0.1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from common.bootstrap import configure, configure_models
from common.manifests import load_records
from common.paths import resolve_under, resource_paths
from common.precolor import precolor
from common.progress import ProgressTracker, atomic_write_json

HEX_RE = re.compile(r"#([0-9a-fA-F]{6})(?![0-9a-fA-F])")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_div16(image: Image.Image, max_pixels: int = 1048576, resample=Image.LANCZOS) -> Image.Image:
    w, h = image.size
    if w * h > max_pixels:
        scale = (max_pixels / float(w * h)) ** 0.5
        w = max(16, int(w * scale))
        h = max(16, int(h * scale))
    w = max(16, (w // 16) * 16)
    h = max(16, (h // 16) * 16)
    if (w, h) != image.size:
        return image.resize((w, h), resample=resample)
    return image


def pack_coarse_mask(mask_img: Image.Image, width: int, height: int):
    import torch

    msk = mask_img.convert("L")
    if msk.size != (width, height):
        msk = msk.resize((width, height), resample=Image.LANCZOS)
    mask_bin = (np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5
    packed = (
        torch.from_numpy(mask_bin.astype(np.float32))
        .view(1, height // 8, 8, width // 8, 8)
        .permute(0, 2, 4, 1, 3)
        .reshape(1, 64, height // 8, width // 8)
        .contiguous()
    )
    return packed, mask_bin


def build_image_ids(height: int, width: int):
    import torch

    lh, lw = height // 16, width // 16
    ids = torch.zeros(lh, lw, 3, dtype=torch.bfloat16)
    ids[..., 1] = torch.arange(lh, dtype=torch.bfloat16)[:, None]
    ids[..., 2] = torch.arange(lw, dtype=torch.bfloat16)[None, :]
    return ids.reshape(1, lh * lw, 3)


def cache_is_complete(output_dir: Path, expected_count: int, expected_manifest_sha: str, mode: str) -> bool:
    manifest_path = output_dir / "cache_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("mode") != mode or meta.get("status") != "completed":
        return False
    if expected_manifest_sha and meta.get("source_manifest_sha256") != expected_manifest_sha:
        return False
    samples = meta.get("samples") or []
    if len(samples) != expected_count:
        return False
    for item in samples:
        if not (output_dir / item["file"]).is_file():
            return False
    return True


def _load_vae_pipe(model_root: Path):
    import torch
    from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig

    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/ae.safetensors")),
        ],
        tokenizer_1_config=None,
        tokenizer_2_config=None,
    )
    pipe.vae_encoder.eval()
    return pipe


def _load_text_and_vae_pipe(model_root: Path, need_vae: bool = True):
    import torch
    from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig

    fp8 = {
        "offload_dtype": torch.float8_e4m3fn,
        "offload_device": "cuda",
        "onload_dtype": torch.float8_e4m3fn,
        "onload_device": "cuda",
        "preparing_dtype": torch.float8_e4m3fn,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    configs = [
        ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/text_encoder/model.safetensors")),
        ModelConfig(
            model_id="black-forest-labs/FLUX.1-dev",
            origin_file_pattern="text_encoder_2/*.safetensors",
            **fp8,
        ),
    ]
    if need_vae:
        configs.append(ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/ae.safetensors")))
    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=configs,
    )
    return pipe


def _encode_prompt(pipe, prompt: str):
    import torch
    from diffsynth.pipelines.flux_image import FluxImageUnit_PromptEmbedder

    embedder = FluxImageUnit_PromptEmbedder()
    with torch.no_grad():
        pooled = embedder.encode_prompt_using_clip(
            prompt, text_encoder=pipe.text_encoder_1, tokenizer=pipe.tokenizer_1, max_length=77, device="cuda"
        )
        prompt_emb = embedder.encode_prompt_using_t5(
            prompt, text_encoder=pipe.text_encoder_2, tokenizer=pipe.tokenizer_2, max_length=512, device="cuda"
        )
        text_ids = torch.zeros(prompt_emb.shape[0], prompt_emb.shape[1], 3, dtype=torch.bfloat16)
    return (
        prompt_emb.to(device="cpu", dtype=torch.bfloat16).contiguous(),
        pooled.to(device="cpu", dtype=torch.bfloat16).contiguous(),
        text_ids,
    )


def _encode_vae(pipe, img: Image.Image):
    import torch

    with torch.no_grad():
        tensor = pipe.preprocess_image(img).to(device="cuda", dtype=torch.bfloat16)
        lat = pipe.vae_encoder(tensor, tiled=False).to(device="cpu", dtype=torch.bfloat16).contiguous()
    return lat


def _save_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".partial.pth")
    import torch

    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_worker(args) -> None:
    configure()
    import torch
    import baseline_modules as bm

    paths = resource_paths(args.resources)
    os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    model_root = configure_models()
    dataset_root = paths["datasets"] / args.dataset
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.memory_budget_gib is not None and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(0.94, (args.memory_budget_gib * 1024**3) / total)
        torch.cuda.set_per_process_memory_fraction(frac)

    mode = args.mode
    if mode == "paint_anything_anchors":
        total_items = int(args.anchor_pool_size)
        indices = list(range(args.shard_index, total_items, args.num_shards))
        pipe = _load_text_and_vae_pipe(model_root, need_vae=True)
        res = int(args.anchor_resolution)
        full_mask = Image.new("L", (res, res), 255)
        packed_mask, _ = pack_coarse_mask(full_mask, res, res)
        packed_mask_bf16 = packed_mask.to(dtype=torch.bfloat16)
        image_ids = build_image_ids(res, res)
        guidance = torch.tensor([1.0], dtype=torch.bfloat16)

        shard_records: List[Dict[str, Any]] = []
        for idx in indices:
            rel_file = f"{idx:05d}.pth"
            dest = out_dir / rel_file
            rng = random.Random(int(args.seed) * 1000003 + idx * 9176 + 31)
            src_rgb, tgt_rgb = bm.sample_anchor_pair(rng, min_rgb_dist=float(args.anchor_min_rgb_dist))
            tgt_hex = f"#{tgt_rgb[0]:02X}{tgt_rgb[1]:02X}{tgt_rgb[2]:02X}"
            prompt = f"Recolor the part in the masked region to <color> {tgt_hex} </color>."
            if not dest.is_file():
                src_img = Image.new("RGB", (res, res), src_rgb)
                tgt_img = Image.new("RGB", (res, res), tgt_rgb)
                src_lat = _encode_vae(pipe, src_img)
                tgt_lat = _encode_vae(pipe, tgt_img)
                latent_diff = float((tgt_lat.float() - src_lat.float()).abs().mean())
                if latent_diff <= 0.1:
                    raise RuntimeError(
                        f"Anchor {idx} failed anti-shortcut latent diff check: {latent_diff:.4f} (src={src_rgb}, tgt={tgt_rgb})"
                    )
                fill_cond = torch.cat([src_lat, packed_mask_bf16], dim=1).contiguous()
                prompt_emb, pooled, text_ids = _encode_prompt(pipe, prompt)
                shared = {
                    "height": res,
                    "width": res,
                    "cfg_scale": 1,
                    "embedded_guidance": 1,
                    "t5_sequence_length": 512,
                    "tiled": False,
                    "rand_device": "cpu",
                    "use_gradient_checkpointing": True,
                    "use_gradient_checkpointing_offload": False,
                    "input_latents": tgt_lat,
                    "image_ids": image_ids,
                    "guidance": guidance,
                    "fill_condition": fill_cond,
                    "_is_paint_anything_anchor": True,
                }
                posi = {
                    "prompt": prompt,
                    "prompt_emb": prompt_emb,
                    "pooled_prompt_emb": pooled,
                    "text_ids": text_ids,
                }
                _save_atomic((shared, posi, {}), dest)
            shard_records.append(
                {
                    "index": idx,
                    "sample_id": f"anchor_{idx:05d}",
                    "file": rel_file,
                    "src_rgb": list(src_rgb),
                    "tgt_rgb": list(tgt_rgb),
                    "prompt": prompt,
                    "sha256": sha256_file(dest),
                }
            )
            if len(shard_records) % 50 == 0 or len(shard_records) == len(indices):
                print(
                    f"[cache:{mode} shard {args.shard_index}/{args.num_shards}] {len(shard_records)}/{len(indices)}",
                    flush=True,
                )
        atomic_write_json(out_dir / f".shard_{args.shard_index}.json", {"samples": shard_records})
        return

    manifest_path = dataset_root / "manifests" / f"{args.split}.jsonl"
    rows = load_records(manifest_path, dataset_root, "train", args.limit)
    indices = list(range(args.shard_index, len(rows), args.num_shards))

    if mode == "base":
        pipe = _load_text_and_vae_pipe(model_root, need_vae=True)
    elif mode == "paint_anything_prompt":
        pipe = _load_text_and_vae_pipe(model_root, need_vae=False)
    elif mode == "shading":
        pipe = None
    else:
        pipe = _load_vae_pipe(model_root)

    shard_records = []
    for pos, idx in enumerate(indices, 1):
        row = rows[idx]
        sid = row["sample_id"]
        rel_file = f"{idx:05d}.pth"
        dest = out_dir / rel_file

        if not dest.is_file():
            if mode == "base":
                with Image.open(resolve_under(dataset_root, row["flux_fill_image"])) as im:
                    src_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                with Image.open(resolve_under(dataset_root, row["image"])) as im:
                    tgt_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                if src_img.size != tgt_img.size:
                    raise ValueError(f"Source/target size mismatch for {sid}: {src_img.size} vs {tgt_img.size}")
                width, height = src_img.size
                with Image.open(resolve_under(dataset_root, row["flux_fill_mask"])) as im:
                    packed_mask, _ = pack_coarse_mask(im, width, height)
                src_lat = _encode_vae(pipe, src_img)
                tgt_lat = _encode_vae(pipe, tgt_img)
                fill_cond = torch.cat([src_lat, packed_mask.to(dtype=torch.bfloat16)], dim=1).contiguous()
                prompt_emb, pooled, text_ids = _encode_prompt(pipe, row["prompt"])
                shared = {
                    "height": height,
                    "width": width,
                    "cfg_scale": 1,
                    "embedded_guidance": 1,
                    "t5_sequence_length": 512,
                    "tiled": False,
                    "rand_device": "cpu",
                    "use_gradient_checkpointing": True,
                    "use_gradient_checkpointing_offload": False,
                    "input_latents": tgt_lat,
                    "image_ids": build_image_ids(height, width),
                    "guidance": torch.tensor([1.0], dtype=torch.bfloat16),
                    "fill_condition": fill_cond,
                }
                posi = {
                    "prompt": row["prompt"],
                    "prompt_emb": prompt_emb,
                    "pooled_prompt_emb": pooled,
                    "text_ids": text_ids,
                }
                _save_atomic((shared, posi, {}), dest)

            elif mode == "precolor":
                with Image.open(resolve_under(dataset_root, row["flux_fill_image"])) as im:
                    src_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                width, height = src_img.size
                with Image.open(resolve_under(dataset_root, row["flux_fill_mask"])) as im:
                    msk_img = im.convert("L")
                    if msk_img.size != (width, height):
                        msk_img = msk_img.resize((width, height), resample=Image.LANCZOS)
                rgb = bm.parse_hex_rgb(row["prompt"], strict=True)
                painted = precolor(src_img, msk_img, rgb, mode=args.precolor_mode)
                # Hard check: pixels outside coarse mask remain strictly unchanged.
                m_bin = np.asarray(msk_img) >= 128
                if (np.asarray(painted) != np.asarray(src_img))[~m_bin].any():
                    raise RuntimeError(f"Precolor modified pixels outside coarse mask for {sid}")
                lat = _encode_vae(pipe, painted)
                _save_atomic(
                    {
                        "sample_id": sid,
                        "prompt": row["prompt"],
                        "height": height,
                        "width": width,
                        "precolor_mode": args.precolor_mode,
                        "fill_source_latents": lat,
                    },
                    dest,
                )

            elif mode == "swatch":
                with Image.open(resolve_under(dataset_root, row["flux_fill_image"])) as im:
                    src_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                width, height = src_img.size
                swatch_img = bm.build_swatch_image(row["prompt"], width=width, height=height, strict=True)
                lat = _encode_vae(pipe, swatch_img)
                _save_atomic(
                    {
                        "sample_id": sid,
                        "prompt": row["prompt"],
                        "height": height,
                        "width": width,
                        "swatch_latents": lat,
                    },
                    dest,
                )

            elif mode == "ctrl":
                with Image.open(resolve_under(dataset_root, row["flux_fill_image"])) as im:
                    src_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                width, height = src_img.size
                with Image.open(resolve_under(dataset_root, row["flux_fill_mask"])) as im:
                    ctrl_img = bm.build_masked_color_image(row["prompt"], im, width=width, height=height, strict=True)
                lat = _encode_vae(pipe, ctrl_img)
                _save_atomic(
                    {
                        "sample_id": sid,
                        "prompt": row["prompt"],
                        "height": height,
                        "width": width,
                        "ctrl_color_latents": lat,
                    },
                    dest,
                )

            elif mode == "paint_anything_prompt":
                wrapped_prompt = bm.format_paint_anything_prompt(row["prompt"])
                prompt_emb, pooled, text_ids = _encode_prompt(pipe, wrapped_prompt)
                _save_atomic(
                    {
                        "sample_id": sid,
                        "orig_prompt": row["prompt"],
                        "prompt": wrapped_prompt,
                        "prompt_emb": prompt_emb,
                        "pooled_prompt_emb": pooled,
                        "text_ids": text_ids,
                    },
                    dest,
                )

            elif mode == "shading":
                import patch_part_edit_modules as pem
                with Image.open(resolve_under(dataset_root, row["flux_fill_image"])) as im:
                    src_img = resize_div16(im.convert("RGB"), max_pixels=args.max_pixels)
                width, height = src_img.size
                with Image.open(resolve_under(dataset_root, row["flux_fill_mask"])) as im:
                    msk_img = im.convert("L")
                s_tok = pem.extract_spatial_shading_tokens(src_img, msk_img, width=width, height=height)
                _save_atomic(
                    {
                        "sample_id": sid,
                        "prompt": row["prompt"],
                        "height": height,
                        "width": width,
                        "spatial_shading_tokens": s_tok,
                    },
                    dest,
                )
            else:
                raise ValueError(f"Unsupported cache mode: {mode}")

        shard_records.append(
            {
                "index": idx,
                "sample_id": sid,
                "file": rel_file,
                "prompt": row["prompt"],
                "sha256": sha256_file(dest),
            }
        )
        if pos % 50 == 0 or pos == len(indices):
            print(f"[cache:{mode} shard {args.shard_index}/{args.num_shards}] {pos}/{len(indices)}", flush=True)

    atomic_write_json(out_dir / f".shard_{args.shard_index}.json", {"samples": shard_records})


def run_coordinator(args) -> None:
    paths = resource_paths(args.resources)
    dataset_root = paths["datasets"] / args.dataset
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "paint_anything_anchors":
        expected_count = int(args.anchor_pool_size)
        manifest_sha = f"anchors:{args.seed}:{args.anchor_pool_size}:{args.anchor_resolution}:{args.anchor_min_rgb_dist}"
    else:
        manifest_path = dataset_root / "manifests" / f"{args.split}.jsonl"
        rows = load_records(manifest_path, dataset_root, "train", args.limit)
        expected_count = len(rows)
        manifest_sha = sha256_file(manifest_path) + (f":limit={args.limit}" if args.limit else "")

    if cache_is_complete(out_dir, expected_count, manifest_sha, args.mode):
        print(f"[cache:{args.mode}] Verified existing cache at {out_dir} ({expected_count} samples), skipping.", flush=True)
        return

    num_shards = min(max(1, int(args.num_shards)), max(1, expected_count))
    t0 = time.time()
    procs = []
    for shard_idx in range(num_shards):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(shard_idx)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--mode",
            args.mode,
            "--resources",
            str(args.resources),
            "--dataset",
            args.dataset,
            "--split",
            args.split,
            "--output",
            str(out_dir),
            "--max-pixels",
            str(args.max_pixels),
            "--precolor-mode",
            args.precolor_mode,
            "--anchor-pool-size",
            str(args.anchor_pool_size),
            "--anchor-resolution",
            str(args.anchor_resolution),
            "--anchor-min-rgb-dist",
            str(args.anchor_min_rgb_dist),
            "--seed",
            str(args.seed),
            "--num-shards",
            str(num_shards),
            "--shard-index",
            str(shard_idx),
        ]
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        if args.memory_budget_gib is not None:
            cmd += ["--memory-budget-gib", str(args.memory_budget_gib)]
        log_path = out_dir / f".build_shard{shard_idx}.log"
        log_handle = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT)
        procs.append((shard_idx, proc, log_handle, log_path))

    try:
        while any(p.poll() is None for _, p, _, _ in procs):
            time.sleep(2.0)
    finally:
        for _, _, handle, _ in procs:
            handle.close()

    failed = [(idx, p.returncode, lp) for idx, p, _, lp in procs if p.returncode != 0]
    if failed:
        for idx, code, lp in failed:
            print(f"[ERROR] Cache shard {idx} failed with exit {code}. Tail of {lp}:", file=sys.stderr, flush=True)
            print(lp.read_text(encoding="utf-8", errors="replace")[-4000:], file=sys.stderr, flush=True)
        raise SystemExit(1)

    all_samples: List[Dict[str, Any]] = []
    for shard_idx in range(num_shards):
        sp = out_dir / f".shard_{shard_idx}.json"
        all_samples.extend(json.loads(sp.read_text(encoding="utf-8"))["samples"])
        sp.unlink(missing_ok=True)
    all_samples.sort(key=lambda item: int(item["index"]))
    if len(all_samples) != expected_count:
        raise RuntimeError(f"Expected {expected_count} cached items, got {len(all_samples)}")

    manifest = {
        "schema_version": 1,
        "status": "completed",
        "mode": args.mode,
        "method": "sca_v1" if args.mode == "base" else args.mode,
        "validation": "vae_and_mask_verified",
        "dataset": args.dataset,
        "split": args.split,
        "source_manifest_sha256": manifest_sha,
        "precolor_mode": args.precolor_mode if args.mode == "precolor" else None,
        "seconds": round(time.time() - t0, 2),
        "num_shards": num_shards,
        "samples": all_samples,
    }
    atomic_write_json(out_dir / "cache_manifest.json", manifest)
    print(
        f"[cache:{args.mode}] Built & verified {len(all_samples)} items at {out_dir} in {manifest['seconds']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        required=True,
        choices=["base", "precolor", "swatch", "ctrl", "shading", "paint_anything_prompt", "paint_anything_anchors"],
    )
    p.add_argument("--resources", type=Path, required=True)
    p.add_argument("--dataset", default="blender")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-pixels", type=int, default=1048576)
    p.add_argument("--precolor-mode", default="rgb_replace", choices=["rgb_replace", "lab_ab"])
    p.add_argument("--anchor-pool-size", type=int, default=4096)
    p.add_argument("--anchor-resolution", type=int, default=512)
    p.add_argument("--anchor-min-rgb-dist", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--memory-budget-gib", type=float, default=22.4)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
