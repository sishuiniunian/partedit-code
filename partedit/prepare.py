"""Resource download/verification and multi-GPU parallel cache builder with live progress."""
from __future__ import annotations

import argparse, hashlib, json, os, random, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from partedit import REQUIRED_MODEL_FILES, ROOT, bootstrap_diffsynth, configure_models, resource_paths
from partedit.config import cache_path_for, load_base_config, load_records, precolor_image, relative_path, resolve_under
from partedit.log import atomic_write_json, fmt_eta, log, update_status

CACHE_SUBDIRS = {
    "base": "cache/blender/keep_source_verified", "shading": "cache/blender/shading_sidecar",
    "precolor": "cache/blender/precolor_rgb_replace_sidecar", "swatch": "cache/blender/swatch_sidecar",
    "ctrl": "cache/blender/ctrl_color_sidecar", "pa_prompt": "cache/blender/paint_anything_prompt_sidecar",
    "pa_anchors": "cache/blender/paint_anything_anchors",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_hf(repo_id: str, revision: str, remote: str, dest: Path, sha: str, repo_type: str = "model", label: str = "") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and sha256_file(dest) == sha:
        log("prepare | download", f"SKIP verified {label or dest.name}")
        return
    from huggingface_hub import hf_hub_download
    import threading
    t0, stop_hb = time.monotonic(), threading.Event()
    log("prepare | download", f"GET {repo_id}@{revision[:8]}:{remote}")
    def _hb():
        while not stop_hb.wait(30.0):
            log("prepare | download", f"  downloading {dest.name}... ({fmt_eta(time.monotonic() - t0)} elapsed)")
    threading.Thread(target=_hb, daemon=True).start()
    try:
        dl = Path(hf_hub_download(repo_id=repo_id, filename=remote, revision=revision, repo_type=repo_type, token=os.environ.get("HF_TOKEN") or None))
    finally:
        stop_hb.set()
    if sha256_file(dl) != sha:
        raise ValueError(f"SHA256 mismatch for {remote}")
    tmp, size_b, copied, next_gb = dest.with_name(f".{dest.name}.{os.getpid()}.tmp"), dl.stat().st_size, 0, 1024 ** 3
    with dl.open("rb") as src, tmp.open("wb") as dst:
        for buf in iter(lambda: src.read(4 * 1024 * 1024), b""):
            dst.write(buf); copied += len(buf)
            if copied >= next_gb:
                log("prepare | download", f"  {dest.name}: {copied / 1024**3:.1f}/{size_b / 1024**3:.1f} GiB")
                next_gb += 1024 ** 3
    os.replace(tmp, dest)
    log("prepare | download", f"OK  {dest.name} ({size_b / 1024**2:.1f} MiB in {max(0.01, time.monotonic() - t0):.1f}s)")


def _extract_bundle(index_path: Path, dest: Path) -> None:
    index, sig = json.loads(index_path.read_text(encoding="utf-8")), sha256_file(index_path)
    receipt = dest / ".resource_receipt.json"
    if dest.is_dir() and receipt.is_file() and json.loads(receipt.read_text()).get("bundle_index_sha256") == sig:
        log("prepare | extract", f"SKIP verified dataset at {dest}")
        return
    if dest.exists():
        raise ValueError(f"Dataset dir {dest} exists without matching receipt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".dataset-install-", dir=dest.parent))
    payload = staging / "payload"; payload.mkdir(parents=True)
    try:
        total, done = sum(len(s["files"]) for s in index["shards"]), 0
        for si, shard in enumerate(index["shards"], 1):
            sp = resolve_under(index_path.parent, shard["path"])
            if sha256_file(sp) != shard["sha256"]:
                raise ValueError(f"Shard checksum mismatch: {shard['path']}")
            expected = {it["path"]: it for it in shard["files"]}
            with tarfile.open(sp, "r:") as tar:
                for mem in tar:
                    name = relative_path(mem.name).as_posix()
                    if not mem.isfile() or name not in expected:
                        raise ValueError(f"Unexpected member: {name}")
                    tgt = resolve_under(payload, name); tgt.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(mem) as src, tgt.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if sha256_file(tgt) != expected[name]["sha256"]:
                        raise ValueError(f"Checksum mismatch: {name}")
                    done += 1
                    if done % 1000 == 0 or done == total:
                        log("prepare | extract", f"shard {si}/{len(index['shards'])} | {done}/{total} files")
        (payload / ".resource_receipt.json").write_text(json.dumps({"bundle_index_sha256": sig, "subset": index.get("subset", False)}) + "\n")
        payload.rename(dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def run_prepare_all(root: Path, suite_dir: Optional[Path] = None) -> None:
    done_flag = root / ".prepare.done"
    if done_flag.is_file():
        log("prepare", f"SKIP .prepare.done present at {root}")
        return
    cfg, paths = load_base_config()["resources"], resource_paths(root)
    update_status(suite_dir, stage="prepare_download", progress_pct=0.0)
    ds, r_idx = cfg["dataset"], cfg["dataset_bundle_index"]
    idx_local = resolve_under(paths["root"] / ".downloads" / f"dataset-{ds['revision']}", r_idx)
    _fetch_hf(ds["repo_id"], ds["revision"], r_idx, idx_local, ds["index_sha256"], "dataset")
    index, pref = json.loads(idx_local.read_text(encoding="utf-8")), Path(r_idx).parent
    for i, shard in enumerate(index["shards"], 1):
        rp = (pref / shard["path"]).as_posix() if str(pref) not in ("", ".") else shard["path"]
        _fetch_hf(ds["repo_id"], ds["revision"], rp, resolve_under(idx_local.parent, shard["path"]), shard["sha256"], "dataset", f"shard {i}/{len(index['shards'])}")
    _extract_bundle(idx_local, resolve_under(paths["root"], cfg["dataset_install_subdir"]))
    for grp in cfg["official_models"]:
        for it in grp["files"]:
            _fetch_hf(grp["repo_id"], grp["revision"], it["remote_path"], resolve_under(resolve_under(paths["models"], grp["repo_id"]), it["path"]), it["sha256"], "model")
    mw = cfg["metric_weights"]
    for it in mw["files"]:
        _fetch_hf(mw["repo_id"], mw["revision"], it["remote_path"], resolve_under(paths["models"] / "metrics", it["path"]), it["sha256"], mw.get("repo_type", "dataset"))
    run_check(root)
    done_flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    update_status(suite_dir, stage="prepare_download", progress_pct=100.0)
    log("prepare", f"DONE all resources verified at {root}")



def run_prepare_real_bench(root: Path, suite_dir: Optional[Path] = None) -> Path:
    cfg, paths = load_base_config()["resources"], resource_paths(root)
    rb, r_idx = cfg["real_bench"], cfg["real_bench_bundle_index"]
    dest = resolve_under(paths["root"], cfg["real_bench_install_subdir"])
    receipt = dest / ".resource_receipt.json"
    if dest.is_dir() and receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8")).get("bundle_index_sha256") == rb["index_sha256"]:
        log("prepare | real_bench", f"SKIP verified real_bench_pairs at {dest}")
        return dest
    update_status(suite_dir, stage="prepare_real_bench", progress_pct=0.0)
    idx_local = resolve_under(paths["root"] / ".downloads" / f"real_bench-{rb['revision']}", r_idx)
    repo_type = rb.get("repo_type", "dataset")
    _fetch_hf(rb["repo_id"], rb["revision"], r_idx, idx_local, rb["index_sha256"], repo_type, "real_bench/bundle_index.json")
    index, pref = json.loads(idx_local.read_text(encoding="utf-8")), Path(r_idx).parent
    for i, shard in enumerate(index["shards"], 1):
        rp = (pref / shard["path"]).as_posix() if str(pref) not in ("", ".") else shard["path"]
        _fetch_hf(rb["repo_id"], rb["revision"], rp, resolve_under(idx_local.parent, shard["path"]), shard["sha256"], repo_type, f"real_bench shard {i}/{len(index['shards'])}")
    _extract_bundle(idx_local, dest)
    update_status(suite_dir, stage="prepare_real_bench", progress_pct=100.0)
    log("prepare | real_bench", f"DONE real_bench_pairs verified at {dest}")
    return dest

def run_check(root: Path, allow_subset: bool = False) -> None:
    import torch
    cfg, paths = load_base_config(), resource_paths(root)
    ds_root = paths["datasets"] / cfg["dataset"]
    receipt = ds_root / ".resource_receipt.json"
    is_subset = allow_subset or (receipt.is_file() and bool(json.loads(receipt.read_text()).get("subset", False)))
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    log("prepare | check", f"GPUs: {ngpu} ({torch.cuda.get_device_name(0) if ngpu else 'none'})")
    for split, exp_n in cfg["expected_splits"].items():
        n = sum(1 for ln in (ds_root / "manifests" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        if not is_subset and n != exp_n:
            raise ValueError(f"Split {split} mismatch: {n} vs {exp_n}")
        log("prepare | check", f"  split {split:5s}: {n} samples {'(subset) ' if is_subset else ''}OK")
    models = paths["models"]
    missing = [r for r in REQUIRED_MODEL_FILES if not (models / r).is_file()]
    missing += [f"metrics/{it['path']}" for it in cfg["resources"]["metric_weights"]["files"] if not (models / "metrics" / it["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing files under {models}: {missing}")
    log("prepare | check", f"  models & metrics: all {len(REQUIRED_MODEL_FILES) + 2} files OK")


def _resize_div16(img: Image.Image, max_pixels: int = 1048576) -> Image.Image:
    w, h = img.size
    if w * h > max_pixels:
        s = (max_pixels / float(w * h)) ** 0.5
        w, h = max(16, int(w * s)), max(16, int(h * s))
    w, h = max(16, (w // 16) * 16), max(16, (h // 16) * 16)
    return img.resize((w, h), resample=Image.LANCZOS) if (w, h) != img.size else img


def _pack_mask(mask_img: Image.Image, w: int, h: int):
    import torch
    msk = mask_img.convert("L")
    msk = msk.resize((w, h), resample=Image.LANCZOS) if msk.size != (w, h) else msk
    m_bin = (np.asarray(msk, dtype=np.float32) / 255.0) >= 0.5
    return torch.from_numpy(m_bin.astype(np.float32)).view(1, h // 8, 8, w // 8, 8).permute(0, 2, 4, 1, 3).reshape(1, 64, h // 8, w // 8).contiguous()


def _image_ids(h: int, w: int):
    import torch
    lh, lw = h // 16, w // 16
    ids = torch.zeros(lh, lw, 3, dtype=torch.bfloat16)
    ids[..., 1], ids[..., 2] = torch.arange(lh, dtype=torch.bfloat16)[:, None], torch.arange(lw, dtype=torch.bfloat16)[None, :]
    return ids.reshape(1, lh * lw, 3)


def _load_pipe(model_root: Path, need_text: bool, need_vae: bool):
    import torch
    from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig
    fp8 = dict(offload_dtype=torch.float8_e4m3fn, offload_device="cuda", onload_dtype=torch.float8_e4m3fn, onload_device="cuda",
               preparing_dtype=torch.float8_e4m3fn, preparing_device="cuda", computation_dtype=torch.bfloat16, computation_device="cuda")
    cfgs = ([ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/text_encoder/model.safetensors")),
             ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="text_encoder_2/*.safetensors", **fp8)] if need_text else [])
    if need_vae:
        cfgs.append(ModelConfig(path=str(model_root / "black-forest-labs/FLUX.1-dev/ae.safetensors")))
    return FluxImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda", model_configs=cfgs,
                                             **({} if need_text else dict(tokenizer_1_config=None, tokenizer_2_config=None)))


def _enc_prompt(pipe, prompt: str):
    import torch
    from diffsynth.pipelines.flux_image import FluxImageUnit_PromptEmbedder
    emb = FluxImageUnit_PromptEmbedder()
    with torch.no_grad():
        po = emb.encode_prompt_using_clip(prompt, text_encoder=pipe.text_encoder_1, tokenizer=pipe.tokenizer_1, max_length=77, device="cuda")
        pe = emb.encode_prompt_using_t5(prompt, text_encoder=pipe.text_encoder_2, tokenizer=pipe.tokenizer_2, max_length=512, device="cuda")
    return pe.to("cpu", torch.bfloat16).contiguous(), po.to("cpu", torch.bfloat16).contiguous(), torch.zeros(pe.shape[0], pe.shape[1], 3, dtype=torch.bfloat16)


def _enc_vae(pipe, img: Image.Image):
    import torch
    with torch.no_grad():
        return pipe.vae_encoder(pipe.preprocess_image(img).to("cuda", torch.bfloat16), tiled=False).to("cpu", torch.bfloat16).contiguous()


def _save_pth(obj: Any, path: Path) -> None:
    import torch
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def _cache_complete(out_dir: Path, expected_n: int, m_sha: str, mode: str) -> bool:
    mp = out_dir / "cache_manifest.json"
    if not mp.is_file():
        return False
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return False
    alias = {"pa_prompt": "paint_anything_prompt", "pa_anchors": "paint_anything_anchors"}.get(mode, mode)
    base_sha = str(meta.get("source_manifest_sha256") or "").split(":limit=")[0]
    samples = meta.get("samples") or []
    return (meta.get("mode") in (mode, alias) and meta.get("status") == "completed"
            and (not m_sha or base_sha == m_sha)
            and len(samples) >= expected_n and all((out_dir / it["file"]).is_file() for it in samples[:expected_n]))


def _run_cache_worker(args) -> None:
    bootstrap_diffsynth(offline=True)
    import torch
    torch.set_num_threads(1 if args.mode == "shading" else min(2, os.cpu_count() or 2))
    from partedit.modules import build_masked_color_image, build_swatch_image, extract_spatial_shading_tokens, format_paint_anything_prompt, parse_hex_rgb, sample_anchor_pair
    paths = resource_paths(args.resources)
    os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    model_root, cfg, out_dir = configure_models(paths["root"]), load_base_config(), Path(args.output)
    ds_root = paths["datasets"] / cfg["dataset"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode != "shading" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.94, args.memory_budget_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    mode, prog_file, records = args.mode, out_dir / f".prog_{args.shard_index}.json", []
    step_log = 10 if (args.limit and args.limit <= 128) else 50

    if mode == "pa_anchors":
        indices, res = list(range(args.shard_index, int(args.anchor_pool_size), args.num_shards)), int(args.anchor_resolution)
        need_gpu = any(not (out_dir / f"{i:05d}.pth").is_file() for i in indices)
        pipe = _load_pipe(model_root, True, True) if need_gpu else None
        pmask, iids, guid = _pack_mask(Image.new("L", (res, res), 255), res, res).to(torch.bfloat16), _image_ids(res, res), torch.tensor([1.0], dtype=torch.bfloat16)
        for pos, idx in enumerate(indices, 1):
            rel, dest = f"{idx:05d}.pth", out_dir / f"{idx:05d}.pth"
            src_rgb, tgt_rgb = sample_anchor_pair(random.Random(args.seed * 1000003 + idx * 9176 + 31), args.anchor_min_rgb_dist)
            prompt = f"Recolor the part in the masked region to <color> #{tgt_rgb[0]:02X}{tgt_rgb[1]:02X}{tgt_rgb[2]:02X} </color>."
            if not dest.is_file():
                s_lat, t_lat = _enc_vae(pipe, Image.new("RGB", (res, res), src_rgb)), _enc_vae(pipe, Image.new("RGB", (res, res), tgt_rgb))
                if float((t_lat.float() - s_lat.float()).abs().mean()) <= 0.1:
                    raise RuntimeError(f"Anchor {idx} failed anti-shortcut check")
                pe, po, ti = _enc_prompt(pipe, prompt)
                sh = {"height": res, "width": res, "cfg_scale": 1, "embedded_guidance": 1, "t5_sequence_length": 512, "tiled": False,
                      "rand_device": "cpu", "use_gradient_checkpointing": True, "use_gradient_checkpointing_offload": False,
                      "input_latents": t_lat, "image_ids": iids, "guidance": guid, "fill_condition": torch.cat([s_lat, pmask], dim=1).contiguous(), "_is_paint_anything_anchor": True}
                _save_pth((sh, {"prompt": prompt, "prompt_emb": pe, "pooled_prompt_emb": po, "text_ids": ti}, {}), dest)
            records.append({"index": idx, "sample_id": f"anchor_{idx:05d}", "file": rel, "prompt": prompt, "sha256": sha256_file(dest)})
            if pos % step_log == 0 or pos == len(indices):
                atomic_write_json(prog_file, {"done": pos, "total": len(indices)})
        atomic_write_json(out_dir / f".shard_{args.shard_index}.json", {"samples": records})
        return

    rows = load_records(ds_root / "manifests/train.jsonl", ds_root, "train", args.limit)
    indices = list(range(args.shard_index, len(rows), args.num_shards))
    need_gpu = mode != "shading" and any(not (out_dir / f"{i:05d}.pth").is_file() for i in indices)
    pipe = _load_pipe(model_root, mode in ("base", "pa_prompt"), mode in ("base", "precolor", "swatch", "ctrl")) if need_gpu else None
    max_px = int(cfg["training"]["max_pixels"])
    for pos, idx in enumerate(indices, 1):
        row = rows[idx]; sid, rel, dest = row["sample_id"], f"{idx:05d}.pth", out_dir / f"{idx:05d}.pth"
        if not dest.is_file():
            if mode == "pa_prompt":
                wp = format_paint_anything_prompt(row["prompt"]); pe, po, ti = _enc_prompt(pipe, wp)
                _save_pth({"sample_id": sid, "orig_prompt": row["prompt"], "prompt": wp, "prompt_emb": pe, "pooled_prompt_emb": po, "text_ids": ti}, dest)
            else:
                with Image.open(resolve_under(ds_root, row["flux_fill_image"])) as im:
                    src = _resize_div16(im.convert("RGB"), max_px)
                w, h = src.size
                if mode == "base":
                    with Image.open(resolve_under(ds_root, row["image"])) as im:
                        tgt = _resize_div16(im.convert("RGB"), max_px)
                    with Image.open(resolve_under(ds_root, row["flux_fill_mask"])) as im:
                        pmask = _pack_mask(im, w, h)
                    s_lat, t_lat, (pe, po, ti) = _enc_vae(pipe, src), _enc_vae(pipe, tgt), _enc_prompt(pipe, row["prompt"])
                    sh = {"height": h, "width": w, "cfg_scale": 1, "embedded_guidance": 1, "t5_sequence_length": 512, "tiled": False,
                          "rand_device": "cpu", "use_gradient_checkpointing": True, "use_gradient_checkpointing_offload": False,
                          "input_latents": t_lat, "image_ids": _image_ids(h, w), "guidance": torch.tensor([1.0], dtype=torch.bfloat16),
                          "fill_condition": torch.cat([s_lat, pmask.to(torch.bfloat16)], dim=1).contiguous()}
                    _save_pth((sh, {"prompt": row["prompt"], "prompt_emb": pe, "pooled_prompt_emb": po, "text_ids": ti}, {}), dest)
                elif mode == "swatch":
                    _save_pth({"sample_id": sid, "prompt": row["prompt"], "height": h, "width": w, "swatch_latents": _enc_vae(pipe, build_swatch_image(row["prompt"], w, h, True))}, dest)
                else:
                    with Image.open(resolve_under(ds_root, row["flux_fill_mask"])) as im:
                        msk = im.convert("L")
                    if mode == "shading":
                        _save_pth({"sample_id": sid, "prompt": row["prompt"], "height": h, "width": w, "spatial_shading_tokens": extract_spatial_shading_tokens(src, msk, w, h)}, dest)
                    elif mode == "precolor":
                        msk = msk.resize((w, h), resample=Image.LANCZOS) if msk.size != (w, h) else msk
                        _save_pth({"sample_id": sid, "prompt": row["prompt"], "height": h, "width": w, "precolor_mode": "rgb_replace",
                                   "fill_source_latents": _enc_vae(pipe, precolor_image(src, msk, parse_hex_rgb(row["prompt"], True), "rgb_replace"))}, dest)
                    elif mode == "ctrl":
                        _save_pth({"sample_id": sid, "prompt": row["prompt"], "height": h, "width": w,
                                   "ctrl_color_latents": _enc_vae(pipe, build_masked_color_image(row["prompt"], msk, w, h, True))}, dest)
        records.append({"index": idx, "sample_id": sid, "file": rel, "prompt": row["prompt"], "sha256": sha256_file(dest)})
        if pos % step_log == 0 or pos == len(indices):
            atomic_write_json(prog_file, {"done": pos, "total": len(indices)})
    atomic_write_json(out_dir / f".shard_{args.shard_index}.json", {"samples": records})


def run_build_cache(mode: str, root: Path, *, num_shards: int, limit: Optional[int] = None, suite_dir: Optional[Path] = None, memory_budget_gib: float = 20.5) -> Path:
    cfg, paths = load_base_config(), resource_paths(root)
    ds_root, seed = paths["datasets"] / cfg["dataset"], int(cfg["training"]["seed"])
    pa_sz = min(4096, max(32, limit)) if (mode == "pa_anchors" and limit) else 4096
    out_dir = cache_path_for(CACHE_SUBDIRS[mode], paths["root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for tmpf in out_dir.glob(".*.tmp"):
        tmpf.unlink(missing_ok=True)
    if mode == "pa_anchors":
        expected_n, m_sha = pa_sz, f"anchors:{seed}:512:30.0"
    else:
        mp = ds_root / "manifests/train.jsonl"
        expected_n, m_sha = len(load_records(mp, ds_root, "train", limit)), sha256_file(mp)
    if _cache_complete(out_dir, expected_n, m_sha, mode):
        log(f"prepare | cache:{mode}", f"SKIP verified cache at {out_dir} (>= {expected_n} samples already saved)")
        return out_dir
    n_existing = sum(1 for i in range(expected_n) if (out_dir / f"{i:05d}.pth").is_file())
    n_workers = min(max(1, num_shards), max(1, expected_n))
    log(f"prepare | cache:{mode}", f"START building {expected_n} items ({n_existing} already on disk, {expected_n - n_existing} to compute) across {n_workers} shards -> {out_dir}")
    t0, last_print, procs = time.monotonic(), 0.0, []
    for i in range(n_workers):
        env = os.environ.copy()
        if mode != "shading":
            vis = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
            env["CUDA_VISIBLE_DEVICES"] = vis[i] if i < len(vis) else str(i)
        cmd = [sys.executable, "-m", "partedit.prepare", "--worker", "--cache", mode, "--resources", str(root),
               "--output", str(out_dir), "--num-shards", str(n_workers), "--shard-index", str(i),
               "--anchor-pool-size", str(pa_sz), "--memory-budget-gib", str(memory_budget_gib), "--seed", str(seed)] + (["--limit", str(limit)] if limit else [])
        lp = out_dir / f".build_shard{i}.log"; fh = lp.open("w", encoding="utf-8")
        procs.append((i, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), fh, lp))
    try:
        while any(p.poll() is None for _, p, _, _ in procs):
            time.sleep(2.0); now = time.monotonic()
            if now - last_print >= 15.0:
                done = sum(int(json.loads((out_dir / f".prog_{i}.json").read_text()).get("done", 0)) for i in range(n_workers) if (out_dir / f".prog_{i}.json").is_file())
                rate = done / max(0.1, now - t0); pct = 100.0 * done / max(1, expected_n)
                eta = fmt_eta((expected_n - done) / rate if rate > 0 else None)
                log(f"prepare | cache:{mode}", f"{done}/{expected_n} ({pct:.1f}%) | {rate:.1f} items/s | ETA {eta}" + (" (loading models...)" if done == 0 else ""))
                update_status(suite_dir, stage=f"cache:{mode}", progress_pct=round(pct, 1), eta=eta)
                last_print = now
    finally:
        for _, _, fh, _ in procs:
            fh.close()
    failed = [(i, p.returncode, lp) for i, p, _, lp in procs if p.returncode != 0]
    if failed:
        for i, rc, lp in failed:
            log(f"prepare | cache:{mode}", f"ERROR shard {i} exit={rc}:\n{lp.read_text(errors='replace')[-2000:]}")
        raise SystemExit(1)
    all_samples = []
    for i in range(n_workers):
        sp = out_dir / f".shard_{i}.json"
        all_samples.extend(json.loads(sp.read_text(encoding="utf-8"))["samples"])
        sp.unlink(missing_ok=True); (out_dir / f".prog_{i}.json").unlink(missing_ok=True)
    all_samples.sort(key=lambda x: int(x["index"]))
    dt = round(time.monotonic() - t0, 2)
    atomic_write_json(out_dir / "cache_manifest.json", {
        "schema_version": 1, "status": "completed", "mode": mode, "method": "sca_v1" if mode == "base" else mode,
        "validation": "vae_and_mask_verified", "dataset": cfg["dataset"], "split": "train",
        "source_manifest_sha256": m_sha, "seconds": dt, "num_shards": n_workers, "samples": all_samples,
    })
    log(f"prepare | cache:{mode}", f"DONE {len(all_samples)} items in {dt:.1f}s -> {out_dir}")
    update_status(suite_dir, stage=f"cache:{mode}", progress_pct=100.0, eta="0s")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true"); ap.add_argument("--real-bench", action="store_true"); ap.add_argument("--check", action="store_true"); ap.add_argument("--allow-subset", action="store_true")
    ap.add_argument("--cache", choices=["all"] + sorted(CACHE_SUBDIRS)); ap.add_argument("--worker", action="store_true")
    ap.add_argument("--resources", default=(os.environ.get("PART_EDIT_RESOURCES") or os.environ.get("PARTEDIT_ROOT") or "/resources"))
    ap.add_argument("--num-shards", type=int, default=int(os.environ.get("NGPU", "8")))
    ap.add_argument("--limit", type=int, default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)
    ap.add_argument("--suite-dir", default=None); ap.add_argument("--output", default=None)
    ap.add_argument("--shard-index", type=int, default=0); ap.add_argument("--anchor-pool-size", type=int, default=4096)
    ap.add_argument("--anchor-resolution", type=int, default=512); ap.add_argument("--anchor-min-rgb-dist", type=float, default=30.0)
    ap.add_argument("--memory-budget-gib", type=float, default=20.5); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.worker:
        _run_cache_worker(args); return
    root, sdir = Path(args.resources).resolve(), Path(args.suite_dir) if args.suite_dir else None
    if args.all: run_prepare_all(root, sdir)
    if args.real_bench: run_prepare_real_bench(root, sdir)
    if args.check: run_check(root, allow_subset=args.allow_subset)
    if args.cache:
        modes = list(CACHE_SUBDIRS) if args.cache == "all" else [args.cache]
        for m in modes:
            run_build_cache(m, root, num_shards=args.num_shards, limit=args.limit, suite_dir=sdir, memory_budget_gib=args.memory_budget_gib)


if __name__ == "__main__":
    main()
