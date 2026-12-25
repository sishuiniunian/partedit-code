"""Unified multi-GPU training loop for all 7 DiT-based Part_Edit methods on DiffSynth-Studio."""
from __future__ import annotations

import argparse, gc, importlib.util, json, math, os, queue, random, shutil, threading, time, traceback
from collections import deque
from datetime import timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from partedit import FRAMEWORK, bootstrap_diffsynth, configure_models, resource_paths
from partedit.config import cache_path_for, load_exp_config, resolve_under
from partedit.log import atomic_write_json, fmt_eta, gpu_mem_str, log, query_nvml_stats, record_failure, set_log_file, update_status
from partedit.methods import get_method
from partedit.modules import EXTRA_KEY_PREFIXES, install_checkpoint_policy


def load_diffsynth_flux_train():
    bootstrap_diffsynth(offline=True)
    spec = importlib.util.spec_from_file_location("_diffsynth_flux_train", str(FRAMEWORK / "examples/flux/model_training/train.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _cpu_tree(val: Any) -> Any:
    if isinstance(val, torch.Tensor): return val.detach().cpu().clone()
    if isinstance(val, dict): return {k: _cpu_tree(v) for k, v in val.items()}
    if isinstance(val, list): return [_cpu_tree(v) for v in val]
    if isinstance(val, tuple): return tuple(_cpu_tree(v) for v in val)
    return val


def _local_rng() -> dict[str, Any]:
    out = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available(): out["cuda"] = torch.cuda.get_rng_state()
    return out


def _restore_rng(rng: dict[str, Any]) -> None:
    random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
    if "cuda" in rng and torch.cuda.is_available(): torch.cuda.set_rng_state(rng["cuda"])


def epoch_order(count: int, world: int, epoch: int, seed: int) -> list[int]:
    steps = math.ceil(count / world)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    return (order * math.ceil(steps * world / count))[: steps * world]


def recover_latest_dir(ckpt_root: Path) -> Optional[Path]:
    latest, backup = ckpt_root / "latest", ckpt_root / ".latest_old"
    if not latest.is_dir() and backup.is_dir():
        backup.rename(latest)
    return latest if (latest / "meta.json").is_file() and (latest / "train_state.pt").is_file() else None


def save_atomic_checkpoint(ckpt_root: Path, model, optimizer, *, epoch: int, step_in_epoch: int, global_step: int,
                           rank: int, world: int, dist_gather_fn, barrier_fn) -> Path:
    rngs = [None] * world if rank == 0 else None
    if world > 1: dist_gather_fn(_local_rng(), rngs)
    else: rngs = [_local_rng()]
    latest = ckpt_root / "latest"
    if rank == 0:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_root / f".tmp_{global_step}_{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        trainable = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"trainable": trainable, "optimizer": _cpu_tree(optimizer.state_dict()), "rng_by_rank": rngs}, tmp / "train_state.pt")
        atomic_write_json(tmp / "meta.json", {"epoch": epoch, "step_in_epoch": step_in_epoch, "global_step": global_step,
                                              "world_size": world, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        backup = ckpt_root / ".latest_old"
        shutil.rmtree(backup, ignore_errors=True)
        if latest.exists(): latest.rename(backup)
        tmp.rename(latest)
        shutil.rmtree(backup, ignore_errors=True)
    barrier_fn()
    return latest


def load_atomic_checkpoint(latest: Path, model, optimizer, rank: int) -> dict[str, Any]:
    meta = json.loads((latest / "meta.json").read_text(encoding="utf-8"))
    state = torch.load(latest / "train_state.pt", map_location="cpu", weights_only=False)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if params.keys() != state["trainable"].keys():
        raise ValueError(f"Resume trainable key mismatch: {len(params)} vs {len(state['trainable'])}")
    with torch.no_grad():
        for n, p in params.items(): p.copy_(state["trainable"][n].to(device=p.device, dtype=p.dtype))
    optimizer.load_state_dict(state["optimizer"])
    rng_list = state.get("rng_by_rank") or []
    if rank < len(rng_list): _restore_rng(rng_list[rank])
    return meta


def export_lora_safetensors(model, out_path: Path, convert_lora_fn) -> None:
    from safetensors.torch import save_file
    raw = {n.removeprefix("pipe.dit."): p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    extra = {k: v for k, v in raw.items() if k.startswith(EXTRA_KEY_PREFIXES)}
    lora = {k: v for k, v in raw.items() if not k.startswith(EXTRA_KEY_PREFIXES)}
    out = convert_lora_fn(lora) if lora else {}; out.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    save_file(out, str(tmp)); os.replace(tmp, out_path)


def _load_sample(base_files: list[Path], base_dir: Path, sidecar_dir: Optional[Path], method, idx: int,
                 *, anchor_files: Optional[list[Path]], is_anchor: bool, anchor_rng: Optional[random.Random],
                 device, gc_offload: bool = False):
    if is_anchor and anchor_files:
        sh, po, ne = torch.load(anchor_files[anchor_rng.randrange(len(anchor_files))], map_location="cpu", weights_only=False)
        sh, po = dict(sh), dict(po); sh["_is_paint_anything_anchor"] = True
    else:
        p = base_files[idx]
        sh, po, ne = torch.load(p, map_location="cpu", weights_only=False)
        sh, po = dict(sh), dict(po)
        if sidecar_dir is not None:
            rel = os.path.relpath(p, base_dir)
            method.apply_sidecar(sh, po, torch.load(sidecar_dir / rel, map_location="cpu", weights_only=False), rel)
        if method.name == "paint_anything": sh["_is_paint_anything_anchor"] = False
    sh.update(use_gradient_checkpointing=True, use_gradient_checkpointing_offload=gc_offload, rand_device=device)
    return sh, po, ne


def prefetch_iter(items, loader_fn, maxsize: int = 4):
    """Single background thread prefetching CPU .pth samples (zero fork/IPC deadlock)."""
    q: queue.Queue = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    def _worker():
        try:
            for item in items:
                if stop.is_set(): break
                q.put(("ok", item, loader_fn(item)))
        except Exception as exc:
            q.put(("err", None, exc))
        finally:
            q.put(("end", None, None))
    t = threading.Thread(target=_worker, daemon=True); t.start()
    try:
        while True:
            tag, item, val = q.get()
            if tag == "end": break
            if tag == "err": raise val
            yield item, val
    finally:
        stop.set()
        while not q.empty():
            try: q.get_nowait()
            except queue.Empty: break


def _make_adamw(params, lr: float, weight_decay: float):
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resources", default=(os.environ.get("PART_EDIT_RESOURCES") or os.environ.get("PARTEDIT_ROOT") or "/resources"))
    ap.add_argument("--suite", default=os.environ.get("SUITE", "main_5ep"))
    ap.add_argument("--limit", type=int, default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)
    args = ap.parse_args()

    cfg = load_exp_config(args.exp)
    if args.epochs is not None: cfg["training"]["epochs"] = args.epochs
    limit, tcfg, method = (args.limit if args.limit is not None else cfg.get("limit")), cfg["training"], get_method(cfg["method"])
    if method.uses_text_trainer: raise ValueError(f"Use partedit.train_text for {args.exp}")

    flux_train = load_diffsynth_flux_train()
    import accelerate, torch.distributed as dist

    paths = resource_paths(args.resources)
    os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    configure_models(paths["root"])
    suite_dir = paths["outputs"] / args.suite
    exp_dir, stage = suite_dir / cfg["experiment"], f"{cfg['experiment']} | train"

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=int(tcfg["gradient_accumulation_steps"]), mixed_precision="bf16",
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=method.find_unused_parameters),
                         accelerate.InitProcessGroupKwargs(timeout=timedelta(minutes=int(tcfg.get("ddp_timeout_minutes", 30))))],
    )
    rank, world, local_rank = accelerator.process_index, accelerator.num_processes, accelerator.local_process_index
    if accelerator.is_main_process: set_log_file(exp_dir / "logs" / "train.log")

    try:
        accelerate.utils.set_seed(int(tcfg["seed"]) + rank)
        if torch.cuda.is_available() and tcfg.get("memory_budget_gib"):
            tot = torch.cuda.get_device_properties(accelerator.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(0.94, float(tcfg["memory_budget_gib"]) * 1024**3 / tot), device=accelerator.device)

        base_dir = cache_path_for(cfg["base_cache"], paths["root"])
        base_files = [resolve_under(base_dir, it["file"]) for it in json.loads((base_dir / "cache_manifest.json").read_text())["samples"]]
        if limit: base_files = base_files[:limit]
        sidecar_dir = cache_path_for(cfg["sidecar_cache"], paths["root"]) if cfg.get("sidecar_cache") else None
        anchor_files = sorted(cache_path_for(cfg["anchor_pool_cache"], paths["root"]).glob("*.pth")) if cfg.get("anchor_pool_cache") else None
        if anchor_files and limit: anchor_files = anchor_files[: min(4096, max(32, limit))]

        spec, mdir = "black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors", paths["models"]
        if accelerator.is_main_process: log(stage, f"Loading FP8 DiT & attaching method={method.name} (world={world})...")
        gc_offload = bool(tcfg.get("gradient_checkpointing_offload", False))
        model = flux_train.FluxTrainingModule(
            model_id_with_origin_paths=spec, tokenizer_1_path=str(mdir / "black-forest-labs/FLUX.1-dev/tokenizer"),
            tokenizer_2_path=str(mdir / "black-forest-labs/FLUX.1-dev/tokenizer_2"), lora_base_model="dit",
            lora_target_modules=str(tcfg["lora_target_modules"]), lora_rank=int(tcfg["lora_rank"]),
            use_gradient_checkpointing=True, use_gradient_checkpointing_offload=gc_offload,
            fp8_models=spec, task="sft:train", device=accelerator.device,
        )
        install_checkpoint_policy(model.pipe.dit, int(tcfg.get("uncheckpointed_single_blocks", 0)))
        method.attach(model.pipe, cfg, train=True); method.attach_loss(model, cfg)
        model._ddp_params_and_buffers_to_ignore = [n for n, p in model.named_parameters() if not p.requires_grad] + [n for n, _ in model.named_buffers()]

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = _make_adamw(trainable_params, float(tcfg["learning_rate"]), float(tcfg["weight_decay"]))
        model, optimizer = accelerator.prepare(model, optimizer)
        unwrapped = accelerator.unwrap_model(model)

        epochs, seed, save_every = int(tcfg["epochs"]), int(tcfg["seed"]), int(tcfg.get("save_every_steps", 400))
        steps_per_epoch = math.ceil(len(base_files) / world)
        total_steps, ckpt_root, lora_dir = epochs * steps_per_epoch, exp_dir / "ckpt", exp_dir / "lora"
        start_ep = start_s = global_step = 0
        latest = recover_latest_dir(ckpt_root)
        if latest is not None:
            meta = load_atomic_checkpoint(latest, unwrapped, optimizer, rank)
            start_ep, start_s, global_step = int(meta["epoch"]), int(meta["step_in_epoch"]), int(meta["global_step"])
            if start_s >= steps_per_epoch: start_ep += 1; start_s = 0
            if accelerator.is_main_process:
                log(stage, f"Resuming from {latest}: epoch {start_ep + 1}/{epochs} step {start_s}/{steps_per_epoch} (global {global_step}/{total_steps})")
        elif accelerator.is_main_process:
            log(stage, f"START method={method.name} samples={len(base_files)} world={world} epochs={epochs} steps/ep={steps_per_epoch} trainable={sum(p.numel() for p in trainable_params):,} unckpt={tcfg.get('uncheckpointed_single_blocks', 0)}")

        pa_prob = float(cfg.get("paint_anything", {}).get("anchor_prob", 0.15)) if method.name == "paint_anything" else 0.0
        loss_win, step_win, peak_nvml, t_run = deque(maxlen=50), deque(maxlen=20), 0.0, time.monotonic()
        _gather = lambda obj, out_l: dist.gather_object(obj, out_l, dst=0)

        for ep in range(start_ep, epochs):
            order, ep_t0, ep_losses = epoch_order(len(base_files), world, ep, seed), time.monotonic(), []
            s0 = start_s if ep == start_ep else 0
            ep_steps = [(s, global_step + (s - s0)) for s in range(s0, steps_per_epoch)]
            def _fetch(item):
                s_i, g_i = item
                is_anc = (pa_prob > 0.0) and (random.Random(seed * 1000003 + ep * 99991 + s_i * 9176 + 17).random() < pa_prob)
                anc_rng = random.Random(seed * 7919 + g_i * 104729 + rank * 3571) if is_anc else None
                return _load_sample(base_files, base_dir, sidecar_dir, method, order[s_i * world + rank],
                                    anchor_files=anchor_files, is_anchor=is_anc, anchor_rng=anc_rng,
                                    device=accelerator.device, gc_offload=gc_offload)
            for (s, _), inputs in prefetch_iter(ep_steps, _fetch, maxsize=4):
                st0 = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                with accelerator.accumulate(model):
                    loss = model({}, inputs=inputs)
                    if not torch.isfinite(loss): raise RuntimeError(f"Non-finite loss at ep={ep} s={s}: {loss}")
                    accelerator.backward(loss); optimizer.step()
                lv = float(loss.detach()); global_step += 1; ep_losses.append(lv); loss_win.append(lv); step_win.append(time.monotonic() - st0)
                if accelerator.is_main_process and (s == s0 or (s + 1) % 10 == 0 or (s + 1) == steps_per_epoch):
                    avg_l, sec_s, pct = sum(loss_win) / len(loss_win), sum(step_win) / len(step_win), 100.0 * global_step / max(1, total_steps)
                    eta = fmt_eta((total_steps - global_step) * sec_s)
                    st = query_nvml_stats(local_rank)
                    nv = st[0] if st[0] is not None else st[1]
                    if nv is not None: peak_nvml = max(peak_nvml, nv)
                    log(stage, f"epoch {ep + 1}/{epochs} step {s + 1}/{steps_per_epoch} (global {global_step}/{total_steps}, {pct:.1f}%) loss={lv:.4f} avg={avg_l:.4f} | {sec_s:.2f} s/step | ETA exp {eta} | {gpu_mem_str(local_rank, st)}")
                    update_status(suite_dir, experiment=cfg["experiment"], stage="train", epoch=f"{ep + 1}/{epochs}", step=f"{global_step}/{total_steps}", progress_pct=round(pct, 1), loss=round(avg_l, 4), eta=eta, gpu_util_pct=st[3])
                if save_every > 0 and (s + 1) % save_every == 0 and (s + 1) < steps_per_epoch:
                    ts = time.monotonic()
                    p_ck = save_atomic_checkpoint(ckpt_root, unwrapped, optimizer, epoch=ep, step_in_epoch=s + 1, global_step=global_step, rank=rank, world=world, dist_gather_fn=_gather, barrier_fn=accelerator.wait_for_everyone)
                    if accelerator.is_main_process: log(stage, f"Saved rolling checkpoint {p_ck} in {time.monotonic() - ts:.1f}s")
            ts = time.monotonic()
            save_atomic_checkpoint(ckpt_root, unwrapped, optimizer, epoch=ep, step_in_epoch=steps_per_epoch, global_step=global_step, rank=rank, world=world, dist_gather_fn=_gather, barrier_fn=accelerator.wait_for_everyone)
            if accelerator.is_main_process:
                ep_lora = lora_dir / f"epoch-{ep}.safetensors"
                export_lora_safetensors(unwrapped, ep_lora, flux_train.convert_lora_format)
                log(stage, f"EPOCH {ep + 1}/{epochs} DONE | avg_loss={sum(ep_losses)/max(1,len(ep_losses)):.4f} | time={fmt_eta(time.monotonic() - ep_t0)} | saved {ep_lora.name} ({time.monotonic() - ts:.1f}s)")
            accelerator.wait_for_everyone(); gc.collect()

        if accelerator.is_main_process:
            final_lora = lora_dir / "final.safetensors"
            export_lora_safetensors(unwrapped, final_lora, flux_train.convert_lora_format)
            perf = {"experiment": cfg["experiment"], "method": method.name, "epochs": epochs, "global_step": global_step, "world_size": world,
                    "wall_sec": round(time.monotonic() - t_run, 1),
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0.0,
                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3) if torch.cuda.is_available() else 0.0,
                    "peak_nvml_gib": round(peak_nvml, 3)}
            atomic_write_json(exp_dir / "train_perf.json", perf)
            log(stage, f"DONE {final_lora} | {perf}")
        accelerator.wait_for_everyone()
    except Exception:
        tb = traceback.format_exc()
        log(stage, f"FAILED on rank={rank} (local_rank={local_rank}):\n{tb}", log_file=exp_dir / "logs" / f"train_error_rank{rank}.log")
        record_failure(exp_dir, f"train_rank{rank}", tb)
        raise


if __name__ == "__main__":
    main()
