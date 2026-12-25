"""Joint DiT + online BF16 T5/CLIP LoRA training (exp02_text_lora) with atomic resume and unified logging."""
from __future__ import annotations

import argparse, copy, gc, json, math, os, time, traceback
from collections import deque
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from partedit import configure_models, resource_paths
from partedit.config import cache_path_for, load_exp_config, resolve_under
from partedit.keep_source import apply as apply_keep_source
from partedit.log import atomic_write_json, fmt_eta, gpu_mem_str, log, query_nvml_stats, record_failure, set_log_file, update_status
from partedit.modules import export_text_bundle, install_checkpoint_policy, load_online_text
from partedit.train import _make_adamw, epoch_order, load_atomic_checkpoint, load_diffsynth_flux_train, prefetch_iter, recover_latest_dir, save_atomic_checkpoint


class TextTrainingModel(torch.nn.Module):
    def __init__(self, flux_train, model_root: Path, device, dit_rank: int, text_rank: int, targets: str, retained_blocks: int):
        super().__init__()
        apply_keep_source()
        spec = "black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors"
        self.dit_rank = int(dit_rank)
        self.flux = flux_train.FluxTrainingModule(
            model_id_with_origin_paths=spec, tokenizer_1_path=str(model_root / "black-forest-labs/FLUX.1-dev/tokenizer"),
            tokenizer_2_path=str(model_root / "black-forest-labs/FLUX.1-dev/tokenizer_2"), lora_base_model="dit",
            lora_target_modules=targets, lora_rank=self.dit_rank, use_gradient_checkpointing=True, fp8_models=spec, task="sft:train", device=device,
        )
        self.flux.pipe.flux_fill_keep_source = True
        install_checkpoint_policy(self.flux.pipe.dit, retained_blocks)
        self.text = load_online_text(model_root, rank=text_rank, device=device)

    def forward(self, cached):
        sh, po, _ = cached
        sh = {k: v for k, v in sh.items() if k not in ("prompt_emb", "pooled_prompt_emb", "text_ids")}
        po = {k: v for k, v in po.items() if k not in ("prompt_emb", "pooled_prompt_emb", "text_ids")}
        po.update(self.text(po["prompt"], sequence_length=int(sh.get("t5_sequence_length", 512))))
        sh.update(rand_device=self.flux.pipe.device, use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False)
        return self.flux({}, inputs=(sh, po, {}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp02_text_lora"); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--resources", default=(os.environ.get("PART_EDIT_RESOURCES") or os.environ.get("PARTEDIT_ROOT") or "/resources"))
    ap.add_argument("--suite", default=os.environ.get("SUITE", "main_5ep"))
    ap.add_argument("--limit", type=int, default=int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None)
    args = ap.parse_args()

    cfg = load_exp_config(args.exp)
    if args.epochs is not None: cfg["training"]["epochs"] = args.epochs
    limit, tcfg = (args.limit if args.limit is not None else cfg.get("limit")), cfg["training"]
    flux_train = load_diffsynth_flux_train()
    from accelerate.utils import set_seed

    world, rank, local_rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    paths = resource_paths(args.resources); os.environ["PART_EDIT_RESOURCES"] = str(paths["root"])
    model_root = configure_models(paths["root"])
    suite_dir = paths["outputs"] / args.suite
    exp_dir, stage = suite_dir / cfg["experiment"], f"{cfg['experiment']} | train"
    if rank == 0: set_log_file(exp_dir / "logs" / "train.log")

    try:
        if tcfg.get("memory_budget_gib"):
            torch.cuda.set_per_process_memory_fraction(min(0.94, float(tcfg["memory_budget_gib"]) * 1024**3 / torch.cuda.get_device_properties(device).total_memory), device)
        if world > 1: dist.init_process_group("nccl", timeout=timedelta(minutes=int(tcfg.get("ddp_timeout_minutes", 30))))
        set_seed(int(tcfg["seed"]) + rank)

        base_dir = cache_path_for(cfg["base_cache"], paths["root"])
        files = [resolve_under(base_dir, it["file"]) for it in json.loads((base_dir / "cache_manifest.json").read_text())["samples"]]
        if limit: files = files[:limit]
        if rank == 0: log(stage, f"Loading FP8 DiT + online BF16 T5/CLIP (world={world})...")
        model = TextTrainingModel(flux_train, model_root, device, int(tcfg["lora_rank"]), int(tcfg.get("text_lora_rank", 16)),
                                  str(tcfg["lora_target_modules"]), int(tcfg.get("uncheckpointed_single_blocks", 5)))
        model.train()
        grp = {"dit": [], "t5": [], "clip": []}
        for n, p in model.named_parameters():
            if p.requires_grad:
                k = "dit" if n.startswith("flux.pipe.dit.") else ("t5" if n.startswith("text.t5.") else "clip")
                grp[k].append(p)
        groups = [{"params": v, "lr": float(tcfg["learning_rate"] if k == "dit" else tcfg.get("text_learning_rate", 5e-5)), "name": k} for k, v in grp.items()]
        optimizer = _make_adamw(groups, float(tcfg["learning_rate"]), float(tcfg["weight_decay"]))
        wrapped = model
        if world > 1:
            model._ddp_params_and_buffers_to_ignore = [n for n, p in model.named_parameters() if not p.requires_grad] + [n for n, _ in model.named_buffers()]
            wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)

        epochs, seed, save_every = int(tcfg["epochs"]), int(tcfg["seed"]), int(tcfg.get("save_every_steps", 400))
        steps_per_epoch = math.ceil(len(files) / world)
        total_steps, ckpt_root, lora_dir = epochs * steps_per_epoch, exp_dir / "ckpt", exp_dir / "lora"
        start_ep = start_s = global_step = 0
        latest = recover_latest_dir(ckpt_root)
        if latest is not None:
            meta = load_atomic_checkpoint(latest, model, optimizer, rank)
            start_ep, start_s, global_step = int(meta["epoch"]), int(meta["step_in_epoch"]), int(meta["global_step"])
            if start_s >= steps_per_epoch: start_ep += 1; start_s = 0
            if rank == 0: log(stage, f"Resuming from {latest}: epoch {start_ep + 1}/{epochs} step {start_s}/{steps_per_epoch} (global {global_step}/{total_steps})")
        elif rank == 0:
            log(stage, f"START method=text_lora samples={len(files)} world={world} epochs={epochs} steps/ep={steps_per_epoch} trainable={sum(p.numel() for g in groups for p in g['params']):,} unckpt={tcfg.get('uncheckpointed_single_blocks', 5)}")

        _gather = lambda obj, out_l: dist.gather_object(obj, out_l, dst=0)
        _barrier = lambda: dist.barrier() if world > 1 else None
        loss_win, step_win, peak_nvml, t_run = deque(maxlen=50), deque(maxlen=20), 0.0, time.monotonic()

        for ep in range(start_ep, epochs):
            order, ep_t0, ep_losses = epoch_order(len(files), world, ep, seed), time.monotonic(), []
            s0 = start_s if ep == start_ep else 0
            grad_accum = max(1, int(tcfg.get("gradient_accumulation_steps", 1)))
            optimizer.zero_grad(set_to_none=True)
            for s, cached in prefetch_iter(range(s0, steps_per_epoch), lambda s_i: torch.load(files[order[s_i * world + rank]], map_location="cpu", weights_only=False)):
                st0 = time.monotonic()
                do_sync = ((s + 1) % grad_accum == 0) or ((s + 1) == steps_per_epoch)
                sync_ctx = contextlib.nullcontext() if (world <= 1 or do_sync) else wrapped.no_sync()
                with sync_ctx:
                    loss = wrapped(copy.deepcopy(cached))
                    if not torch.isfinite(loss): raise RuntimeError(f"Non-finite loss at ep={ep} s={s}: {loss}")
                    (loss / grad_accum).backward()
                if do_sync:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                lv = float(loss.detach()); global_step += 1; ep_losses.append(lv); loss_win.append(lv); step_win.append(time.monotonic() - st0)
                if rank == 0 and (s == s0 or (s + 1) % 10 == 0 or (s + 1) == steps_per_epoch):
                    avg_l, sec_s, pct = sum(loss_win) / len(loss_win), sum(step_win) / len(step_win), 100.0 * global_step / max(1, total_steps)
                    eta = fmt_eta((total_steps - global_step) * sec_s)
                    st = query_nvml_stats(local_rank)
                    nv = st[0] if st[0] is not None else st[1]
                    if nv is not None: peak_nvml = max(peak_nvml, nv)
                    log(stage, f"epoch {ep + 1}/{epochs} step {s + 1}/{steps_per_epoch} (global {global_step}/{total_steps}, {pct:.1f}%) loss={lv:.4f} avg={avg_l:.4f} | {sec_s:.2f} s/step | ETA exp {eta} | {gpu_mem_str(local_rank, st)}")
                    update_status(suite_dir, experiment=cfg["experiment"], stage="train", epoch=f"{ep + 1}/{epochs}", step=f"{global_step}/{total_steps}", progress_pct=round(pct, 1), loss=round(avg_l, 4), eta=eta, gpu_util_pct=st[3])
                if save_every > 0 and (s + 1) % save_every == 0 and (s + 1) < steps_per_epoch:
                    ts = time.monotonic()
                    p_ck = save_atomic_checkpoint(ckpt_root, model, optimizer, epoch=ep, step_in_epoch=s + 1, global_step=global_step, rank=rank, world=world, dist_gather_fn=_gather, barrier_fn=_barrier)
                    if rank == 0: log(stage, f"Saved rolling checkpoint {p_ck} in {time.monotonic() - ts:.1f}s")
            ts = time.monotonic()
            save_atomic_checkpoint(ckpt_root, model, optimizer, epoch=ep, step_in_epoch=steps_per_epoch, global_step=global_step, rank=rank, world=world, dist_gather_fn=_gather, barrier_fn=_barrier)
            if rank == 0:
                export_text_bundle(model, lora_dir / f"epoch-{ep}", flux_train.convert_lora_format)
                log(stage, f"EPOCH {ep + 1}/{epochs} DONE | avg_loss={sum(ep_losses)/max(1,len(ep_losses)):.4f} | time={fmt_eta(time.monotonic() - ep_t0)} | saved epoch-{ep} ({time.monotonic() - ts:.1f}s)")
            _barrier(); gc.collect()

        if rank == 0:
            export_text_bundle(model, lora_dir / "final", flux_train.convert_lora_format)
            perf = {"experiment": cfg["experiment"], "method": "text_lora", "epochs": epochs, "global_step": global_step, "world_size": world,
                    "wall_sec": round(time.monotonic() - t_run, 1), "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3), "peak_nvml_gib": round(peak_nvml, 3)}
            atomic_write_json(exp_dir / "train_perf.json", perf)
            log(stage, f"DONE {lora_dir / 'final'} | {perf}")
        _barrier()
        if world > 1: dist.destroy_process_group()
    except Exception:
        tb = traceback.format_exc()
        log(stage, f"FAILED on rank={rank} (local_rank={local_rank}):\n{tb}", log_file=exp_dir / "logs" / f"train_error_rank{rank}.log")
        record_failure(exp_dir, f"train_rank{rank}", tb)
        raise


if __name__ == "__main__":
    main()
