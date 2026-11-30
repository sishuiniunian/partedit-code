"""FLUX.1-Fill 掩码改色推理脚本（复用 DiffSynth 框架，可选 LoRA + keep_source）。

对一份 jsonl 元数据逐条推理，保存预测图与 manifest。

jsonl 每行字段：
    image           目标/GT 图（edit_image.png）
    flux_fill_image 源图（image.png）
    flux_fill_mask  涂抹 mask（mask.png）
    prompt          改色指令（含目标 hex 色）

用法示例：
    # 带 LoRA + keep_source（与训练一致）
    python infer.py --jsonl test.jsonl --base /path/3Ddata \
        --out out/lora --lora output/lora/epoch-0.safetensors --keep_source

    # 不带 LoRA（基线，同样 keep_source，公平对比）
    python infer.py --jsonl test.jsonl --base /path/3Ddata \
        --out out/baseline --keep_source
"""
import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.bootstrap import configure, configure_models
from common.progress import ProgressTracker
configure()


import torch
from PIL import Image
from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig

# 复用训练时的 keep_source 补丁（不挖空 mask，保留完整原图）及三大解耦模块
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import patch_keep_source  # noqa: E402
import patch_part_edit_modules  # noqa: E402

# fp8 存储 + bf16 计算（与训练一致，DiT 从 24GB 压到 12GB，可塞进半张卡）
FP8 = {
    "offload_dtype": torch.float8_e4m3fn,
    "offload_device": "cuda",
    "onload_dtype": torch.float8_e4m3fn,
    "onload_device": "cuda",
    "preparing_dtype": torch.float8_e4m3fn,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}
FP8_CPU_OFFLOAD = {**FP8, "offload_device": "cpu"}


def stable_shading_seed(base_seed: int, sample_key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{sample_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def load_pipe(
    lora_path=None,
    keep_source=False,
    cpu_offload=False,
    use_color_cond=False,
    use_implicit_color_token=False,
    use_spatial_color_cond=False,
    use_spatial_color_v2=False,
    use_shading_cond=False,
    use_swatch_cond=False,
    use_color_controlnet=False,
    sca_shading_mode="normal",
    sca_shading_seed=0,
):
    configure_models()
    fp8_cfg = FP8_CPU_OFFLOAD if cpu_offload else FP8
    model_configs = [
        ModelConfig(model_id="black-forest-labs/FLUX.1-Fill-dev",
                    origin_file_pattern="flux1-fill-dev.safetensors", **fp8_cfg),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev",
                    origin_file_pattern="text_encoder/model.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev",
                    origin_file_pattern="text_encoder_2/*.safetensors", **fp8_cfg),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev",
                    origin_file_pattern="ae.safetensors"),
    ]
    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda", model_configs=model_configs,
    )
    print(f"[vram] fp8 cpu_offload={cpu_offload}", flush=True)
    if keep_source:
        patch_keep_source.apply()
        pipe.flux_fill_keep_source = True
        print("[keep_source] enabled", flush=True)

    # 自动检测 checkpoint 中是否包含颜色色卡 / 隐式 Token / SCA / 光影 / 色卡通道 / ControlNet 模块
    ckpt_info = {
        "has_color_cond": False,
        "has_implicit_color_token": False,
        "has_spatial_color_cond": False,
        "has_spatial_color_v2": False,
        "has_shading_cond": False,
        "has_swatch_cond": False,
        "has_color_controlnet": False,
        "color_num_tokens": 4,
        "color_num_freqs": 10,
        "implicit_color_num_tokens": 4,
        "implicit_color_hidden_dim": 256,
        "controlnet_num_blocks": 2,
    }
    if lora_path:
        ckpt_info = patch_part_edit_modules.inspect_checkpoint_modules(lora_path)
    enable_color = bool(use_color_cond or ckpt_info["has_color_cond"])
    enable_implicit = bool(use_implicit_color_token or ckpt_info.get("has_implicit_color_token", False))
    enable_spatial_color = bool(use_spatial_color_cond or ckpt_info.get("has_spatial_color_cond", False))
    enable_spatial_color_v2 = bool(use_spatial_color_v2 or ckpt_info.get("has_spatial_color_v2", False))
    enable_shading = bool(use_shading_cond or ckpt_info["has_shading_cond"])
    enable_swatch = bool(use_swatch_cond or ckpt_info.get("has_swatch_cond", False))
    enable_controlnet = bool(use_color_controlnet or ckpt_info.get("has_color_controlnet", False))

    any_extra = (
        enable_color or enable_implicit or enable_spatial_color or enable_spatial_color_v2
        or enable_shading or enable_swatch or enable_controlnet
    )
    if any_extra:
        patch_part_edit_modules.attach_modules_to_pipe(
            pipe,
            use_color_cond=enable_color,
            use_implicit_color_token=enable_implicit,
            use_spatial_color_cond=enable_spatial_color,
            use_spatial_color_v2=enable_spatial_color_v2,
            use_shading_cond=enable_shading,
            use_swatch_cond=enable_swatch,
            use_color_controlnet=enable_controlnet,
            use_boundary_loss=False,
            color_num_tokens=ckpt_info["color_num_tokens"],
            color_num_freqs=ckpt_info["color_num_freqs"],
            implicit_color_num_tokens=ckpt_info.get("implicit_color_num_tokens", 4),
            implicit_color_hidden_dim=ckpt_info.get("implicit_color_hidden_dim", 256),
            controlnet_num_blocks=ckpt_info.get("controlnet_num_blocks", 2),
            add_preprocess_units=True,
            trainable=False,
            strict_spatial_hex=False,
        )
        pipe.sca_shading_mode = sca_shading_mode
        pipe.sca_shading_shuffle_seed = sca_shading_seed
        print(
            f"[part_edit] attached modules: color={enable_color}, implicit_token={enable_implicit}, "
            f"spatial_color={enable_spatial_color}, spatial_color_v2={enable_spatial_color_v2} "
            f"(shading_mode={sca_shading_mode}), shading={enable_shading}, swatch={enable_swatch}, "
            f"controlnet={enable_controlnet}",
            flush=True,
        )

    if lora_path:
        if any_extra:
            res = patch_part_edit_modules.load_part_edit_checkpoint(pipe, lora_path, alpha=1.0)
            print(
                f"[lora+part_edit] loaded {lora_path} "
                f"(lora_keys={res['lora_keys']}, extra_keys={len(res['extra_keys'])})",
                flush=True,
            )
        else:
            pipe.load_lora(pipe.dit, lora_path, alpha=1)
            print(f"[lora] loaded {lora_path}", flush=True)
    return pipe


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_id(row):
    # 从 flux_fill_image 的 basename 取前缀 id（如 08348_image.png -> 08348）
    if row.get("sample_id") is not None:
        return row["sample_id"]
    name = Path(row["flux_fill_image"]).name
    return name.replace("_image.png", "").replace(".png", "")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--base", required=True, help="数据集根目录（jsonl 内路径相对于此）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--lora", default=None, help="可选 LoRA 权重路径")
    ap.add_argument("--keep_source", action="store_true")
    ap.add_argument("--use_color_cond", action="store_true", help="显式启用颜色色卡模块（默认随 checkpoint 自动检测）")
    ap.add_argument("--use_implicit_color_token", action="store_true", help="显式启用 Exp 4 隐式 Color Token 模块")
    ap.add_argument("--use_spatial_color_cond", action="store_true", help="显式启用 SCA V1 空间颜色模块（默认随 checkpoint 自动检测）")
    ap.add_argument("--use_spatial_color_v2", action="store_true", help="显式启用 SCA-V2 光影感知空间颜色模块（默认随 checkpoint 自动检测）")
    ap.add_argument("--sca_shading_mode", default="normal", choices=["normal", "zero", "shuffle"],
                    help="SCA-V2 光影条件模式（normal=正常 / zero=置零 / shuffle=粗Mask内随机打乱）")
    ap.add_argument("--sca_shading_seed", type=int, default=0, help="SCA-V2 shuffle 消融基准随机种子")
    ap.add_argument("--use_shading_cond", action="store_true", help="显式启用黑白光影素描模块（默认随 checkpoint 自动检测）")
    ap.add_argument("--use_swatch_cond", action="store_true", help="显式启用 Exp 6 纯色参考图 VAE 通道模块")
    ap.add_argument("--use_color_controlnet", action="store_true", help="显式启用 Exp 5 轻量并行 Color ControlNet 模块")
    ap.add_argument("--paint_anything_prompt", action="store_true", help="将推理提示词中的 #HEX 包裹为 <color> #HEX </color>（Exp 3）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（调试用）")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu_offload", action="store_true",
                    help="Offload inactive FP8 DiT/T5 modules to CPU RAM between stages to cut peak VRAM to ~15GB")
    ap.add_argument('--memory-budget-gib',type=float)
    ap.add_argument('--precolor-mode',choices=['rgb_replace','lab_ab'])
    ap.add_argument('--num-shards',type=int,default=1,help='Total parallel GPU shards')
    ap.add_argument('--shard-index',type=int,default=0,help='Zero-based shard index')
    args = ap.parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f'Invalid shard settings: {args.shard_index}/{args.num_shards}')
    if args.precolor_mode and args.lora:
        info=patch_part_edit_modules.inspect_checkpoint_modules(args.lora)
        if any(info.get(k,False) for k in (
            'has_color_cond','has_implicit_color_token','has_spatial_color_cond',
            'has_spatial_color_v2','has_shading_cond','has_swatch_cond','has_color_controlnet'
        )):
            raise ValueError('Pixel baseline checkpoint must not contain added color/shading/swatch/controlnet adapters')
    if args.memory_budget_gib is not None:
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.94, args.memory_budget_gib*1024**3/total))

    out = Path(args.out)
    preds_dir = out / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.jsonl)
    if args.limit:
        rows = rows[: args.limit]
    if args.num_shards > 1:
        rows = rows[args.shard_index::args.num_shards]
    if not rows:
        print(f"[shard {args.shard_index}/{args.num_shards}] no rows assigned, skipping", flush=True)
        return

    pipe = load_pipe(
        args.lora,
        args.keep_source,
        cpu_offload=args.cpu_offload,
        use_color_cond=args.use_color_cond,
        use_implicit_color_token=args.use_implicit_color_token,
        use_spatial_color_cond=args.use_spatial_color_cond,
        use_spatial_color_v2=args.use_spatial_color_v2,
        use_shading_cond=args.use_shading_cond,
        use_swatch_cond=args.use_swatch_cond,
        use_color_controlnet=args.use_color_controlnet,
        sca_shading_mode=args.sca_shading_mode,
        sca_shading_seed=args.sca_shading_seed,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    suffix = f".shard{args.shard_index}" if args.num_shards > 1 else ""
    manifest_path = out / f"manifest{suffix}.jsonl"
    fail_path = out / f"failures{suffix}.jsonl"
    progress_path = out / f"progress{suffix}.json"
    done = {}
    if manifest_path.exists():                      # 断点续跑：读取已完成记录
        for line in open(manifest_path):
            line = line.strip()
            if line:
                rec = json.loads(line)
                done[rec["sample_id"]] = rec

    n_new = n_fail = 0
    t0 = time.time()
    progress = ProgressTracker(
        total_units=len(rows),
        stage_name=f"infer{suffix}",
        progress_file=progress_path,
        completed_offset=sum(1 for row in rows if sample_id(row) in done and (preds_dir / f"{sample_id(row)}.png").exists()),
        extra={"shard_index": args.shard_index, "num_shards": args.num_shards},
    )
    with open(manifest_path, "a") as mf, open(fail_path, "a") as ff:
        for i, row in enumerate(rows):
            sid = sample_id(row)
            pred_path = preds_dir / f"{sid}.png"
            if sid in done and pred_path.exists():
                continue
            t1 = time.time()
            try:
                if not pred_path.exists():
                    flux_fill_image = Image.open(Path(args.base) / row["flux_fill_image"]).convert("RGB")
                    flux_fill_mask = Image.open(Path(args.base) / row["flux_fill_mask"]).convert("L")
                    if args.precolor_mode:
                        from common.precolor import precolor
                        import re
                        color=re.search(r'#[0-9A-Fa-f]{6}',row['prompt']).group()
                        rgb=[int(color[j:j+2],16) for j in (1,3,5)]
                        flux_fill_image=precolor(flux_fill_image,flux_fill_mask,rgb,args.precolor_mode)
                    w, h = flux_fill_image.size
                    pipe.sca_shading_shuffle_seed = stable_shading_seed(args.sca_shading_seed, sid)
                    prompt_text = row["prompt"]
                    if args.paint_anything_prompt:
                        import baseline_modules as _bm
                        prompt_text = _bm.format_paint_anything_prompt(prompt_text)
                    image = pipe(
                        prompt=prompt_text,
                        flux_fill_image=flux_fill_image,
                        flux_fill_mask=flux_fill_mask,
                        height=h, width=w,
                        seed=args.seed,
                        embedded_guidance=args.guidance,
                        num_inference_steps=args.steps,
                    )
                    tmp = pred_path.with_suffix(".tmp.png")
                    image.save(tmp)
                    os.replace(tmp, pred_path)      # 原子落盘，避免中断留下半张图
                rec = {
                    "sample_id": sid,
                    "image": row["image"],
                    "flux_fill_image": row["flux_fill_image"],
                    "flux_fill_mask": row["flux_fill_mask"],
                    "prompt": row["prompt"],
                    "prediction": str(pred_path.relative_to(out)),
                    "prediction_sha256": sha256_file(pred_path),
                    "seconds": round(time.time() - t1, 2),
                    "seed": args.seed, "steps": args.steps, "guidance": args.guidance,
                    "lora": args.lora, "keep_source": args.keep_source,
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                done[sid] = rec
                n_new += 1
            except Exception as e:                  # 单张失败不影响整体
                n_fail += 1
                ff.write(json.dumps({"sample_id": sid, "error": repr(e)}, ensure_ascii=False) + "\n")
                ff.flush()
                print(f"[FAIL] {sid}: {e!r}", flush=True)
                torch.cuda.empty_cache()
            if (i + 1) == 1 or (i + 1) % 5 == 0 or (i + 1) == len(rows):
                snap = progress.update(i + 1, extra={"new": n_new, "failed": n_fail})
                print(progress.format_line(snap), flush=True)

    manifest = list(done.values())
    dt = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    progress.update(len(rows), status="completed" if not n_fail else "failed", extra={"new": n_new, "failed": n_fail})
    if n_new > 0:
        (out / f"infer_perf{suffix}.json").write_text(
            json.dumps(
                {
                    "n_new": n_new,
                    "total_wall_sec": round(dt, 2),
                    "avg_sec_per_image": round(dt / n_new, 3),
                    "peak_vram_gb": round(peak_gb, 3),
                    "sca_shading_mode": args.sca_shading_mode,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    print(f"[done] total={len(manifest)} new={n_new} failed={n_fail} in {dt:.0f}s (peak_vram={peak_gb:.2f}GB)", flush=True)
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
