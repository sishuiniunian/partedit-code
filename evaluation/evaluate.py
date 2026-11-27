"""改色评估：计算主指标（8 项，含双边 MeanShift 聚类 ΔE00 与 COR）+ 诊断指标。

主指标
    deltaE00_target   ↓  生成图与 GT 渲染图在 GT 部件内分别经 CIELAB MeanShift (ours) 聚类提取代表色后的 CIEDE2000
    iou               ↑  “实际改色区域”(pred vs 原图 ΔE00>阈值) 与真实部件 GT 的 IoU
    precision         ↑
    recall            ↑
    COR               ↓  Color Overflow Ratio：错误修改的部件外面积相对于真实目标部件面积的比例 FP/(TP+FN)
    LPIPS_non_target  ↓  AlexNet-LPIPS，先把 GT 部件内像素恢复为原图再算，只在非目标区域取均值
    SSIM_L_target     ↑  Lab-L 通道，11×11 高斯窗，只平均整窗落在 GT 内的位置；无有效窗口则 N/A
    PSNR_target_dB    ↑  GT 部件内 pred vs 期望图（RGB 0–255，逐样本 dB 后再平均）
诊断指标
    deltaE00_target_hex（pred 聚类色 vs 目标 #HEX）, deltaE00_reference（逐像素）,
    initial_deltaE00_target, color_error_reduction, initial_deltaE00_target_hex, color_error_reduction_hex,
    changed_ratio, iou_thr3 / iou_thr10, psnr_full, ssim_full, LPIPS_target_inside

GT mask：优先使用 --gt_mask_dir/{sid}.png（真实可见部件 mask，由 03_dataset_build/export_gt_masks.py 导出）；
缺失精确 mask 或图片尺寸不匹配时直接报错，不使用粗 mask 替代。

用法：
    python evaluate.py --jsonl data/test.jsonl --base data/3Ddata \
        --pred_dir runs/EXP/eval/lora/preds --out runs/EXP/eval/lora/metrics
"""
import argparse
import csv
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

import metrics_core as core

HERE = Path(__file__).resolve().parent
HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")

# 主表 8 项（顺序即汇总表顺序）
PROTOCOL = ["deltaE00_target", "iou", "precision", "recall", "COR", "LPIPS_non_target", "SSIM_L_target", "PSNR_target_dB"]
EXTRA = [
    "deltaE00_target_hex", "deltaE00_reference",
    "initial_deltaE00_target", "color_error_reduction",
    "initial_deltaE00_target_hex", "color_error_reduction_hex",
    "changed_ratio", "iou_thr3", "iou_thr10",
    "psnr_full", "ssim_full", "LPIPS_target_inside",
]
MAIN = PROTOCOL + EXTRA
THRESHOLD = 5.0


def parse_target_rgb(prompt):
    m = HEX_RE.search(prompt)
    if not m:
        return None
    h = m.group(0).lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).astype(np.uint8)


def read_mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 127


def resize_like(arr, shape_hw, resample):
    img = Image.fromarray(arr)
    return np.asarray(img.resize((shape_hw[1], shape_hw[0]), resample))


def psnr_in_mask(pred, expected, mask):
    r = pred[mask].astype(np.float64) - expected[mask].astype(np.float64)
    mse = float(np.mean(r ** 2))
    return (float("inf") if mse == 0 else 10 * math.log10(255. ** 2 / mse)), mse


def scalar_metrics(pred, orig, expected, gt, target_rgb, lp_net=None, threshold=THRESHOLD):
    """pred/orig/expected: HxWx3 uint8；gt: HxW bool；target_rgb: [r,g,b]；lp_net: LPIPSAlex 或 None。"""
    assert gt.any(), "GT mask 为空"
    pred_lab, orig_lab, exp_lab = core.lab(pred), core.lab(orig), core.lab(expected)

    r = dict.fromkeys(MAIN)
    # --- 颜色（pred 与 expected 分别经 MeanShift(ours) 聚类提取代表色再算 ΔE00；同步保留对 #HEX 参考值） ---
    pred_rep, _, _ = core.cluster_part_color(pred, gt)
    exp_rep, _, _ = core.cluster_part_color(expected, gt)
    orig_rep, _, _ = core.cluster_part_color(orig, gt)
    pred_rep_lab = core.lab(np.asarray(pred_rep, dtype=np.uint8).reshape(1, 1, 3))
    exp_rep_lab = core.lab(np.asarray(exp_rep, dtype=np.uint8).reshape(1, 1, 3))
    orig_rep_lab = core.lab(np.asarray(orig_rep, dtype=np.uint8).reshape(1, 1, 3))

    r["deltaE00_target"] = float(core.delta(pred_rep_lab, exp_rep_lab)[0, 0])
    r["initial_deltaE00_target"] = float(core.delta(orig_rep_lab, exp_rep_lab)[0, 0])
    r["color_error_reduction"] = r["initial_deltaE00_target"] - r["deltaE00_target"]
    if target_rgb is not None:
        tgt_lab = core.lab(np.asarray(target_rgb, dtype=np.uint8).reshape(1, 1, 3))
        r["deltaE00_target_hex"] = float(core.delta(pred_rep_lab, tgt_lab)[0, 0])
        r["initial_deltaE00_target_hex"] = float(core.delta(orig_rep_lab, tgt_lab)[0, 0])
        r["color_error_reduction_hex"] = r["initial_deltaE00_target_hex"] - r["deltaE00_target_hex"]
    r["pred_cluster_rgb"] = json.dumps(list(pred_rep))
    r["expected_cluster_rgb"] = json.dumps(list(exp_rep))
    r["deltaE00_reference"] = core.region_mean(core.delta(pred_lab, exp_lab), gt)

    # --- 改色范围（IoU / Precision / Recall / Color Overflow Ratio） ---
    change = core.delta(pred_lab, orig_lab)
    scope = core.scope_scores(change > threshold, gt)
    r["iou"], r["precision"], r["recall"], r["COR"] = scope["iou"], scope["precision"], scope["recall"], scope["COR"]
    r["iou_thr3"] = core.scope_scores(change > 3., gt)["iou"]
    r["iou_thr10"] = core.scope_scores(change > 10., gt)["iou"]
    r["changed_ratio"] = float(np.mean(change[gt] > threshold))

    # --- 保真：SSIM(L) / PSNR ---
    r["SSIM_L_target"], _ = core.local_ssim(pred_lab, exp_lab, gt)
    psnr, mse = psnr_in_mask(pred, expected, gt)
    r["PSNR_target_dB"], r["PSNR_target_MSE"] = psnr, mse
    mse_full = float(np.mean((pred.astype(np.float64) - expected.astype(np.float64)) ** 2))
    r["psnr_full"] = float("inf") if mse_full == 0 else 10 * math.log10(255. ** 2 / mse_full)
    r["ssim_full"] = float(structural_similarity(pred, expected, channel_axis=2, data_range=255))

    # --- LPIPS（非目标）---
    if lp_net is not None:
        neutral = pred.copy()
        neutral[gt] = orig[gt]          # 仅评测副本：去掉目标内合法改色，避免感受野泄漏
        lp = lp_net.spatial(orig, neutral)
        r["LPIPS_non_target"] = core.region_mean(lp, ~gt)
        r["LPIPS_target_inside"] = core.region_mean(lp_net.spatial(orig, pred), gt)
    return r


def finite_mean(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def summarize(rows, seed=42, n_boot=2000):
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
        s[m + "_CI95_low"], s[m + "_CI95_high"] = float(lo), float(hi)
        s[m + "_n"] = int(len(vals))
    s["SSIM_L_available"] = sum(r.get("SSIM_L_target") is not None for r in rows)
    s["PSNR_exact_matches"] = sum(r.get("PSNR_target_dB") is not None and math.isinf(r["PSNR_target_dB"]) for r in rows)
    s["gt_source_counts"] = {k: sum(r["gt_source"] == k for r in rows) for k in {r["gt_source"] for r in rows}}
    return s


def load_part_meta(base):
    """sid -> {part, source}，来自 3Ddata/manifest.json；没有则返回空。"""
    p = Path(base) / "manifest.json"
    if not p.exists():
        return {}
    try:
        data = json.load(open(p))
    except Exception:
        return {}
    out = {}
    for d in data:
        sid = Path(d["image"]).name.split("_")[0]
        out[sid] = {"part": d.get("part"), "source": d.get("source")}
    return out


_WORKER_CTX = {}


def _init_worker(gpu_queue, use_lpips, base, pred_dir, gt_dir, require_gt, threshold, meta, device, torch_threads=2):
    dev = device
    if gpu_queue is not None:
        gid = gpu_queue.get()
        dev = f"cuda:{gid}"
    lp_net = None
    if use_lpips:
        import torch
        from lpips_local import LPIPSAlex
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        torch.set_num_threads(torch_threads)
        lp_net = LPIPSAlex(device=dev)
    _WORKER_CTX.update(lp_net=lp_net, base=Path(base), pred_dir=Path(pred_dir), gt_dir=Path(gt_dir),
                       require_gt=require_gt, threshold=threshold, meta=meta)


def _eval_one(row):
    ctx = _WORKER_CTX
    base, pred_dir, gt_dir = ctx["base"], ctx["pred_dir"], ctx["gt_dir"]
    sid = row.get("sample_id") or Path(row["flux_fill_image"]).name.replace("_image.png", "").replace(".png", "")
    pred_path = pred_dir / f"{sid}.png"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing prediction: {sid}")

    orig = read_rgb(base / row["flux_fill_image"])
    expected = read_rgb(base / row["image"])
    pred = read_rgb(pred_path)
    if pred.shape != expected.shape or orig.shape != expected.shape:
        raise ValueError(f"Image dimension mismatch: {sid}")

    gt_path = base / row["exact_mask"] if row.get("exact_mask") else gt_dir / f"{sid}.png"
    if gt_path.exists():
        gt, gt_source = read_mask(gt_path), "gt"
    else:
        raise FileNotFoundError(f"Missing exact mask: {gt_path}")
    if gt.shape != expected.shape[:2]:
        raise ValueError(f"Exact-mask dimension mismatch: {sid}")
    if not gt.any():
        raise ValueError(f"Empty exact mask: {sid}")

    m = scalar_metrics(pred, orig, expected, gt, parse_target_rgb(row["prompt"]), ctx["lp_net"], ctx["threshold"])
    meta = ctx["meta"]
    m.update(sample_id=sid, gt_source=gt_source, gt_pixels=int(gt.sum()),
             part=meta.get(sid, {}).get("part"), source=meta.get(sid, {}).get("source"))
    return ("ok", m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--base", required=True, help="数据集根目录（jsonl 内路径相对于此）")
    ap.add_argument("--pred_dir", required=True, help="预测图目录（preds/，文件名 {sid}.png）")
    ap.add_argument("--manifest", default=None, help="推理 manifest.jsonl（仅用于统计失败数，可省略）")
    ap.add_argument("--out", required=True, help="输出目录：per_case.csv / summary.json / summary_by_part.csv")
    ap.add_argument("--gt_mask_dir", required=True)
    ap.add_argument("--require_gt", action="store_true", help="GT mask 缺失时直接报错而不是退回涂抹 mask")
    ap.add_argument("--no_lpips", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpus", default=None, help="多进程评估使用的 GPU 列表，如 1,3,4,7")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数（建议为 GPU 数的 4~6 倍）")
    ap.add_argument("--threshold", type=float, default=THRESHOLD, help="实际改色区域的 ΔE00 阈值")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_in = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    if args.limit:
        rows_in = rows_in[:args.limit]
    base, pred_dir, gt_dir = Path(args.base), Path(args.pred_dir), Path(args.gt_mask_dir)
    meta = load_part_meta(base)

    results, missing_pred, t0 = [], 0, time.time()
    if args.workers <= 1:
        lp_net = None
        if not args.no_lpips:
            import torch
            from lpips_local import LPIPSAlex
            dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
            if args.gpus:
                dev = f"cuda:{args.gpus.split(',')[0].strip()}"
            lp_net = LPIPSAlex(device=dev)
            print(f"[lpips] AlexNet-LPIPS loaded on {dev}", flush=True)
        _WORKER_CTX.update(lp_net=lp_net, base=base, pred_dir=pred_dir, gt_dir=gt_dir,
                           require_gt=args.require_gt, threshold=args.threshold, meta=meta)
        for i, row in enumerate(rows_in):
            status, payload = _eval_one(row)
            if status == "ok":
                results.append(payload)
            elif status == "missing":
                missing_pred += 1
                print(f"[skip] {payload}: prediction missing", flush=True)
            else:
                print(f"[skip] {payload}: empty mask", flush=True)
            if (i + 1) % 50 == 0:
                print(f"[{i+1}/{len(rows_in)}] scored, {time.time()-t0:.0f}s", flush=True)
    else:
        import multiprocessing as mp
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        torch_threads = 1 if args.workers >= 8 else 2
        ctx = mp.get_context("spawn")
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else None
        gpu_queue = ctx.Queue() if gpu_list else None
        if gpu_queue is not None:
            for w in range(args.workers):
                gpu_queue.put(gpu_list[w % len(gpu_list)])
        print(f"[parallel] {args.workers} workers on gpus={gpu_list or args.device} (torch_threads={torch_threads})", flush=True)
        with ctx.Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(gpu_queue, not args.no_lpips, str(base), str(pred_dir), str(gt_dir),
                      args.require_gt, args.threshold, meta, args.device, torch_threads),
        ) as pool:
            for i, (status, payload) in enumerate(pool.imap(_eval_one, rows_in, chunksize=4)):
                if status == "ok":
                    results.append(payload)
                elif status == "missing":
                    missing_pred += 1
                if (i + 1) % 100 == 0 or (i + 1) == len(rows_in):
                    print(f"[{i+1}/{len(rows_in)}] scored, {time.time()-t0:.0f}s", flush=True)

    if not results:
        raise SystemExit("没有任何样本被评分（预测目录是否为空？）")

    fields = ["sample_id", "part", "source", "gt_source", "gt_pixels"] + MAIN + ["PSNR_target_MSE", "pred_cluster_rgb", "expected_cluster_rgb"]
    with open(out / "per_case.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    summary = summarize(results)
    summary["missing_predictions"] = missing_pred
    if args.manifest and Path(args.manifest).exists():
        fl = Path(args.manifest).parent / "failures.jsonl"
        summary["inference_failures"] = sum(1 for _ in open(fl)) if fl.exists() else 0
    summary["config"] = dict(threshold=args.threshold, lpips=not args.no_lpips, gt_mask_dir=str(gt_dir), jsonl=args.jsonl)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, ensure_ascii=False)

    by_part = defaultdict(list)
    for r in results:
        by_part[r["part"] or "unknown"].append(r)
    with open(out / "summary_by_part.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["part", "n"] + PROTOCOL)
        for part, rs in sorted(by_part.items(), key=lambda kv: -len(kv[1])):
            w.writerow([part, len(rs)] + [finite_mean([r[m] for r in rs]) for m in PROTOCOL])

    print("=== SUMMARY ({} cases; gt_source={}) ===".format(summary["cases"], summary["gt_source_counts"]), flush=True)
    for k in PROTOCOL:
        v = summary[k]
        print(f"  {k:20s} = {v:.4f}" if v is not None else f"  {k:20s} = N/A", flush=True)
    if summary["gt_source_counts"].get("coarse"):
        print("  [警告] 部分样本使用了涂抹 mask 代替 GT，请先导出 GT mask。", flush=True)


if __name__ == "__main__":
    main()
