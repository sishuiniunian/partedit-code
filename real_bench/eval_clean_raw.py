#!/usr/bin/env python3
"""Clean pure-Raw (zero +CP) evaluator for Part_Edit:
Outside gt_mask:
  - BG-PSNR (up), BG-SSIM (up), BG-LPIPS (down), BG-dE00 (down), Boundary-dE00 (15px ring, down)
Inside gt_mask:
  - Target-dE00 (MeanShift dominant color, down)
  - Coverage@10 (shadow/highlight-aware % of pixels matching target color, up)
  - SSIM_L (Lab L* structural similarity vs src, up)
  - In-PSNR (3D only: RGB PSNR vs rendered GT image inside gt_mask, up)
"""
from __future__ import annotations
import os
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
import argparse, csv, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim_fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import partedit.metrics_core as core


def _read_rgb(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _read_mask(p: Path) -> np.ndarray:
    with Image.open(p) as im:
        return np.asarray(im.convert("L")) > 127


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.uint8)


def _find_pred(pred_dir: Path, cid: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = pred_dir / f"{cid}{ext}"
        if p.exists():
            return p
    return None




def _shading_metrics(lab_pred: np.ndarray, lab_src: np.ndarray, gt_mask: np.ndarray):
    """Scale/shift-invariant lighting & texture preservation inside gt_mask."""
    l_src = lab_src[:, :, 0].astype(np.float64)
    l_pred = lab_pred[:, :, 0].astype(np.float64)
    s_in = l_src[gt_mask]
    p_in = l_pred[gt_mask]
    if s_in.size < 16 or float(np.std(s_in)) < 1e-4:
        r_l = float("nan")
        c_ratio = float("nan")
    else:
        p_std = float(np.std(p_in))
        s_std = float(np.std(s_in))
        c_ratio = p_std / s_std
        r_l = 0.0 if p_std < 1e-4 else float(np.corrcoef(s_in, p_in)[0, 1])

    # Sobel L* gradient cosine similarity inside eroded gt_mask
    gx_s = ndimage.sobel(l_src, axis=1)
    gy_s = ndimage.sobel(l_src, axis=0)
    gx_p = ndimage.sobel(l_pred, axis=1)
    gy_p = ndimage.sobel(l_pred, axis=0)
    eroded = ndimage.binary_erosion(gt_mask, iterations=1)
    m_grad = eroded if int(eroded.sum()) >= 16 else gt_mask
    vs = np.concatenate([gx_s[m_grad], gy_s[m_grad]])
    vp = np.concatenate([gx_p[m_grad], gy_p[m_grad]])
    ns = float(np.linalg.norm(vs))
    np_ = float(np.linalg.norm(vp))
    if ns < 1e-4 or np_ < 1e-4:
        grad_sim = float("nan")
    else:
        grad_sim = float(np.dot(vs, vp) / (ns * np_))
    return r_l, grad_sim


def _eval_one(args):
    cid, src_p, gt_mask_p, tgt_img_p, tgt_hex, pred_p, mode, ring_px = args
    src = _read_rgb(Path(src_p))
    pred = _read_rgb(Path(pred_p))
    if pred.shape[:2] != src.shape[:2]:
        pred = np.asarray(Image.fromarray(pred).resize((src.shape[1], src.shape[0]), Image.BICUBIC), dtype=np.uint8)
    gt_mask = _read_mask(Path(gt_mask_p))
    if gt_mask.shape[:2] != src.shape[:2]:
        gt_mask = np.asarray(Image.fromarray(gt_mask.astype(np.uint8) * 255).resize((src.shape[1], src.shape[0]), Image.NEAREST)) > 127
    bg_mask = ~gt_mask

    # 15px outer boundary ring
    struct = ndimage.generate_binary_structure(2, 2)
    ring_mask = ndimage.binary_dilation(gt_mask, structure=struct, iterations=ring_px) & bg_mask

    lab_src = core.lab(src)
    lab_pred = core.lab(pred)

    # Outside gt_mask metrics
    bg_diff = pred[bg_mask].astype(np.float64) - src[bg_mask].astype(np.float64)
    bg_mse = float(np.mean(bg_diff ** 2))
    bg_psnr = 50.0 if bg_mse == 0 else float(10.0 * math.log10(255.0 ** 2 / bg_mse))

    # BG-SSIM: composite gt_mask with src so only ~gt_mask contributes
    pred_bg_only = pred.copy()
    pred_bg_only[gt_mask] = src[gt_mask]
    bg_ssim = float(ssim_fn(src, pred_bg_only, channel_axis=-1, data_range=255))

    de_vs_src = core.delta(lab_pred, lab_src)
    bg_de = float(np.mean(de_vs_src[bg_mask]))
    ring_de = float(np.mean(de_vs_src[ring_mask])) if np.any(ring_mask) else 0.0

    # Inside gt_mask: SSIM_L (lighting/texture preservation vs src)
    _sl = core.local_ssim(lab_pred, lab_src, gt_mask)[0]; ssim_l = float(_sl) if _sl is not None else float('nan')
    shading_corr, grad_sim = _shading_metrics(lab_pred, lab_src, gt_mask)

    # Inside gt_mask: Target-dE00 & shadow-aware Coverage@10
    pred_dom = core.lab(np.array(core.cluster_part_color(pred, gt_mask)[0], dtype=np.uint8).reshape(1, 1, 3)).reshape(3)
    in_psnr = float("nan")

    if tgt_img_p and Path(tgt_img_p).exists():
        tgt_img = _read_rgb(Path(tgt_img_p))
        if tgt_img.shape[:2] != src.shape[:2]:
            tgt_img = np.asarray(Image.fromarray(tgt_img).resize((src.shape[1], src.shape[0]), Image.BICUBIC), dtype=np.uint8)
        lab_tgt_img = core.lab(tgt_img)
        tgt_dom = core.lab(np.array(core.cluster_part_color(tgt_img, gt_mask)[0], dtype=np.uint8).reshape(1, 1, 3)).reshape(3)
        target_de = float(core.delta(pred_dom, tgt_dom)) if mode == "3d" else float(core.delta(pred_dom, core.lab(_hex_to_rgb(tgt_hex).reshape(1,1,3)).reshape(3)))
        # Shadow/highlight-aware pixel-wise coverage against rendered GT image
        de_in = core.delta(lab_pred[gt_mask], lab_tgt_img[gt_mask])
        cov10 = float(np.mean(de_in < 10.0) * 100.0)
        cov5 = float(np.mean(de_in < 5.0) * 100.0)
        in_diff = pred[gt_mask].astype(np.float64) - tgt_img[gt_mask].astype(np.float64)
        in_mse = float(np.mean(in_diff ** 2))
        in_psnr = 50.0 if in_mse == 0 else float(10.0 * math.log10(255.0 ** 2 / in_mse))
    else:
        tgt_rgb = _hex_to_rgb(tgt_hex)
        tgt_lab = core.lab(tgt_rgb.reshape(1, 1, 3)).reshape(3)
        target_de = float(core.delta(pred_dom, tgt_lab))
        # Shadow/highlight-aware coverage on real photos:
        # 1) Filter valid diffuse pixels (15 <= L_src <= 92) to avoid pure-black shadows / blown-out highlights
        # 2) Align L* to L_src so shading darkness does not penalize correctly recolored shadow pixels
        l_src_in = lab_src[gt_mask, 0]
        valid = (l_src_in >= 15.0) & (l_src_in <= 92.0)
        if np.sum(valid) < 20:
            valid = np.ones_like(l_src_in, dtype=bool)
        p_in = lab_pred[gt_mask][valid].copy()
        t_in = np.empty_like(p_in)
        t_in[:, 0] = l_src_in[valid]
        p_in[:, 0] = l_src_in[valid]
        t_in[:, 1] = tgt_lab[1]
        t_in[:, 2] = tgt_lab[2]
        de_in = core.delta(p_in, t_in)
        cov10 = float(np.mean(de_in < 10.0) * 100.0)
        cov5 = float(np.mean(de_in < 5.0) * 100.0)

    return {
        "id": cid,
        "bg_psnr": bg_psnr,
        "bg_ssim": bg_ssim,
        "bg_de": bg_de,
        "ring_de": ring_de,
        "target_de": target_de,
        "cov10": cov10,
        "cov5": cov5,
        "ssim_l": ssim_l, "shading_corr": shading_corr, "grad_sim": grad_sim,
        "in_psnr": in_psnr,
    }


def eval_benchmark(name: str, rows: list[dict], models: list[tuple[str, Path]], mode: str, out_csv: Path, workers: int = 16):
    print(f"\n================ {name} (mode={mode}, N={len(rows)}) ================")
    summary_rows = []
    for mname, mdir in models:
        tasks = []
        for r in rows:
            cid = r["id"]
            pred_p = _find_pred(mdir, cid)
            if pred_p is None:
                continue
            tasks.append((cid, r["src"], r["gt_mask"], r.get("tgt_img", ""), r.get("tgt_hex", ""), str(pred_p), mode, 15))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_eval_one, tasks, chunksize=4))
        n = len(res)
        if n == 0:
            print(f"  {mname:<28} | NO PREDS")
            continue
        def mean(k):
            vals = [x[k] for x in res if not math.isnan(x[k])]
            return float(np.mean(vals)) if vals else float("nan")
        lt5 = float(np.mean([x["target_de"] < 5.0 for x in res]) * 100.0)
        row_s = {
            "model": mname, "N": n,
            "BG_PSNR": mean("bg_psnr"), "BG_SSIM": mean("bg_ssim"),
            "BG_dE00": mean("bg_de"), "Boundary_dE00": mean("ring_de"),
            "Target_dE00": mean("target_de"), "Target_lt5_pct": lt5,
            "Coverage10_pct": mean("cov10"), "Coverage5_pct": mean("cov5"),
            "SSIM_L": mean("ssim_l"), "Shading_Corr": mean("shading_corr"), "Grad_Sim": mean("grad_sim"), "In_PSNR": mean("in_psnr"),
        }
        summary_rows.append(row_s)
        in_p_str = f" | InPSNR={row_s['In_PSNR']:.2f}" if mode == "3d" else ""
        print(
            f"  {mname:<26} | N={n:3d} | "
            f"OUT: BG_PSNR={row_s['BG_PSNR']:5.2f} BG_SSIM={row_s['BG_SSIM']:.4f} BG_dE={row_s['BG_dE00']:4.2f} Bnd_dE={row_s['Boundary_dE00']:5.2f} | "
            f"IN: Tgt_dE={row_s['Target_dE00']:4.2f} (<5:{row_s['Target_lt5_pct']:4.1f}%) Cov10={row_s['Coverage10_pct']:5.1f}% SSIM_L={row_s['SSIM_L']:.3f} rL={row_s['Shading_Corr']:.4f} Grad={row_s['Grad_Sim']:.4f}{in_p_str}"
        )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved: {out_csv}")


def main():
    res = Path("/home/zhouzy/partedit_lab59_resources")
    # 1. Blender-150
    b150_manifest = res / "outputs/real_bench_eval/blender150_vs_seedream/blender150_manifest.jsonl"
    b150_rows = []
    b_root = Path("/home/zhouzy/partedit_lab59_resources/datasets/blender")
    for line in b150_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        d = json.loads(line)
        b150_rows.append({
            "id": str(d["sample_id"]),
            "src": str(b_root / d["source_image"]),
            "gt_mask": str(b_root / d["exact_mask"]),
            "tgt_img": str(b_root / d["target_image"]),
            "tgt_hex": d.get("target_hex", ""),
        })
    b150_models = [
        ("exp04_ep10 (Raw)", res / "outputs/lab59_10ep/exp04_color_token/eval_ep9/preds"),
        ("exp10c_ep15 (Raw)", res / "outputs/color_token_spatial_v1/exp10c_attn_detach/eval_ep14/preds"),
        ("exp11a_ep5 (Raw)", res / "outputs/color_token_spatial_v1/exp11a_warmstart_attn/eval_ep4/preds"),
        ("Seedream_5.0_Pro (Raw)", res / "outputs/real_bench_eval/blender150_vs_seedream/seedream_preds/seedream5pro_match_direct/preds"),
        ("Nano_Banana_3 (Raw)", res / "outputs/real_bench_eval/blender150_vs_seedream/nb3_preds/nanobanana3_hard_mask_swatch_1k_direct/preds"),
    ]
    eval_benchmark("BLENDER-150 PURE RAW", b150_rows, b150_models, "3d", res / "outputs/real_bench_eval/clean_raw_eval/blender150_clean_raw.csv")

    # 2. Real-186
    r_root = Path("/home/zhouzy/archive/zhouzy/Part_Edit_file/collect_photo_seg/real_bench_pairs")
    r_rows = []
    for line in (r_root / "human_coarse_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        d = json.loads(line)
        r_rows.append({
            "id": str(d["sample_id"]),
            "src": str(r_root / d["source_image"]),
            "gt_mask": str(r_root / d["exact_mask"]),
            "tgt_img": str(r_root / d["target_image"]),
            "tgt_hex": d["target_hex"],
        })
    r_models = [
        ("exp04_ep10 (Raw)", res / "outputs/real_bench_eval/local_full186/exp04_color_token_ep10/preds"),
        ("exp10c_ep15 (Raw)", res / "outputs/color_token_spatial_v1/exp10c_attn_detach/eval_real186_ep14/preds"),
        ("exp11a_ep5 (Raw)", res / "outputs/color_token_spatial_v1/exp11a_warmstart_attn/eval_real186_ep4/preds"),
        ("Seedream_5.0_Pro (Raw)", res / "outputs/real_bench_eval/closed_source/seedream5pro_1024x1024_lb1024/preds"),
        ("Nano_Banana_3 (Raw)", res / "outputs/real_bench_eval/closed_source/nanobanana3_hard_mask_swatch_1k_lb1024/preds"),
    ]
    eval_benchmark("REAL-186 PURE RAW", r_rows, r_models, "real", res / "outputs/real_bench_eval/clean_raw_eval/real186_clean_raw.csv")

if __name__ == "__main__":
    main()
