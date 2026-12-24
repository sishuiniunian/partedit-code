"""Explicit metric primitives (CIEDE2000, anisotropic MeanShift color clustering, scope, local SSIM)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
import torch

_LAB_LUT: torch.Tensor | None = None
_RGB2XYZ_T: torch.Tensor | None = None
_D65_WP: torch.Tensor | None = None


def _lab_consts():
    global _LAB_LUT, _RGB2XYZ_T, _D65_WP
    if _LAB_LUT is None:
        c = torch.arange(256, dtype=torch.float64) / 255.0
        _LAB_LUT = torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4)).float()
        _RGB2XYZ_T = torch.tensor([
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
        ], dtype=torch.float32).t().contiguous()
        _D65_WP = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32)
    return _LAB_LUT, _RGB2XYZ_T, _D65_WP


def lab(rgb):
    """Exact D65/2deg sRGB->CIELAB via PyTorch LUT (avoids glibc float32 powf/cbrtf slowpath)."""
    lut, m_t, wp = _lab_consts()
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        lin = lut[torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).long()]
    else:
        x = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)) / 255.0
        lin = torch.where(x <= 0.04045, x / 12.92, torch.pow(((x + 0.055) / 1.055).clamp_min(1e-12), 2.4))
    xyz = torch.matmul(lin, m_t) / wp
    f = torch.where(xyz > 0.008856, torch.pow(xyz.clamp_min(1e-12), 1.0 / 3.0), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1).numpy()


def delta(a, b):
    """CIEDE2000 kL=kC=kH=1 with stable exact-180-degree hue branches."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    L1, a1, b1 = np.moveaxis(x, -1, 0)
    L2, a2, b2 = np.moveaxis(y, -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cb = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - np.sqrt(cb ** 7 / (cb ** 7 + 25.0 ** 7)))
    A1, A2 = (1.0 + G) * a1, (1.0 + G) * a2
    P1, P2 = np.hypot(A1, b1), np.hypot(A2, b2)
    H1, H2 = np.degrees(np.arctan2(b1, A1)) % 360.0, np.degrees(np.arctan2(b2, A2)) % 360.0
    zero, dh, tol = (P1 * P2 == 0), H2 - H1, 1e-12
    dh = np.where(dh > 180.0 + tol, dh - 360.0, dh)
    dh = np.where(dh < -180.0 - tol, dh + 360.0, dh)
    dh = np.where(zero, 0.0, dh)
    dH = 2.0 * np.sqrt(P1 * P2) * np.sin(np.radians(dh / 2.0))
    dC, dL = P2 - P1, L2 - L1
    Hb = (H1 + H2) / 2.0
    Hb = np.where(np.abs(H1 - H2) > 180.0 + tol, np.where(H1 + H2 < 360.0, Hb + 180.0, Hb - 180.0), Hb)
    Hb = np.where(zero, H1 + H2, Hb)
    Cb, Lb = (P1 + P2) / 2.0, (L1 + L2) / 2.0
    T = (1.0 - 0.17 * np.cos(np.radians(Hb - 30.0)) + 0.24 * np.cos(np.radians(2.0 * Hb))
         + 0.32 * np.cos(np.radians(3.0 * Hb + 6.0)) - 0.20 * np.cos(np.radians(4.0 * Hb - 63.0)))
    Sl = 1.0 + 0.015 * (Lb - 50.0) ** 2 / np.sqrt(20.0 + (Lb - 50.0) ** 2)
    Sc, Sh = 1.0 + 0.045 * Cb, 1.0 + 0.015 * Cb * T
    angle = 30.0 * np.exp(-(((Hb - 275.0) / 25.0) ** 2))
    Rc = 2.0 * np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7))
    Rt = -Rc * np.sin(np.radians(2.0 * angle))
    l, c, h = dL / Sl, dC / Sc, dH / Sh
    return np.sqrt(np.maximum(0.0, l * l + c * c + h * h + Rt * c * h))


def region_mean(values, mask):
    return float(np.mean(values[mask])) if np.any(mask) else None


def scope_scores(changed, gt):
    tp = int(np.count_nonzero(changed & gt))
    fp = int(np.count_nonzero(changed & ~gt))
    fn = int(np.count_nonzero(~changed & gt))
    gt_area = tp + fn
    return dict(
        iou=tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        precision=tp / (tp + fp) if (tp + fp) else 0.0,
        recall=tp / gt_area if gt_area else 0.0,
        COR=fp / gt_area if gt_area else 0.0,
        tp=tp, fp=fp, fn=fn,
    )


def _get_bin_seeds(X, bin_size, min_bin_freq=1):
    bins = {}
    for pt in X:
        b = tuple(np.round(pt / bin_size))
        bins[b] = bins.get(b, 0) + 1
    seeds = np.array([pt for pt, freq in bins.items() if freq >= min_bin_freq], dtype=np.float32)
    return X if (len(seeds) == len(X) or len(seeds) == 0) else seeds.astype(np.float64) * bin_size


def _meanshift_fit_predict(X, bandwidth=0.05, max_iter=300):
    seeds = _get_bin_seeds(X, bandwidth, 1)
    tree = cKDTree(X)
    stop_thresh = 1e-3 * bandwidth
    center_intensity = {}
    for seed in seeds:
        my_mean, it, n_pts = seed.astype(np.float64), 0, 0
        while True:
            idx = tree.query_ball_point(my_mean, bandwidth)
            if not idx:
                n_pts = 0
                break
            n_pts, old_mean = len(idx), my_mean
            my_mean = X[idx].mean(axis=0)
            if np.linalg.norm(my_mean - old_mean) <= stop_thresh or it == max_iter:
                break
            it += 1
        if n_pts > 0:
            center_intensity[tuple(my_mean)] = n_pts
    if not center_intensity:
        return X[:1], np.zeros(len(X), dtype=int)
    sorted_items = sorted(center_intensity.items(), key=lambda t: (t[1], t[0]), reverse=True)
    sorted_centers = np.array([t[0] for t in sorted_items], dtype=np.float64)
    unique = np.ones(len(sorted_centers), dtype=bool)
    ctree = cKDTree(sorted_centers)
    for i, c in enumerate(sorted_centers):
        if unique[i]:
            unique[ctree.query_ball_point(c, bandwidth)] = False
            unique[i] = True
    centers = sorted_centers[unique]
    _, labels = cKDTree(centers).query(X, k=1)
    return centers, labels


def cluster_part_color(
    rgb, measurement, *, erosion_kernel_size=5, erosion_iterations=1, min_core_pixels=200,
    max_samples=3000, random_seed=42, bandwidth=0.05, lightness_weight=0.2,
    lightness_quantiles=(0.65, 0.85), min_lit_pixels=10, max_iter=300,
):
    assert measurement.any()
    mask = measurement != 0
    if erosion_iterations > 0:
        core = ndimage.binary_erosion(
            mask, structure=np.ones((erosion_kernel_size, erosion_kernel_size), dtype=bool),
            iterations=erosion_iterations, border_value=0,
        )
        valid = rgb[core]
        if len(valid) < min_core_pixels:
            valid = rgb[mask]
    else:
        valid = rgb[mask]
    sampled = (valid[np.random.default_rng(random_seed).choice(len(valid), max_samples, replace=False)]
               if len(valid) > max_samples else valid)
    lab_vals = lab(sampled).astype(np.float64)
    feat = np.empty_like(lab_vals)
    feat[:, 0] = (lab_vals[:, 0] / 100.0) * lightness_weight
    feat[:, 1:] = (lab_vals[:, 1:] + 128.0) / 255.0
    _, labels = _meanshift_fit_predict(feat, bandwidth=bandwidth, max_iter=max_iter)
    uniq, cnts = np.unique(labels, return_counts=True)
    order = np.argsort(-cnts, kind="stable")
    dom = uniq[order[0]]
    sel = labels == dom
    dom_rgb, dom_L = sampled[sel], lab_vals[sel, 0]
    lo, hi = np.quantile(dom_L, lightness_quantiles)
    lit = dom_rgb[(dom_L >= lo) & (dom_L <= hi)]
    final = np.median(lit if len(lit) >= min_lit_pixels else dom_rgb, axis=0)
    return tuple(int(v) for v in np.clip(np.floor(final + 0.5), 0, 255)), float(cnts[order[0]] / len(labels)), len(uniq)


def local_ssim(output_lab, expected_lab, gt):
    valid = ndimage.binary_erosion(gt, structure=np.ones((11, 11), dtype=bool), border_value=0)
    if not valid.any():
        return None, 0
    _, score = structural_similarity(
        output_lab[:, :, 0], expected_lab[:, :, 0], data_range=100.0, win_size=11,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False, full=True,
    )
    return float(np.mean(score[valid])), int(valid.sum())
