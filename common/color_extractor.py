"""Ours-Lite: Chroma-Guided Diffuse-Mode Representative RGB Extractor.

Extracts a stable, human-perceived diffuse representative RGB color from a
single-color object part given an RGB image and its exact binary part mask.

Physical Motivation (Dichromatic Reflection Model, Shafer 1985):
    I(p) = s_d(p) * C_diffuse + s_s(p) * C_light + eps(p)

Steps:
    1. Adaptive 1px binary erosion (fallback to full mask if eroded area < max(64, 50%))
       to remove anti-aliased boundary bleed eps(p) while protecting thin parts.
    2. Dual-tail shadow & white-specular highlight trimming in D65 CIELAB:
       - Drop bottom 20% darkest pixels (deep shadows / AO where s_d(p) -> 0),
         unless the entire part is dark (median L* <= 15).
       - For chromatic parts (median chroma C* > 12), drop bright desaturated
         specular glare (L* > P85 and C* < 0.65 * C*_med).
    3. Lightness-downweighted (0.25*L*, a*, b*) 2-cluster chromaticity grouping:
       merges shading gradients along L* and only drops a secondary cluster if
       chromaticity centers are genuinely separated (> 18 in a*b*), filtering
       minor decals/artifacts without splitting a single shaded surface.
    4. Well-lit diffuse band median: take the CIELAB median of pixels in
       L* in [P60, P85] and convert back to sRGB uint8.

Also computes `de_band = CIEDE2000(median[P55,P75], median[P65,P85])` as a
zero-cost hyperparameter-stability diagnostic (does not filter samples).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy import ndimage
from skimage.color import lab2rgb, rgb2lab


def _ciede2000_single(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Exact CIEDE2000 between two 3-element CIELAB vectors."""
    L1, a1, b1 = float(lab1[0]), float(lab1[1]), float(lab1[2])
    L2, a2, b2 = float(lab2[0]), float(lab2[1]), float(lab2[2])
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    cb = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt((cb**7) / (cb**7 + 25.0**7)))
    A1, A2 = (1.0 + G) * a1, (1.0 + G) * a2
    P1, P2 = np.hypot(A1, b1), np.hypot(A2, b2)
    H1 = np.degrees(np.arctan2(b1, A1)) % 360.0
    H2 = np.degrees(np.arctan2(b2, A2)) % 360.0
    zero = (P1 * P2) == 0.0
    dh = H2 - H1
    if zero:
        dh = 0.0
    elif dh > 180.0 + 1e-12:
        dh -= 360.0
    elif dh < -180.0 - 1e-12:
        dh += 360.0
    dH = 2.0 * np.sqrt(P1 * P2) * np.sin(np.radians(dh * 0.5))
    dC = P2 - P1
    dL = L2 - L1
    if zero:
        Hb = H1 + H2
    elif abs(H1 - H2) > 180.0 + 1e-12:
        Hb = 0.5 * (H1 + H2 + (360.0 if (H1 + H2) < 360.0 else -360.0))
    else:
        Hb = 0.5 * (H1 + H2)
    Cb = 0.5 * (P1 + P2)
    Lb = 0.5 * (L1 + L2)
    T = (
        1.0
        - 0.17 * np.cos(np.radians(Hb - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * Hb))
        + 0.32 * np.cos(np.radians(3.0 * Hb + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * Hb - 63.0))
    )
    Sl = 1.0 + (0.015 * (Lb - 50.0) ** 2) / np.sqrt(20.0 + (Lb - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cb
    Sh = 1.0 + 0.015 * Cb * T
    angle = 30.0 * np.exp(-(((Hb - 275.0) / 25.0) ** 2))
    Rc = 2.0 * np.sqrt((Cb**7) / (Cb**7 + 25.0**7))
    Rt = -Rc * np.sin(np.radians(2.0 * angle))
    l, c, h = dL / Sl, dC / Sc, dH / Sh
    return float(np.sqrt(max(0.0, l * l + c * c + h * h + Rt * c * h)))


def extract_ours_lite(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    max_samples: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Extract representative sRGB color and stability diagnostics via Ours-Lite.

    Args:
        rgb: HxWx3 uint8 sRGB image.
        mask: HxW bool or uint8 binary exact part mask (non-zero = target part).
        max_samples: Deterministic subsampling cap for fast runtime (~4 ms/image).
        seed: Random seed for reproducible subsampling.

    Returns:
        dict with keys:
          - rgb: [R, G, B] list of ints in [0, 255]
          - hex: '#RRGGBB' uppercase string
          - lab: [L*, a*, b*] float list
          - de_band: CIEDE2000 between [P55,P75] and [P65,P85] diffuse bands
          - l_med: median L* across core part pixels
          - core_pixels: number of pixels used after adaptive erosion
    """
    m = np.asarray(mask) > 0
    if not m.any():
        raise ValueError("Exact part mask is empty.")

    # Step 1: Adaptive 1px erosion to remove boundary anti-aliasing bleed
    core = ndimage.binary_erosion(m, structure=np.ones((3, 3), dtype=bool), iterations=1, border_value=0)
    use_core = int(core.sum()) >= max(64, int(0.5 * int(m.sum())))
    pts = np.asarray(rgb, dtype=np.uint8)[core if use_core else m]
    core_pixels = int(len(pts))
    if len(pts) > max_samples:
        idx = np.random.default_rng(seed).choice(len(pts), max_samples, replace=False)
        pts = pts[idx]

    lab = rgb2lab(pts.astype(np.float64) / 255.0, illuminant="D65", observer="2")
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(a, b)
    l_med_all = float(np.median(L))

    # Step 2: Dual-tail shadow & white-specular highlight trimming
    keep = np.ones(len(pts), dtype=bool)
    if l_med_all > 15.0:
        keep &= L >= float(np.quantile(L, 0.20))
    c_med = float(np.median(C[keep])) if keep.any() else float(np.median(C))
    specular_dropped = 0
    if c_med > 12.0:
        l_hi = float(np.quantile(L[keep], 0.85))
        specular = (L > l_hi) & (C < 0.65 * c_med)
        if int((keep & ~specular).sum()) >= max(32, int(0.25 * len(pts))):
            specular_dropped = int((keep & specular).sum())
            keep &= ~specular
    cand = lab[keep] if int(keep.sum()) >= 16 else lab

    # Step 3: Lightness-downweighted 2-cluster chromaticity grouping
    feat = np.column_stack([cand[:, 0] * 0.25, cand[:, 1], cand[:, 2]])
    if len(feat) >= 32:
        q_idx = np.argsort(cand[:, 1] + cand[:, 2])
        centers = feat[[q_idx[len(q_idx) // 4], q_idx[3 * len(q_idx) // 4]]].copy()
        for _ in range(10):
            labels = np.argmin(((feat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1), axis=1)
            for ci in (0, 1):
                if (labels == ci).any():
                    centers[ci] = feat[labels == ci].mean(axis=0)
        dom = 0 if int((labels == 0).sum()) >= int((labels == 1).sum()) else 1
        if float(np.linalg.norm(centers[0, 1:] - centers[1, 1:])) > 18.0:
            cand = cand[labels == dom]

    # Step 4: Well-lit diffuse band [P60, P85] CIELAB median -> sRGB
    def _band_median(qlo: float, qhi: float) -> np.ndarray:
        lo, hi = np.quantile(cand[:, 0], [qlo, qhi])
        sub = cand[(cand[:, 0] >= lo) & (cand[:, 0] <= hi)]
        return np.median(sub if len(sub) >= 10 else cand, axis=0)

    rep_main = _band_median(0.60, 0.85)
    rep_lo = _band_median(0.55, 0.75)
    rep_hi = _band_median(0.65, 0.85)
    de_band = _ciede2000_single(rep_lo, rep_hi)

    srgb = np.clip(lab2rgb(rep_main.reshape(1, 1, 3), illuminant="D65", observer="2").reshape(3) * 255.0, 0, 255)
    rgb_list = [int(round(v)) for v in srgb]
    hex_str = f"#{rgb_list[0]:02X}{rgb_list[1]:02X}{rgb_list[2]:02X}"
    return {
        "rgb": rgb_list,
        "hex": hex_str,
        "lab": [round(float(x), 4) for x in rep_main],
        "de_band": round(de_band, 4),
        "l_med": round(l_med_all, 3),
        "core_pixels": core_pixels,
        "specular_dropped": specular_dropped,
    }


extract_diffuse_color_with_diagnostics = extract_ours_lite


def ciede2000_rgb(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    l1 = rgb2lab(np.asarray(rgb1, dtype=np.float64).reshape(1, 1, 3) / 255.0, illuminant="D65", observer="2").reshape(3)
    l2 = rgb2lab(np.asarray(rgb2, dtype=np.float64).reshape(1, 1, 3) / 255.0, illuminant="D65", observer="2").reshape(3)
    return _ciede2000_single(l1, l2)
