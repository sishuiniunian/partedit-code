#!/usr/bin/env python3
"""Relabel all 9,801 3Ddata samples using Ours-Lite while preserving original Blender Albedo backups.

Updates:
  1. Backs up original Albedo-labeled manifests in `Part_Edit/data/backup_albedo_original/`
     (and `3Ddata/backup_albedo_original/`), never overwriting an existing backup.
  2. Computes Ours-Lite representative RGB/HEX for all 9,801 samples using `data/gt_masks/{sid}.png`
     and `3Ddata/images/{sid}_edit_image.png` in parallel across CPU workers.
  3. Updates:
       - `Part_Edit/data/{train,val,test,train_en,val_en,test_en}.jsonl` (preserving `albedo_hex` & `albedo_rgb`)
       - `Part_Edit/data/3Ddata/{train,val,test}.jsonl` & `manifest.json` (preserving `albedo_color` / `albedo_hex`)
       - `Part_Edit_Experiments/outputs/stage2_validation/full_manifests/manifests/{train,val,test}.jsonl`
         (preserving `albedo_hex`, `albedo_rgb`, `de_band`, `l_med`, `color_method='ours_lite'`)
  4. Saves full relabeling audit report to `Part_Edit_Experiments/reports/relabel_ours_lite_report.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.color_extractor import ciede2000_rgb, extract_ours_lite

HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}(?![0-9A-Fa-f])")


def _extract_one(task: Tuple[str, str, str, str]) -> Tuple[str, Dict[str, Any]]:
    sid, img_path, mask_path, orig_hex = task
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(mask_path) as im:
        msk = np.asarray(im.convert("L")) > 127
    res = extract_ours_lite(rgb, msk)
    orig_rgb = [int(orig_hex[i : i + 2], 16) for i in (1, 3, 5)]
    res["albedo_hex"] = orig_hex.upper()
    res["albedo_rgb"] = orig_rgb
    res["de_vs_albedo"] = round(ciede2000_rgb(tuple(res["rgb"]), tuple(orig_rgb)), 4)
    return sid, res


def backup_once(src: Path, backup_dir: Path) -> None:
    if not src.is_file():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)


def replace_prompt_hex(prompt: str, new_hex: str) -> str:
    matches = HEX_RE.findall(prompt or "")
    if len(matches) != 1:
        raise ValueError(f"Expected 1 hex code in prompt, got {matches!r} in {prompt!r}")
    return HEX_RE.sub(new_hex.upper(), prompt, count=1)


def atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part-edit-root", type=Path, default=Path("/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit"))
    p.add_argument("--exp-root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    args = p.parse_args()

    pe_data = args.part_edit_root / "data"
    d3_root = (pe_data / "3Ddata").resolve()
    gt_dir = (pe_data / "gt_masks").resolve()
    fm_dir = args.exp_root / "outputs/stage2_validation/full_manifests/manifests"

    # 1. Read all 9,801 samples from full_manifests (canonical IDs + original Albedo HEX)
    split_rows: Dict[str, List[Dict[str, Any]]] = {}
    tasks: List[Tuple[str, str, str, str]] = []
    for split in ("train", "val", "test"):
        mp = fm_dir / f"{split}.jsonl"
        rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        split_rows[split] = rows
        for r in rows:
            sid = r["sample_id"]
            img_p = d3_root / "images" / Path(r["target_image"]).name
            msk_p = gt_dir / f"{sid}.png"
            if not img_p.is_file():
                raise FileNotFoundError(f"Missing target image: {img_p}")
            if not msk_p.is_file():
                raise FileNotFoundError(f"Missing exact mask: {msk_p}")
            orig_hex = r.get("albedo_hex") or r["target_hex"]
            tasks.append((sid, str(img_p), str(msk_p), orig_hex))

    print(f"[relabel] Computing Ours-Lite RGB for {len(tasks)} samples using {args.workers} workers...", flush=True)
    t0 = time.time()
    color_map: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (sid, res) in enumerate(pool.map(_extract_one, tasks, chunksize=32), 1):
            color_map[sid] = res
            if i % 1000 == 0 or i == len(tasks):
                print(f"[relabel] {i}/{len(tasks)} done ({time.time() - t0:.1f}s)", flush=True)

    # 2. Backup original Albedo manifests (idempotent — never overwrites existing backups)
    pe_backup = pe_data / "backup_albedo_original"
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "train_en.jsonl", "val_en.jsonl", "test_en.jsonl"):
        backup_once(pe_data / name, pe_backup)
    d3_backup = d3_root / "backup_albedo_original"
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json"):
        backup_once(d3_root / name, d3_backup)
    fm_backup = fm_dir.parent / "backup_albedo_original_manifests"
    for split in ("train", "val", "test"):
        backup_once(fm_dir / f"{split}.jsonl", fm_backup)

    # 3. Update Part_Edit_Experiments full_manifests
    for split, rows in split_rows.items():
        updated = []
        for r in rows:
            c = color_map[r["sample_id"]]
            nr = dict(r)
            nr["albedo_hex"] = c["albedo_hex"]
            nr["albedo_rgb"] = c["albedo_rgb"]
            nr["target_hex"] = c["hex"]
            nr["target_rgb"] = c["rgb"]
            nr["prompt"] = replace_prompt_hex(nr["prompt"], c["hex"])
            nr["color_method"] = "ours_lite"
            nr["color_de_band"] = c["de_band"]
            nr["color_l_med"] = c["l_med"]
            updated.append(nr)
        atomic_write_jsonl(fm_dir / f"{split}.jsonl", updated)
        print(f"[updated] {fm_dir / f'{split}.jsonl'} ({len(updated)} rows)", flush=True)

    # 4. Update Part_Edit/data/*.jsonl
    def _sid_from_row(r: Dict[str, Any]) -> str:
        if r.get("sample_id"):
            return str(r["sample_id"])
        for k in ("image", "flux_fill_image", "edit_image"):
            if r.get(k):
                return Path(r[k]).name.split("_")[0]
        raise ValueError(f"Cannot infer sample_id from row keys={list(r.keys())}")

    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "train_en.jsonl", "val_en.jsonl", "test_en.jsonl"):
        fp = pe_data / name
        if not fp.is_file():
            continue
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        updated = []
        for r in rows:
            sid = _sid_from_row(r)
            c = color_map[sid]
            nr = dict(r)
            nr["albedo_hex"] = c["albedo_hex"]
            nr["albedo_rgb"] = c["albedo_rgb"]
            nr["target_hex"] = c["hex"]
            nr["target_rgb"] = c["rgb"]
            if "color" in nr:
                nr["color"] = c["hex"]
            nr["prompt"] = replace_prompt_hex(nr["prompt"], c["hex"])
            nr["color_method"] = "ours_lite"
            nr["color_de_band"] = c["de_band"]
            updated.append(nr)
        atomic_write_jsonl(fp, updated)
        print(f"[updated] {fp} ({len(updated)} rows)", flush=True)

    # 5. Update 3Ddata/{train,val,test}.jsonl and 3Ddata/manifest.json
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        fp = d3_root / name
        if not fp.is_file():
            continue
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        updated = []
        for r in rows:
            sid = _sid_from_row(r)
            c = color_map[sid]
            nr = dict(r)
            nr["albedo_hex"] = c["albedo_hex"]
            nr["albedo_rgb"] = c["albedo_rgb"]
            nr["color"] = c["hex"]
            nr["target_hex"] = c["hex"]
            nr["target_rgb"] = c["rgb"]
            nr["prompt"] = replace_prompt_hex(nr["prompt"], c["hex"])
            nr["color_method"] = "ours_lite"
            nr["color_de_band"] = c["de_band"]
            updated.append(nr)
        atomic_write_jsonl(fp, updated)
        print(f"[updated] {fp} ({len(updated)} rows)", flush=True)

    m_path = d3_root / "manifest.json"
    if m_path.is_file():
        mdata = json.loads(m_path.read_text(encoding="utf-8"))
        for r in mdata:
            sid = _sid_from_row(r)
            c = color_map[sid]
            r["albedo_hex"] = c["albedo_hex"]
            r["albedo_rgb"] = c["albedo_rgb"]
            r["color"] = c["hex"]
            r["target_hex"] = c["hex"]
            r["target_rgb"] = c["rgb"]
            r["prompt"] = replace_prompt_hex(r["prompt"], c["hex"])
            r["color_method"] = "ours_lite"
            r["color_de_band"] = c["de_band"]
        tmp = m_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(mdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, m_path)
        print(f"[updated] {m_path} ({len(mdata)} entries)", flush=True)

    # 6. Compute and save full 9,801-sample summary report
    stats: Dict[str, Any] = {
        "method": "ours_lite",
        "total_samples": len(color_map),
        "elapsed_sec": round(time.time() - t0, 2),
        "backups": {
            "part_edit_data": str(pe_backup),
            "3ddata": str(d3_backup),
            "exp_full_manifests": str(fm_backup),
        },
        "splits": {},
    }
    for split, rows in split_rows.items():
        sids = [r["sample_id"] for r in rows]
        deb = np.array([color_map[s]["de_band"] for s in sids], dtype=np.float64)
        dea = np.array([color_map[s]["de_vs_albedo"] for s in sids], dtype=np.float64)
        lm = np.array([color_map[s]["l_med"] for s in sids], dtype=np.float64)
        stats["splits"][split] = {
            "count": len(sids),
            "unique_hex": len({color_map[s]["hex"] for s in sids}),
            "de_band_mean": round(float(deb.mean()), 3),
            "de_band_median": round(float(np.median(deb)), 3),
            "de_band_p90": round(float(np.quantile(deb, 0.90)), 3),
            "pct_de_band_lt_3": round(float((deb < 3.0).mean() * 100), 2),
            "pct_de_band_lt_5": round(float((deb < 5.0).mean() * 100), 2),
            "pct_de_band_gt_10": round(float((deb > 10.0).mean() * 100), 2),
            "count_pitch_black_L_lt_10": int((lm < 10.0).sum()),
            "de_vs_albedo_mean": round(float(dea.mean()), 3),
            "de_vs_albedo_median": round(float(np.median(dea)), 3),
            "de_vs_albedo_p90": round(float(np.quantile(dea, 0.90)), 3),
        }

    rep_path = args.exp_root / "reports/relabel_ours_lite_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
