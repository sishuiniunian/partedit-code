#!/usr/bin/env python3
"""Stratified 3D-object-level 85/10/5 resplit (0% object overlap across train/val/test).

Groups all 9,801 3Ddata samples by true underlying 3D object ID (stripping both
`square__` / `bulk__` batch prefixes and `__pair_N` suffixes), then performs a
category-stratified deterministic split across all 23 PartNet categories so that
every 3D object (and all of its square 1024x1024 + bulk 1200x800 renders) stays
strictly inside a single split.

Updates atomically (with one-time backups in `backup_pair_split_20261130/`):
  1. /data4/users/zhouzy/archive/zhouzy/datasets/3Ddata/{train,val,test}.jsonl & manifest.json
  2. Part_Edit/data/{train,val,test,train_en,val_en,test_en,test_tiny,test_tiny_en}.jsonl
  3. Part_Edit_Experiments/outputs/stage2_validation/full_manifests/{manifests,metadata,bundle_sources.local.json}
  4. Incrementally repacks hf_upload_partedit/dataset/data-00010.tar + bundle_index.json
     while keeping data-00000.tar..data-00009.tar (~20.5 GiB) 100% byte-identical,
     adding all remaining 8,821 exact_masks/*.png (~19.9 MiB) so all 9,801 samples
     have verified exact masks in the portable bundle.
  5. Writes audit report to Part_Edit_Experiments/reports/resplit_object_level_report.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bundle_resources import HashReader, digest as sha256_file, verify as verify_bundle

HEX_RE = re.compile(r"#[0-9A-Fa-f]{6}(?![0-9A-Fa-f])")


def backup_once(src: Path, backup_dir: Path) -> None:
    if not src.is_file():
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, text)


def parse_source_ids(source: str) -> Tuple[str, str, str, str]:
    if "__" not in source:
        raise ValueError(f"Unexpected source format (missing '__'): {source!r}")
    batch, rest = source.split("__", 1)
    if batch not in ("square", "bulk"):
        raise ValueError(f"Unexpected batch prefix {batch!r} in {source!r}")
    full_asset = re.sub(r"__pair_\d+$", "", source)
    raw_obj = re.sub(r"__pair_\d+$", "", rest)
    if "_" not in raw_obj:
        raise ValueError(f"Unexpected raw object ID {raw_obj!r} in {source!r}")
    category = raw_obj.rsplit("_", 1)[0]
    return batch, full_asset, raw_obj, category


def to_en_prompt(hex_color: str) -> str:
    return f"Recolor the part in the masked region to {hex_color.upper()}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part-edit-root", type=Path, default=Path("/home/zhouzy/archive/zhouzy/Part_Edit_file/Part_Edit"))
    p.add_argument("--exp-root", type=Path, default=ROOT)
    p.add_argument("--hf-dataset-dir", type=Path, default=Path("/home/zhouzy/archive/zhouzy/Part_Edit_file/hf_upload_partedit/dataset"))
    p.add_argument("--backup-tag", default="backup_pair_split_20261130")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--skip-bundle", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    pe_data = args.part_edit_root / "data"
    d3_root = (pe_data / "3Ddata").resolve()
    gt_dir = (pe_data / "gt_masks").resolve()
    fm_root = args.exp_root / "outputs/stage2_validation/full_manifests"
    fm_dir = fm_root / "manifests"

    # 1. Load canonical 9,801 samples from 3Ddata and merge color_l_med from full_manifests
    fm_l_med: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        fp = fm_dir / f"{sp}.jsonl"
        if fp.is_file():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                fm_l_med[r["sample_id"]] = r.get("color_l_med")

    all_d3: Dict[str, Dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        for line in (d3_root / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sid = Path(r["image"]).name.split("_")[0]
            if sid in all_d3:
                raise ValueError(f"Duplicate sample_id {sid}")
            # Verify all files & gt_mask exist
            for k in ("image", "edit_image", "mask"):
                if not (d3_root / r[k]).is_file():
                    raise FileNotFoundError(d3_root / r[k])
            if not (gt_dir / f"{sid}.png").is_file():
                raise FileNotFoundError(gt_dir / f"{sid}.png")
            all_d3[sid] = r

    if len(all_d3) != 9801:
        raise RuntimeError(f"Expected 9801 samples, found {len(all_d3)}")
    print(f"[load] Verified all {len(all_d3)} samples & exact masks.", flush=True)

    # 2. Group by raw 3D object ID and perform category-stratified 85/10/5 split
    by_raw: Dict[str, List[str]] = defaultdict(list)
    by_cat: Dict[str, List[str]] = defaultdict(list)
    sid_meta: Dict[str, Tuple[str, str, str, str]] = {}

    for sid in sorted(all_d3):
        batch, full_asset, raw_obj, cat = parse_source_ids(all_d3[sid]["source"])
        sid_meta[sid] = (batch, full_asset, raw_obj, cat)
        by_raw[raw_obj].append(sid)

    for raw_obj in sorted(by_raw):
        cat = raw_obj.rsplit("_", 1)[0]
        by_cat[cat].append(raw_obj)

    splits_objs: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    per_cat_stats: Dict[str, Dict[str, int]] = {}
    for cat in sorted(by_cat):
        objs = list(by_cat[cat])
        seed_int = int.from_bytes(
            hashlib.sha256(f"partedit_obj_split_{args.seed}:{cat}".encode("utf-8")).digest()[:8],
            "big",
        )
        random.Random(seed_int).shuffle(objs)
        n = len(objs)
        n_test = max(1, round(n * 0.10))
        n_val = max(1, round(n * 0.05))
        n_train = n - n_test - n_val
        assert n_train > 0 and n_test > 0 and n_val > 0, (cat, n)
        splits_objs["train"].extend(objs[:n_train])
        splits_objs["test"].extend(objs[n_train : n_train + n_test])
        splits_objs["val"].extend(objs[n_train + n_test :])
        per_cat_stats[cat] = {
            "total_objs": n,
            "train_objs": n_train,
            "val_objs": n_val,
            "test_objs": n_test,
        }

    # Verify strict 0-overlap across splits
    s_tr, s_va, s_te = (set(splits_objs[k]) for k in ("train", "val", "test"))
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Object overlap detected!"
    assert len(s_tr) + len(s_va) + len(s_te) == len(by_raw)

    split_sids: Dict[str, List[str]] = {}
    for sp in ("train", "val", "test"):
        sids = [sid for obj in splits_objs[sp] for sid in by_raw[obj]]
        shuf_seed = int.from_bytes(
            hashlib.sha256(f"partedit_order_{args.seed}:{sp}".encode("utf-8")).digest()[:8],
            "big",
        )
        random.Random(shuf_seed).shuffle(sids)
        split_sids[sp] = sids

    assert sum(len(v) for v in split_sids.values()) == 9801
    assert len(set(split_sids["train"]) | set(split_sids["val"]) | set(split_sids["test"])) == 9801

    # Double-check full_asset overlap as well
    fa_by_split = {sp: {sid_meta[s][1] for s in sids} for sp, sids in split_sids.items()}
    assert not (fa_by_split["train"] & fa_by_split["val"])
    assert not (fa_by_split["train"] & fa_by_split["test"])
    assert not (fa_by_split["val"] & fa_by_split["test"])

    # 3. Backup existing manifests before modifying anything
    d3_backup = d3_root / args.backup_tag
    for fn in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json"):
        backup_once(d3_root / fn, d3_backup)

    pe_backup = pe_data / args.backup_tag
    for fn in ("train.jsonl", "val.jsonl", "test.jsonl", "train_en.jsonl", "val_en.jsonl", "test_en.jsonl", "test_tiny.jsonl", "test_tiny_en.jsonl"):
        backup_once(pe_data / fn, pe_backup)

    fm_backup = fm_root / args.backup_tag
    for rel in ("manifests/train.jsonl", "manifests/val.jsonl", "manifests/test.jsonl", "metadata/conversion_report.json", "bundle_sources.local.json"):
        src = fm_root / rel
        if src.is_file():
            dst = fm_backup / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
    print(f"[backup] Preserved previous pair-level splits in */{args.backup_tag}/", flush=True)

    # 4. Write updated 3Ddata/{train,val,test}.jsonl & manifest.json
    manifest_entries: List[Dict[str, Any]] = []
    for sp in ("train", "val", "test"):
        rows_sp = [all_d3[sid] for sid in split_sids[sp]]
        atomic_write_jsonl(d3_root / f"{sp}.jsonl", rows_sp)
        for sid, r in zip(split_sids[sp], rows_sp):
            manifest_entries.append({**r, "split": sp, "thumb": f"thumbs/{sid}.jpg"})
        print(f"[updated] {d3_root / f'{sp}.jsonl'} ({len(rows_sp)} rows)", flush=True)

    manifest_entries.sort(key=lambda x: x["image"])
    atomic_write_text(d3_root / "manifest.json", json.dumps(manifest_entries, ensure_ascii=False, indent=2) + "\n")
    print(f"[updated] {d3_root / 'manifest.json'} ({len(manifest_entries)} entries)", flush=True)

    # 5. Write updated Part_Edit/data/{train,val,test}{,_en}.jsonl & test_tiny{,_en}.jsonl
    for sp in ("train", "val", "test"):
        zh_rows, en_rows = [], []
        for sid in split_sids[sp]:
            r = all_d3[sid]
            target_hex = (r.get("target_hex") or r["color"]).upper()
            target_rgb = r.get("target_rgb") or [int(target_hex[i : i + 2], 16) for i in (1, 3, 5)]
            base_rec = {
                "image": r["edit_image"],
                "flux_fill_image": r["image"],
                "flux_fill_mask": r["mask"],
                "prompt": r["prompt"],
                "albedo_hex": r.get("albedo_hex"),
                "albedo_rgb": r.get("albedo_rgb"),
                "target_hex": target_hex,
                "target_rgb": target_rgb,
                "color_method": r.get("color_method", "ours_lite"),
                "color_de_band": r.get("color_de_band"),
            }
            zh_rows.append(base_rec)
            en_rows.append({**base_rec, "prompt": to_en_prompt(target_hex)})
        atomic_write_jsonl(pe_data / f"{sp}.jsonl", zh_rows)
        atomic_write_jsonl(pe_data / f"{sp}_en.jsonl", en_rows)
        print(f"[updated] {pe_data / f'{sp}.jsonl'} & {sp}_en.jsonl ({len(zh_rows)} rows)", flush=True)
        if sp == "test":
            atomic_write_jsonl(pe_data / "test_tiny.jsonl", zh_rows[:50])
            atomic_write_jsonl(pe_data / "test_tiny_en.jsonl", en_rows[:50])
            print(f"[updated] {pe_data / 'test_tiny.jsonl'} & test_tiny_en.jsonl (50 rows)", flush=True)

    # 6. Write updated Part_Edit_Experiments/outputs/stage2_validation/full_manifests
    fm_report: Dict[str, Any] = {
        "schema_version": 1,
        "dataset_name": "blender",
        "subset": False,
        "limit_per_split": None,
        "split_strategy": f"stratified_3d_object_level_85_10_5_seed_{args.seed}",
        "splits": {},
        "input_manifest_sha256": {},
        "path_base": "dataset root; independent of manifest directory",
        "exact_mask_policy": "all 9801 train/val/test samples include verified exact_masks/{sid}.png",
        "image_content_validated": False,
        "asset_overlap_count": 0,
        "asset_overlap_by_split_set": {},
        "raw_object_overlap_count": 0,
        "raw_object_overlap_by_split_set": {},
        "warnings": [],
    }
    plan_files: Dict[str, Dict[str, Any]] = {}

    def add_plan_file(src_path: Path, dst_rel: str) -> None:
        src_path = src_path.resolve()
        st = src_path.stat()
        plan_files[dst_rel] = {
            "source": str(src_path),
            "path": dst_rel,
            "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }

    for sp in ("train", "val", "test"):
        fm_report["input_manifest_sha256"][f"{sp}_en.jsonl"] = sha256_file(pe_data / f"{sp}_en.jsonl")
        fm_report["input_manifest_sha256"][f"original_{sp}.jsonl"] = sha256_file(d3_root / f"{sp}.jsonl")
        portable_rows = []
        for sid in split_sids[sp]:
            r = all_d3[sid]
            batch, full_asset, raw_obj, cat = sid_meta[sid]
            target_hex = (r.get("target_hex") or r["color"]).upper()
            target_rgb = [int(target_hex[i : i + 2], 16) for i in (1, 3, 5)]
            src_img, coarse_msk, tgt_img = r["image"], r["mask"], r["edit_image"]
            exact_rel = f"exact_masks/{sid}.png"
            for rel in (src_img, coarse_msk, tgt_img):
                add_plan_file(d3_root / rel, rel)
            add_plan_file(gt_dir / f"{sid}.png", exact_rel)
            rec: Dict[str, Any] = {
                "sample_id": sid,
                "source_image": src_img,
                "coarse_mask": coarse_msk,
                "target_image": tgt_img,
                "exact_mask": exact_rel,
                "target_rgb": target_rgb,
                "target_hex": target_hex,
                "prompt": to_en_prompt(target_hex),
                "object_name": cat,
                "part_name": r.get("part"),
                "meta": {
                    "domain": "blender",
                    "split": sp,
                    "source_id": r["source"],
                    "asset_id": full_asset,
                    "raw_object_id": raw_obj,
                    "category": cat,
                    "render_batch": batch,
                    "split_strategy": fm_report["split_strategy"],
                    "asset_id_basis": "source identifier with trailing __pair_N removed; grouped by raw_object_id across square+bulk",
                    "mask_area": r.get("mask_area"),
                },
                "albedo_hex": r.get("albedo_hex"),
                "albedo_rgb": r.get("albedo_rgb"),
                "color_method": r.get("color_method", "ours_lite"),
                "color_de_band": r.get("color_de_band"),
            }
            if fm_l_med.get(sid) is not None:
                rec["color_l_med"] = fm_l_med[sid]
            portable_rows.append(rec)
        mf_path = fm_dir / f"{sp}.jsonl"
        atomic_write_jsonl(mf_path, portable_rows)
        add_plan_file(mf_path, f"manifests/{sp}.jsonl")
        fm_report["splits"][sp] = {
            "samples": len(portable_rows),
            "unique_raw_objects": len(splits_objs[sp]),
            "square_samples": sum(1 for s in split_sids[sp] if sid_meta[s][0] == "square"),
            "bulk_samples": sum(1 for s in split_sids[sp] if sid_meta[s][0] == "bulk"),
            "categories": len({sid_meta[s][3] for s in split_sids[sp]}),
            "exact_masks": len(portable_rows),
            "missing_exact_masks": 0,
        }
        print(f"[updated] {mf_path} ({len(portable_rows)} rows)", flush=True)

    rep_meta_path = fm_root / "metadata/conversion_report.json"
    atomic_write_text(rep_meta_path, json.dumps(fm_report, ensure_ascii=False, indent=2) + "\n")
    add_plan_file(rep_meta_path, "metadata/conversion_report.json")

    plan_obj = {
        "schema_version": 1,
        "kind": "local_pack_plan",
        "dataset_name": "blender",
        "subset": False,
        "files": [plan_files[k] for k in sorted(plan_files)],
    }
    atomic_write_text(fm_root / "bundle_sources.local.json", json.dumps(plan_obj, ensure_ascii=False, indent=2) + "\n")
    print(f"[updated] {fm_root / 'bundle_sources.local.json'} ({len(plan_obj['files'])} files)", flush=True)

    # 7. Incremental zero-waste repack of hf_upload_partedit/dataset/data-00010.tar + bundle_index.json
    bundle_info: Dict[str, Any] = {}
    if not args.skip_bundle:
        hf_ds = args.hf_dataset_dir.resolve()
        old_index_path = hf_ds / "bundle_index.json"
        hf_backup = hf_ds.parent / f"dataset_{args.backup_tag}"
        backup_once(old_index_path, hf_backup)

        old_index = json.loads(old_index_path.read_text(encoding="utf-8"))
        kept_shards = old_index["shards"][:-1]  # data-00000.tar .. data-00009.tar
        last_shard_name = old_index["shards"][-1]["path"]
        assert last_shard_name == "data-00010.tar", last_shard_name

        # Collect all member paths already in data-00000..00009 and verify every single one matches plan_files
        already_packed = set()
        for sh in kept_shards:
            for fitem in sh["files"]:
                rel = fitem["path"]
                if rel not in plan_files:
                    raise RuntimeError(f"Kept shard {sh['path']} contains unexpected path not in new plan: {rel}")
                if plan_files[rel]["bytes"] != fitem["bytes"]:
                    raise RuntimeError(f"Size changed for {rel} in kept shard {sh['path']}")
                already_packed.add(rel)

        # Everything remaining in plan_files goes into rebuilt data-00010.tar
        to_pack = [plan_files[k] for k in sorted(plan_files) if k not in already_packed]
        print(
            f"[bundle] Keeping {len(kept_shards)} shards unchanged ({len(already_packed)} files). "
            f"Repacking {last_shard_name} with {len(to_pack)} files...",
            flush=True,
        )

        partial_tar = hf_ds / f"{last_shard_name}.repack.partial"
        if partial_tar.exists():
            partial_tar.unlink()
        entries = []
        with tarfile.open(partial_tar, "w", format=tarfile.PAX_FORMAT) as archive:
            for item in to_pack:
                src_p = Path(item["source"])
                info = tarfile.TarInfo(item["path"])
                info.size, info.mode, info.mtime = item["bytes"], 0o644, 0
                with src_p.open("rb") as f:
                    stream = HashReader(f)
                    archive.addfile(info, stream)
                entries.append(
                    {
                        "path": item["path"],
                        "bytes": item["bytes"],
                        "sha256": stream.hash.hexdigest(),
                    }
                )
        final_tar = hf_ds / last_shard_name
        os.replace(partial_tar, final_tar)
        last_shard_entry = {
            "path": last_shard_name,
            "bytes": final_tar.stat().st_size,
            "sha256": sha256_file(final_tar),
            "files": entries,
        }
        new_index = {
            "schema_version": 1,
            "kind": "tar_resource_bundle",
            "dataset_name": "blender",
            "subset": False,
            "shard_target_payload_bytes": old_index["shard_target_payload_bytes"],
            "shards": kept_shards + [last_shard_entry],
        }
        atomic_write_text(old_index_path, json.dumps(new_index, ensure_ascii=False, indent=2) + "\n")
        index_sha = sha256_file(old_index_path)
        print(
            f"[bundle] Rebuilt {last_shard_name} ({last_shard_entry['bytes']/1024/1024:.2f} MiB, sha={last_shard_entry['sha256'][:12]}) "
            f"and bundle_index.json (sha={index_sha})",
            flush=True,
        )

        # Full cryptographic verification via official bundle_resources.verify()
        print("[bundle] Running full bundle_resources.verify() across all 11 shards...", flush=True)
        verified = verify_bundle(old_index_path)
        verified_files = sum(len(s["files"]) for s in verified["shards"])
        print(f"[bundle] VERIFIED OK: {len(verified['shards'])} shards, {verified_files} files!", flush=True)
        bundle_info = {
            "bundle_index_path": str(old_index_path),
            "bundle_index_sha256": index_sha,
            "bundle_index_bytes": old_index_path.stat().st_size,
            "rebuilt_shard": last_shard_name,
            "rebuilt_shard_bytes": last_shard_entry["bytes"],
            "rebuilt_shard_sha256": last_shard_entry["sha256"],
            "unchanged_shards": [s["path"] for s in kept_shards],
            "verified_shards": len(verified["shards"]),
            "verified_files": verified_files,
        }

    # 8. Save audit report
    audit = {
        "split_strategy": fm_report["split_strategy"],
        "seed": args.seed,
        "total_samples": 9801,
        "total_unique_raw_3d_objects": len(by_raw),
        "total_categories": len(by_cat),
        "raw_object_overlap_train_val": 0,
        "raw_object_overlap_train_test": 0,
        "raw_object_overlap_val_test": 0,
        "full_asset_overlap_any": 0,
        "splits": fm_report["splits"],
        "per_category_objects": per_cat_stats,
        "backups": {
            "3ddata": str(d3_backup),
            "part_edit_data": str(pe_backup),
            "full_manifests": str(fm_backup),
        },
        "bundle": bundle_info,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    audit_path = args.exp_root / "reports/resplit_object_level_report.json"
    atomic_write_text(audit_path, json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "per_category_objects"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
