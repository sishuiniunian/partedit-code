"""Configuration loading, manifest validation, path safety, and precolor utilities."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Optional

import numpy as np
from PIL import Image
import yaml

from partedit import ROOT, resource_paths

CONFIG_DIR = ROOT / "configs"
HEX_STRICT_RE = re.compile(r"#[0-9A-Fa-f]{6}(?![0-9A-Fa-f])")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_base_config() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))


def load_exp_config(exp: str) -> dict[str, Any]:
    base = load_base_config()
    exp_path = CONFIG_DIR / (exp if exp.endswith(".yaml") else f"{exp}.yaml")
    if not exp_path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {exp_path}")
    cfg = _deep_merge(base, yaml.safe_load(exp_path.read_text(encoding="utf-8")) or {})
    if os.environ.get("EPOCHS"):
        cfg["training"]["epochs"] = int(os.environ["EPOCHS"])
    if os.environ.get("LIMIT"):
        cfg["limit"] = int(os.environ["LIMIT"])
    return cfg


def cache_path_for(base_rel: str, root: Path, limit: Optional[int] = None) -> Path:
    p = resolve_under(root, base_rel)
    return p.with_name(f"{p.name}_limit{limit}") if limit else p


def relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Expected nonempty POSIX relative path: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or value != p.as_posix() or value == ".":
        raise ValueError(f"Unsafe or noncanonical relative path: {value!r}")
    return p


def resolve_under(root: str | Path, value: str) -> Path:
    r = Path(root).resolve()
    p = r.joinpath(*relative_path(value).parts).resolve()
    if not p.is_relative_to(r):
        raise ValueError(f"Path escapes root {r}: {value!r}")
    return p


def load_records(manifest: str | Path, dataset_root: str | Path, purpose: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
    if purpose not in ("train", "infer", "eval"):
        raise ValueError(f"Unknown manifest purpose: {purpose}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(Path(manifest).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sid = row["sample_id"]
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", sid):
            raise ValueError(f"Invalid sample ID at line {line_no}")
        if sid in seen:
            raise ValueError(f"Duplicate sample ID: {sid}")
        seen.add(sid)
        color = row["target_hex"]
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
            raise ValueError(f"Invalid color: {sid}")
        rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
        if row.get("target_rgb") != rgb:
            raise ValueError(f"RGB/HEX disagreement: {sid}")
        prompt = row.get("prompt") or f"Recolor the part in the masked region to {color.upper()}"
        colors = HEX_STRICT_RE.findall(prompt)
        if len(colors) != 1 or colors[0].upper() != color.upper():
            raise ValueError(f"Prompt color mismatch: {sid}")
        keys = ["source_image", "coarse_mask"]
        if purpose in ("train", "eval"):
            keys.append("target_image")
        if purpose == "eval":
            keys.append("exact_mask")
        for key in keys:
            if not row.get(key):
                raise ValueError(f"Missing {key}: {sid}")
            if not resolve_under(dataset_root, row[key]).is_file():
                raise FileNotFoundError(f"Missing {key} for {sid}: {row[key]}")
        rec = {
            "sample_id": sid,
            "flux_fill_image": row["source_image"],
            "flux_fill_mask": row["coarse_mask"],
            "prompt": prompt,
            "target_rgb": rgb,
            "image": row["target_image"] if purpose in ("train", "eval") else None,
        }
        if purpose == "eval":
            rec["exact_mask"] = row["exact_mask"]
        records.append(rec)
        if limit is not None and len(records) >= limit:
            break
    if not records:
        raise ValueError(f"Empty manifest: {manifest}")
    return records


def precolor_image(image: Image.Image, mask: Image.Image, rgb: list[int] | tuple[int, int, int], mode: str = "rgb_replace") -> Image.Image:
    if image.size != mask.size:
        raise ValueError("Source/mask size mismatch")
    if len(rgb) != 3 or any(not isinstance(v, (int, np.integer)) or not 0 <= int(v) <= 255 for v in rgb):
        raise ValueError("Expected three integer RGB values in [0, 255]")
    src = np.array(image.convert("RGB"))
    selected = np.array(mask.convert("L")) >= 128
    out = src.copy()
    if mode == "rgb_replace":
        out[selected] = [int(v) for v in rgb]
    elif mode == "lab_ab":
        from skimage.color import lab2rgb, rgb2lab
        lab = rgb2lab(src.astype(np.float64) / 255.0)
        tgt = rgb2lab(np.array(rgb, dtype=np.float64).reshape(1, 1, 3) / 255.0)[0, 0]
        lab[..., 1:][selected] = tgt[1:]
        conv = np.clip(np.floor(lab2rgb(lab) * 255.0 + 0.5), 0, 255).astype(np.uint8)
        out[selected] = conv[selected]
    else:
        raise ValueError(f"Unknown precolor mode: {mode}")
    return Image.fromarray(out)


def suite_output_dir(suite: str, root: str | Path | None = None) -> Path:
    return resource_paths(root)["outputs"] / suite
