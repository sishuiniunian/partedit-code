"""Part_Edit_Experiments core package built on DiffSynth-Studio."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "vendor" / "DiffSynth-Studio"
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))

REQUIRED_MODEL_FILES = (
    "black-forest-labs/FLUX.1-Fill-dev/flux1-fill-dev.safetensors",
    "black-forest-labs/FLUX.1-dev/ae.safetensors",
    "black-forest-labs/FLUX.1-dev/text_encoder/model.safetensors",
    "black-forest-labs/FLUX.1-dev/text_encoder_2/model-00001-of-00002.safetensors",
    "black-forest-labs/FLUX.1-dev/text_encoder_2/model-00002-of-00002.safetensors",
    "black-forest-labs/FLUX.1-dev/tokenizer/vocab.json",
    "black-forest-labs/FLUX.1-dev/tokenizer/merges.txt",
    "black-forest-labs/FLUX.1-dev/tokenizer/tokenizer_config.json",
    "black-forest-labs/FLUX.1-dev/tokenizer_2/tokenizer.json",
    "black-forest-labs/FLUX.1-dev/tokenizer_2/tokenizer_config.json",
    "black-forest-labs/FLUX.1-dev/tokenizer_2/spiece.model",
)


def bootstrap_diffsynth(*, offline: bool = True) -> Path:
    for path in (ROOT, FRAMEWORK):
        val = str(path)
        if val in sys.path:
            sys.path.remove(val)
        sys.path.insert(0, val)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if offline:
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return FRAMEWORK


def resource_paths(root: str | Path | None = None) -> dict[str, Path]:
    val = root if root is not None else os.environ.get("PART_EDIT_RESOURCES")
    if not val:
        raise ValueError("Set PART_EDIT_RESOURCES or pass an explicit resource root.")
    base = Path(val).expanduser()
    if not base.is_absolute():
        raise ValueError(f"Resource root must be absolute, got {val!r}")
    base = base.resolve()
    return {"root": base, **{k: base / k for k in ("datasets", "models", "cache", "outputs")}}


def configure_models(root: str | Path | None = None) -> Path:
    models = resource_paths(root)["models"]
    missing = [rel for rel in REQUIRED_MODEL_FILES if not (models / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model files under {models}: {missing}")
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(models)
    return models
