"""Check exported PartEdit tensor names and shapes without loading the FLUX base on GPU."""
from functools import lru_cache
import hashlib
import json

from safetensors import safe_open

from partedit.config import CONFIG_DIR, load_exp_config


def config_name(exp):
    if (CONFIG_DIR / (exp + ".yaml")).is_file():
        return exp
    return "real_bench/" + exp


@lru_cache(maxsize=32)
def expected_shapes(exp):
    import torch
    from diffsynth.models.flux_dit import FluxDiT
    from diffsynth.utils.lora.flux import FluxLoRAConverter
    from partedit.modules import ImplicitColorTokenAdapter, SpatialColorXEmbedder, SwatchXEmbedder

    cfg = load_exp_config(config_name(exp))
    method = cfg["method"]
    rank = cfg["training"]["lora_rank"]
    targets = tuple("." + x.strip() for x in cfg["training"]["lora_target_modules"].split(","))
    with torch.device("meta"):
        dit = FluxDiT(input_dim=384)
        pairs = {}
        for name, mod in dit.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.endswith(targets):
                pairs[name+".lora_A.weight"] = torch.empty(rank, mod.in_features)
                pairs[name+".lora_B.weight"] = torch.empty(mod.out_features, rank)
        expected = FluxLoRAConverter.align_to_opensource_format(pairs)
        if not expected:
            raise ValueError("No configured DiT LoRA modules")
        def add(prefix, module):
            expected.update({prefix+"."+k: v for k, v in module.named_parameters()})
        if method == "implicit_color_token":
            add("part_edit_implicit_color_token", ImplicitColorTokenAdapter(**cfg["implicit_color_token"]))
        elif method in ("sca_v1", "sca_v2"):
            add("x_embedder.color_mlp", SpatialColorXEmbedder(
                dit.x_embedder, hidden_dim=3072, in_dim=3 if method == "sca_v1" else 4).color_mlp)
        elif method == "vae_swatch":
            add("x_embedder.swatch_proj", SwatchXEmbedder(dit.x_embedder).swatch_proj)
        elif method == "color_controlnet":
            add("part_edit_color_controlnet.control_x_embedder", torch.nn.Linear(384, 3072))
            for i in range(cfg["color_controlnet"]["num_blocks"]):
                add(f"part_edit_color_controlnet.blocks.{i}", dit.blocks[i])
                add(f"part_edit_color_controlnet.zero_convs.{i}", torch.nn.Linear(3072, 3072))
    return {k: tuple(v.shape) for k, v in expected.items()}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoint(exp, path):
    cfg = load_exp_config(config_name(exp))
    method = cfg["method"]
    saved = path.parents[1] / "resolved_config.json"
    if saved.exists():
        old = json.loads(saved.read_text())
        old = old.get("config", old)
        for key in ("method", "experiment"):
            if old.get(key, cfg[key]) != cfg[key]:
                raise ValueError(f"Saved {key}={old[key]} conflicts with {cfg[key]}")
    parts = [path]
    if method == "text_lora":
        from partedit.modules import inspect_text_bundle
        spec = inspect_text_bundle(path)
        parts = [path / spec["files"][x]["path"] for x in ("dit", "clip", "t5")]
        if parts[0].name != "dit.safetensors":
            raise ValueError("Text bundle requires dit.safetensors")
        for name, file in zip(("clip", "t5"), parts[1:]):
            with safe_open(file, framework="pt", device="cpu") as f:
                if not f.keys() or len(f.keys()) != spec["files"][name]["tensors"]:
                    raise ValueError(f"Missing {name} tensors")
    with safe_open(parts[0], framework="pt", device="cpu") as f:
        actual = {k.removeprefix("pipe.dit."): tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    shapes = expected_shapes(exp)
    missing, extra = shapes.keys()-actual.keys(), actual.keys()-shapes.keys()
    wrong = [k for k in shapes.keys() & actual.keys() if shapes[k] != actual[k]]
    if missing or extra or wrong:
        raise ValueError(f"Weight mismatch: missing={sorted(missing)[:3]}, unexpected={sorted(extra)[:3]}, "
                         f"wrong shape={[(k, actual[k], shapes[k]) for k in wrong[:3]]}")
    digest = sha256(path / "manifest.json" if path.is_dir() else path)
    return dict(method=method, sha256=digest, size_mib=round(sum(p.stat().st_size for p in parts)/2**20, 1),
                lora_pairs=sum(k.endswith(".lora_down.weight") for k in shapes),
                extra=sum(not k.startswith("lora_unet_") for k in shapes))
