"""FLUX.1-Fill-dev 掩码引导改色 LoRA 训练。

不修改 DiffSynth-Studio 原始文件：通过 patch_keep_source 运行时替换 FillCondition 单元行为，
让 masked_image 保留完整原图（不挖空），mask 退化为粗略位置提示。

复用框架的 FluxTrainingModule / flux_parser / convert_lora_format，仅额外加 --keep_source 开关。
"""
import os, sys, json, math, time, argparse, importlib.util
from datetime import timedelta

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.bootstrap import configure, configure_models
from common.progress import ProgressTracker
configure()

import torch
import accelerate
import diffsynth.diffusion.runner as _runner_mod
from diffsynth.diffusion.base_pipeline import PipelineUnit

FRAMEWORK = str(configure())
_train_py = os.path.join(FRAMEWORK, "examples", "flux", "model_training", "train.py")

# 以独立模块名导入框架的 train.py（避免与本文件同名冲突）
_spec = importlib.util.spec_from_file_location("_flux_train", _train_py)
flux_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flux_train)

from diffsynth.diffusion import (  # noqa: E402
    ModelLogger, launch_training_task, launch_data_process_task,
)
from diffsynth.core import UnifiedDataset  # noqa: E402

import patch_keep_source  # noqa: E402
import patch_part_edit_modules  # noqa: E402
import baseline_modules  # noqa: E402
patch_keep_source.apply()


def make_parser():
    parser = flux_train.flux_parser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-budget-gib",type=float)
    parser.add_argument("--uncheckpointed-single-blocks",type=int,default=0)
    parser.add_argument("--keep_source", action="store_true",
                        help="保留完整原图作为 Fill 条件（不挖空 mask 区域），mask 退化为粗略位置提示")
    parser.add_argument("--use_color_cond", action="store_true",
                        help="[模块1-颜色] 启用显式连续色彩色卡模块（RGB+CIELAB 傅里叶编码 -> Color Tokens + AdaLN）")
    parser.add_argument("--use_implicit_color_token", action="store_true",
                        help="[Exp4-隐式Token] 启用 3D Lab -> Kx4096 隐式 Color Token（无 AdaLN / 无 Fourier）")
    parser.add_argument("--implicit_color_num_tokens", type=int, default=4)
    parser.add_argument("--implicit_color_hidden_dim", type=int, default=256)
    parser.add_argument("--use_spatial_color_cond", action="store_true",
                        help="[模块SCA-空间颜色] 启用轻量 Lab->MLP 粗掩码空间残差注入（直接绑定到 x_embedder 图像 Token）")
    parser.add_argument("--use_spatial_color_v2", action="store_true",
                        help="[模块SCA-V2] 启用光影感知空间颜色适配器（Lab+原图相对明度 S_token -> MLP 4->128->3072）")
    parser.add_argument("--shading_cache_dir", type=str, default=None,
                        help="sft:train 预缓存训练时附带的旁路 S_token 缓存目录（与 dataset_base_path 分片相对路径对齐）")
    parser.add_argument("--sidecar_cache_dir", type=str, default=None,
                        help="sft:train 预缓存训练时附带的实验旁路缓存目录（precolor / swatch / ctrl / paint_anything_prompt）")
    parser.add_argument("--sidecar_mode", type=str, default=None,
                        choices=["precolor", "swatch", "ctrl", "paint_anything_prompt"],
                        help="sidecar_cache_dir 对应的注入模式")
    parser.add_argument("--use_swatch_cond", action="store_true",
                        help="[Exp6-VAE色卡] 启用纯色参考图 VAE 16通道拼接（fill_condition 80->96ch，零初始化 SwatchXEmbedder）")
    parser.add_argument("--use_color_controlnet", action="store_true",
                        help="[Exp5-ControlNet] 启用前 N 层并行 Color ControlNet（384维防纯黑歧义输入）")
    parser.add_argument("--controlnet_num_blocks", type=int, default=2)
    parser.add_argument("--use_paint_anything", action="store_true",
                        help="[Exp3-PaintAnything] 启用 <color> #HEX </color> 标签与高噪声(sigma>=0.8)纯色锚点混合训练")
    parser.add_argument("--anchor_prob", type=float, default=0.15)
    parser.add_argument("--anchor_sigma_min", type=float, default=0.8)
    parser.add_argument("--anchor_pool_dir", type=str, default=None)
    parser.add_argument("--anchor_resolution", type=int, default=512)
    parser.add_argument("--anchor_min_rgb_dist", type=float, default=30.0)
    parser.add_argument("--color_num_tokens", type=int, default=4,
                        help="[模块1-颜色] 拼接到文本序列末端的专属色卡 Token 数量（默认 4）")
    parser.add_argument("--color_num_freqs", type=int, default=10,
                        help="[模块1-颜色] 连续色彩傅里叶高频编码阶数（默认 10）")
    parser.add_argument("--use_shading_cond", action="store_true",
                        help="[模块2-光影] 启用去色居中黑白光影素描条件（扩展 x_embedder 16 通道零初始化接入）")
    parser.add_argument("--use_boundary_loss", action="store_true",
                        help="[模块3-边界] 启用靶心 + 粗涂鸦外圈禁区三区域加权 FlowMatchSFTLoss")
    parser.add_argument("--boundary_w_gt", type=float, default=5.0,
                        help="[模块3-边界] 靶心区 (M_gt) 基础权重（默认 5.0）")
    parser.add_argument("--boundary_w_gt_max", type=float, default=8.0,
                        help="[模块3-边界] 小部件自适应靶心权重上限（默认 8.0）")
    parser.add_argument("--boundary_w_ring", type=float, default=4.0,
                        help="[模块3-边界] 外圈禁区 (M_coarse \\ M_gt) 越界惩罚权重（默认 4.0）")
    parser.add_argument("--boundary_w_bg", type=float, default=1.0,
                        help="[模块3-边界] 外部背景权重（默认 1.0）")
    parser.add_argument("--start_epoch", type=int, default=0,
                        help="断点续训起始 epoch 编号（保存为 epoch-{start_epoch + epoch_id}.safetensors）")
    parser.add_argument("--start_step", type=int, default=0,
                        help="断点续训起始 step 编号（用于续写 loss.csv）")
    parser.add_argument("--rolling_ckpt_steps", type=int, default=0,
                        help="每 N 步原子保存一次 rolling_latest.safetensors 以支持权重续训（不含优化器和随机状态）（0 为关闭）")
    parser.add_argument("--ddp_backend", default="nccl", choices=["nccl", "gloo"],
                        help="DDP 通信后端（同卡多进程需使用 gloo）")
    parser.add_argument("--exclude_frozen_ddp", action="store_true",
                        help="跳过 DDP 对冻结参数/缓冲区的同步，只同步可训练 LoRA 权重（每卡省 ~8GB 显存）")
    parser.add_argument("--prune_split_cache", action="store_true",
                        help="sft:data_process 时裁剪未使用的原始 PIL 图与冗余张量，大幅缩小缓存体积")
    return parser


class _PruneSplitCacheUnit(PipelineUnit):
    """在 sft:data_process 缓存落盘前移除训练阶段不再需要的原图与冗余张量。"""

    def __init__(self):
        super().__init__(take_over=True)

    def process(self, pipe, inputs_shared, inputs_posi, inputs_nega):
        for k in ("input_image", "flux_fill_image", "flux_fill_mask", "noise", "latents"):
            inputs_shared.pop(k, None)
        if inputs_shared.get("cfg_scale", 1) == 1:
            inputs_nega = {}
        return inputs_shared, inputs_posi, inputs_nega


class _ShadingSidecarLoader:
    """在 sft:train 阶段为预缓存 .pth 注入旁路 S_token，同时保持多进程 DataLoader 可序列化。"""

    def __init__(self, orig_op, base_cache_dir: str, shading_cache_dir: str):
        self.orig_op = orig_op
        self.base_cache_dir = os.path.abspath(base_cache_dir)
        self.shading_cache_dir = os.path.abspath(shading_cache_dir)

    def __call__(self, path: str):
        inputs_shared, inputs_posi, inputs_nega = self.orig_op(path)
        rel = os.path.relpath(os.path.abspath(path), self.base_cache_dir)
        sidecar_path = os.path.join(self.shading_cache_dir, rel)
        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=False)
        if (int(inputs_shared["height"]), int(inputs_shared["width"])) != (int(sidecar["height"]), int(sidecar["width"])):
            raise ValueError(
                f"Shading sidecar size mismatch for {rel}: "
                f"({inputs_shared['height']}, {inputs_shared['width']}) vs ({sidecar['height']}, {sidecar['width']})"
            )
        if inputs_posi.get("prompt") != sidecar.get("prompt"):
            raise ValueError(f"Shading sidecar prompt mismatch for {rel}")
        inputs_shared["spatial_shading_tokens"] = sidecar["spatial_shading_tokens"]
        return (inputs_shared, inputs_posi, inputs_nega)


class _GenericSidecarLoader:
    """sft:train 旁路缓存注入器（兼容多进程 DataLoader 序列化）。"""

    def __init__(self, orig_op, base_cache_dir: str, sidecar_cache_dir: str, mode: str):
        self.orig_op = orig_op
        self.base_cache_dir = os.path.abspath(base_cache_dir)
        self.sidecar_cache_dir = os.path.abspath(sidecar_cache_dir)
        self.mode = mode

    def __call__(self, path: str):
        inputs_shared, inputs_posi, inputs_nega = self.orig_op(path)
        inputs_shared = dict(inputs_shared)
        inputs_posi = dict(inputs_posi)
        rel = os.path.relpath(os.path.abspath(path), self.base_cache_dir)
        sidecar_path = os.path.join(self.sidecar_cache_dir, rel)
        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=False)
        if self.mode == "precolor":
            fc = inputs_shared["fill_condition"].clone()
            src_lat = sidecar["fill_source_latents"].to(dtype=fc.dtype)
            if src_lat.shape != fc[:, :16].shape:
                raise ValueError(f"Precolor sidecar shape mismatch for {rel}: {src_lat.shape} vs {fc[:, :16].shape}")
            fc[:, :16] = src_lat
            inputs_shared["fill_condition"] = fc
        elif self.mode == "swatch":
            inputs_shared["swatch_latents"] = sidecar["swatch_latents"]
        elif self.mode == "ctrl":
            inputs_shared["ctrl_color_latents"] = sidecar["ctrl_color_latents"]
        elif self.mode == "paint_anything_prompt":
            inputs_posi["prompt"] = sidecar["prompt"]
            inputs_posi["prompt_emb"] = sidecar["prompt_emb"]
            inputs_posi["pooled_prompt_emb"] = sidecar["pooled_prompt_emb"]
            inputs_posi["text_ids"] = sidecar["text_ids"]
        else:
            raise ValueError(f"Unsupported sidecar mode: {self.mode}")
        return (inputs_shared, inputs_posi, inputs_nega)


def _install_exclude_frozen_ddp():
    def _exclude_frozen(accelerator, model):
        ignored = [name for name, p in model.named_parameters() if not p.requires_grad]
        ignored += [name for name, _ in model.named_buffers()]
        model._ddp_params_and_buffers_to_ignore = ignored
        if accelerator.is_main_process:
            print(f"[exclude_frozen_ddp] 已排除 {len(ignored)} 个冻结参数/缓冲区，仅同步可训练 LoRA", flush=True)

    _runner_mod.exclude_quantized_params_from_ddp_sync = _exclude_frozen


def main():
    parser = make_parser()
    args = parser.parse_args()
    configure_models()
    accelerate.utils.set_seed(args.seed)

    kwargs_handlers = [accelerate.DistributedDataParallelKwargs(find_unused_parameters=bool(args.find_unused_parameters or args.use_color_controlnet))]
    if args.ddp_backend != "nccl":
        kwargs_handlers.append(accelerate.InitProcessGroupKwargs(backend=args.ddp_backend, timeout=timedelta(seconds=3600)))

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=kwargs_handlers,
    )

    if args.memory_budget_gib is not None:
        device=accelerator.device
        total=torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.94, args.memory_budget_gib*1024**3/total),device=device)

    if args.exclude_frozen_ddp:
        _install_exclude_frozen_ddp()

    # Keep cached-tensor runs independent of dataset_metadata_path image decoding when task == sft:train
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
    )

    if args.task.endswith(":train") and args.shading_cache_dir:
        dataset.cached_data_operator = _ShadingSidecarLoader(
            dataset.cached_data_operator,
            args.dataset_base_path,
            args.shading_cache_dir,
        )
        if accelerator.is_main_process:
            print(f"[shading_cache] 已挂载旁路 S_token 缓存: {os.path.abspath(args.shading_cache_dir)}", flush=True)

    if args.task.endswith(":train") and args.sidecar_cache_dir:
        if not args.sidecar_mode:
            raise ValueError("--sidecar_mode is required when --sidecar_cache_dir is provided.")
        dataset.cached_data_operator = _GenericSidecarLoader(
            dataset.cached_data_operator,
            args.dataset_base_path,
            args.sidecar_cache_dir,
            args.sidecar_mode,
        )
        if accelerator.is_main_process:
            print(f"[sidecar_cache] mode={args.sidecar_mode} dir={os.path.abspath(args.sidecar_cache_dir)}", flush=True)

    if args.use_paint_anything:
        dataset = baseline_modules.PaintAnythingAnchorDataset(
            dataset,
            anchor_prob=args.anchor_prob,
            anchor_pool_dir=args.anchor_pool_dir,
            anchor_resolution=args.anchor_resolution,
            anchor_min_rgb_dist=args.anchor_min_rgb_dist,
            seed=args.seed,
            cached_mode=args.task.endswith(":train"),
        )
        if accelerator.is_main_process:
            print(
                f"[paint_anything] anchor_prob={args.anchor_prob}, sigma_min={args.anchor_sigma_min}, "
                f"cached={args.task.endswith(':train')}, pool={args.anchor_pool_dir}",
                flush=True,
            )

    model = flux_train.FluxTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_1_path=args.tokenizer_1_path,
        tokenizer_2_path=args.tokenizer_2_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu" if args.enable_model_cpu_offload else accelerator.device,
    )

    from memory_policy import install_checkpoint_policy
    install_checkpoint_policy(model.pipe.dit,args.uncheckpointed_single_blocks)

    if args.keep_source:
        model.pipe.flux_fill_keep_source = True
        print("[keep_source] 已启用：保留完整原图作为 Fill 条件", flush=True)

    any_part_edit_mod = (
        args.use_color_cond
        or args.use_implicit_color_token
        or args.use_spatial_color_cond
        or args.use_spatial_color_v2
        or args.use_shading_cond
        or args.use_swatch_cond
        or args.use_color_controlnet
        or args.use_boundary_loss
    )
    if any_part_edit_mod:
        is_split_train = args.task.endswith(":train")
        patch_part_edit_modules.attach_modules_to_pipe(
            model.pipe,
            use_color_cond=args.use_color_cond,
            use_implicit_color_token=args.use_implicit_color_token,
            use_spatial_color_cond=args.use_spatial_color_cond,
            use_spatial_color_v2=args.use_spatial_color_v2,
            use_shading_cond=args.use_shading_cond,
            use_swatch_cond=args.use_swatch_cond,
            use_color_controlnet=args.use_color_controlnet,
            use_boundary_loss=args.use_boundary_loss,
            color_num_tokens=args.color_num_tokens,
            color_num_freqs=args.color_num_freqs,
            implicit_color_num_tokens=args.implicit_color_num_tokens,
            implicit_color_hidden_dim=args.implicit_color_hidden_dim,
            controlnet_num_blocks=args.controlnet_num_blocks,
            w_gt_base=args.boundary_w_gt,
            w_gt_max=args.boundary_w_gt_max,
            w_ring=args.boundary_w_ring,
            w_bg=args.boundary_w_bg,
            add_preprocess_units=not is_split_train,
            trainable=True,
            strict_spatial_hex=True,
        )
        # 颜色解析单元均为纯 CPU 公式计算；在 sft:train 时也挂载，以便直接复用现有 cached .pth 中的 prompt
        if is_split_train and args.use_color_cond:
            model.pipe.units.append(patch_part_edit_modules.PartEditColorUnit())
        if is_split_train and args.use_implicit_color_token:
            model.pipe.units.append(
                baseline_modules.PartEditImplicitColorUnit(patch_part_edit_modules.hex_to_lab_vec, strict=True)
            )
        if is_split_train and (args.use_spatial_color_cond or args.use_spatial_color_v2):
            model.pipe.units.append(patch_part_edit_modules.PartEditSpatialColorUnit(strict=True))
        if args.use_boundary_loss:
            model.task_to_loss["sft"] = lambda pipe, inputs_shared, inputs_posi, inputs_nega: (
                patch_part_edit_modules.PartEditFlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi)
            )
            model.task_to_loss["sft:train"] = lambda pipe, inputs_shared, inputs_posi, inputs_nega: (
                patch_part_edit_modules.PartEditFlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi)
            )
        ckpt_for_extra = args.resume_from_checkpoint or args.lora_checkpoint
        has_extra_weights = (
            args.use_color_cond
            or args.use_implicit_color_token
            or args.use_spatial_color_cond
            or args.use_spatial_color_v2
            or args.use_shading_cond
            or args.use_swatch_cond
            or args.use_color_controlnet
        )
        if ckpt_for_extra and has_extra_weights:
            restored = patch_part_edit_modules.load_extra_module_weights(model.pipe, ckpt_for_extra)
            if not restored:
                raise RuntimeError(f"Expected PartEdit extra module tensors in resume checkpoint: {ckpt_for_extra}")
            if accelerator.is_main_process:
                print(f"[part_edit] 已从断点恢复 {len(restored)} 个新增模块张量 ({ckpt_for_extra})", flush=True)
        if accelerator.is_main_process:
            print(
                f"[part_edit] 模块开关: color={args.use_color_cond}, implicit_token={args.use_implicit_color_token} "
                f"(K={args.implicit_color_num_tokens}, H={args.implicit_color_hidden_dim}), "
                f"spatial_color={args.use_spatial_color_cond}, spatial_color_v2={args.use_spatial_color_v2}, "
                f"shading={args.use_shading_cond}, swatch={args.use_swatch_cond}, "
                f"controlnet={args.use_color_controlnet} (blocks={args.controlnet_num_blocks}), "
                f"boundary_loss={args.use_boundary_loss}",
                flush=True,
            )

    if args.use_paint_anything:
        pa_loss = baseline_modules.PaintAnythingFlowMatchSFTLoss(anchor_sigma_min=args.anchor_sigma_min)
        model.task_to_loss["sft"] = lambda pipe, inputs_shared, inputs_posi, inputs_nega: pa_loss(
            pipe, **inputs_shared, **inputs_posi
        )
        model.task_to_loss["sft:train"] = lambda pipe, inputs_shared, inputs_posi, inputs_nega: pa_loss(
            pipe, **inputs_shared, **inputs_posi
        )
        if not args.task.endswith(":train"):
            _orig_get_inputs = model.get_pipeline_inputs
            def _pa_get_inputs(data):
                sh, po, ne = _orig_get_inputs(data)
                if "_is_paint_anything_anchor" in data:
                    sh["_is_paint_anything_anchor"] = bool(data["_is_paint_anything_anchor"])
                return sh, po, ne
            model.get_pipeline_inputs = _pa_get_inputs

    if args.prune_split_cache and args.task.endswith(":data_process"):
        model.pipe.units.append(_PruneSplitCacheUnit())
        print("[prune_split_cache] 已启用：仅缓存训练必需张量", flush=True)

    if args.task.endswith(":train"):
        _orig_forward = model.forward
        def _forward_with_ckpt_flags(data, inputs=None):
            if inputs is not None and isinstance(inputs, (tuple, list)) and isinstance(inputs[0], dict):
                inputs[0]["use_gradient_checkpointing"] = args.use_gradient_checkpointing
                inputs[0]["use_gradient_checkpointing_offload"] = args.use_gradient_checkpointing_offload
                inputs[0]["rand_device"] = model.pipe.device
            return _orig_forward(data, inputs=inputs)
        model.forward = _forward_with_ckpt_flags

    def _convert_state_dict(state_dict):
        if not args.align_to_opensource_format:
            return state_dict
        extra_prefixes = (
            "part_edit_color_adapter.",
            "part_edit_implicit_color_token.",
            "x_embedder.extra_proj.",
            "x_embedder.swatch_proj.",
            "x_embedder.color_mlp.",
            "part_edit_color_controlnet.",
        )
        extra_sd = {k: v for k, v in state_dict.items() if k.startswith(extra_prefixes)}
        lora_sd = {k: v for k, v in state_dict.items() if not k.startswith(extra_prefixes)}
        converted = flux_train.convert_lora_format(lora_sd) if lora_sd else {}
        converted.update(extra_sd)
        return converted

    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        state_dict_converter=_convert_state_dict,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
    )
    if args.start_step > 0:
        model_logger.num_steps = args.start_step

    def _atomic_save_model(acc, mdl, file_name):
        acc.wait_for_everyone()
        state_dict = acc.get_state_dict(mdl)
        if acc.is_main_process:
            state_dict = acc.unwrap_model(mdl).export_trainable_state_dict(
                state_dict, remove_prefix=model_logger.remove_prefix_in_ckpt
            )
            state_dict = model_logger.state_dict_converter(state_dict)
            os.makedirs(model_logger.output_path, exist_ok=True)
            final_path = os.path.join(model_logger.output_path, file_name)
            tmp_path = os.path.join(model_logger.output_path, f".tmp.{file_name}")
            acc.save(state_dict, tmp_path, safe_serialization=True)
            os.replace(tmp_path, final_path)
        acc.wait_for_everyone()

    model_logger.save_model = _atomic_save_model

    _resume_track = {
        "cur_epoch": int(args.start_epoch),
        "epoch_step_start": int(args.start_step),
        "steps_in_epoch": 0,
    }
    _steps_per_epoch = max(1, math.ceil(len(dataset) / max(1, int(accelerator.num_processes))))
    _total_steps = max(1, int(args.start_step) + int(args.num_epochs) * _steps_per_epoch)
    _progress = ProgressTracker(
        total_units=_total_steps,
        stage_name="train",
        progress_file=(Path(args.output_path) / "progress.json") if accelerator.is_main_process else None,
        completed_offset=int(args.start_step),
        extra={"num_processes": int(accelerator.num_processes), "num_epochs": int(args.num_epochs)},
    )
    _orig_on_step_end = model_logger.on_step_end
    _orig_on_epoch_end = model_logger.on_epoch_end

    def _wrapped_on_step_end(acc, mdl, save_steps=None, **kwargs):
        _orig_on_step_end(acc, mdl, save_steps, **kwargs)
        _resume_track["steps_in_epoch"] += 1
        if acc.is_main_process:
            cur_step = int(model_logger.num_steps)
            if cur_step == int(args.start_step) + 1 or cur_step % 10 == 0 or cur_step >= _total_steps:
                snap = _progress.update(cur_step, extra={"epoch": _resume_track["cur_epoch"]})
                print(_progress.format_line(snap), flush=True)
        if args.rolling_ckpt_steps > 0 and args.task.endswith(":train"):
            if _resume_track["steps_in_epoch"] % args.rolling_ckpt_steps == 0:
                model_logger.save_model(acc, mdl, "rolling_latest.safetensors")
                if acc.is_main_process:
                    meta_path = os.path.join(args.output_path, "rolling_meta.json")
                    tmp_meta = os.path.join(args.output_path, ".tmp.rolling_meta.json")
                    with open(tmp_meta, "w", encoding="utf-8") as mf:
                        json.dump(
                            {
                                "epoch_in_progress": _resume_track["cur_epoch"],
                                "last_completed_epoch": _resume_track["cur_epoch"] - 1,
                                "global_step": int(model_logger.num_steps),
                                "steps_in_epoch": int(_resume_track["steps_in_epoch"]),
                                "num_processes": int(acc.num_processes),
                                "checkpoint": "rolling_latest.safetensors",
                                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            },
                            mf,
                            indent=2,
                            ensure_ascii=False,
                        )
                    os.replace(tmp_meta, meta_path)

    def _wrapped_on_epoch_end(acc, mdl, ep):
        true_ep = int(ep) + int(args.start_epoch)
        _orig_on_epoch_end(acc, mdl, true_ep)
        if acc.is_main_process:
            snap = _progress.update(int(model_logger.num_steps), extra={"last_completed_epoch": true_ep})
            print(f"[epoch {true_ep + 1}/{int(args.start_epoch) + int(args.num_epochs)}] {_progress.format_line(snap)}", flush=True)
        if acc.is_main_process and args.task.endswith(":train"):
            os.makedirs(args.output_path, exist_ok=True)
            hist_path = os.path.join(args.output_path, "epoch_history.jsonl")
            rec = {
                "epoch": true_ep,
                "step_start": int(_resume_track["epoch_step_start"]),
                "step_end": int(model_logger.num_steps),
                "steps": int(_resume_track["steps_in_epoch"]),
                "num_processes": int(acc.num_processes),
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            with open(hist_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            meta_path = os.path.join(args.output_path, "rolling_meta.json")
            tmp_meta = os.path.join(args.output_path, ".tmp.rolling_meta.json")
            with open(tmp_meta, "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "epoch_in_progress": true_ep + 1,
                        "last_completed_epoch": true_ep,
                        "global_step": int(model_logger.num_steps),
                        "steps_in_epoch": 0,
                        "num_processes": int(acc.num_processes),
                        "checkpoint": f"epoch-{true_ep}.safetensors",
                        "saved_at": rec["saved_at"],
                    },
                    mf,
                    indent=2,
                    ensure_ascii=False,
                )
            os.replace(tmp_meta, meta_path)
        _resume_track["cur_epoch"] = true_ep + 1
        _resume_track["epoch_step_start"] = int(model_logger.num_steps)
        _resume_track["steps_in_epoch"] = 0

    model_logger.on_step_end = _wrapped_on_step_end
    model_logger.on_epoch_end = _wrapped_on_epoch_end

    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_train_start = time.time()
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
    if accelerator.is_main_process and args.task in ("sft", "sft:train"):
        total_wall_sec = time.time() - t_train_start
        steps_ran = max(1, int(model_logger.num_steps) - int(args.start_step))
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        perf = {
            "total_wall_sec": round(total_wall_sec, 2),
            "steps_ran": steps_ran,
            "sec_per_step": round(total_wall_sec / steps_ran, 4),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "peak_reserved_gb": round(peak_reserved_gb, 3),
            "memory_budget_gib": args.memory_budget_gib,
            "uncheckpointed_single_blocks": int(args.uncheckpointed_single_blocks),
            "num_processes": int(accelerator.num_processes),
        }
        os.makedirs(args.output_path, exist_ok=True)
        with open(os.path.join(args.output_path, "train_perf.json"), "w", encoding="utf-8") as pf:
            json.dump(perf, pf, indent=2, ensure_ascii=False)
        with open(os.path.join(args.output_path, "train_perf_history.jsonl"), "a", encoding="utf-8") as hf:
            hf.write(json.dumps({**perf, "start_epoch": int(args.start_epoch), "start_step": int(args.start_step)}, ensure_ascii=False) + "\n")
        _progress.update(int(model_logger.num_steps), status="completed")
        print(f"[perf] {perf}", flush=True)


if __name__ == "__main__":
    main()
