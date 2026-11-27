"""三大解耦改进模块单元测试（CPU 快速验证前向、反向、零初始化、权重保存与自动识别加载）。"""

import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from safetensors.torch import save_file

TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR.parent / "vendor" / "DiffSynth-Studio"))

import patch_part_edit_modules as m  # noqa: E402


def test_hex_to_color_vec():
    v_black = m.hex_to_color_vec("Recolor to #000000")
    assert v_black.shape == (1, 6)
    assert torch.allclose(v_black[0, :4], torch.zeros(4), atol=1e-4)

    v_white = m.hex_to_color_vec("Recolor to #FFFFFF")
    assert torch.allclose(v_white[0, :4], torch.ones(4), atol=1e-4)
    assert abs(float(v_white[0, 4])) < 1e-3 and abs(float(v_white[0, 5])) < 1e-3

    v_red = m.hex_to_color_vec("Recolor the part in the masked region to #FF0000")
    assert v_red[0, 0] == 1.0 and v_red[0, 1] == 0.0 and v_red[0, 2] == 0.0
    assert v_red[0, 4] > 0.5  # +a* (red)

    v_none = m.hex_to_color_vec("no hex here")
    assert v_none.shape == (1, 6)
    print("[PASS] test_hex_to_color_vec")


def test_grayscale_shading_extraction():
    h, w = 64, 64
    # 构造带强烈红色渐变（高光+阴影）的原图
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        arr[y, :, 0] = int(40 + 200 * (y / (h - 1)))  # 红色渐变
        arr[y, :, 1] = 10
        arr[y, :, 2] = 15
    src = Image.fromarray(arr, mode="RGB")

    msk_arr = np.zeros((h, w), dtype=np.uint8)
    msk_arr[16:48, 16:48] = 255
    msk = Image.fromarray(msk_arr, mode="L")

    shading = m.extract_grayscale_shading_image(src, msk, width=w, height=h, feather_radius=1.0)
    sh_arr = np.asarray(shading)
    assert sh_arr.shape == (h, w, 3)
    # 必须是严格无色灰度图 (R == G == B)
    assert np.array_equal(sh_arr[..., 0], sh_arr[..., 1])
    assert np.array_equal(sh_arr[..., 1], sh_arr[..., 2])
    # 掩码内部必须保留明暗梯度起伏
    inside_std = float(sh_arr[20:44, 20:44, 0].std())
    assert inside_std > 10.0, f"Expected shading contrast > 10, got {inside_std}"
    # 掩码外部应为均匀中性灰
    outside_std = float(sh_arr[0:10, 0:10, 0].std())
    assert outside_std < 1e-5
    print(f"[PASS] test_grayscale_shading_extraction (inside_std={inside_std:.2f})")


def test_boundary_loss_weight_map():
    h, w = 128, 128
    src_arr = np.full((h, w, 3), 100, dtype=np.uint8)
    tgt_arr = src_arr.copy()
    # 靶心 M_gt: 16x16 (占比 1.56% < 5%，应触发小部件自适应加权)
    tgt_arr[48:64, 48:64, :] = [220, 40, 180]
    # 粗掩码 M_coarse: 48x48 (覆盖靶心外围一圈外圈禁区)
    msk_arr = np.zeros((h, w), dtype=np.uint8)
    msk_arr[32:80, 32:80] = 255

    wmap = m.build_boundary_loss_weight_map(
        Image.fromarray(tgt_arr), Image.fromarray(src_arr), Image.fromarray(msk_arr),
        width=w, height=h, w_gt_base=5.0, w_gt_max=8.0, w_ring=4.0, w_bg=1.0,
    )
    assert wmap.shape == (1, 1, h // 8, w // 8)
    assert abs(float(wmap.mean().item()) - 1.0) < 1e-4

    # 验证三区域权重严格排序: gt > ring > bg
    val_gt = float(wmap[0, 0, 7, 7].item())
    val_ring = float(wmap[0, 0, 4, 4].item())
    val_bg = float(wmap[0, 0, 0, 0].item())
    assert val_gt > val_ring > val_bg, f"Expected gt({val_gt}) > ring({val_ring}) > bg({val_bg})"
    print(f"[PASS] test_boundary_loss_weight_map (gt={val_gt:.2f}, ring={val_ring:.2f}, bg={val_bg:.2f})")


def test_modules_forward_backward_and_checkpoint_roundtrip():
    class MockDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.x_embedder = nn.Linear(384, 32)
            self.context_embedder = nn.Linear(4096, 32)
            self.pooled_text_embedder = nn.Linear(768, 32)
            self.out_proj = nn.Linear(32, 64)

    class MockScheduler:
        timesteps = torch.tensor([500.0])

        def add_noise(self, x, noise, t):
            return 0.5 * x + 0.5 * noise

        def training_target(self, x, noise, t):
            return noise - x

        def training_weight(self, t):
            return torch.tensor(1.0)

    def mock_model_fn(dit, latents=None, fill_condition=None, prompt_emb=None, pooled_prompt_emb=None, text_ids=None, timestep=None, **kwargs):
        x = torch.cat([latents, fill_condition], dim=1)  # (B, 112, H, W)
        B, C, H, W = x.shape
        x_patch = x.view(B, C, H // 2, 2, W // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(B, (H // 2) * (W // 2), C * 4)
        h_img = dit.x_embedder(x_patch)
        h_txt = dit.context_embedder(prompt_emb).mean(dim=1, keepdim=True)
        h_pool = dit.pooled_text_embedder(pooled_prompt_emb).unsqueeze(1)
        out = dit.out_proj(h_img + h_txt + h_pool)  # (B, HW/4, 64)
        return out.view(B, H // 2, W // 2, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, 16, H, W)

    pipe = types.SimpleNamespace()
    pipe.dit = MockDiT()
    pipe.dit.requires_grad_(False)
    pipe.device = torch.device("cpu")
    pipe.torch_dtype = torch.float32
    pipe.units = []
    pipe.model_fn = mock_model_fn
    pipe.scheduler = MockScheduler()
    pipe.in_iteration_models = ("dit",)
    pipe.load_models_to_device = lambda names: None
    pipe.preprocess_image = lambda img: torch.zeros((1, 3, img.size[1], img.size[0]))
    pipe.vae_encoder = lambda x, **kw: torch.ones((1, 16, x.shape[2] // 8, x.shape[3] // 8)) * 0.25

    # 验证零初始化前基线输出
    latents = torch.randn(1, 16, 8, 8)
    fill_80 = torch.randn(1, 80, 8, 8)
    prompt_emb = torch.randn(1, 12, 4096)
    pooled_emb = torch.randn(1, 768)
    text_ids = torch.zeros(1, 12, 3)

    with torch.no_grad():
        base_out = mock_model_fn(
            pipe.dit, latents=latents, fill_condition=fill_80,
            prompt_emb=prompt_emb, pooled_prompt_emb=pooled_emb, text_ids=text_ids,
        )

    # 挂载三大模块
    m.attach_modules_to_pipe(
        pipe, use_color_cond=True, use_shading_cond=True, use_boundary_loss=True,
        color_num_tokens=4, color_num_freqs=8, add_preprocess_units=True, trainable=True,
    )
    assert len(pipe.units) == 3

    # 1. 验证 Step 0 零初始化行为（输出应与未加模块完全等价，除了 context mean 序列长度稀释）
    assert torch.allclose(pipe.dit.x_embedder.extra_proj.weight, torch.zeros_like(pipe.dit.x_embedder.extra_proj.weight))
    assert torch.allclose(pipe.dit.part_edit_color_adapter.token_proj.weight, torch.zeros_like(pipe.dit.part_edit_color_adapter.token_proj.weight))
    assert torch.allclose(pipe.dit.part_edit_color_adapter.pooled_proj.weight, torch.zeros_like(pipe.dit.part_edit_color_adapter.pooled_proj.weight))

    # 2. 跑完整 PipelineUnit 预处理 + Loss 前向与反向传播
    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    tgt = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))
    msk = Image.fromarray(np.full((64, 64), 255, dtype=np.uint8))

    inputs_shared = {
        "input_image": tgt,
        "flux_fill_image": img,
        "flux_fill_mask": msk,
        "height": 64,
        "width": 64,
        "input_latents": latents,
        "fill_condition": fill_80,
        "prompt_emb": prompt_emb,
        "pooled_prompt_emb": pooled_emb,
        "text_ids": text_ids,
    }
    inputs_posi = {"prompt": "Recolor the part in the masked region to #8A3A7C"}
    inputs_nega = {}

    for u in pipe.units:
        if u.take_over:
            inputs_shared, inputs_posi, inputs_nega = u.process(pipe, inputs_shared, inputs_posi, inputs_nega)
        else:
            res = u.process(pipe, flux_fill_image=img, flux_fill_mask=msk, height=64, width=64)
            inputs_shared.update(res)

    assert "target_color_vec" in inputs_shared
    assert "shading_latents" in inputs_shared and inputs_shared["shading_latents"].shape == (1, 16, 8, 8)
    assert "loss_weight_map" in inputs_shared and inputs_shared["loss_weight_map"].shape == (1, 1, 8, 8)

    loss = m.PartEditFlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi)
    loss.backward()

    assert pipe.dit.part_edit_color_adapter.token_proj.weight.grad is not None
    assert pipe.dit.part_edit_color_adapter.pooled_proj.weight.grad is not None
    assert pipe.dit.x_embedder.extra_proj.weight.grad is not None
    assert pipe.dit.x_embedder.base_embedder.weight.grad is None  # 预训练层保持冻结

    # 3. 验证 safetensors 保存 -> 自动检测 -> 加载闭环
    trainable_sd = {k: v.detach().clone() for k, v in pipe.dit.named_parameters() if v.requires_grad}
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "epoch-0.safetensors")
        save_file(trainable_sd, ckpt)
        info = m.inspect_checkpoint_modules(ckpt)
        assert info["has_color_cond"] is True
        assert info["has_shading_cond"] is True
        assert info["color_num_tokens"] == 4
        assert info["color_num_freqs"] == 8

        # 模拟推理加载
        pipe.load_lora = lambda dit, state_dict=None, alpha=1.0: None
        res = m.load_part_edit_checkpoint(pipe, ckpt, alpha=1.0)
        assert len(res["extra_keys"]) == len(trainable_sd)

    print(f"[PASS] test_modules_forward_backward_and_checkpoint_roundtrip (loss={loss.item():.4f}, extra_keys={len(trainable_sd)})")


def test_hex_to_lab_vec():
    import math

    # 纯黑 -> [0, 0, 0]
    black = m.hex_to_lab_vec("#000000", strict=True)
    assert black is not None and black.shape == (1, 3) and black.dtype == torch.float32
    assert torch.allclose(black, torch.zeros(1, 3), atol=1e-5), f"black={black}"

    # 纯白 D65 -> L*=100, a*≈0, b*≈0 -> [1, 0, 0]
    white = m.hex_to_lab_vec("#FFFFFF", strict=True)
    assert white is not None and torch.allclose(white, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-3), f"white={white}"

    # 典型纯红 #FF0000: D65 标准值约 L*=53.2329, a*=80.1093, b*=67.2201
    red = m.hex_to_lab_vec("Recolor car to #ff0000", strict=True)
    expected_red = torch.tensor([[53.2329 / 100.0, 80.1093 / 128.0, 67.2201 / 128.0]], dtype=torch.float32)
    assert red is not None and torch.allclose(red, expected_red, atol=1e-3), f"red={red} vs {expected_red}"

    # strict=True 遇到缺失或非法 HEX 必须抛出异常；strict=False 返回 None（不能兜底全黑）
    for bad_prompt in ["Recolor car to red", "Recolor to #GGGGGG", "Recolor to #12345", ""]:
        raised = False
        try:
            m.hex_to_lab_vec(bad_prompt, strict=True)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for strict=True on prompt={bad_prompt!r}"
        assert m.hex_to_lab_vec(bad_prompt, strict=False) is None

    print("[PASS] test_hex_to_lab_vec")


def test_pool_coarse_mask_to_tokens_nonsquare():
    import torch.nn.functional as F

    torch.manual_seed(0)
    # 对应原图 800x1200 -> VAE latent 100x150 -> token grid 50x75 (N=3750), batch=2
    b, h_lat, w_lat = 2, 100, 150
    latent_mask = torch.zeros(b, 1, h_lat, w_lat, dtype=torch.float32)
    latent_mask[0, 0, 10:35, 20:90] = 1.0
    latent_mask[1, 0, 5:16, 1:4] = 1.0  # 跨过 2x2 边界以测试部分覆盖率 (0.25/0.5/0.75/1.0)

    fill_80 = torch.zeros(b, 80, h_lat, w_lat, dtype=torch.bfloat16)
    fill_80[:, 16:80] = latent_mask.expand(-1, 64, -1, -1).to(torch.bfloat16)

    def patchify(x: torch.Tensor) -> torch.Tensor:
        bs, ch, hh, ww = x.shape
        x = x.view(bs, ch, hh // 2, 2, ww // 2, 2)
        return x.permute(0, 2, 4, 1, 3, 5).contiguous().view(bs, (hh // 2) * (ww // 2), ch * 4)

    tok_avg = m.pool_coarse_mask_to_tokens(fill_80, patchify_fn=None)
    tok_patch = m.pool_coarse_mask_to_tokens(fill_80, patchify_fn=patchify)
    ref = F.avg_pool2d(latent_mask, kernel_size=2, stride=2).flatten(2).transpose(1, 2)

    assert tok_avg.shape == (b, 50 * 75, 1)
    assert tok_patch.shape == (b, 50 * 75, 1)
    assert torch.allclose(tok_avg, ref, atol=1e-6, rtol=0)
    assert torch.allclose(tok_patch, ref, atol=1e-6, rtol=0)
    assert tok_patch.min().item() >= 0.0 and tok_patch.max().item() <= 1.0
    assert torch.any((tok_patch > 0.0) & (tok_patch < 1.0)), "Expected fractional boundary coverage"
    print("[PASS] test_pool_coarse_mask_to_tokens_nonsquare")


class _SCAMockDiT(nn.Module):
    def __init__(self, in_channels: int = 384, hidden_dim: int = 32):
        super().__init__()
        self.x_embedder = nn.Linear(in_channels, hidden_dim)
        self.block = nn.Linear(hidden_dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, 64)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.view(b, c, h // 2, 2, w // 2, 2)
        return x.permute(0, 2, 4, 1, 3, 5).contiguous().view(b, (h // 2) * (w // 2), c * 4)

    def unpatchify(self, tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, _ = tokens.shape
        x = tokens.view(b, h // 2, w // 2, 16, 2, 2)
        return x.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, 16, h, w)


def _sca_mock_model_fn(dit, latents=None, fill_condition=None, prompt_emb=None, pooled_prompt_emb=None, text_ids=None, **kwargs):
    b, _, h, w = latents.shape
    x_in = torch.cat([latents, fill_condition], dim=1) if fill_condition is not None else latents
    tokens = dit.patchify(x_in)
    feat = dit.x_embedder(tokens)
    out_tok = dit.proj_out(torch.tanh(dit.block(feat)))
    return dit.unpatchify(out_tok, h, w)


def test_sca_unit_zero_init_mask_grad_and_checkpoint_roundtrip():
    torch.manual_seed(42)
    base_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)

    # 非正方形图像 64x96 (latent 8x12 -> 4x6 tokens, N=24), batch=2
    b, h_lat, w_lat = 2, 8, 12
    latents = torch.randn(b, 16, h_lat, w_lat)
    mask_lat = torch.zeros(b, 1, h_lat, w_lat)
    mask_lat[0, 0, 2:6, 2:8] = 1.0
    mask_lat[1, 0, 0:4, 6:10] = 1.0

    fill_cond = torch.zeros(b, 80, h_lat, w_lat)
    fill_cond[:, :16] = torch.randn(b, 16, h_lat, w_lat)
    fill_cond[:, 16:80] = mask_lat.expand(-1, 64, -1, -1)

    # 1. 基线（关闭 SCA）
    with torch.no_grad():
        baseline_out = _sca_mock_model_fn(base_dit, latents=latents, fill_condition=fill_cond)

    # 2. 互斥开关校验
    dummy_pipe = types.SimpleNamespace(
        dit=_SCAMockDiT(in_channels=384, hidden_dim=32),
        model_fn=_sca_mock_model_fn,
        units=[],
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    raised_mutex = False
    try:
        m.attach_modules_to_pipe(dummy_pipe, use_spatial_color_cond=True, use_color_cond=True)
    except ValueError:
        raised_mutex = True
    assert raised_mutex, "Expected ValueError when combining use_spatial_color_cond with use_color_cond"

    # 复制完全相同的 base 权重，验证 SCA 零初始化下 step=0 与基线输出严格一致
    sca_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)
    sca_dit.load_state_dict(base_dit.state_dict())
    pipe = types.SimpleNamespace(
        dit=sca_dit,
        model_fn=_sca_mock_model_fn,
        units=[],
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    m.attach_modules_to_pipe(pipe, use_spatial_color_cond=True, trainable=True, strict_spatial_hex=True)
    pipe.dit.x_embedder.base_embedder.requires_grad_(False)
    pipe.dit.block.requires_grad_(False)
    pipe.dit.proj_out.requires_grad_(False)

    # 参数量验证: (3*128+128) + (128*32+32) = 512 + 4128 = 4640
    mlp_params = sum(p.numel() for p in pipe.dit.x_embedder.color_mlp.parameters())
    assert mlp_params == 3 * 128 + 128 + 128 * 32 + 32
    assert isinstance(pipe.units[-1], m.PartEditSpatialColorUnit)

    # Unit 测试（阳性写 spatial_color_vec，阴性不写；strict=False 缺失 hex 不写且不兜底）
    s_in, p_in, n_in = pipe.units[-1].process(pipe, {}, {"prompt": "Recolor to #FF3366"}, {"prompt": ""})
    assert "spatial_color_vec" in p_in and "spatial_color_vec" not in n_in

    color_batch = torch.cat([m.hex_to_lab_vec("#FF3366"), m.hex_to_lab_vec("#1188EE")], dim=0)
    with torch.no_grad():
        out_step0 = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_cond, spatial_color_vec=color_batch)
    assert torch.allclose(out_step0, baseline_out, atol=1e-7, rtol=0), "Zero-init step 0 must match baseline"

    # 验证关闭/无 HEX（spatial_color_vec=None）也严格等价于基线
    with torch.no_grad():
        out_no_vec = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_cond, spatial_color_vec=None)
    assert torch.allclose(out_no_vec, baseline_out, atol=1e-7, rtol=0)

    # 3. 连续 2 步优化：第 1 步末层线性层先收到梯度并更新，第 2 步第一层线性层收到非零梯度并更新
    opt = torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=1e-2)
    target = torch.randn_like(baseline_out)
    init_w0 = pipe.dit.x_embedder.color_mlp[0].weight.detach().clone()
    init_w2 = pipe.dit.x_embedder.color_mlp[2].weight.detach().clone()

    for step in range(2):
        opt.zero_grad()
        pred = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_cond, spatial_color_vec=color_batch)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        g0 = pipe.dit.x_embedder.color_mlp[0].weight.grad
        g2 = pipe.dit.x_embedder.color_mlp[2].weight.grad
        assert g2 is not None and g2.abs().max().item() > 0.0, f"step {step}: final layer grad should be non-zero"
        if step == 1:
            assert g0 is not None and g0.abs().max().item() > 0.0, "step 1: first layer grad must become non-zero"
        opt.step()

    assert not torch.equal(pipe.dit.x_embedder.color_mlp[0].weight, init_w0)
    assert not torch.equal(pipe.dit.x_embedder.color_mlp[2].weight, init_w2)
    # _active_color_vec / _active_token_mask 在 forward 后必须被清空
    assert pipe.dit.x_embedder._active_color_vec is None
    assert pipe.dit.x_embedder._active_token_mask is None

    # 4. Mask=0 / Mask=1 / 局部 Mask 的空间作用域行为校验
    fill_zero_mask = fill_cond.clone()
    fill_zero_mask[:, 16:80] = 0.0
    fill_one_mask = fill_cond.clone()
    fill_one_mask[:, 16:80] = 1.0

    with torch.no_grad():
        x_pack = torch.cat([latents, fill_cond], dim=1)
        tok = pipe.dit.patchify(x_pack)
        base_feat = pipe.dit.x_embedder.base_embedder(tok)

        # 全 0 mask 下，x_embedder 输出与 base_embedder 完全相等，且最终输出与关闭 color_vec 完全相等
        pipe.dit.x_embedder.set_active_cond(color_batch, m.pool_coarse_mask_to_tokens(fill_zero_mask, pipe.dit.patchify))
        feat_zero = pipe.dit.x_embedder(tok)
        pipe.dit.x_embedder.clear_active_cond()
        assert torch.allclose(feat_zero, base_feat, atol=1e-7, rtol=0)

        out_zero_mask = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_zero_mask, spatial_color_vec=color_batch)
        out_zero_no_vec = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_zero_mask, spatial_color_vec=None)
        assert torch.allclose(out_zero_mask, out_zero_no_vec, atol=1e-7, rtol=0)

        # 全 1 mask 下，所有 token 均有相同非零颜色偏移 e_c
        pipe.dit.x_embedder.set_active_cond(color_batch, m.pool_coarse_mask_to_tokens(fill_one_mask, pipe.dit.patchify))
        feat_one = pipe.dit.x_embedder(tok)
        pipe.dit.x_embedder.clear_active_cond()
        diff_one = feat_one - base_feat
        assert diff_one.abs().max().item() > 1e-4
        assert torch.allclose(diff_one, diff_one[:, :1, :].expand_as(diff_one), atol=1e-6)

        # 局部 mask 下，mask=0 的 token 残差为 0，mask=1 的 token 残差非 0
        tok_mask = m.pool_coarse_mask_to_tokens(fill_cond, pipe.dit.patchify)
        pipe.dit.x_embedder.set_active_cond(color_batch, tok_mask)
        feat_local = pipe.dit.x_embedder(tok)
        pipe.dit.x_embedder.clear_active_cond()
        diff_local = feat_local - base_feat
        bg_idx = tok_mask[0, :, 0] == 0.0
        fg_idx = tok_mask[0, :, 0] == 1.0
        assert bg_idx.any() and fg_idx.any()
        assert torch.allclose(diff_local[0, bg_idx], torch.zeros_like(diff_local[0, bg_idx]), atol=1e-7)
        assert diff_local[0, fg_idx].abs().max().item() > 1e-4

        out_trained = pipe.model_fn(pipe.dit, latents=latents, fill_condition=fill_cond, spatial_color_vec=color_batch)

    # 5. Safetensors 保存 -> 自动检测 -> 重载 -> 确定性推理严格一致
    trainable_sd = {k: v.detach().clone() for k, v in pipe.dit.named_parameters() if v.requires_grad}
    assert sorted(trainable_sd.keys()) == [
        "x_embedder.color_mlp.0.bias",
        "x_embedder.color_mlp.0.weight",
        "x_embedder.color_mlp.2.bias",
        "x_embedder.color_mlp.2.weight",
    ]
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "epoch-0.safetensors")
        save_file(trainable_sd, ckpt)
        info = m.inspect_checkpoint_modules(ckpt)
        assert info["has_spatial_color_cond"] is True
        assert info["has_color_cond"] is False
        assert info["has_shading_cond"] is False

        reload_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)
        reload_dit.load_state_dict(base_dit.state_dict())
        reload_pipe = types.SimpleNamespace(
            dit=reload_dit,
            model_fn=_sca_mock_model_fn,
            units=[],
            device=torch.device("cpu"),
            torch_dtype=torch.float32,
        )
        m.attach_modules_to_pipe(
            reload_pipe,
            use_spatial_color_cond=bool(info["has_spatial_color_cond"]),
            trainable=False,
            strict_spatial_hex=False,
        )
        reload_pipe.load_lora = lambda dit, state_dict=None, alpha=1.0: None
        res = m.load_part_edit_checkpoint(reload_pipe, ckpt, alpha=1.0)
        assert len(res["extra_keys"]) == 4

        with torch.no_grad():
            out_reloaded = reload_pipe.model_fn(
                reload_pipe.dit, latents=latents, fill_condition=fill_cond, spatial_color_vec=color_batch
            )
        assert torch.allclose(out_reloaded, out_trained, atol=1e-7, rtol=0)

        # strict_spatial_hex=False 下，无 HEX 返回 None 且不注入 color residual
        _, p_nohex, _ = reload_pipe.units[-1].process(reload_pipe, {}, {"prompt": "No hex here"}, {"prompt": ""})
        assert "spatial_color_vec" not in p_nohex

        # sca_override_color_vec 机制验证接口校验
        reload_pipe.sca_override_color_vec = m.hex_to_lab_vec("#00AAFF", strict=True)
        _, p_ovr, n_ovr = reload_pipe.units[-1].process(reload_pipe, {}, {"prompt": "Recolor to #FF3366"}, {"prompt": ""})
        assert torch.allclose(p_ovr["spatial_color_vec"], reload_pipe.sca_override_color_vec)
        assert "spatial_color_vec" not in n_ovr

    print("[PASS] test_sca_unit_zero_init_mask_grad_and_checkpoint_roundtrip")


def test_sca_v2_shading_extraction_and_nonsquare_alignment():
    # 非正方形 80x112 -> 10x14 latent -> 5x7 tokens (N=35)
    h, w = 80, 112
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        arr[y, :, 0] = int(40 + 180 * (y / (h - 1)))
        arr[y, :, 1] = int(30 + 140 * (y / (h - 1)))
        arr[y, :, 2] = 60
    src = Image.fromarray(arr, mode="RGB")

    msk_arr = np.zeros((h, w), dtype=np.uint8)
    # 局部覆盖：第 0 行 token 仅覆盖下半 8px；第 1-3 行完整覆盖；第 4 行全 0
    msk_arr[8:64, 16:96] = 255
    msk = Image.fromarray(msk_arr, mode="L")

    s_tok = m.extract_spatial_shading_tokens(src, msk, width=w, height=h)
    assert s_tok.shape == (1, (h // 16) * (w // 16), 1)
    assert s_tok.dtype == torch.float32

    # 校验与 FluxDiT.patchify 顺序一致（构造 16x16 像素块 -> 8x8 -> 2x2 patchify）
    s_grid = s_tok.view(1, h // 16, w // 16)
    # 第 4 行完全在 Mask 外部，S_token 必须严格为 0
    assert torch.all(s_grid[0, 4, :] == 0.0), f"Outside mask S_token must be 0, got {s_grid[0, 4, :]}"
    # 第 0, 1 列 (<16px) 与第 6 列 (>=96px) 完全在 Mask 外部，S_token 必须严格为 0
    assert torch.all(s_grid[0, :, 0] == 0.0)
    assert torch.all(s_grid[0, :, 6] == 0.0)
    # 垂向明度由暗变亮，Masked 内顶部 S_token < 中部 < 底部
    assert float(s_grid[0, 0, 3]) < float(s_grid[0, 2, 3]) < float(s_grid[0, 3, 3])
    # 相对中位数居中：Mask 内部 S_token 均值接近 0（范围在 [-1, 1] 内）
    assert s_tok.min().item() >= -1.0 and s_tok.max().item() <= 1.0

    # 与实际 3072 隐维理论参数量校验：4*128 + 128 + 128*3072 + 3072 = 396928
    v2_full = m.SpatialColorXEmbedder(nn.Linear(384, 3072), hidden_dim=3072, in_dim=4)
    assert sum(p.numel() for p in v2_full.color_mlp.parameters()) == 396928
    print("[PASS] test_sca_v2_shading_extraction_and_nonsquare_alignment")


def test_sca_v2_all_five_checks_and_ablation():
    torch.manual_seed(123)
    base_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)

    # 非正方形 96x128 -> latent 12x16 -> 6x8 tokens (N=48), batch=2
    b, h_img, w_img = 2, 96, 128
    h_lat, w_lat = h_img // 8, w_img // 8
    latents = torch.randn(b, 16, h_lat, w_lat)
    mask_lat = torch.zeros(b, 1, h_lat, w_lat)
    mask_lat[0, 0, 2:8, 4:12] = 1.0
    mask_lat[1, 0, 4:10, 2:10] = 1.0

    fill_cond = torch.zeros(b, 80, h_lat, w_lat)
    fill_cond[:, :16] = torch.randn(b, 16, h_lat, w_lat)
    fill_cond[:, 16:80] = mask_lat.expand(-1, 64, -1, -1)

    s_tokens = torch.zeros(b, (h_img // 16) * (w_img // 16), 1)
    # 给 Mask 内不同 Token 赋予差异化相对明度（如 -0.25 到 +0.25）
    tok_mask_ref = m.pool_coarse_mask_to_tokens(fill_cond, base_dit.patchify)
    fg0 = tok_mask_ref[0, :, 0] > 0
    fg1 = tok_mask_ref[1, :, 0] > 0
    s_tokens[0, fg0, 0] = torch.linspace(-0.25, 0.25, int(fg0.sum().item()))
    s_tokens[1, fg1, 0] = torch.linspace(0.20, -0.20, int(fg1.sum().item()))

    with torch.no_grad():
        baseline_out = _sca_mock_model_fn(base_dit, latents=latents, fill_condition=fill_cond)

    # 互斥校验：V1 与 V2 不能同时启用，V2 也不能与 ColorAdapter 等同时启用
    for kwargs in (
        {"use_spatial_color_cond": True, "use_spatial_color_v2": True},
        {"use_spatial_color_v2": True, "use_color_cond": True},
    ):
        dummy_pipe = types.SimpleNamespace(
            dit=_SCAMockDiT(in_channels=384, hidden_dim=32),
            model_fn=_sca_mock_model_fn,
            units=[],
            device=torch.device("cpu"),
            torch_dtype=torch.float32,
        )
        raised = False
        try:
            m.attach_modules_to_pipe(dummy_pipe, **kwargs)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {kwargs}"

    v2_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)
    v2_dit.load_state_dict(base_dit.state_dict())
    pipe = types.SimpleNamespace(
        dit=v2_dit,
        model_fn=_sca_mock_model_fn,
        units=[],
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
    )
    m.attach_modules_to_pipe(pipe, use_spatial_color_v2=True, trainable=True, strict_spatial_hex=True)
    pipe.dit.x_embedder.base_embedder.requires_grad_(False)
    pipe.dit.block.requires_grad_(False)
    pipe.dit.proj_out.requires_grad_(False)

    assert len(pipe.units) == 2
    assert isinstance(pipe.units[0], m.PartEditSpatialColorUnit)
    assert isinstance(pipe.units[1], m.PartEditSpatialShadingUnit)

    # Check 1: 零初始化时，V2 前向结果与关闭 SCA 时严格一致
    color_batch = torch.cat([m.hex_to_lab_vec("#FF3366"), m.hex_to_lab_vec("#1188EE")], dim=0)
    with torch.no_grad():
        out_step0 = pipe.model_fn(
            pipe.dit, latents=latents, fill_condition=fill_cond,
            spatial_color_vec=color_batch, spatial_shading_tokens=s_tokens,
        )
    assert torch.allclose(out_step0, baseline_out, atol=1e-7, rtol=0), "V2 zero-init must match baseline"

    # Check 4: SCA-V2 参数获得非零梯度并被优化器更新，base_embedder 保持冻结
    opt = torch.optim.AdamW([p for p in pipe.dit.parameters() if p.requires_grad], lr=2e-2)
    target = torch.randn_like(baseline_out)
    init_w0 = pipe.dit.x_embedder.color_mlp[0].weight.detach().clone()
    init_w2 = pipe.dit.x_embedder.color_mlp[2].weight.detach().clone()

    for step in range(2):
        opt.zero_grad()
        pred = pipe.model_fn(
            pipe.dit, latents=latents, fill_condition=fill_cond,
            spatial_color_vec=color_batch, spatial_shading_tokens=s_tokens,
        )
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        g0 = pipe.dit.x_embedder.color_mlp[0].weight.grad
        g2 = pipe.dit.x_embedder.color_mlp[2].weight.grad
        assert g2 is not None and g2.abs().max().item() > 0.0
        if step == 1:
            assert g0 is not None and g0.abs().max().item() > 0.0
        assert pipe.dit.x_embedder.base_embedder.weight.grad is None
        opt.step()

    assert not torch.equal(pipe.dit.x_embedder.color_mlp[0].weight, init_w0)
    assert not torch.equal(pipe.dit.x_embedder.color_mlp[2].weight, init_w2)
    assert pipe.dit.x_embedder._active_shading_tokens is None

    # Check 2 & Check 3: Mask 外部残差严格为 0；相同目标颜色 + 不同 S_token 产生不同 color_features
    with torch.no_grad():
        x_pack = torch.cat([latents, fill_cond], dim=1)
        tok = pipe.dit.patchify(x_pack)
        base_feat = pipe.dit.x_embedder.base_embedder(tok)
        pipe.dit.x_embedder.set_active_cond(color_batch, tok_mask_ref, shading_tokens=s_tokens)
        feat_v2 = pipe.dit.x_embedder(tok)
        pipe.dit.x_embedder.clear_active_cond()
        diff_v2 = feat_v2 - base_feat

        bg_idx = tok_mask_ref[0, :, 0] == 0.0
        fg_idx = tok_mask_ref[0, :, 0] == 1.0
        assert bg_idx.any() and fg_idx.any()
        assert torch.allclose(diff_v2[0, bg_idx], torch.zeros_like(diff_v2[0, bg_idx]), atol=1e-7, rtol=0)

        fg_diffs = diff_v2[0, fg_idx]  # (N_fg, D) 相同 HEX、不同 S_token 应互不相同
        max_token_spread = float((fg_diffs - fg_diffs[:1]).abs().max().item())
        assert max_token_spread > 1e-4, f"Expected shading-dependent token features, got spread={max_token_spread}"

        out_trained = pipe.model_fn(
            pipe.dit, latents=latents, fill_condition=fill_cond,
            spatial_color_vec=color_batch, spatial_shading_tokens=s_tokens,
        )

    # Check 5: 保存 -> 自动检测为 V2 -> 重载一致性
    trainable_sd = {k: v.detach().clone() for k, v in pipe.dit.named_parameters() if v.requires_grad}
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "epoch-0.safetensors")
        save_file(trainable_sd, ckpt)
        info = m.inspect_checkpoint_modules(ckpt)
        assert info["has_spatial_color_v2"] is True
        assert info["has_spatial_color_cond"] is False
        assert info["spatial_color_version"] == "v2"

        reload_dit = _SCAMockDiT(in_channels=384, hidden_dim=32)
        reload_dit.load_state_dict(base_dit.state_dict())
        reload_pipe = types.SimpleNamespace(
            dit=reload_dit,
            model_fn=_sca_mock_model_fn,
            units=[],
            device=torch.device("cpu"),
            torch_dtype=torch.float32,
        )
        m.attach_modules_to_pipe(
            reload_pipe,
            use_spatial_color_v2=bool(info["has_spatial_color_v2"]),
            trainable=False,
            strict_spatial_hex=False,
        )
        reload_pipe.load_lora = lambda dit, state_dict=None, alpha=1.0: None
        res = m.load_part_edit_checkpoint(reload_pipe, ckpt, alpha=1.0)
        assert len(res["extra_keys"]) == 4

        with torch.no_grad():
            out_reloaded = reload_pipe.model_fn(
                reload_pipe.dit, latents=latents, fill_condition=fill_cond,
                spatial_color_vec=color_batch, spatial_shading_tokens=s_tokens,
            )
        assert torch.allclose(out_reloaded, out_trained, atol=1e-7, rtol=0)

        # Stage 2 消融检查：normal / zero / shuffle
        s_zero = m.apply_shading_ablation_mode(s_tokens, tok_mask_ref, mode="zero", seed=7)
        assert torch.all(s_zero == 0.0)
        s_shuf = m.apply_shading_ablation_mode(s_tokens, tok_mask_ref, mode="shuffle", seed=7)
        assert torch.allclose(s_shuf[0, bg_idx], torch.zeros_like(s_shuf[0, bg_idx]))
        assert not torch.allclose(s_shuf[0, fg_idx], s_tokens[0, fg_idx])
        assert torch.allclose(torch.sort(s_shuf[0, fg_idx, 0]).values, torch.sort(s_tokens[0, fg_idx, 0]).values)

    print("[PASS] test_sca_v2_all_five_checks_and_ablation")


def test_sca_v2_resume_restores_lora_and_color_mlp():
    from safetensors.torch import save_file
    from peft import LoraConfig, inject_adapter_in_model
    from diffsynth.utils.lora.flux import FluxLoRAConverter, FluxLoRALoader

    # 构建一个与 FLUX DiT 同构命名的轻量模块，验证 --align_to_opensource_format 保存后的权重
    # 通过 FluxLoRALoader + mapping_lora_state_dict + load_extra_module_weights 能 100% 无损恢复（含 color_mlp）
    class _ResumeMockDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.x_embedder = nn.Linear(16, 32)
            self.blocks = nn.ModuleList([nn.Module()])
            self.blocks[0].attn = nn.Module()
            self.blocks[0].attn.a_to_qkv = nn.Linear(32, 96, bias=False)
            self.single_blocks = nn.ModuleList([nn.Module()])
            self.single_blocks[0].proj_out = nn.Linear(32, 32, bias=False)

    def _build_pipe(trainable: bool):
        dit = _ResumeMockDiT()
        lora_cfg = LoraConfig(r=4, lora_alpha=4, target_modules=["a_to_qkv", "proj_out"])
        dit = inject_adapter_in_model(lora_cfg, dit)
        p = types.SimpleNamespace(dit=dit, model_fn=_sca_mock_model_fn, units=[], device=torch.device("cpu"), torch_dtype=torch.float32)
        m.attach_modules_to_pipe(p, use_spatial_color_v2=True, trainable=trainable, strict_spatial_hex=False)
        return p

    src_pipe = _build_pipe(trainable=True)
    with torch.no_grad():
        for name, p in src_pipe.dit.named_parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.1)

    extra_prefixes = ("part_edit_color_adapter.", "x_embedder.extra_proj.", "x_embedder.color_mlp.")
    raw_trainable = {k: v.detach().clone() for k, v in src_pipe.dit.named_parameters() if v.requires_grad}
    extra_sd = {k: v for k, v in raw_trainable.items() if k.startswith(extra_prefixes)}
    lora_sd = {k: v for k, v in raw_trainable.items() if not k.startswith(extra_prefixes)}
    converted = FluxLoRAConverter.align_to_opensource_format(lora_sd)
    converted.update(extra_sd)

    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "rolling_latest.safetensors")
        save_file(converted, ckpt)

        dst_pipe = _build_pipe(trainable=True)
        # 确保恢复前 dst_pipe 权重与 src_pipe 不同
        assert not torch.equal(dst_pipe.dit.x_embedder.color_mlp[0].weight, src_pipe.dit.x_embedder.color_mlp[0].weight)

        # 按 FluxTrainingModule (--lora_checkpoint) + train.py (load_extra_module_weights) 完全相同链路恢复
        from safetensors.torch import load_file
        loaded = load_file(ckpt, device="cpu")
        lora_conv = FluxLoRALoader(device="cpu", torch_dtype=torch.float32).convert_state_dict(loaded)
        lora_mapped = {}
        for k, v in lora_conv.items():
            if "lora_A.weight" in k or "lora_B.weight" in k:
                lora_mapped[k.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight")] = v
        dst_pipe.dit.load_state_dict(lora_mapped, strict=False)
        restored_extra = m.load_extra_module_weights(dst_pipe, ckpt)
        assert len(restored_extra) == 4, f"Expected 4 color_mlp tensors, got {restored_extra}"

        for name, p_src in src_pipe.dit.named_parameters():
            if p_src.requires_grad:
                p_dst = dict(dst_pipe.dit.named_parameters())[name]
                assert torch.allclose(p_dst, p_src, atol=1e-7, rtol=0), f"Mismatch after resume on {name}"

    print("[PASS] test_sca_v2_resume_restores_lora_and_color_mlp")


if __name__ == "__main__":
    test_hex_to_color_vec()
    test_grayscale_shading_extraction()
    test_boundary_loss_weight_map()
    test_modules_forward_backward_and_checkpoint_roundtrip()
    test_hex_to_lab_vec()
    test_pool_coarse_mask_to_tokens_nonsquare()
    test_sca_unit_zero_init_mask_grad_and_checkpoint_roundtrip()
    test_sca_v2_shading_extraction_and_nonsquare_alignment()
    test_sca_v2_all_five_checks_and_ablation()
    test_sca_v2_resume_restores_lora_and_color_mlp()
    print("ALL TESTS PASSED!")
