"""指标自检（无需数据集）。  python test_metrics.py [--device cuda] [--parity]

1. CIEDE2000 对 Sharma 官方 34 组参考值（metrics_core.tests）
2. 对照实验：
   - 预测==原图（零编辑）：IoU=0, Recall=0, LPIPS_non_target=0
   - 预测==期望图（oracle）：deltaE00_reference=0, PSNR=inf, 非目标 LPIPS=0
   - 只在 GT 内改成目标色：IoU/Precision/Recall≈1, deltaE00_target≈0, 非目标 LPIPS=0
   - 在 GT 外也改色：Precision<1，LPIPS_non_target>0
3. --parity：与 torchmetrics 的 LPIPS 数值对拍（需要装有 torchmetrics 的环境，如 envs/sam3d）
"""
import argparse
import math

import numpy as np

import metrics_core as core
import evaluate as ev


def make_case(h=192, w=256, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 / w), (yy * 255 / h), ((xx + yy) * 255 / (h + w))], -1)
    base = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    gt = np.zeros((h, w), bool)
    gt[50:150, 60:200] = True
    target = [200, 40, 40]
    expected = base.copy()
    expected[gt] = target
    return base, expected, gt, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--parity", action="store_true")
    args = ap.parse_args()

    print("CIEDE2000 / scope / SSIM 基础自检:", core.tests())

    import torch
    from lpips_local import LPIPSAlex
    dev = args.device if torch.cuda.is_available() else "cpu"
    net = LPIPSAlex(device=dev)
    orig, expected, gt, target = make_case()

    zero = ev.scalar_metrics(orig, orig, expected, gt, target, net)
    assert zero["iou"] == 0 and zero["recall"] == 0 and zero["COR"] == 0 and zero["LPIPS_non_target"] < 1e-6, zero
    print("OK 零编辑: IoU=0, COR=0, LPIPS_non_target=0")

    oracle = ev.scalar_metrics(expected, orig, expected, gt, target, net)
    assert oracle["deltaE00_reference"] < 1e-9 and math.isinf(oracle["PSNR_target_dB"]), oracle
    assert oracle["LPIPS_non_target"] < 1e-6 and oracle["deltaE00_target"] < 1e-3 and oracle["COR"] == 0, oracle
    print("OK oracle: ΔE_ref=0, PSNR=inf, LPIPS_non_target=0, ΔE_target=%.3f, COR=0, IoU=%.3f" % (oracle["deltaE00_target"], oracle["iou"]))

    assert oracle["iou"] > 0.99 and oracle["precision"] > 0.99 and oracle["recall"] > 0.99, oracle

    leaky = expected.copy()
    leaky[10:40, 10:50] = [0, 255, 0]          # GT 外误改 (30*40=1200 px; GT=100*140=14000 px)
    r = ev.scalar_metrics(leaky, orig, expected, gt, target, net)
    expected_cor = 1200.0 / 14000.0
    assert r["precision"] < 1 and abs(r["COR"] - expected_cor) < 1e-6 and r["LPIPS_non_target"] > 1e-3, r
    print("OK 误改GT外: precision=%.3f, COR=%.4f, LPIPS_non_target=%.4f" % (r["precision"], r["COR"], r["LPIPS_non_target"]))

    # 验证小部件（腐蚀后为空）自动退回未腐蚀 GT 像素 + 抗阴影 MeanShift 分位数提色
    tiny_gt = np.zeros_like(gt)
    tiny_gt[10:13, 10:18] = True  # 3x8=24 px，5x5 腐蚀后为空
    tiny_img = orig.copy()
    tiny_img[tiny_gt] = [30, 180, 90]
    rep_tiny, dom_r, k_tiny = core.cluster_part_color(tiny_img, tiny_gt)
    assert rep_tiny == (30, 180, 90) and dom_r == 1.0 and k_tiny == 1, (rep_tiny, dom_r, k_tiny)
    print("OK 小部件退回未腐蚀 GT MeanShift 聚类:", rep_tiny)

    noisy = expected.copy()
    noisy[60:80, 70:90] = 128
    r_noisy = ev.scalar_metrics(noisy, orig, expected, gt, target, net)
    s = ev.summarize([dict(r, gt_source="gt"), dict(r_noisy, gt_source="gt")])
    assert s["cases"] == 2 and "PSNR_target_dB_CI95_low" in s and s["PSNR_exact_matches"] == 1
    print("OK summarize")

    if args.parity:
        from torchmetrics.functional.image.lpips import _LPIPS
        ref = _LPIPS(net="alex", spatial=True).eval().to(dev)
        a = (np.random.default_rng(1).random((200, 300, 3)) * 255).astype(np.uint8)
        b = (np.random.default_rng(2).random((200, 300, 3)) * 255).astype(np.uint8)
        t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().to(dev) / 255
        with torch.inference_mode():
            want = ref(t(a), t(b), normalize=True)[0, 0].cpu().numpy()
        got = net.spatial(a, b)
        err = float(np.abs(want - got).max())
        print("LPIPS 与 torchmetrics 最大绝对误差:", err)
        assert err < 1e-4, err
    print("ALL PASSED")


if __name__ == "__main__":
    main()
