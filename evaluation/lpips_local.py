"""自包含的 LPIPS（AlexNet, v0.1, 空间图版本），不依赖 torchmetrics / lpips 包。

与 torchmetrics 的 `_LPIPS(net='alex', spatial=True)` 数值等价（见 test_metrics.py 的对拍说明），
权重来自 $PART_EDIT_RESOURCES/models/metrics：
    alexnet-owt-7be5be79.pth   torchvision AlexNet ImageNet 主干
    lpips_alex_lin.pth         LPIPS 官方线性校准层

用法：
    net = LPIPSAlex(device="cuda")
    dist_map = net.spatial(img_a_uint8, img_b_uint8)   # HxW float32 数组
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os


def metric_assets():
    root = os.environ.get("PART_EDIT_RESOURCES")
    if not root or not Path(root).is_absolute():
        raise ValueError("Set PART_EDIT_RESOURCES to an absolute path for metric weights")
    return Path(root) / "models" / "metrics"
_CHNS = [64, 192, 384, 256, 256]
_SLICES = [(0, 2), (2, 5), (5, 8), (8, 10), (10, 12)]  # AlexNet.features 的 5 个 relu 输出


class LPIPSAlex(nn.Module):
    def __init__(self, device="cuda", backbone=None, lin=None):
        super().__init__()
        import torchvision
        net = torchvision.models.alexnet(weights=None)
        net.load_state_dict(torch.load(backbone or metric_assets() / "alexnet-owt-7be5be79.pth", map_location="cpu"))
        self.features = net.features.eval()
        self.lins = nn.ModuleList([nn.Conv2d(c, 1, 1, stride=1, padding=0, bias=False) for c in _CHNS])
        sd = torch.load(lin or metric_assets() / "lpips_alex_lin.pth", map_location="cpu")
        for k in range(5):
            self.lins[k].weight.data.copy_(sd[f"lin{k}.model.1.weight"])
        self.register_buffer("shift", torch.tensor([-.030, -.088, -.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([.458, .448, .450]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval().to(device)
        self.device = device

    @staticmethod
    def _unit(x, eps=1e-10):
        return x / (torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + eps)

    def _feats(self, x):
        outs, h = [], x
        for a, b in _SLICES:
            for i in range(a, b):
                h = self.features[i](h)
            outs.append(h)
        return outs

    @torch.inference_mode()
    def forward(self, a, b):
        """a, b: Bx3xHxW，取值 [0,1]。返回 Bx1xHxW 空间距离图。"""
        a = (2 * a - 1 - self.shift) / self.scale
        b = (2 * b - 1 - self.shift) / self.scale
        fa, fb = self._feats(a), self._feats(b)
        out = 0
        for k in range(5):
            d = (self._unit(fa[k]) - self._unit(fb[k])) ** 2
            out = out + F.interpolate(self.lins[k](d), size=a.shape[2:], mode="bilinear", align_corners=False)
        return out

    def spatial(self, img_a, img_b):
        """uint8 HxWx3 两张图 → HxW float32 距离图。"""
        def prep(x):
            return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(self.device) / 255.
        return self.forward(prep(img_a), prep(img_b))[0, 0].float().cpu().numpy()
