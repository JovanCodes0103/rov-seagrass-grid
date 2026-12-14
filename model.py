#!/usr/bin/env python3
"""GridNet — small CNN: rectified 10x10 grid image -> per-cell green mask.

Architecture (v3, ~100k params):
  conv(3→32, 3×3) → BN → ReLU → MaxPool2d(2)   (160→80)
  conv(32→64, 3×3) → BN → ReLU → MaxPool2d(2)  (80→40)
  conv(64→128, 3×3) → BN → ReLU               (40→40)
  1×1 conv(128→1) + bilinear interpolate       (40→10)

Count = round(sum(sigmoid)). ~100k params.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GridNet(nn.Module):
    def __init__(self, in_ch=3, grid=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 1, 1),  # per-pixel logit at 40×40
        )

    def forward(self, x):
        f = self.features(x)                          # B,1,40,40
        f = F.interpolate(f, size=(10, 10), mode="bilinear", align_corners=False)
        return f.squeeze(1)                           # B,10,10


def param_count(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    m = GridNet()
    print(f"params: {param_count(m):,}")
    x = torch.randn(2, 3, 160, 160)
    print("out:", m(x).shape)  # (2, 10, 10)
