#!/usr/bin/env python3
"""Inference: underwater grid image -> 10×10 mask + green count.

Usage:
  python3 predict.py <image.png>                # single image
  python3 predict.py <img_a.png> <img_b.png>    # two images: prior vs current -> delta
  python3 predict.py --net <path.pt> ...        # custom weights (default model.pt)

Prints the green mask, count, detection status, and for two images the delta.
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GridNet
from rectify import rectify, sheet_corners

HOME = os.path.dirname(os.path.abspath(__file__))
IMG = 160


def read_geometric(img):
    """Deterministic grid read: 3×3 cell-center mean, G−R + G−B thresholds.
    Same classifier used in `rectify.py`'s self-check. Returns 10×10 bool."""
    a = np.asarray(img, dtype=np.float32)
    n = IMG // 10
    out = np.zeros((10, 10), dtype=bool)
    for r in range(10):
        for c in range(10):
            y, x = int((r + 0.5) * n), int((c + 0.5) * n)
            p = a[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3).mean(axis=0)
            out[r, c] = (p[1] - p[0] > 40) and (p[1] - p[2] > 20)
    return out


def load(path, net_path, thresh=0.5):
    """Returns (mask, count, detected, certainty_ok)."""
    model = GridNet()
    ckpt = torch.load(net_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    raw = Image.open(path).convert("RGB")
    found = sheet_corners(raw) is not None
    canon = rectify(raw, IMG)

    arr = np.asarray(canon, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        probs = torch.sigmoid(model(x)).squeeze(0).numpy().reshape(10, 10)

    # confidence-gated fallback: if the frame is highly uncertain
    # (min logit margin < 0.2), augment with geometric read on smeared cells
    min_margin = float((np.abs(probs - 0.5)).min())
    if min_margin < 0.2:
        geo = read_geometric(canon)
        uncertain = (probs > 0.25) & (probs < 0.75)
        probs = np.where(uncertain, 0.5 * probs + 0.5 * geo.astype(np.float32), probs)

    mask = probs > thresh
    count = int(mask.sum())
    return mask, count, found


def show(mask, count, label=""):
    grid = "\n".join(" ".join("#" if c else "." for c in row) for row in mask.astype(int))
    print(f"{label}green count: {count}")
    print(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--net", default=os.path.join(HOME, "model.pt"))
    ap.add_argument("--thresh", type=float, default=0.5)
    args = ap.parse_args()

    results = []
    for path in args.images:
        mask, count, found = load(path, args.net, thresh=args.thresh)
        status = "DETECTED" if found else "NO SHEET FOUND"
        print(f"{path}: {status}")
        show(mask, count, f"{path}: ")
        results.append((mask, count, found))

    if len(args.images) == 2:
        m1, c1, f1 = results[0]
        m2, c2, f2 = results[1]
        delta = c2 - c1
        if delta > 0:
            print(f"recovery: +{delta} green squares")
        elif delta < 0:
            print(f"decrease: {-delta} green squares")
        else:
            print("no change: 0 squares")


if __name__ == "__main__":
    main()