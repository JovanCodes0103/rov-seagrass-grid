#!/usr/bin/env python3
"""3D surface plot of the trained model's weights.

Two layers worth plotting:
  1. conv1 (3→32, 3×3): 32 filters of 27 values — 3D scatter/bars, per-filter
     columns. Shows low-level feature detectors the model learned.
  2. head (128→1, 1×1): 128 weights over the 10×10 grid cells — surface z=w.

Usage:
  python3 plot_weights.py model.pt out.png [--layer conv1|head|stats]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GridNet


def load_model(path):
    m = GridNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return m


def plot_conv1(m, out):
    w = m.features[0].weight.detach().numpy()      # 32,3,3,3
    nf = w.shape[0]
    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(111, projection="3d")
    colors = plt.cm.RdYlGn(np.clip(0.5 * w.mean(axis=(1, 2, 3)) + 0.5, 0, 1))
    for i in range(nf):
        vals = w[i].reshape(-1, 3)                  # 27 RGB triples
        xs = np.full(27, i)
        ys = np.tile(np.arange(3), 9)
        zs = np.repeat(np.arange(3), 3) * 0.3
        C = np.clip((vals + 0.5), 0, 1)
        ax.scatter(xs, ys, zs, c=C, s=30, linewidths=0)
    ax.set_title("conv1 filters (32 × 3×3×3; RGB channel = color)")
    ax.set_xlabel("filter #")
    ax.set_ylabel("kernel row")
    ax.set_zlabel("kernel col")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_head(m, out):
    """3D surface of the strided 4×4 head: effective per-channel weight
    magnitude (L1 sum over the 4×4 kernel pixels), 128 channels as a 16×8
    value plane. Z = weight; spikes = channels driving a cell green."""
    w = m.features[11].weight.detach().numpy()[0]     # (128, 4, 4)
    chan = np.abs(w).sum(axis=(1, 2))                  # 128 scalars
    rows, cols = 16, 8
    W = chan.reshape(rows, cols)
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(x, y, W, cmap="RdYlGn", edgecolor="k", linewidth=0.3)
    ax.set_title("head 4×4 conv per-channel L1 weight (128 channels → 16×8 surface)")
    ax.set_xlabel("col")
    ax.set_ylabel("channel row")
    ax.set_zlabel("weight |L1|")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_stats(m, out):
    names, ws = [], []
    for name, p in m.named_parameters():
        if p.dim() >= 2:
            names.append(name)
            ws.append(p.detach().numpy().flatten())
    nw = len(ws)
    cols = min(3, nw)
    rows = (nw + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if nw == 1:
        axs = np.array([axs])
    axs = axs.flat
    fig.suptitle("trained weight distributions")
    for i, (n, w) in enumerate(zip(names, ws)):
        axs[i].hist(w, bins=100)
        axs[i].set_title(f"{n}\n{len(w)} params")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt"))
    ap.add_argument("out", nargs="?", default="weights_3d.png")
    ap.add_argument("--layer", default="conv1", choices=["conv1", "head", "stats"])
    args = ap.parse_args()
    m = load_model(args.model)
    if args.layer == "conv1":
        plot_conv1(m, args.out)
    elif args.layer == "head":
        plot_head(m, args.out)
    else:
        plot_stats(m, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()