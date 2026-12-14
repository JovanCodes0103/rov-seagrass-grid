#!/usr/bin/env python3
"""Evaluate the trained model on the fresh holdout set (unseen seeds).

Run:  /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 test_holdout.py
Uses data/holdout.npz (generated with a different seed than train/val).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GridNet
from train import load_split  # reuse loader (same IMG semantics)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt")
BATCH = 256
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def main():
    if not os.path.exists(OUT):
        sys.exit("no model.pt — train first")
    X, Y = load_split("holdout.npz")
    print(f"holdout: {len(X)} samples")
    model = GridNet()
    model.load_state_dict(torch.load(OUT, map_location="cpu", weights_only=True)["state_dict"])
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            preds.append(torch.sigmoid(model(X[i : i + BATCH])))
    p = torch.cat(preds) > 0.5
    y = Y > 0.5
    pf, yf = p.reshape(len(p), -1), y.reshape(len(y), -1)

    cell = (pf == yf).float().mean().item()
    exact = (pf == yf).all(dim=1).float().mean().item()
    mae = (pf.sum(1) - yf.sum(1)).abs().float().mean().item()
    ec = (pf.sum(1) == yf.sum(1)).float().mean().item()
    print(f"cell acc:   {cell:.5f}")
    print(f"exact grid: {exact:.5f}")
    print(f"count MAE:  {mae:.5f}")
    print(f"count exact:{ec:.5f}")

    misses = (~(pf == yf).all(dim=1)).nonzero().flatten()
    if len(misses):
        print(f"misses: {len(misses)}/{len(pf)} | worst count err: "
              f"{(pf.sum(1)-yf.sum(1)).abs().max().item()}")
    # pass gate: 99.9% exact grid (user's bar)
    gate = exact >= 0.999
    print("PASS 99.9%" if gate else "FAIL 99.9%")
    sys.exit(0 if gate else 1)


if __name__ == "__main__":
    main()