#!/usr/bin/env python3
"""Train GridNet on synthetic seagrass grids. CPU-friendly, ~100k params.

Metrics: per-cell accuracy, exact-grid accuracy (all 100 match), count MAE and
count exact-match. Checked on underwater val, plus clean-val (flat station
image) as the domain-shift probe the competition actually requires.

Run:  /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 train.py
Out:  weights/model.pt
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GridNet

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt")
EPOCHS = 60
BATCH = 128
LR = 1e-3
IMG = 160


def load_split(name):
    d = np.load(os.path.join(DATA, name))
    X = d["X"].astype(np.float32) / 255.0                 # N,H,W,3
    X = np.transpose(X, (0, 3, 1, 2))                    # N,3,H,W
    Y = d["Y"].astype(np.float32).reshape(-1, 10, 10)    # N,10,10
    return torch.from_numpy(X), torch.from_numpy(Y)


def evaluate(model, X, Y, thresh=0.5, dev=None):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            x = X[i : i + BATCH].to(dev)
            preds.append(torch.sigmoid(model(x)).cpu())
    p = torch.cat(preds) > thresh                       # N,10,10 bool
    y = Y > 0.5
    pf, yf = p.reshape(len(p), -1), y.reshape(len(y), -1)
    cell_acc = (pf == yf).float().mean().item()
    exact = (pf == yf).all(dim=1).float().mean().item()
    pcount = pf.sum(dim=1)
    ycount = yf.sum(dim=1)
    mae = (pcount - ycount).abs().float().mean().item()
    exact_count = (pcount == ycount).float().mean().item()
    return cell_acc, exact, mae, exact_count


def main():
    global EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS,
                    help="training epochs (cosine schedule adapts); converged ~1 on rectified data")
    EPOCHS = ap.parse_args().epochs
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"  # Apple Silicon GPU
    else:
        dev = "cpu"
    print(f"device: {dev}")
    Xt, Yt = load_split("train.npz")
    Xv, Yv = load_split("val.npz")
    Xc, Yc = load_split("clean_val.npz")
    print(f"train {len(Xt)} val {len(Yv)} clean-val {len(Yc)}")

    torch.manual_seed(7)
    model = GridNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    def schedule(ep):
        # cosine decay: 1.0 at ep0 -> 0.05 at last epoch
        return 0.05 + 0.95 * (1 + math.cos(math.pi * ep / EPOCHS)) / 2

    lossfn = nn.BCEWithLogitsLoss()

    n = len(Xt)
    best = -1.0
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        order = torch.randperm(n)
        tot = 0.0
        for g in opt.param_groups:
            g["lr"] = LR * schedule(ep)
        for s in range(0, n - BATCH + 1, BATCH):
            idx = order[s : s + BATCH]
            x, y = Xt[idx].to(dev), Yt[idx].to(dev)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        tr_loss = tot / n
        ca, ex, mae, ec = evaluate(model, Xv, Yv, dev=dev)
        cc, cex, cmae, cec = evaluate(model, Xc, Yc, dev=dev)
        print(f"ep {ep+1:02d} loss {tr_loss:.4f} "
              f"val cell {ca:.4f} exact {ex:.4f} countMAE {mae:.3f} countExact {ec:.3f} "
              f"clean cell {cc:.4f} exact {cex:.4f} countMAE {cmae:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        # checkpoint best val so an interrupted run still leaves a usable model
        if ca > best:
            best = ca
            torch.save({"state_dict": model.state_dict()}, OUT)

    # no final save: the loop already checkpointed the best-val epoch, and an
    # unconditional save here would overwrite it with a possibly worse last epoch
    print(f"saved {OUT} (best val cell {best:.4f})")
    # final line, easy to grep
    ca, ex, mae, ec = evaluate(model, Xv, Yv, dev=dev)
    cc, cex, cmae, cec = evaluate(model, Xc, Yc, dev=dev)
    print(f"RESULT val: cell={ca:.4f} grid={ex:.4f} countMAE={mae:.3f} countExact={ec:.3f}")
    print(f"RESULT clean: cell={cc:.4f} grid={cex:.4f} countMAE={cmae:.3f} countExact={cec:.3f}")


if __name__ == "__main__":
    main()