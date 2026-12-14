#!/usr/bin/env python3
"""Fine-tune GridNet on the high-turbidity set, warm-started from model.pt.

The base model (train.py) misreads a few frames at 'high' turbidity: the
naive luminance read of the same rectified image is 100%, so the pixels
carry the answer — the CNN just under-saw high-turb frames (20% of generic
data). Oversample: 50% base pool + 50% forced-high per batch, 25 epochs
(the generic half guards against catastrophic forgetting).

Run:  /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 train_highturb.py
Out:  model.pt (replaces base weights; base saved as model_base.pt first)
"""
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
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_base.pt")
EPOCHS = 25
BATCH = 128
LR = 3e-4          # warm-start: lower than base LR
HIGH_FRAC = 0.5    # per-batch share of forced-high frames


def load_split(name):
    d = np.load(os.path.join(DATA, name))
    X = np.transpose(d["X"].astype(np.float32) / 255.0, (0, 3, 1, 2))
    Y = d["Y"].astype(np.float32).reshape(-1, 10, 10)
    return torch.from_numpy(X), torch.from_numpy(Y)


def evaluate(model, X, Y, thresh=0.5, dev=None):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            preds.append(torch.sigmoid(model(X[i : i + BATCH].to(dev))).cpu())
    p = torch.cat(preds) > thresh
    y = Y > 0.5
    pf, yf = p.reshape(len(p), -1), y.reshape(len(y), -1)
    cell = (pf == yf).float().mean().item()
    exact = (pf == yf).all(dim=1).float().mean().item()
    mae = (pf.sum(1) - yf.sum(1)).abs().float().mean().item()
    return cell, exact, mae


def main():
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {dev}")
    Xh, Yh = load_split("highturb.npz")
    Xt, Yt = load_split("train.npz")  # generic-turb pool (train split!)
    Xv, Yv = load_split("val.npz")
    Xc, Yc = load_split("clean_val.npz")
    print(f"highturb {len(Xh)} generic {len(Xt)} val {len(Yv)} clean {len(Yc)}")
    print("evaluating high-turb BEFORE fine-tune...")
    model = GridNet().to(dev)
    model.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True)["state_dict"])
    c0, e0, m0 = evaluate(model, Xh, Yh, dev=dev)
    print(f"  pre: high-turb cell {c0:.4f} exact {e0:.4f} countMAE {m0:.3f}")

    # hold base weights aside; we fine-tune the saved OUT
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossfn = nn.BCEWithLogitsLoss()
    nh, nt = len(Xh), len(Xt)
    n_high = int(BATCH * HIGH_FRAC)  # batch pieces: high + generic
    n_gen = BATCH - n_high
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        oh = torch.randperm(nh)
        og = torch.randperm(nt)
        tot, nb = 0.0, 0
        for s in range(0, min(nh - n_high, nt - n_gen) + 1, BATCH):
            h = oh[s : s + n_high]
            g = og[s : s + n_gen]
            x = torch.cat([Xh[h], Xt[g]])
            y = torch.cat([Yh[h], Yt[g]])
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x) ; nb += len(x)
        ch, eh, mh = evaluate(model, Xh, Yh, dev=dev)
        cv, ev, mv = evaluate(model, Xv, Yv, dev=dev)
        cc, ec, mc = evaluate(model, Xc, Yc, dev=dev)
        print(f"ep {ep+1:02d} loss {tot/nb:.4f} "
              f"high cell {ch:.4f} exact {eh:.4f} mae {mh:.3f} | "
              f"val cell {cv:.4f} exact {ev:.4f} | clean exact {ec:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    torch.save({"state_dict": model.state_dict()}, OUT)
    print(f"saved {OUT} (base kept at {BASE})")


if __name__ == "__main__":
    if not os.path.exists(BASE):
        base = torch.load(OUT, map_location="cpu", weights_only=True)
        torch.save(base, BASE)
        print(f"base weights archived to {BASE}")
    main()