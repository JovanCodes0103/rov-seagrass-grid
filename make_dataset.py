#!/usr/bin/env python3
"""Generate synthetic training data for the seagrass grid model.

Renders 10×10 grids (random green/white layout) through the full pipeline:
transforms (warp/rotate/scale/tilt) + underwater effects (turbidity, tint,
blur, caustics, particles, vignette, noise). Mix of underwater-warped frames
(what the ROV's camera sees on the pool bottom) and clean flat renders (the
prior-year image at the station). Labels are the 10×10 green mask.

Output: data/train.npz + data/val.npz — X uint8 (N,H,W,3), Y uint8 (N,10,10).
Third split (clean plots only) comes as separate file for a domain-shift check.

Run:  /Library/Frameworks/Python.framework/Versions/3.14/bin/python3 make_dataset.py
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generator.grid_core import random_mask, render_grid_from_mask
from generator.transforms import apply_all
from generator.underwater import apply_underwater
from rectify import rectify, sheet_corners

IMG = 160          # output image size (px)
CELL = 80          # grid cell px; grid = 800px centered on canvas
CANVAS = 1500      # floor margin 350px each side. Rotation 25dg bbox 1045px,
                   # plus persp 0.15 + tilt 8 + scale 1.08 -> measured min
                   # grid margin 126px over 200 samples (see lab notebook).
TURB = ["zero", "low", "medium", "high"]
WARPED_FRAC = 0.8  # fraction of samples rendered with warp + underwater
REALISTIC_FRAC = 0.35  # laminate border + sunlit floor: the real-venue domain


def make_sample(rng, warped, turb=None):
    """One (img uint8 IMG×IMG×3, mask uint8 10×10, corners_found bool).

    Grid rendered centered on a large canvas, so zoom and rotation never push
    a cell out of frame — every cell's label is learnable. Brightness jitter
    models camera auto-exposure drift in pool water. turb overrides the
    uniform turbidity draw (used to oversample hard frames like 'high')."""
    mask = random_mask(seed=rng.integers(0, 2**31 - 1))
    grid = render_grid_from_mask(mask, cell_size=CELL)
    # realistic scene: laminated sheet carries a white border around the print,
    # sunlit floor caustics outshine the cells (the real-venue failure domain)
    realistic = rng.random() < REALISTIC_FRAC
    if realistic:
        # half the venue sheets are borderless: cells run to the sheet edge
        border = int(rng.integers(40, 61)) if rng.random() < 0.5 else 0
        side = CELL * 10 + 2 * border
        sheet = Image.new("RGB", (side, side), (235, 240, 245))
        sheet.paste(grid, (border, border))
        floor, cscale = (10, 70, 100), 2.2
    else:
        sheet, floor, cscale = grid, (0, 60, 90), 1.0
    canvas = Image.new("RGB", (CANVAS, CANVAS), floor)
    off = (CANVAS - sheet.size[0]) // 2
    canvas.paste(sheet, (off, off))
    if warped:
        canvas = apply_all(canvas, seed=rng.integers(0, 2**31 - 1))
        cells_in_frame(np.asarray(canvas))  # guard must see pre-underwater colors
        turb = turb if turb is not None else TURB[int(rng.integers(0, len(TURB)))]
        canvas = apply_underwater(canvas, turbidity=turb,
                                  seed=rng.integers(0, 2**31 - 1),
                                  caustics_scale=cscale)
    # sheet must be detectable BEFORE unwrap, else rectify's fallback leaves a
    # warped grid in front of the fixed head (the bug rectify removes). Flag
    # it so the worker resamples rather than keeping a broken sample.
    detected = sheet_corners(canvas) is not None
    canvas = rectify(canvas, IMG)  # canonical square; CNN sees photometrics only
    # brightness/exposure jitter AFTER rectification: pool light differs shot
    # to shot (auto-ISO, sun angle, water column). Applied post-rectify on
    # purpose — detection needs sharp edges, brightness is photometric noise
    # the CNN must learn (see rectify.py header).
    gain = rng.uniform(0.7, 1.35)  # pool-wide exposure drift
    canvas = Image.eval(canvas, lambda v: max(0, min(255, int(v * gain))))
    return np.asarray(canvas, dtype=np.uint8), mask, detected


def cells_in_frame(canvas_np):
    """Post-transform check: none of the 4 edge strips may contain a cell
    (green 34,139,34 or white 245,245,245). A cell touching the frame edge
    was cropped -> its label is unlearnable and pollutes the set. Asserts
    instead of silently keeping bad samples."""
    a = canvas_np.astype(int)
    green = (np.abs(a[:, :, 0] - 34) + np.abs(a[:, :, 1] - 139)
             + np.abs(a[:, :, 2] - 34)) < 45
    # tight: the laminate border (235,240,245) is sheet, not a cell
    white = (np.abs(a[:, :, 0] - 245) + np.abs(a[:, :, 1] - 245)
             + np.abs(a[:, :, 2] - 245)) < 10
    cell = green | white
    w = cell.shape[1]
    strips = [cell[:2, :], cell[-2:, :], cell[:, :2], cell[:, -2:]]
    assert not any(s.any() for s in strips), "grid cell hit frame edge: cropped"


def _sample_one(args):
    """Process-pool worker: (base_seed, idx, warp_chance, turb) -> (img, mask).
    Sample rng is derived from base_seed+idx so ordering is deterministic
    regardless of worker scheduling.

    Warped frames whose sheet corners cannot be found are resampled with a
    fresh sub-seed: handing rectify a failed (identity) un-wrap would put a
    geometrically misaligned grid back in front of the fixed CNN head and
    reintroduce the exact bug rectify exists to remove. Clean frames never
    fail (no geometric stage)."""
    base_seed, idx, warped_frac, turb = args
    rng = np.random.default_rng((base_seed, idx))
    warped = rng.random() < warped_frac
    for attempt in range(8):  # bounded resample: ~0/4000 rate, never loops long
        try:
            img, mask, detected = make_sample(rng, warped, turb=turb)
            if warped and not detected:
                rng = np.random.default_rng((base_seed, idx, attempt))
                continue
            return img, mask
        except Exception:
            rng = np.random.default_rng((base_seed, idx, attempt))
    raise RuntimeError("sample generation failed 8 attempts")


def make_split(n, seed, warped_frac, workers=10, turb=None):
    """Generate n samples in parallel, deterministic per seed+idx.
    turb: override turbidity for all warped samples (e.g. 'high')."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    X = np.empty((n, IMG, IMG, 3), dtype=np.uint8)
    Y = np.empty((n, 10, 10), dtype=np.uint8)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for i, (img, mask) in enumerate(ex.map(_sample_one,
                ((seed, i, warped_frac, turb) for i in range(n)), chunksize=32)):
            X[i], Y[i] = img, mask
            if i and i % 2000 == 0:
                print(f"  {i}/{n}", flush=True)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--clean-val", type=int, default=300)
    args = ap.parse_args()

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    print(f"train n={args.train} (warped_frac={WARPED_FRAC})")
    Xt, Yt = make_split(args.train, seed=11, warped_frac=WARPED_FRAC)
    np.savez_compressed(os.path.join(data_dir, "train.npz"), X=Xt, Y=Yt)
    print(f"train saved ({Xt.nbytes/1e6:.0f} MB raw)")

    print(f"val n={args.val}")
    Xv, Yv = make_split(args.val, seed=22, warped_frac=WARPED_FRAC)
    np.savez_compressed(os.path.join(data_dir, "val.npz"), X=Xv, Y=Yv)
    print(f"val saved ({Xv.nbytes/1e6:.0f} MB raw)")

    # clean-only split: prior-year station image, no warp/underwater
    print(f"clean-val n={args.clean_val} (flat, no underwater)")
    Xc, Yc = make_split(args.clean_val, seed=33, warped_frac=0.0)
    np.savez_compressed(os.path.join(data_dir, "clean_val.npz"), X=Xc, Y=Yc)
    print(f"clean-val saved ({Xc.nbytes/1e6:.0f} MB raw)")

    # quick sanity: green rate roughly half
    print(f"train green rate: {Yt.mean():.3f}")


if __name__ == "__main__":
    main()