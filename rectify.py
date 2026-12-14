#!/usr/bin/env python3
"""Canonicalize a grid photo: find the laminated sheet, unwrap to a square.

Why: GridNet's 10x10 head is spatially fixed (receptive field ~2 cells), so a
rotated/perspective grid moves cells several cell-widths away from their output
positions and the model can never learn the mapping. Unwarping first makes the
input distribution canonical; the CNN then only handles photometric degradation.

Detection (numpy + PIL only, offline-safe):
  Sheet pixels differ from the dark pool floor (0,60,90) in two tint-robust
  features: G-R is high for green cells (~90-105) and ~0 for white; R is high
  for white cells. Caustics add equally to all channels, so G-R cancels them;
  8x8 block averaging kills single-pixel particles and noise.
  sheet = (G-R > 70) | (R > 65). Floor: G-R <= 60, R <= ~50 worst caustic peak.

  IMPORTANT: this runs on the PRE-brightness frame. Exposure jitter is applied
  AFTER rectification in the data pipeline — brightness is photometric noise
  the CNN must learn, while sheet detection needs sharp edges, and blur at
  high turbidity already smears sheet-color into the floor. Decoupling the
  two keeps detection working (verified worst cell acc 1.000 on clean-edge
  frames) and still gives the CNN realistic exposure variety.
Corners: extreme diagonal projections (x+y, x-y) give coarse corners (valid
for rotation < 45deg; generator caps at 25), then least-squares lines fitted
to the four sheet edges are intersected for unbiased subpixel corners.
PIL QUAD unwraps the quad to a canonical square.

shortcut: assumes one bright sheet on a dark floor, rotation < 45deg; upgrade
to learned corner regression if venue photos violate that (clutter, >45deg).
"""
import numpy as np
from PIL import Image

DET = 188  # detection resolution: ~8x8 block average of the 1500px canvas


def sheet_corners(img):
    """Return (TL, TR, BR, BL) pixel corners of the sheet, or None if not found."""
    small = img.convert("RGB").resize((DET, DET), Image.BOX)  # area-average blocks
    a = np.asarray(small, dtype=np.float32)
    mask = ((a[:, :, 1] - a[:, :, 0]) > 70) | (a[:, :, 0] > 65)
    frac = mask.mean()
    if frac < 0.02 or frac > 0.98:
        return None  # no sheet, or grid already fills the frame
    ys, xs = np.nonzero(mask)
    k = 10  # average top-k extremes: ~1px corner bias at DET, noise-robust

    def corner(score):
        idx = np.argpartition(score, -k)[-k:]
        return float(xs[idx].mean()), float(ys[idx].mean())

    s, d = xs + ys, xs - ys
    coarse = np.array([corner(-s), corner(d), corner(s), corner(-d)])  # TL TR BR BL

    # refine: fit a line to each edge's boundary pixels, intersect adjacent lines.
    # top-k mean alone biases corners inward asymmetrically under perspective.
    b = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0)
                 & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    by, bx = np.nonzero(b)
    pts = np.stack([bx, by], 1).astype(float)
    lines = []
    for i in range(4):
        p0, p1 = coarse[i], coarse[(i + 1) % 4]
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        rel = pts - p0
        t = rel @ u
        dist = np.abs(rel @ np.array([-u[1], u[0]]))
        q = pts[(t > 0.15 * np.linalg.norm(p1 - p0)) & (t < 0.85 * np.linalg.norm(p1 - p0))
                & (dist < 4)]
        if len(q) < 8:
            return None  # edge too sparse (heavy blur): can't fit a line
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c)
        lines.append((c, vt[1]))  # point + normal (least-squares direction = vt[0])
    out = []
    for i in range(4):
        (c0, n0), (c1, n1) = lines[(i - 1) % 4], lines[i]
        try:
            out.append(np.linalg.solve(np.stack([n0, n1]), [n0 @ c0, n1 @ c1]))
        except np.linalg.LinAlgError:
            return None  # parallel edges (degenerate quad): caller falls back
    # detection space is square (DET×DET) regardless of input aspect: map x
    # and y back with separate scales, else non-square photos unwrap wrong.
    sx, sy = img.size[0] / DET, img.size[1] / DET
    return [(float(x * sx), float(y * sy)) for x, y in out]


def rectify(img, out_size=160):
    """Grid photo -> canonical square (sheet fills the frame). Identity resize
    when the grid already fills the frame or no sheet is detected."""
    corners = sheet_corners(img)
    if corners is None:
        return img.convert("RGB").resize((out_size, out_size), Image.BILINEAR)
    tl, tr, br, bl = corners
    # PIL QUAD source order: NW, SW, SE, NE (same order apply_perspective uses)
    quad = (*tl, *bl, *br, *tr)
    return img.convert("RGB").transform((out_size, out_size), Image.QUAD, quad,
                                        Image.BILINEAR)


if __name__ == "__main__":
    # self-check: warped + underwater grid must rectify back to its true mask
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generator.grid_core import random_mask, render_grid_from_mask
    from generator.transforms import apply_all
    from generator.underwater import apply_underwater

    def read_mask(img):
        a = np.asarray(img, dtype=np.float32)
        n = img.size[0] // 10
        out = np.zeros((10, 10), dtype=np.uint8)
        for r in range(10):
            for c in range(10):
                y, x = int((r + 0.5) * n), int((c + 0.5) * n)
                p = a[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3).mean(axis=0)
                out[r, c] = (p[1] - p[0] > 40) and (p[1] - p[2] > 20)
        return out

    worst = 1.0
    for turb in ("zero", "low", "medium", "high"):
        for seed in range(5):
            mask = random_mask(seed=seed)
            grid = render_grid_from_mask(mask, cell_size=80)
            canvas = Image.new("RGB", (1500, 1500), (0, 60, 90))
            canvas.paste(grid, (350, 350))
            canvas = apply_all(canvas, seed=seed + 100)
            canvas = apply_underwater(canvas, turbidity=turb, seed=seed + 200)
            got = read_mask(rectify(canvas, 160))
            acc = (got == mask).mean()
            worst = min(worst, acc)
    print(f"worst cell accuracy after rectify: {worst:.3f}")
    assert worst >= 0.98, "rectification misaligns cells"
    print("rectify self-check ok")
