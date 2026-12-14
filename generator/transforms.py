"""Geometric transforms simulating non-frontal underwater camera views."""

from pathlib import Path

import numpy as np
from PIL import Image


def _rng(seed):
    return np.random.default_rng(seed)


def apply_perspective(img, strength=0.15, seed=None):
    """Random 4-point perspective warp. strength 0=no, 1=max."""
    rng = _rng(seed)
    w, h = img.size
    s = strength * min(w, h) * 0.25
    # source quad corners (TL, TR, BR, BL) perturbed
    corners = np.array([
        [0, 0], [w, 0], [w, h], [0, h],
    ], dtype=float)
    offsets = rng.uniform(-s, s, size=(4, 2))
    # clamp inside image
    dst = np.clip(corners + offsets, 0, np.array([[w, h]] * 4))
    # PIL QUAD source order is NW,SW,SE,NE; dst is TL,TR,BR,BL -> reorder,
    # else the warp silently transposes the image (labels no longer match).
    flat = dst[[0, 3, 2, 1]].flatten().tolist()
    return img.transform((w, h), Image.QUAD, flat, Image.BILINEAR)


def apply_rotation(img, max_angle=25, seed=None):
    """Random rotation in [-max_angle, +max_angle] degrees."""
    rng = _rng(seed)
    angle = rng.uniform(-max_angle, max_angle)
    return img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))


def apply_scale_crop(img, min_scale=1.0, max_scale=1.1, seed=None):
    """Scale then center-crop back to original size. Scale>=1 avoids black borders."""
    rng = _rng(seed)
    w, h = img.size
    scale = rng.uniform(max(1.0, min_scale), max_scale)
    nw, nh = int(w * scale), int(h * scale)
    scaled = img.resize((nw, nh), Image.BILINEAR)
    # center crop
    left = (nw - w) // 2
    top = (nh - h) // 2
    return scaled.crop((left, top, left + w, top + h))


def apply_tilt(img, max_tilt=8, seed=None):
    """Camera tilt via affine shear."""
    rng = _rng(seed)
    w, h = img.size
    # shear angles in radians, small
    tx = np.tan(np.deg2rad(rng.uniform(-max_tilt, max_tilt)))
    ty = np.tan(np.deg2rad(rng.uniform(-max_tilt, max_tilt)))
    # PIL affine coeffs: output->input. x' = a*x + b*y + c, y' = d*x + e*y + f
    # inverse of shear [[1, tx],[ty, 1]] is 1/(1-tx*ty) * [[1, -tx],[-ty, 1]]
    det = 1 - tx * ty
    if abs(det) < 1e-6:
        return img.copy()
    a = 1 / det
    b = -tx / det
    d = -ty / det
    e = 1 / det
    cx = w / 2
    cy = h / 2
    # translate so center stays fixed
    c = cx - a * cx - b * cy
    f = cy - d * cx - e * cy
    return img.transform((w, h), Image.AFFINE, (a, b, c, d, e, f), Image.BILINEAR)


def apply_all(img, seed=None):
    """Chain all transforms in fixed safe order. Single seed controls params.

    Order is fixed (not shuffled) so grid-cell drift stays bounded: rotation
    MUST be first — a rotated off-center corner sweeps a radius that exceeds
    the canvas half-width once tilt/perspective have shifted the grid, and
    leaves the frame. Rotated while centered (corner radius 424 < 550) it is
    safe; the affine warps afterward drift at most ~119px, scale-crop trims
    ~72px, and the 250px floor margin absorbs it all.

    Same seed -> same set of random params, same pixels."""
    rng = _rng(seed)
    steps = [
        (apply_rotation, {}),
        (apply_perspective, {}),
        (apply_tilt, {}),
        (apply_scale_crop, {}),
    ]
    out = img
    for fn, kw in steps:
        step_seed = int(rng.integers(0, 2**31))
        out = fn(out, seed=step_seed, **kw)
    return out


if __name__ == "__main__":
    import sys

    # repo root on path so the demo works both as a script and via -m
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    samples_dir = Path(__file__).resolve().parent.parent / "samples"
    samples_dir.mkdir(exist_ok=True)
    src = samples_dir / "grid_sample.png"
    if not src.exists():
        # generate via grid_core
        from generator.grid_core import render_grid
        img, _, _ = render_grid(seed=42)
        img.save(src)
    else:
        img = Image.open(src)

    seed = 7
    out = apply_perspective(img, strength=0.3, seed=seed)
    out.save(samples_dir / "transform_perspective.png")
    out = apply_rotation(img, max_angle=25, seed=seed)
    out.save(samples_dir / "transform_rotation.png")
    out = apply_scale_crop(img, min_scale=0.7, max_scale=1.0, seed=seed)
    out.save(samples_dir / "transform_scale_crop.png")
    out = apply_tilt(img, max_tilt=15, seed=seed)
    out.save(samples_dir / "transform_tilt.png")
    out = apply_all(img, seed=seed)
    out.save(samples_dir / "transform_all.png")
    print(f"saved 5 transform samples to {samples_dir}")
