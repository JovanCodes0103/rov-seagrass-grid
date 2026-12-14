"""Underwater photo simulation. Clean grid -> pool-shot look for MATE ROV task 1.1.

PIL + numpy only. Pure functions, no classes.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# turbidity presets, roughly competition NTU ranges:
# zero ~0-5, low ~5-15, medium ~15-30, high ~30+
PRESETS = {
    "zero":   dict(tint=0.05, sigma=0.0, noise=2.0,  caustics=0.02, particles=0.0,    vignette=0.10, falloff=0.05),
    "low":    dict(tint=0.25, sigma=1.0, noise=4.0,  caustics=0.05, particles=0.0002, vignette=0.18, falloff=0.10),
    "medium": dict(tint=0.50, sigma=3.0, noise=8.0,  caustics=0.12, particles=0.0008, vignette=0.28, falloff=0.15),
    "high":   dict(tint=0.80, sigma=5.5, noise=14.0, caustics=0.16, particles=0.0020, vignette=0.45, falloff=0.22),
}


def _to_float(img):
    return np.asarray(img.convert("RGB")).astype(np.float32)


def _to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _radial(shape):
    """r in [0,1]: 0 at center, 1 at farthest corner."""
    h, w = shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    y = (y - h / 2) / (h / 2)
    x = (x - w / 2) / (w / 2)
    return np.sqrt(x * x + y * y) / np.sqrt(2.0)


def _tint_gain(strength):
    # red attenuates fastest in water, then green
    s = float(strength)
    return np.array([1 - 0.70 * s, 1 - 0.15 * s, 1 - 0.02 * s], dtype=np.float32)


def apply_tint(img, strength=0.5):
    """Blue-green tint only."""
    return _to_img(_to_float(img) * _tint_gain(strength))


def apply_blur(img, sigma=2.0):
    """Gaussian blur only."""
    if sigma <= 0:
        return img.copy()
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def add_particles(img, density=0.001, seed=None):
    """Sparse bright specks (suspended matter near lens)."""
    a = _to_float(img)
    h, w = a.shape[:2]
    n = int(w * h * density)
    if n:
        rng = np.random.default_rng(seed)
        a[rng.integers(0, h, n), rng.integers(0, w, n)] = rng.uniform(180, 255, (n, 1))
    return _to_img(a)


def apply_underwater(img, turbidity="medium", seed=None, caustics_scale=1.0):
    """One pass: tint, light falloff, caustics, particles, blur, vignette, noise.

    caustics_scale >1 models sunlit pool water where floor caustics outshine
    the sheet's white cells (real venue photos); 1.0 keeps the MATE presets.
    Returns PIL Image, same size as input.
    """
    if turbidity not in PRESETS:
        raise ValueError(f"turbidity must be one of {sorted(PRESETS)}, got {turbidity!r}")
    p = dict(PRESETS[turbidity], caustics=PRESETS[turbidity]["caustics"] * caustics_scale)
    rng = np.random.default_rng(seed)
    a = _to_float(img)
    h, w = a.shape[:2]
    r = _radial(a.shape)

    # tint
    a *= _tint_gain(p["tint"])

    # light falloff: radial darkening from center (depth/distance)
    a *= (1 - p["falloff"] * r**2)[..., None]

    # caustics: additive sine interference, phase from seed
    if p["caustics"] > 0:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        ph = rng.uniform(0, 2 * np.pi, 3)
        c = np.sin(x / 47 + ph[0]) * np.sin(y / 39 + ph[1]) + 0.5 * np.sin((x + y) / 71 + ph[2])
        a += (c / 1.5 * p["caustics"] * 255)[..., None]

    # particles
    n = int(w * h * p["particles"])
    if n:
        a[rng.integers(0, h, n), rng.integers(0, w, n)] = rng.uniform(180, 255, (n, 1))

    # blur (PIL domain)
    out = apply_blur(_to_img(a), p["sigma"])
    a = _to_float(out)

    # vignette
    a *= (1 - p["vignette"] * r**2)[..., None]

    # gaussian noise
    a += rng.normal(0, p["noise"], a.shape).astype(np.float32)

    return _to_img(a)


if __name__ == "__main__":
    import sys

    # repo root on path so the demo works both as a script and via -m
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from generator.grid_core import render_grid

    out_dir = Path(__file__).resolve().parent.parent / "samples"
    out_dir.mkdir(exist_ok=True)
    grid, _, _ = render_grid(seed=42)

    for level in PRESETS:
        img = apply_underwater(grid, turbidity=level, seed=7)
        assert img.size == grid.size
        path = out_dir / f"underwater_{level}.png"
        img.save(path)
        print(f"saved {path}")

    # self-checks: seed determinism + murk ordering
    a = np.asarray(apply_underwater(grid, "high", seed=1)).mean()
    b = np.asarray(apply_underwater(grid, "high", seed=1)).mean()
    z = np.asarray(apply_underwater(grid, "zero", seed=1)).mean()
    assert a == b, "seed not reproducible"
    assert a < z, "high turbidity should be darker than zero"
    try:
        apply_underwater(grid, turbidity="bogus")
        raise AssertionError("bad turbidity should raise ValueError")
    except ValueError:
        pass
    print("checks ok")
