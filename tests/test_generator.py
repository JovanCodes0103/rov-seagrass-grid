"""Self-check suite for generator modules. No pytest. Run:
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 tests/test_generator.py
"""

import json
import sys
import tempfile
from pathlib import Path

# project root = parent of tests/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from generator.grid_core import random_mask, render_grid, render_grid_from_mask
from generator.transforms import (
    apply_all,
    apply_perspective,
    apply_rotation,
    apply_scale_crop,
    apply_tilt,
)
from generator.underwater import PRESETS, apply_tint, apply_underwater
from generator.pairs import generate_pair, save_pair


def check(name, fn):
    """Run one test. Print PASS/FAIL, re-raise on fail so exit code is 1."""
    try:
        fn()
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}")
        raise
    print(f"PASS {name}")


def is_img(img, size=None):
    assert isinstance(img, Image.Image), f"not PIL Image: {type(img)}"
    assert img.mode == "RGB", f"mode {img.mode}, want RGB"
    if size is not None:
        assert img.size == size, f"size {img.size}, want {size}"


# ---------- grid_core ----------

def test_random_mask():
    m = random_mask(n=10)
    assert m.shape == (10, 10), m.shape
    assert m.dtype == np.uint8, m.dtype
    assert set(np.unique(m)) <= {0, 1}, np.unique(m)
    # seeded = reproducible
    assert random_mask(n=10, seed=5).tolist() == random_mask(n=10, seed=5).tolist()


def test_render_grid():
    img, mask, count = render_grid(n=10, cell_size=60, seed=3)
    is_img(img, (600, 600))
    assert mask.shape == (10, 10) and mask.dtype == np.uint8
    assert count == int(mask.sum())


def test_render_roundtrip():
    mask = random_mask(n=10, seed=9)
    a = render_grid_from_mask(mask)
    b = render_grid_from_mask(mask)
    assert np.asarray(a).tolist() == np.asarray(b).tolist(), "same mask, different pixels"
    # render_grid with seed -> its mask re-renders identically
    img, m, _ = render_grid(n=10, seed=11)
    assert np.asarray(img).tolist() == np.asarray(render_grid_from_mask(m)).tolist()


def test_count_matches_mask():
    _, mask, count = render_grid(n=10, seed=42)
    assert count == int(mask.sum())
    # extreme probs: all green / all white
    _, m1, c1 = render_grid(n=5, green_prob=1.0, seed=1)
    assert c1 == 25 and m1.all()
    _, m0, c0 = render_grid(n=5, green_prob=0.0, seed=1)
    assert c0 == 0 and not m0.any()


# ---------- transforms ----------

def test_transforms_keep_dims():
    img, _, _ = render_grid(n=10, seed=1)
    w, h = img.size
    for fn in (apply_perspective, apply_rotation, apply_scale_crop, apply_tilt):
        out = fn(img, seed=2)
        is_img(out, (w, h))


def test_apply_all_deterministic():
    img, _, _ = render_grid(n=10, seed=1)
    a = apply_all(img, seed=0)
    b = apply_all(img, seed=0)
    is_img(a, img.size)
    assert np.asarray(a).tolist() == np.asarray(b).tolist(), "seed=0 not reproducible"


def test_transforms_orientation():
    # regression: QUAD corner order once transposed every warped image while
    # labels stayed untransposed. Off-diagonal TR marker must stay top-right.
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0, 9] = 1
    grid = render_grid_from_mask(mask, cell_size=80)
    canvas = Image.new("RGB", (1500, 1500), (0, 60, 90))
    canvas.paste(grid, (350, 350))
    for fn in (apply_perspective, apply_all):
        a = np.asarray(fn(canvas, seed=100), dtype=int)
        g = (a[:, :, 1] - a[:, :, 0] > 60) & (a[:, :, 1] - a[:, :, 2] > 60)
        ys, xs = np.nonzero(g)
        assert xs.mean() > 750 and ys.mean() < 750, f"{fn.__name__} moved TR marker"


def test_rectify_roundtrip():
    from rectify import rectify
    for turb in ("zero", "high"):
        for seed in (3, 4):
            mask = random_mask(seed=seed)
            grid = render_grid_from_mask(mask, cell_size=80)
            canvas = Image.new("RGB", (1500, 1500), (0, 60, 90))
            canvas.paste(grid, (350, 350))
            canvas = apply_underwater(apply_all(canvas, seed=seed + 100),
                                      turbidity=turb, seed=seed + 200)
            a = np.asarray(rectify(canvas, 160), dtype=np.float32)
            got = np.zeros((10, 10), dtype=np.uint8)
            for r in range(10):
                for c in range(10):
                    y, x = int((r + 0.5) * 16), int((c + 0.5) * 16)
                    p = a[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3).mean(axis=0)
                    got[r, c] = (p[1] - p[0] > 40) and (p[1] - p[2] > 20)
            assert (got == mask).mean() >= 0.98, f"rectify misaligns {turb} seed{seed}"


# ---------- underwater ----------

def test_turbidity_levels():
    img, _, _ = render_grid(n=10, seed=1)
    for level in ("zero", "low", "medium", "high"):
        out = apply_underwater(img, turbidity=level, seed=4)
        is_img(out, img.size)


def test_high_murkier_than_zero():
    img, _, _ = render_grid(n=10, seed=1)
    hi = np.asarray(apply_underwater(img, "high", seed=4), dtype=float).mean()
    ze = np.asarray(apply_underwater(img, "zero", seed=4), dtype=float).mean()
    assert hi < ze, f"high {hi:.1f} not darker than zero {ze:.1f}"


def test_invalid_turbidity_raises():
    img, _, _ = render_grid(n=10, seed=1)
    try:
        apply_underwater(img, turbidity="bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bogus turbidity should raise ValueError")


def test_apply_tint_bluer():
    img, _, _ = render_grid(n=10, seed=1)
    src = np.asarray(img, dtype=float).mean(axis=(0, 1))  # R,G,B
    out = apply_tint(img, strength=0.5)
    is_img(out, img.size)
    tinted = np.asarray(out, dtype=float).mean(axis=(0, 1))
    # red attenuates most underwater: B/R ratio must rise
    assert tinted[2] / tinted[0] > src[2] / src[0], (src, tinted)
    assert tinted[0] < src[0], "red channel should drop"


# ---------- pairs ----------

REQUIRED_KEYS = {
    "prior_image", "current_image", "prior_mask", "current_mask",
    "prior_count", "current_count", "delta", "n_flipped", "seed",
}


def test_pair_keys_and_masks():
    p = generate_pair(n=10, seed=77)
    assert REQUIRED_KEYS <= set(p), sorted(REQUIRED_KEYS - set(p))
    for k in ("prior_mask", "current_mask"):
        assert p[k].shape == (10, 10), (k, p[k].shape)
        assert p[k].dtype == np.uint8, (k, p[k].dtype)
        assert set(np.unique(p[k])) <= {0, 1}


def test_pair_label_math():
    p = generate_pair(n=10, seed=88)
    assert p["delta"] == p["current_count"] - p["prior_count"]
    assert p["n_flipped"] == int((p["prior_mask"] != p["current_mask"]).sum())
    assert p["prior_count"] == int(p["prior_mask"].sum())
    assert p["current_count"] == int(p["current_mask"].sum())


def test_save_pair_files_and_labels():
    p = generate_pair(n=10, seed=99)
    with tempfile.TemporaryDirectory() as td:
        paths = save_pair(p, td, prefix="x")
        assert set(paths) == {"prior", "current", "labels"}
        for v in paths.values():
            assert Path(v).is_file(), v
        # JSON valid, round-trips
        labels = json.loads(Path(paths["labels"]).read_text())
        for k in ("prior_count", "current_count", "delta"):
            assert labels[k] == p[k], k
        assert labels["prior_mask"] == p["prior_mask"].tolist()
        assert labels["current_mask"] == p["current_mask"].tolist()
        assert np.asarray(labels["prior_mask"]).shape == (10, 10)
        # PNGs load back as images
        is_img(Image.open(paths["prior"]), p["prior_image"].size)
        is_img(Image.open(paths["current"]), p["current_image"].size)


# ---------- integration ----------

def test_pipeline_on_current_image():
    p = generate_pair(n=10, seed=5)
    out = apply_underwater(apply_all(p["current_image"], seed=0), turbidity="medium", seed=1)
    is_img(out, p["current_image"].size)


def test_end_to_end_batch():
    with tempfile.TemporaryDirectory() as td:
        expected = []
        for i in range(1, 11):
            p = generate_pair(n=10, seed=1000 + i)
            paths = save_pair(p, td, prefix=f"pair{i:02d}")
            expected.append((p["prior_count"], p["current_count"], p["delta"]))
        # reload all labels from disk, verify counts
        found = sorted(Path(td).glob("*_labels.json"))
        assert len(found) == 10, len(found)
        for path, (pc, cc, d) in zip(found, expected):
            labels = json.loads(path.read_text())
            assert labels["prior_count"] == pc, path
            assert labels["current_count"] == cc, path
            assert labels["delta"] == d, path
            assert labels["delta"] == labels["current_count"] - labels["prior_count"]


TESTS = [
    ("grid_core.random_mask", test_random_mask),
    ("grid_core.render_grid", test_render_grid),
    ("grid_core.roundtrip", test_render_roundtrip),
    ("grid_core.count", test_count_matches_mask),
    ("transforms.dims", test_transforms_keep_dims),
    ("transforms.deterministic", test_apply_all_deterministic),
    ("transforms.orientation", test_transforms_orientation),
    ("rectify.roundtrip", test_rectify_roundtrip),
    ("underwater.levels", test_turbidity_levels),
    ("underwater.murk", test_high_murkier_than_zero),
    ("underwater.invalid", test_invalid_turbidity_raises),
    ("underwater.tint", test_apply_tint_bluer),
    ("pairs.keys", test_pair_keys_and_masks),
    ("pairs.label_math", test_pair_label_math),
    ("pairs.save", test_save_pair_files_and_labels),
    ("integration.pipeline", test_pipeline_on_current_image),
    ("integration.batch10", test_end_to_end_batch),
]


def main():
    failed = 0
    for name, fn in TESTS:
        try:
            check(name, fn)
        except Exception:
            failed += 1
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    if failed:
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
