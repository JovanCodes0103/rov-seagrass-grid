"""Paired prior/current seagrass grids with net-change labels. MATE ROV task 1.1 Instant Replay Review.

Run as a module from p25-task1.1-seagrass/: python -m generator.pairs
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from .grid_core import random_mask, render_grid_from_mask


def flip_mask(mask, flip_prob, rng):
    """XOR each cell with a Bernoulli flip. Returns (flipped uint8 mask, bool flip flags)."""
    flags = rng.random(mask.shape) < flip_prob
    return (mask ^ flags.astype(np.uint8)).astype(np.uint8), flags


def generate_pair(n=10, cell_size=60, flip_prob=0.15, seed=None):
    """Prior mask, then current mask by flipping each cell with prob flip_prob. Images + labels.

    delta = current_count - prior_count: positive=recovery, negative=decrease, zero=no net change.
    """
    if not 0.0 <= flip_prob <= 1.0:
        raise ValueError(f"flip_prob must be in [0,1], got {flip_prob}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    # independent streams: prior draw vs flip draw, both reproducible from seed
    prior_ss, flip_ss = np.random.SeedSequence(seed).spawn(2)

    prior_mask = random_mask(n=n, seed=prior_ss)
    current_mask, flags = flip_mask(prior_mask, flip_prob, np.random.default_rng(flip_ss))

    prior_count = int(prior_mask.sum())
    current_count = int(current_mask.sum())

    return {
        "prior_image": render_grid_from_mask(prior_mask, cell_size=cell_size),
        "current_image": render_grid_from_mask(current_mask, cell_size=cell_size),
        "prior_mask": prior_mask,
        "current_mask": current_mask,
        "prior_count": prior_count,
        "current_count": current_count,
        "delta": current_count - prior_count,
        "n_flipped": int(flags.sum()),
        "seed": seed,
    }


def generate_batch(n_pairs=10, seed=None, **kwargs):
    """N pairs, one unique seed each. Base seed (or entropy) makes the whole batch reproducible."""
    if n_pairs < 1:
        return []
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)
    # base+i, not spawn(): spawned SeedSequences share .entropy, so they are not unique ints.
    # SeedSequence decorrelates nearby seeds, so offsets stay independent streams.
    return [generate_pair(seed=seed + i, **kwargs) for i in range(n_pairs)]


def save_pair(pair, out_dir, prefix="pair"):
    """Write prior/current PNGs + labels JSON. Returns the three file paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_path = out_dir / f"{prefix}_prior.png"
    current_path = out_dir / f"{prefix}_current.png"
    labels_path = out_dir / f"{prefix}_labels.json"

    pair["prior_image"].save(prior_path)
    pair["current_image"].save(current_path)
    labels_path.write_text(
        json.dumps(
            {
                "prior_count": pair["prior_count"],
                "current_count": pair["current_count"],
                "delta": pair["delta"],
                "prior_mask": pair["prior_mask"].tolist(),
                "current_mask": pair["current_mask"].tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    return {"prior": str(prior_path), "current": str(current_path), "labels": str(labels_path)}


def _selfcheck():
    """Assert-based check of flip + label invariants, incl. all-green/all-white/zero-delta edges."""
    p = generate_pair(n=10, seed=1234)
    assert p["delta"] == p["current_count"] - p["prior_count"]
    assert p["n_flipped"] == int((p["prior_mask"] != p["current_mask"]).sum())
    assert p["prior_mask"].dtype == np.uint8 and p["prior_mask"].shape == (10, 10)
    assert generate_pair(n=10, seed=1234)["current_mask"].tolist() == p["current_mask"].tolist()

    # flip_prob=0 -> identical, zero delta; flip_prob=1 -> exact inversion
    same = generate_pair(n=8, flip_prob=0.0, seed=7)
    assert same["n_flipped"] == 0 and same["delta"] == 0
    assert same["prior_mask"].tolist() == same["current_mask"].tolist()
    inv = generate_pair(n=8, flip_prob=1.0, seed=7)
    assert inv["n_flipped"] == 64
    assert (inv["prior_mask"] ^ inv["current_mask"]).sum() == 64

    # degenerate priors: all green flips to 0 green, all white flips to all green
    for val, flipped_sum in ((1, 0), (0, 100)):
        f, flags = flip_mask(np.full((10, 10), val, dtype=np.uint8), 1.0, np.random.default_rng(0))
        assert int(f.sum()) == flipped_sum and flags.all() and f.dtype == np.uint8

    # zero delta with real flips: one loss cancels one gain
    m = np.zeros((2, 2), dtype=np.uint8)
    m[0, 0] = 1
    flags = np.zeros((2, 2), dtype=bool)
    flags[0, 0] = flags[1, 1] = True
    flipped = (m ^ flags.astype(np.uint8)).astype(np.uint8)
    assert int(flipped.sum()) == int(m.sum()) == 1
    assert int(flags.sum()) == 2
    assert flipped.tolist() == [[0, 0], [0, 1]]

    # batch: unique seeds, kwargs forwarded
    b = generate_batch(n_pairs=5, n=6, flip_prob=0.5, seed=99)
    assert len({x["seed"] for x in b}) == 5
    assert all(x["prior_mask"].shape == (6, 6) for x in b)
    again = generate_batch(n_pairs=5, n=6, flip_prob=0.5, seed=99)
    assert again[3]["current_mask"].tolist() == b[3]["current_mask"].tolist()
    assert generate_batch(n_pairs=0) == []
    # save_pair round trip
    with tempfile.TemporaryDirectory() as td:
        paths = save_pair(p, td, prefix="t")
        assert all(Path(v).is_file() for v in paths.values())
        saved = json.loads(Path(paths["labels"]).read_text())
        assert saved["delta"] == p["delta"]
        assert saved["prior_mask"] == p["prior_mask"].tolist()

    for bad in (-0.1, 1.5):
        try:
            generate_pair(flip_prob=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"flip_prob={bad} should raise")
    print("selfcheck ok")


if __name__ == "__main__":
    _selfcheck()

    out_dir = Path(__file__).resolve().parent.parent / "samples" / "pairs"
    pairs = generate_batch(n_pairs=5, seed=2025)

    deltas = []
    for i, pair in enumerate(pairs, start=1):
        paths = save_pair(pair, out_dir, prefix=f"pair{i:02d}")
        deltas.append(pair["delta"])
        print(
            f"pair{i:02d} seed={pair['seed']} prior={pair['prior_count']:3d} "
            f"current={pair['current_count']:3d} delta={pair['delta']:+3d} "
            f"flipped={pair['n_flipped']:3d} -> {Path(paths['labels']).name}"
        )

    arr = np.array(deltas)
    print(
        f"\ndelta stats (n={len(arr)}): min={arr.min()} max={arr.max()} "
        f"mean={arr.mean():+.2f} recovery={int((arr > 0).sum())} "
        f"decrease={int((arr < 0).sum())} unchanged={int((arr == 0).sum())}"
    )
    print(f"saved to {out_dir}")
