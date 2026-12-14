"""Seagrass grid renderer. 10x10 random green/white grid for MATE ROV task 1.1."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# palette
GREEN = (34, 139, 34)       # forest green — seagrass present
WHITE = (245, 245, 245)     # off-white — no seagrass
LINE_COLOR = (60, 60, 60)   # dark gray grid lines
LINE_WIDTH = 2


def random_mask(n=10, green_prob=0.5, seed=None):
    """Generate (n,n) uint8 mask. 1=green, 0=white. Seed for repro."""
    rng = np.random.default_rng(seed)
    return (rng.random((n, n)) < green_prob).astype(np.uint8)


def render_grid_from_mask(mask, cell_size=60):
    """Render PIL image from existing mask. Grid lines drawn between cells."""
    n = mask.shape[0]
    img_size = n * cell_size
    img = Image.new("RGB", (img_size, img_size), WHITE)
    draw = ImageDraw.Draw(img)

    # fill cells
    for r in range(n):
        for c in range(n):
            if mask[r, c]:
                x0, y0 = c * cell_size, r * cell_size
                draw.rectangle([x0, y0, x0 + cell_size - 1, y0 + cell_size - 1], fill=GREEN)

    # grid lines — horizontal then vertical
    for i in range(n + 1):
        # horizontal
        y = i * cell_size
        draw.line([(0, y), (img_size, y)], fill=LINE_COLOR, width=LINE_WIDTH)
        # vertical
        x = i * cell_size
        draw.line([(x, 0), (x, img_size)], fill=LINE_COLOR, width=LINE_WIDTH)

    return img


def render_grid(n=10, cell_size=60, green_prob=0.5, seed=None):
    """Render random grid. Returns (image, mask, count)."""
    mask = random_mask(n=n, green_prob=green_prob, seed=seed)
    img = render_grid_from_mask(mask, cell_size=cell_size)
    return img, mask, int(mask.sum())


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "samples"
    out_dir.mkdir(exist_ok=True)

    img, mask, count = render_grid(seed=42)
    out_path = out_dir / "grid_sample.png"
    img.save(out_path)
    print(f"saved {out_path}  green={count}/100")
