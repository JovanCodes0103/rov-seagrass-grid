# Seagrass Grid Reader — MATE ROV 2027 Task 1.1

Synthetic-data-trained model that reads the 10×10 seagrass grid underwater.
MATE ROV 2027 RANGER, p.25 Task 1.1 "Instant Replay Review": compare prior vs
current grid image, report net change in green squares.

## Pipeline

```
photo → rectify.py (detect sheet, unwrap to canonical square)
      → GridNet (~100k params CNN, per-cell green mask)
      → count + delta (prior vs current)
```

- `rectify.py` — geometric stage: find the laminated sheet, straighten it.
  CNN never sees warped grids; it handles only photometric degradation.
- `model.py` — GridNet: 3 conv blocks + 1×1 head + bilinear → 10×10 logits.
- `predict.py` — CLI: image → mask/count; two images → delta. Confidence-gated
  geometric fallback for high-turbidity frames.
- `web_app.py` — Flask upload UI (localhost:5000).
- `make_dataset.py` — synthetic generator: random grid + warp + underwater
  (4 MATE turbidity levels) + brightness jitter, 10-worker parallel.
- `train.py` / `train_highturb.py` — base training + high-turb fine-tune.
- `test_holdout.py` — 8k fresh-sample evaluation.

## Hardware / env

- Apple M5 GPU via torch MPS; 10-core CPU for dataset generation.
- Python 3.14: `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`
- deps: torch, numpy, Pillow, scipy, flask, matplotlib

## Usage

```bash
# regenerate dataset (12k train, 1.5k val, 400 clean-val)
python make_dataset.py --train 12000 --val 1500 --clean-val 400

# train + evaluate
python train.py
python test_holdout.py

# build test images + run the web UI
python web_app.py        # → http://127.0.0.1:5000

# CLI inference
python predict.py <img.png>
python predict.py <prior.png> <current.png>
```

`data/`, `*.pt`, `test_images/`, `samples/` are gitignored — regenerate them.

## Current results

8k fresh holdout: **cell 0.99978, exact-grid 0.99663, count MAE 0.0035**.
Remaining misses are all high-turbidity frames; v4 (AvgPool + strided 4×4 head)
is applied in `model.py`/`predict.py` but not yet retrained.

## docs/

- `STATUS.md` — full status, issue history, hardware, constraints.
- `LAB_NOTEBOOK.md` — autonomous-fix-loop log (v1–v4).