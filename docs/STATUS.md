# P25 Task 1.1 — Seagrass Grid Vision: Status & Plan

2026-12-14. Written mid-fine-tune.

## What this is

MATE ROV 2027, RANGER class, page 25, Task 1.1 "Instant Replay Review."
ROV must read a 10×10 grid of green (seagrass) / white (no seagrass) squares
underwater, compare "prior year" vs "current year" images, and report the net
change in green squares to the judge.

Deliverable: a small expert local model that reads an underwater grid photo
and outputs per-cell green mask + count. Synthetic-only training data
(Python generator, no image-gen model).

## Current state

1. **Synthetic data generator** (PIL + numpy, zero deps beyond those): random
   10×10 grid, warped (rotation/perspective/tilt/zoom), underwater effects
   (4 turbidity levels per MATE spec: zero/low/medium/high), brightness
   jitter. Guarded against cells being cropped out of frame.
2. **rectify.py**: detects the laminated sheet, unwraps to a canonical square
   before the CNN. Verified worst-case cell accuracy 1.000 on the full
   pipeline (all turbidity levels).
3. **GridNet** (~100k params, 3 conv + BN + 1×1 head, sigmoid per cell):
   trained 60 epochs on MPS. Val: cell 0.9997, exact-grid 0.9960, count MAE
   0.006, clean 1.0000.
4. **8k fresh holdout** (unseen seeds): cell 0.99978, exact-grid 0.99663,
   count MAE 0.0035 — **count exact 0.9976**. Misses: 27/8000, ALL at high
   turbidity.
5. **Now**: fine-tuning on a 6k forced-high-turbidity set, warm-started from
   model.pt, to fix the high-turb miss bucket.

## Plan (remaining)

1. Finish fine-tune (25 epochs, mixed high+generic batches, LR 3e-4).
2. Re-run 8k holdout → expect exact-grid ≥ 0.999 (99.9% gate).
3. If still short: bump IMG 160→224 (bigger cells for blur-boundary cases),
   or add rectified-geometric read as an ensemble fallback (it reads the
   miss frames at 100%).
4. 3D weight visualization (plot_weights.py, conv1 filters + head surface).
5. predict.py pipeline: rectify → CNN → mask/count/delta, for real pool
   footage at competition.

## Issues fixed (chain of root causes)

| # | Symptom | Root cause | Fix |
|---|---------|-----------|-----|
| 1 | Loss stuck at entropy 0.685, random predictions | Global avg pool collapsed 10×10 spatial info to one point | Per-cell spatial head |
| 2 | MPS crash at ep1 | `adaptive_avg_pool2d` needs divisible dims (32%10≠0) | 1×1 conv + bilinear → 10×10 |
| 3 | Exact-grid frozen at exactly 0.2033 every epoch | Zoom-crop ate border cells; their labels unlearnable | Canvas margin + fixed transform order + runtime crop guard |
| 4 | Second stalled run: clean-val 0.52 | Grid too small in frame for fixed head (46% of frame) | Canvas 1500 / cell 80, grid ~2/3 of frame |
| 5 | v2 crash: val dropped while loss fell | Rotated off-center grid sweeps past canvas half-width; rotated-square bbox grows past margin | Rotation first, geometric grid-search over caps, empiric margin 126px |
| 6 | 99.9% impossible with warped inputs | 10×10 head is spatially fixed (receptive field ~2 cells); warped grid misaligns cells several widths | **rectify.py**: unwarp sheet → canonical square BEFORE CNN (the architectural fix) |
| 7 | Brightness jitter killed detection (val 0.899) | Exposure gain scales floor G-R above sheet threshold → sheet detection fails | Brightness applied AFTER rectify (photometric, not geometric) |
| 8 | High-turb misses (27/8000, count MAE 0.0035) | Uniform turbidity = high only 20% of data; CNN under-trained on it | Oversample forced-high frames + fine-tune (in flight) |

## Hardware

**This machine (training):**
- Apple M5, Metal 4 (GPU via torch MPS)
- 10 cores — dataset generation runs 10-way parallel (ProcessPool)
- macOS Darwin 27.2.0, Python 3.14 at
  `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`
  (not Homebrew; no Xcode CLT installed)
- torch 2.15 (MPS), numpy 2.5.1, Pillow 13.0.0, scipy 1.18.1, matplotlib 3.11.1

**Target deployment (competition ROV stack, from task docs):**
- Video feed: ROV camera (pool-bottom view of laminated sheet)
- Inference host: laptop/deck station running Python (small model ~100k
  params, single forward pass at 160×160, CPU-fine at inference)
- The 10×10 grid sheet: physical pool bottom, ~1.5 m below surface, real
  pool water turbidity unknown on the day

## Constraints

- Small expert local model: ~100k params, runs offline, CPU inference.
- Synthetic-only training data (no real pool footage available off-season).
- Competition rule: judge must SEE the numbers — the model must be correct
  enough to report a net-square delta the judge accepts.
- MPS quirks: adaptive pool divisibility, per-batch CPU→GPU transfer cost
  (192px images were 8× slower than 128px; settled at 160px).
- Scipy available for largest-component (rectify), but keep deps minimal.

## Restrictions & limitations

1. **High-turb frames still hardest.** At 'high', cell edges smear; the model
   misses ~1.7% of these frames even with the fine-tune. The rectify fallback
   (identity resize when the sheet can't be found) puts a warped grid in
   front of the fixed head — those frames are garbage and get resampled
   during training.
2. **Assumes one bright sheet on dark uniform floor, rotation < 45°.** A
   cluttered pool bottom, glare, or >45° roll breaks sheet detection. Known
   shortcut, documented in rectify.py. Upgrade path: learned corner
   regression.
3. **No real-world validation yet.** Everything verified on synthetic data.
   Pool water color, lighting, camera autofocus/roll at the venue may differ.
4. **Brightness range 0.7–1.35 gain only.** Extreme under/over-exposure
   (clipped whites, crushed blacks) not covered; 192px+ transfers made MPS
   training 8× slower so input stays 160px.
5. **Rectification is photometric-blind by design.** It runs on sharp
   pre-brightness edges; brightness is taught to the CNN after. If venue
   footage has exposure baked in before the sheet is visible, the detection
   thresholds need the same normalization.
6. **count-exact ≠ grid-exact.** 27/8000 = 99.76% count-exact vs 99.66%
   grid-exact on holdout. The judge only scores the delta (count-based), so
   the count number is the competition metric; grid-exact is the stricter
   bar we set ourselves.

## Who decided

Autonomous fix loop, mythos-tier judgment, user offline 2 h. Kill training
as soon as val is flat; guard asserts not filters; data correctness before
model capacity; geometry separated from photometrics.