# Training Lab Notebook — Seagrass Grid Model

Autonomous troubleshooting loop, mythos-decided. Started 2026-12-14.

## Context

Goal: small local CNN reads underwater 10×10 green/white grid images,
outputs per-cell green mask + count, matches MATE ROV 2027 Task 1.1
(Instant Replay Review: compare prior vs current grid, report net change).

User standing orders: train on GPU (M5/MPS), after training test on a fresh
larger generated set, push to 99.9% accuracy.

## Timeline

### v1 — first architecture (HISTORY, failed)
- `AdaptiveAvgPool2d(1)` global pool: destroyed spatial info. Loss stuck at
  ~0.685 (= log 2, entropy), val cell acc 0.53, countMAE exploded 4→30.
  Model could only learn global green rate. **Root cause identified.**
- Secondary bug: underwater effects applied at 120px (blur sigma 5.5 there
  washes the grid out). Rendered 600px then downscaled to 128px.

### v2 — spatial head + 600px fx (fixed those two)
- Head: 1×1 conv + AdaptiveAvgPool((10,10)). Clean-val 100% exact at ep1.
  But MPS crash: `adaptive_avg_pool2d` requires divisible dims (32 % 10 != 0).
  Swapped to 1×1 conv on 32×32 logit map + bilinear interpolate to 10×10.
  Model runs CPU + MPS.
- val cell acc stalled 0.606-0.626, exact EXACTLY 0.2033 every epoch,
  countMAE oscillating 5-13. Flat val = model can't learn border cells.

### v3 — root cause: edge cropping (CURRENT)
Diagnosis:
- `apply_scale_crop` (1.0-1.3x) zoom-crops the frame -> grid rows/cols at
  image border get cut off. Their labels are unlearnable (pixels gone).
  Exactly-per-grid accuracy frozen at exactly 0.2033 = evidence.
- `apply_all` shuffled transform order -> unbounded drift in any pipelined
  case.
- Grid filled entire frame, so ANY rotation clipped corners.
- Turbidity sampled uniformly; high-turb frames ~chance for a small model.

Fixes applied:
- Render grid 600px centered on 1100px canvas (pool floor margin 250px).
- Transform order fixed: perspective(0.2) -> tilt(12) -> scale_crop(1.15max)
  -> rotation(25), drift bounded (~50+~40+~72 < 250 margin).
- Runtime guard `cells_in_frame()`: asserts no grid-colored pixel in edge
  strips after warp (green/white tolerance 45), before underwater.
- IMG 192 (cells ~19px at train res), MPS GPU, 10k train.
- Turbidity weighting unchanged for now (uniform), revisit if high-turb is
  the remaining error bucket.

### Decisions (mythos tier)
- Kill training as soon as flat val detected; don't let epochs burn.
- Data correctness > model capacity while synthetic pipeline has bugs.
- Guard asserts, not filters: a cropped cell means label garbage; assert.

## Issues Log
| # | Issue | Cause | Fix | Status |
|---|-------|-------|-----|--------|
| 1 | Loss stuck 0.685, random | Global avg pool killed spatial info | Spatial head | DONE |
| 2 | MPS crash adaptive pool | 32 % 10 != 0 | bilinear interpolate head | DONE |
| 3 | Flat val 0.2033 exact | Zoom-crop ate border cells | Canvas + margin, fixed order, guard | DONE |
| 4 | Guard fired on real crop | scale max 1.3 + tilt 12 + shuffled order | order: rot->persp->tilt->scale_crop, caps, canvas 1400 | DONE |
| 5 | TBD | TBD | TBD | OPEN |

## v3.1 geometry rework
- Crop persisted: `apply_scale_crop` max_scale was still 1.3 in defaults
  (crops 165px/edge, eats margin). Capped 1.15. Tilt 12 -> 10.
- Rotation MUST be first: a rotated off-center corner sweeps past canvas
  half-width once affine warps shift the grid.
- Guard adversarial-verified: fired on broken geometry, silent on safe.

## v3.2 geometry — measured, not guessed (KEY)
- First pass at canvas 1400/cell 64 STILL cropped. Reason: rotation alone
  collapSES the margin (200 -> 74px) because a rotated 800px square's bbox
  grows past the margin — I forgot rotated-square bbox growth entirely.
- Second pass 1500 canvas / 80 cell: rotation 25dg bbox 1045px, margin 350.
  Grid-search over caps, empiric min grid-to-edge margin:
  | config (rot,persp,tilt,scale) | fails/200 | min margin |
  | (20,0.15,8,1.08) | 2 | 0 |
  | (25,0.15,8,1.08) @1500 | 0 | 126 |
  | (25,0.15,8,1.06) @1400/70 | 0 | 160 |
  | (25,0.15,8,1.08) @1500/70 | 0 | 202 |
- VERDICT (mythos): 1500/80 with (25,0.15,8,1.08) — full real roll + margin
  126px. Guard stays as the hard assertion.
- ALSO: 192px images stalled MPS badly (56MB/batch transfer). Dropped IMG
  to 160. (Second stalled run was on unfixed geometry + 192px both.)
- Regenerating: 12k train, 1.5k val, 400 clean-val @160px/1500canvas.

## v4 — rectify pipeline (ARCHITECTURAL PIVOT, the fix)
- 3rd run crashed differently: val exact 0.000, clean-val 0.544, loss barely
  moves. Diagnosis: 10x10 output head is spatially fixed (receptive field
  ~2 cells). A rotated/warped grid puts cell i several cell-widths from
  output position i. The CNN can NEVER learn that mapping; data size and
  capacity are irrelevant. Any residual grid-vs-head misalignment floors
  accuracy at ~0.2-0.55 regardless of photometrics.
- `rectify.py` (on disk 17:39) solves it: detect sheet (tint-robust G-R and
  R features beat the dark floor; caustics add equally to all channels so
  G-R cancels), unwrap quad to canonical square via PIL QUAD, THEN the CNN
  sees a sheet that fills the frame. CNN handles only photometric chill.
- Self-check: warped + all 4 underwater turbidities rectify back to the true
  mask at worst cell acc 1.000. Solid.
- Pipeline now: grid -> canvas -> transforms -> underwater -> rectify -> 160.
  make_dataset / predict / train all sync'd.
- Regenerating train/val/clean-val with rectify in the loop (this run).

## Targets
- val exact-grid: >= 0.99
- fresh held-out 10k+ generated set: >= 0.995 cell, count MAE <= 0.1
- running time budget ~2h