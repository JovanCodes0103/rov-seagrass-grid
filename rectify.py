#!/usr/bin/env python3
"""Canonicalize a grid photo: find the laminated sheet, unwrap to a square.

Why: GridNet's 10x10 head is spatially fixed (receptive field ~2 cells), so a
rotated/perspective grid moves cells several cell-widths away from their output
positions and the model can never learn the mapping. Unwarping first makes the
input distribution canonical; the CNN then only handles photometric degradation.

Two detectors (numpy + PIL only, offline-safe), picked per photo by confident
cell count (_conf) minus a laminate-outside penalty, tie-break by grid-wall
darkness (_walls):

1. Sheet-mask corners (_mask_corners). Sheet pixels differ from the dark pool
   floor (0,60,90) in two tint-robust features: G-R is high for green cells
   (~90-105) and ~0 for white; R is high for white cells. Caustics add equally
   to all channels, so G-R cancels them; 8x8 block averaging kills single-pixel
   particles and noise. sheet = (G-R > 70) | (R > 65). Floor: G-R <= 60,
   R <= ~50 worst caustic peak. Fails when venue light pushes the floor past
   those thresholds (bright caustics) or a laminate border widens the sheet.

2. Grid-line Hough lattice (_candidates). Top-hat darkness peaks -> Hough
   lines -> circular angle clusters -> 1D projective lattice per family ->
   best orthogonal family pair -> absolute index anchor from green-free
   outside strips. Survives bright floor and laminate borders because it
   reads the printed lines, not the sheet silhouette. Falls back to the mask
   path when too few lines survive (heavy blur).

A rotation-fill frame (photo rotated inside a solid-color canvas) is first
de-rotated (_derotate): the fill triangles give the angle mod 90, verified by
bbox fill fraction. Both the original and the de-rotated source compete in
the selector, so a bad de-rotation cannot win alone.

  IMPORTANT: this runs on the PRE-brightness frame. Exposure jitter is applied
  AFTER rectification in the data pipeline — brightness is photometric noise
  the CNN must learn, while sheet detection needs sharp edges, and blur at
  high turbidity already smears sheet-color into the floor. Decoupling the
  two keeps detection working (verified worst cell acc 1.000 on clean-edge
  frames) and still gives the CNN realistic exposure variety.
PIL QUAD unwraps the quad to a canonical square.

shortcut: assumes one bright sheet on a dark floor, rotation < 45deg; upgrade
to learned corner regression if venue photos violate that (clutter, >45deg).
"""
import numpy as np
from PIL import Image, ImageFilter

DET = 188  # mask detection resolution: ~8x8 block average of the 1500px canvas


def _mask_corners(img):
    """Return (TL, TR, BR, BL) pixel corners of the sheet mask, or None."""
    small = img.convert("RGB").resize((DET, DET), Image.BOX)  # area-average blocks
    a = np.asarray(small, dtype=np.float32)
    mask = ((a[:, :, 1] - a[:, :, 0]) > 70) | (a[:, :, 0] > 65)
    # opening kills thin bright caustic streaks on the floor: real pool light
    # pushes floor R past 65 and drags the corner extremes off the sheet.
    # The sheet is a solid ~100px blob at DET, streaks are a few px wide.
    mimg = Image.fromarray((mask * 255).astype(np.uint8))
    mimg = mimg.filter(ImageFilter.MinFilter(7)).filter(ImageFilter.MaxFilter(7))
    mask = np.asarray(mimg) > 127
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


def _grid_crop(img):
    """Trim a white laminate border: real MATE sheets carry a margin around
    the printed grid, so unwrapping the sheet edge leaves cells inset and the
    fixed 10x10 head misaligned. The printed grid lines are neutral dark; the
    border is bright and the pool floor is blue, so a neutral-dark bbox finds
    the grid itself. No-op when lines already reach the frame edge."""
    a = np.asarray(img, dtype=np.int16)
    dark = (a.max(axis=2) < 110) & ((a[:, :, 2] - a[:, :, 0]) < 35)
    if dark.sum() < 20:
        return img  # lines invisible (heavy blur): nothing safe to crop to
    ys, xs = np.nonzero(dark)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = img.size
    if (x1 - x0) < 0.6 * w or (y1 - y0) < 0.6 * h:
        return img  # bbox too small: stray dark specks, not the grid
    if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
        return img
    # crop only when a bright laminate margin really sits outside the bbox.
    # The synthetic render has no right/bottom outer line, so its dark bbox
    # stops one cell short: there the margin is cell colors, not white.
    bright = a.min(axis=2) > 140
    margins = [(bright[:y0, :], y0), (bright[y1:, :], h - y1),
               (bright[:, :x0], x0), (bright[:, x1:], w - x1)]
    # a laminate border surrounds the grid on ALL four sides; the synthetic
    # render lacks right/bottom outer lines, so its bbox touches top/left.
    if any(thick <= 2 for _, thick in margins):
        return img
    for strip, thick in margins:
        if thick > 0.2 * w or strip.mean() < 0.8:
            return img
    return img.crop((x0, y0, x1, y1)).resize((w, h), Image.BILINEAR)


def _mask_rectify(img, out_size=160):
    """Mask-path canonical square. Identity resize when no sheet is detected."""
    corners = _mask_corners(img)
    if corners is None:
        return _grid_crop(img.convert("RGB").resize((out_size, out_size), Image.BILINEAR))
    tl, tr, br, bl = corners
    # PIL QUAD source order: NW, SW, SE, NE (same order apply_perspective uses)
    quad = (*tl, *bl, *br, *tr)
    out = img.convert("RGB").transform((out_size, out_size), Image.QUAD, quad,
                                       Image.BILINEAR)
    return _grid_crop(out)


def _mask_refine(img, out_size, K):
    """No-lattice fallback (heavy caustics break Hough): the mask quad spans the
    laminate sheet, so the grid is a shrunk copy. _grid_crop's line snap fails
    under caustics, leaving the grid too big (miss 4138/7816). Search scale +
    offset of the mask quad, scored by confident cells + wall darkness, which
    peaks when cell centers clear the printed lines."""
    corners = _mask_corners(img)
    if corners is None:
        return _mask_rectify(img, out_size)
    q = np.array(corners)
    cen = q.mean(0)
    best = None
    for sc in np.arange(0.76, 1.01, 0.02):
        for dx in (-6, 0, 6):
            for dy in (-6, 0, 6):
                q2 = cen + (q - cen) * sc + [dx, dy]
                canon = _grid_crop(_warp(img, q2.tolist(), out_size))
                a = np.asarray(canon, dtype=np.float32)
                score = _conf(a, 0, 0, out_size) + K * _walls(a)
                if best is None or score > best[0]:
                    best = (score, canon)
    return _finish(best[1], out_size)


# --- grid-line Hough lattice path -------------------------------------------
HDET = 500  # lattice detection resolution: line peaks need finer rho bins
CEN = np.array([HDET / 2.0, HDET / 2.0])
THETAS = np.arange(-45, 136, 1.0)
RHO_OFF = 360
RHO_N = 1080


def _tophat(img):
    small = img.convert("RGB").resize((HDET, HDET), Image.BOX)
    a = np.asarray(small, dtype=np.float32)
    mx = a.max(2)
    bg = np.asarray(Image.fromarray(mx.astype(np.uint8)).filter(ImageFilter.MaxFilter(9)),
                    dtype=np.float32)
    return np.clip(bg - mx - 8.0, 0, None)


def _cdiff(a, b):
    """Circular angle difference mod 180 (line normals are unoriented)."""
    return abs(((a - b + 90) % 180) - 90)


def _hough_acc(t):
    ys, xs = np.nonzero(t > 0)
    w = t[ys, xs].astype(np.float64)
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    rad = np.deg2rad(THETAS)
    cos, sin = np.cos(rad), np.sin(rad)
    acc = np.empty((len(THETAS), RHO_N))
    for i in range(len(THETAS)):
        r = np.clip((x * cos[i] + y * sin[i] + RHO_OFF).astype(int), 0, RHO_N - 1)
        acc[i] = np.bincount(r, weights=w, minlength=RHO_N)[:RHO_N]
    acc = (np.roll(acc, 1, 1) + 2 * acc + np.roll(acc, -1, 1)) / 4
    return acc, (x, y, w)


def _global_peaks(acc):
    kept = []
    for lo, hi in ((0, 91), (91, len(THETAS))):
        sub = acc[lo:hi]
        mx = sub.max()
        if mx <= 0:
            continue
        ths = THETAS[lo:hi]
        loc = ((sub > 0.08 * mx)
               & (sub >= np.roll(sub, 1, 1)) & (sub > np.roll(sub, -1, 1)))
        ii, rr = np.nonzero(loc)
        cand = sorted(zip(sub[ii, rr], ths[ii], rr - RHO_OFF), reverse=True)
        fk = []
        for score, th, rho in cand:
            n = np.array([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))])
            p = rho - CEN @ n
            if any(abs(p - k[3]) < 8 for k in fk):
                continue
            fk.append((float(score), float(th), float(rho), float(p)))
            if len(fk) >= 30:
                break
        kept.extend(fk)
    return kept


def _band_peaks(acc, dom):
    """Rho-peak extraction in a +-5deg band around dom (NMS p<12). The band
    center is chosen by clustering so a rotation-fill frame edge cannot
    starve the grid family."""
    # circular band (a family near 135 wraps to -45 in THETAS); integer center
    # keeps the column set stable under sub-degree refine jitter.
    dom = float(round(dom))
    band = np.array([_cdiff(t, dom) <= 5 for t in THETAS])
    ss = acc[band]
    bb = THETAS[band]
    # threshold against the FAMILY max, not the band max: a lower band-local
    # threshold admits weak caustic peaks that corrupt the line set.
    lo, hi = (0, 91) if dom < 45 else (91, len(THETAS))
    mx = acc[lo:hi].max()
    if mx <= 0:
        return []
    loc = ((ss > 0.10 * mx)
           & (ss >= np.roll(ss, 1, 1)) & (ss > np.roll(ss, -1, 1)))
    ii, rr = np.nonzero(loc)
    cand = sorted(zip(ss[ii, rr], bb[ii], rr - RHO_OFF), reverse=True)
    kept = []
    for score, th, rho in cand:
        n = np.array([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))])
        p = rho - CEN @ n
        if any(abs(p - (k[2] - CEN @ np.array(
                [np.cos(np.deg2rad(k[1])), np.sin(np.deg2rad(k[1]))]))) < 12 for k in kept):
            continue
        kept.append((float(score), float(th), float(rho)))
        if len(kept) >= 15:
            break
    return kept


def _refine(peak, x, y, w):
    """Weighted TLS line fit on inlier top-hat points near the peak line."""
    _, th, rho = peak
    n = np.array([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))])
    d = x * n[0] + y * n[1] - rho
    sel = np.abs(d) < 3.0
    if w[sel].sum() <= 0:
        return th, rho
    ww = w[sel]
    pts = np.stack([x[sel], y[sel]], 1)
    c = (pts * ww[:, None]).sum(0) / ww.sum()
    cov = ((pts - c) * ww[:, None]).T @ (pts - c)
    _, _, vt = np.linalg.svd(cov)
    dirv = vt[0]
    nv = np.array([-dirv[1], dirv[0]])
    th2 = np.rad2deg(np.arctan2(nv[1], nv[0]))
    rho2 = float(c @ nv)
    if abs(((th2 - th + 180) % 360) - 180) > 90:
        th2, rho2 = th2 + 180, -rho2
    return float(th2), rho2


def _angle_clusters(refined, gap=3.0):
    """Circular gap clustering of line angles mod 180, weighted by Hough score.
    refined: [(score, theta, rho)] -> list of (weight, mean_theta, members)."""
    items = sorted(((th % 180.0, sc, th, rho) for sc, th, rho in refined))
    if not items:
        return []
    groups = [[items[0]]]
    for it in items[1:]:
        if it[0] - groups[-1][-1][0] > gap:
            groups.append([it])
        else:
            groups[-1].append(it)
    # wraparound merge: first and last group may be one cluster across 0/180
    if len(groups) > 1 and (180.0 - groups[-1][-1][0] + groups[0][0][0]) <= gap:
        groups[0] = groups[-1] + groups[0]
        groups.pop()
    out = []
    for g in groups:
        w = sum(it[1] for it in g)
        # circular mean via doubled angles
        ang = np.deg2rad([it[0] for it in g])
        mean = (np.rad2deg(np.arctan2(np.sin(2 * ang).mean(),
                                      np.cos(2 * ang).mean())) / 2) % 180.0
        out.append((w, mean, [(it[1], it[2], it[3]) for it in g]))
    out.sort(key=lambda c: -c[0])
    return out


def _lattice(lines):
    """lines: [(theta_deg, rho)] -> lattice dict or None.

    Robust period search + 1D projective fit p(k)=(a k+b)/(c k+1). Indices are
    RELATIVE to the first inlier; absolute anchoring happens later (_anchor).
    """
    if len(lines) < 5:
        return None
    th = np.array([l[0] for l in lines])
    med_th = float(np.median(th))
    # fixed 4deg gate: trims perspective extremes to the core parallel set.
    # Widening it lets edge outliers corrupt the period median (regressed real
    # photos). Rotation jitter is handled by cluster band selection, not here.
    keep = np.abs(th - med_th) < 4.0
    if keep.sum() < 5:
        return None
    th = th[keep]
    lines = [l for l, k in zip(lines, keep) if k]
    ns = np.stack([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))], 1)
    p = np.array([l[1] for l in lines]) - ns @ CEN
    order = np.argsort(p)
    p, th = p[order], th[order]
    if p[-1] - p[0] < 0.25 * HDET:
        return None
    diffs = np.unique(np.round(np.diff(p), 1))
    med = float(np.median(np.diff(p)))

    # Wide period window: bright caustics interleave half-period troughs that
    # drop the median below the true period (bare-frame failure), and missing
    # lines double it. Searching the wide set and scoring by inlier COUNT lets
    # the true 11-line lattice beat the half-period's 6-8. n_in>=5 keeps sparse
    # perspective-drifted real families alive; extent 7..12 admits the
    # integer-border sheet edges (absolute index fixed later by _anchor).
    best = None
    # true grid period spans ~10 cells over >=0.4*HDET; caustic half-period
    # troughs sit near half that. Floor the period to kill half-period lattices
    # that would otherwise win on inlier count (rotation / bare stress).
    for per in [d for d in diffs if max(0.45 * med, 0.038 * HDET) <= d <= 3.2 * med]:
        for ref in range(len(p)):
            k = np.round((p - p[ref]) / per)
            inl = np.abs((p - p[ref]) - k * per) < 0.18 * per
            ki = k[inl]
            if len(np.unique(ki)) != len(ki):
                continue
            n_in = int(inl.sum())
            ext = ki.max() - ki.min()
            if n_in < 5 or ext > 12 or ext < 7:
                continue
            kk = ki - ki.min()
            pp = p[inl]
            A = np.stack([kk, np.ones_like(kk), -kk * pp], 1)
            coef, *_ = np.linalg.lstsq(A, pp, rcond=None)
            a, b, c = coef
            res = float(np.max(np.abs(pp - (a * kk + b) / (c * kk + 1))))
            if res > 0.08 * per:
                continue
            # grid spans exactly 10 cells: over-span lattices (ext>10) swallowed
            # a sheet-edge line and stretch the period; break count ties toward
            # ext<=10 (real_03: ext11 per22.3 vs true ext10 per21.2).
            key = (n_in, -max(0, ext - 10), -res / per)
            if best is None or key > best[0]:
                best = (key, kk, th[inl], (a, b, c), n_in, res / per)
    if best is None:
        return None
    _, ki, thi, (a, b, c), n_in, rel_res = best
    tc = np.polyfit(ki, thi, 1) if len(ki) >= 3 else (0.0, thi.mean())
    lo, hi = thi.min() - 3, thi.max() + 3

    def pos(k):
        return (a * k + b) / (c * k + 1)

    def thf(k):
        return float(np.clip(np.polyval(tc, k), lo, hi))

    return dict(pos=pos, thf=thf, n=n_in, res=rel_res, ki=ki)


def _line(p, th):
    n = np.array([np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))])
    return n, p + CEN @ n


def _intersect(l0, l1):
    (n0, r0), (n1, r1) = l0, l1
    M = np.stack([n0, n1])
    if abs(np.linalg.det(M)) < 1e-6:
        return None
    return np.linalg.solve(M, [r0, r1])


def _quad_at(lv, lh, k0v, k1v, k0h, k1h):
    v0 = _line(lv["pos"](k0v), lv["thf"](k0v))
    v1 = _line(lv["pos"](k1v), lv["thf"](k1v))
    h0 = _line(lh["pos"](k0h), lh["thf"](k0h))
    h1 = _line(lh["pos"](k1h), lh["thf"](k1h))
    quad = [_intersect(v0, h0), _intersect(v1, h0),
            _intersect(v1, h1), _intersect(v0, h1)]  # TL TR BR BL
    if any(q is None for q in quad):
        return None
    return np.array(quad)


def _strip_pts(det, lv, lh, q0, q1, r0, r1, frs=None):
    """Sample points in the quad between v-offsets q0..q1 and h-offsets r0..r1,
    by line intersections in HDET space (perspective-exact, no warp drift)."""
    pts = []
    va, ha = lv["thf"](5), lh["thf"](5)  # normal drift over grid < 1deg
    if frs is None:
        frs = np.linspace(0.02, 0.98, 10)
    for fq in np.linspace(0.2, 0.8, 6):
        vl = _line(q0 + (q1 - q0) * fq, va)
        # 10 tangential samples near cell centers: edge-column green must stay
        # visible, else a sparse edge row (1000000001) reads green-free and a
        # window holding the laminate border row ties or wins.
        for fr in frs:
            hl = _line(r0 + (r1 - r0) * fr, ha)
            pt = _intersect(vl, hl)
            if pt is None:
                continue
            xi, yi = int(round(pt[0])), int(round(pt[1]))
            if 0 <= xi < det.shape[1] and 0 <= yi < det.shape[0]:
                pts.append(det[yi, xi])
    return np.array(pts, dtype=np.float32).reshape(-1, 3)


def _green_frac(p):
    if len(p) == 0:
        return 0.0
    g = p[:, 1]
    return float(((g - p[:, 0] > 40) & (g - p[:, 2] > 20)).mean())


def _floor_frac(p):
    """Blue pool-floor fraction: B-R large. Caustics add equally to all
    channels so B-R survives them; laminate white and cell white have B-R~0."""
    if len(p) == 0:
        return 0.0
    return float(((p[:, 2] - p[:, 0]) > 40).mean())


def _white_frac(p):
    """Bright non-green fraction: cell-white / laminate. Floor is dark, so a
    window holding a real cell row has more of this than one holding a floor
    band. Tertiary tie-break after green and cross-line structure (miss 2395)."""
    if len(p) == 0:
        return 0.0
    g = (p[:, 1] - p[:, 0] > 40) & (p[:, 1] - p[:, 2] > 20)
    return float((~g & (p.max(1) > 170)).mean())


def _strip_green(det, lv, lh, q0, q1, r0, r1, frs=None):
    return _green_frac(_strip_pts(det, lv, lh, q0, q1, r0, r1, frs))


def _band_linefrac(det, la, lb, j):
    """Fraction of the 9 internal lb-lines that are printed-dark across band j's
    center. A real cell row (even all-white) carries the printed grid lines; a
    laminate border / floor band has none. Breaks inside-green ties that abs(s)
    would otherwise pin to a border-shifted window (miss 706/6944/92)."""
    va = la["thf"](j + 0.5)
    hl = _line(la["pos"](j + 0.5), va)

    def samp(pt):
        xi, yi = int(round(pt[0])), int(round(pt[1]))
        if 0 <= xi < det.shape[1] and 0 <= yi < det.shape[0]:
            return float(det[yi, xi].max())
        return None

    centers = []
    for k in range(10):
        hc = _line(lb["pos"](k + 0.5), lb["thf"](k + 0.5))
        pt = _intersect(hc, hl)
        if pt is not None:
            v = samp(pt)
            if v is not None:
                centers.append(v)
    if not centers:
        return 0.0
    med = float(np.median(centers))
    dark = tot = 0
    for k in range(1, 10):
        ha = lb["thf"](k)
        vl = _line(lb["pos"](k), ha)
        pt = _intersect(vl, hl)
        if pt is None:
            continue
        n = np.array([np.cos(np.deg2rad(ha)), np.sin(np.deg2rad(ha))])
        vals = [samp(pt + n * o) for o in (-2, -1, 0, 1, 2)]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        tot += 1
        if min(vals) < 0.85 * med:
            dark += 1
    return dark / max(tot, 1)


def _flat_cells(det, lv, lh):
    """Median per-cell interior std. Synthetic renders have flat cells (~0);
    real photos are textured (>~8). Lets a sparse real lattice keep the proven
    narrow anchor while a sparse synthetic one still uses wide edge bounds."""
    ss = []
    for r in range(10):
        y = int(round(lh["pos"](r + 0.5)))
        for c in range(10):
            x = int(round(lv["pos"](c + 0.5)))
            if 2 <= x < det.shape[1] - 2 and 2 <= y < det.shape[0] - 2:
                p = det[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3)
                ss.append(p.std(0).mean())
    return float(np.median(ss)) if ss else 99.0


def _anchor(det, lv, lh, axis):
    """Absolute index shift of the first inlier along one axis.

    The true grid spans exactly 10 cells, so the correct window is the one whose
    immediate outside strips on BOTH sides are green-free (laminate border or
    floor). A window shifted by one cell has a cell strip outside one edge ->
    green there (P(all-white row)=2^-10). Sampled directly in HDET space via line
    intersections so perspective spacing drift cannot misplace the strips.
    Ties favor shift 0.

    When NO shift passes the green-free gate (rotation fill / caustics / sparse
    background green corrupt every outside strip, or the grid is cut by the
    photo edge so green sits outside every window), fall back to the
    max-inside-green shift instead of blindly returning 0. real_03 rot10:
    axis1 gate fails for all shifts, blind 0 landed one row short.
    """
    la, lb = (lv, lh) if axis == 0 else (lh, lv)
    # Adaptive tangential bounds. Wide pos(0.3)..pos(9.7) exposes edge-column
    # green so a sparse edge row (1000000001) cannot hide outside a border-
    # shifted window (miss idx 92/6023). But wide bounds are only trustworthy
    # when the tangential lattice has a full inlier span (n>=11): a sparse real
    # family (n6-10) extrapolates its edge positions, so wide samples drift into
    # the floor/background and mis-rank shifts (real_03/real_08). There, keep the
    # proven narrow pos(1.5)..pos(8.5) bounds.
    # Wide tangential bounds expose sparse edge-row green (miss 92/6023) but
    # only trustworthy on a full-span tangential family. A sparse ANCHORED
    # family (la n<11) goes wide only on flat synthetic cells; a textured real
    # photo (real_08 fld10) keeps narrow bounds + the shift-0 prior instead.
    flat = _flat_cells(det, lv, lh)
    wide = lb["n"] >= 11 and (la["n"] >= 11 or flat < 0.5)
    if wide:
        r0, r1 = lb["pos"](0.3), lb["pos"](9.7)
        frs = np.linspace(0.02, 0.98, 10)
        gate = 0.09  # one green cell of 10 ~0.1 with 60 samples
    else:
        r0, r1 = lb["pos"](1.5), lb["pos"](8.5)
        frs = np.linspace(0.1, 0.9, 8)
        gate = 0.15
    # Per-band green / bright-white / printed cross-line structure. Outside
    # strips and inside windows are just sums over these bands, so sample once.
    gr, wh, lf = {}, {}, {}
    for j in range(-3, 13):
        p = _strip_pts(det, la, lb, la["pos"](j), la["pos"](j + 1), r0, r1, frs)
        gr[j] = _green_frac(p)
        wh[j] = _white_frac(p)
        lf[j] = _band_linefrac(det, la, lb, j)
    best = None
    fallback = None
    for s in range(-2, 3):
        f0, f1 = gr[s - 1], gr[s + 10]
        inside = sum(gr[s + j] for j in range(10))
        struct = sum(lf[s + j] for j in range(10))
        white = sum(wh[s + j] for j in range(10))
        # fallback ranks by raw inside-green (no shift-0 bonus): when every
        # outside strip is corrupted the bonus would pin a truncated window to
        # 0 (real_03 rot10 fld axis1). The gated path keeps the bonus below.
        fkey = (-round(inside, 2), -round(struct, 1), -round(white, 1), abs(s), s)
        if fallback is None or fkey < fallback[0]:
            fallback = (fkey, s)
        if f0 >= gate or f1 >= gate:
            continue  # a cell strip sits outside this window -> shifted
        # shift-0 bonus only on sparse (real) lattices: background green outside
        # the grid (real_08) needs a margin to beat 0. On a full-span synthetic
        # lattice the bonus would pin a border-shifted tie to 0 (706/6944), so
        # there cross-line structure then bright-white break the tie instead.
        bonus = inside + (0.25 if (s == 0 and not wide) else 0.0)
        key = (-round(bonus, 2), -round(struct, 1), -round(white, 1), abs(s), s)
        if best is None or key < best[0]:
            best = (key, s)
    if best is not None:
        return best[1]
    return fallback[1] if fallback else 0


def _derotate(img):
    """Undo a rotation-fill frame: exact-color texture-free corner triangles.
    The photo region is a rotated rectangle; its four extreme points are its
    corners, and any edge gives the rotation angle mod 90. Verify the undo by
    bbox fill fraction, then crop to the photo rectangle."""
    small = img.convert("RGB").resize((400, 400), Image.BOX)
    a = np.asarray(small, dtype=np.float32)
    ref = np.median(np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]), 0)
    close = np.abs(a - ref).max(2) <= 6
    # fill is texture-free; a same-colored pool floor is not (caustics)
    m = a.mean(2)
    sm = sum(np.roll(np.roll(m, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    sm2 = sum(np.roll(np.roll(m * m, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    close &= np.sqrt(np.clip(sm2 - sm * sm, 0, None)) < 2.0
    if not (close[0, 0] and close[0, -1] and close[-1, 0] and close[-1, -1]):
        return img
    if not (0.02 <= close.mean() <= 0.52):
        return img
    # each canvas-corner fill triangle holds ONE photo edge (hypotenuse);
    # pair-angle histogram per quadrant avoids mixing two edges at a vertex
    b = close & ~(np.roll(close, 1, 0) & np.roll(close, -1, 0)
                  & np.roll(close, 1, 1) & np.roll(close, -1, 1))
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = False
    num = den = 0.0
    for qy, qx in ((0, 0), (0, 200), (200, 0), (200, 200)):
        q = b[qy:qy + 200, qx:qx + 200].copy()
        q[-1, :] = q[:, -1] = q[0, :] = q[:, 0] = False
        ys, xs = np.nonzero(q)
        if len(ys) < 20:
            continue
        pts = np.stack([xs, ys], 1).astype(np.float64)
        idx = np.linspace(0, len(pts) - 1, min(200, len(pts))).astype(int)
        P = pts[idx]
        d = P[:, None, :] - P[None, :, :]
        dist = np.hypot(d[..., 0], d[..., 1])
        aa = np.rad2deg(np.arctan2(d[..., 1], d[..., 0])) % 90.0
        sel = dist > 20
        if sel.sum() < 30:
            continue
        hist = np.bincount(aa[sel].astype(int), weights=dist[sel], minlength=90)
        pk = int(np.argmax(hist))
        near = sel & (np.abs((aa - pk + 45) % 90 - 45) <= 2)
        aq = float(np.average(aa[near], weights=dist[near]))
        w = float(dist[near].sum())
        num += w * np.sin(np.deg2rad(4 * aq))
        den += w * np.cos(np.deg2rad(4 * aq))
    if den == 0 and num == 0:
        return img
    ang = float(np.rad2deg(np.arctan2(num, den)) / 4) % 90.0
    fill = tuple(int(v) for v in ref)
    for cand in sorted((ang, ang - 90.0, -ang, 90.0 - ang), key=abs):
        if abs(cand) < 2 or abs(cand) > 40:
            continue
        rot = img.rotate(-cand, resample=Image.BILINEAR, expand=True, fillcolor=fill)
        rs = np.asarray(rot.convert("RGB").resize((250, 250), Image.BOX), dtype=np.float32)
        rc = np.abs(rs - ref).max(2) <= 6
        py, px = np.nonzero(~rc)
        if len(py) < 500:
            continue
        y0, y1, x0, x1 = py.min(), py.max(), px.min(), px.max()
        if y0 < 2 or x0 < 2 or y1 > 247 or x1 > 247:
            continue
        box = ~rc[y0:y1 + 1, x0:x1 + 1]
        if box.mean() < 0.97 or box.sum() / len(py) < 0.97:
            continue
        # crop to photo rect, 1 small-px inset to drop the resample halo
        cx0 = int((x0 + 1) * rot.size[0] / 250.0)
        cy0 = int((y0 + 1) * rot.size[1] / 250.0)
        cx1 = int((x1) * rot.size[0] / 250.0)
        cy1 = int((y1) * rot.size[1] / 250.0)
        return rot.crop((cx0, cy0, cx1, cy1))
    return img


def _lats_from(acc, x, y, w):
    kept = _global_peaks(acc)
    if len(kept) < 10:
        return []
    refined = [(pk[0], *_refine(pk[:3], x, y, w)) for pk in kept]
    clusters = _angle_clusters(refined)
    lats, seen = [], set()
    for wgt, mean, members in clusters[:4]:
        # Band center = the cluster's STRONGEST peak angle. Clustering chooses
        # WHICH family (grid vs rotation-fill edge) by trying the top clusters;
        # the band extraction then gives the clean line set the lattice needs.
        dom = max(members, key=lambda m: m[0])[1]
        dom_u = ((dom + 45) % 180) - 45  # into THETAS range [-45,135)
        band = _band_peaks(acc, dom_u)
        lat = _lattice([_refine(pk, x, y, w) for pk in band])
        if lat is None:
            continue
        sig = (round(mean), round((lat["pos"](10) - lat["pos"](0)) / 10))
        if sig in seen:
            continue
        seen.add(sig)
        lats.append((mean, lat))
    return lats


def _pairs(lats):
    out = []
    for i in range(len(lats)):
        for j in range(i + 1, len(lats)):
            m1, l1 = lats[i]
            m2, l2 = lats[j]
            if not (60 <= _cdiff(m1, m2) <= 120):
                continue  # grid families are near-orthogonal
            # the grid is square: both families span ~10 comparable cells. A
            # weak sparse family (n5, half-span) paired with a strong one gives
            # a twisted quad; require sane spans and rank by the WEAKER family
            # first so both must be solid (rotation stress).
            sp1 = l1["pos"](10) - l1["pos"](0)
            sp2 = l2["pos"](10) - l2["pos"](0)
            if not (0.36 * HDET <= sp1 <= 0.85 * HDET and 0.36 * HDET <= sp2 <= 0.85 * HDET):
                continue
            if not (0.55 <= sp1 / sp2 <= 1.8):
                continue
            # square grid under perspective: per-family periods agree within
            # ~1.4x. Use agreement as a tie-break so a stretched sparse family
            # (per 35 vs 21) loses to a consistent partner at equal inliers.
            consistent = int(0.72 <= sp1 / sp2 <= 1.38)
            key = (min(l1["n"], l2["n"]), l1["n"] + l2["n"], consistent,
                   -(l1["res"] + l2["res"]))
            # lv = vertical-line family (normal near 0/180), lh = horizontal.
            # Assign by angle, not cluster weight order, or the quad twists.
            if _cdiff(m1, 0) <= _cdiff(m1, 90):
                lv, lh = l1, l2
            else:
                lv, lh = l2, l1
            out.append((key, lv, lh))
    return out


def _strip_white(det, la, lb, q0, q1, r0, r1):
    """Strict laminate-white fraction of a strip (pool floor fails B-R<70)."""
    pts = []
    va, ha = la["thf"](5), lb["thf"](5)
    for fq in np.linspace(0.2, 0.8, 6):
        vl = _line(q0 + (q1 - q0) * fq, va)
        for fr in np.linspace(0.1, 0.9, 8):
            hl = _line(r0 + (r1 - r0) * fr, ha)
            pt = _intersect(vl, hl)
            if pt is None:
                continue
            xi, yi = int(round(pt[0])), int(round(pt[1]))
            if 0 <= xi < det.shape[1] and 0 <= yi < det.shape[0]:
                pts.append(det[yi, xi])
    if not pts:
        return 0.0
    p = np.array(pts, dtype=np.float32)
    w = ((p[:, 1] - p[:, 2] < 15) & (p[:, 2] - p[:, 0] < 70) & (p[:, 1] > 90)
         & (p.max(1) < 250))
    return float(w.mean())


def _white_out(det, lv, lh, a, b):
    """Laminate white in the one-cell strips just outside the quad: a shifted
    window leaves the laminate frame (or white grid cells) outside itself."""
    tot = 0.0
    for j0, j1 in ((a - 1, a), (a + 10, a + 11)):
        tot += _strip_white(det, lv, lh, lv["pos"](j0), lv["pos"](j1),
                            lh["pos"](b + 1.5), lh["pos"](b + 8.5))
    for j0, j1 in ((b - 1, b), (b + 10, b + 11)):
        tot += _strip_white(det, lh, lv, lh["pos"](j0), lh["pos"](j1),
                            lv["pos"](a + 1.5), lv["pos"](a + 8.5))
    return tot / 4


def _candidates(img):
    """Top-pair quad (single best orthogonal lattice pair, absolute anchor)."""
    t = _tophat(img)
    acc, (x, y, w) = _hough_acc(t)
    pairs = _pairs(_lats_from(acc, x, y, w))
    if not pairs:
        return []
    _, lv, lh = max(pairs, key=lambda p: p[0])
    det = np.asarray(img.convert("RGB").resize((HDET, HDET), Image.BOX), dtype=np.float32)
    sv = _anchor(det, lv, lh, 0)
    sh = _anchor(det, lv, lh, 1)
    q = _quad_at(lv, lh, sv, sv + 10, sh, sh + 10)
    if q is None:
        return []
    sx, sy = img.size[0] / HDET, img.size[1] / HDET
    return [([(float(px * sx), float(py * sy)) for px, py in q],
             _white_out(det, lv, lh, sv, sh), min(lv["n"], lh["n"]))]


def sheet_corners(img):
    """Grid-line lattice corners (TL, TR, BR, BL), mask corners as fallback."""
    c = _candidates(img)
    return c[0][0] if c else _mask_corners(img)


def _warp(img, corners, out_size):
    tl, tr, br, bl = corners
    quad = (*tl, *bl, *br, *tr)
    return img.convert("RGB").transform((out_size, out_size), Image.QUAD, quad, Image.BILINEAR)


def _conf(a, ox, oy, s):
    rr = np.arange(10)
    cx = np.round(ox + (rr + 0.5) * s / 10).astype(int)
    cy = np.round(oy + (rr + 0.5) * s / 10).astype(int)
    if min(cx.min(), cy.min()) < 1 or max(cx.max(), cy.max()) > a.shape[0] - 2:
        return -1.0
    gy, gx = np.meshgrid(cy, cx, indexing="ij")
    d = np.arange(-1, 2)
    p = a[gy[..., None, None] + d[None, None, :, None],
          gx[..., None, None] + d[None, None, None, :]].mean(axis=(2, 3))
    gb = p[:, :, 1] - p[:, :, 2]
    white = (gb < 10) & (p[:, :, 1] > 60)
    return float(((gb > 40) | white).sum())


def _walls(a):
    """Fraction of the 22 grid lines (incl. outer border) whose darkest
    perpendicular profile is darker than 0.72x the adjacent cell centers.
    A whole-cell-shifted window keeps internal walls but its border lines cut
    through cell interiors, so this separates shifts that _conf cannot."""
    n = a.shape[0] // 10
    rr = np.arange(10)
    cx = np.round((rr + 0.5) * n).astype(int)
    cy = np.round((rr + 0.5) * n).astype(int)
    gy, gx = np.meshgrid(cy, cx, indexing="ij")
    d = np.arange(-1, 2)
    p = a[gy[..., None, None] + d[None, None, :, None],
          gx[..., None, None] + d[None, None, None, :]].mean(axis=(2, 3)).max(axis=2)
    dark = tot = 0
    for axis in (0, 1):
        for k in range(11):
            pos = int(round(k * n))
            pos = min(max(pos, 2), a.shape[0] - 3)
            for t in range(10):
                if axis == 0:
                    y, x = pos, cx[t]
                    prof = a[y - 2:y + 3, x - 1:x + 2].max(axis=2).mean(axis=1)
                    nb = p[t, k - 1] if k == 10 else (p[t, k] if k == 0 else (p[t, k - 1] + p[t, k]) / 2)
                else:
                    y, x = cy[t], pos
                    prof = a[y - 1:y + 2, x - 2:x + 3].max(axis=2).mean(axis=0)
                    nb = p[k - 1, t] if k == 10 else (p[k, t] if k == 0 else (p[k - 1, t] + p[k, t]) / 2)
                if prof.min() < 0.72 * nb:
                    dark += 1
                tot += 1
    return round(dark / tot, 2)


def _finish(canon, out_size):
    """Sub-cell snap: small offset/scale search maximizing confident cells."""
    a = np.asarray(canon, dtype=np.float32)
    best = (_conf(a, 0, 0, out_size), 0, out_size)
    for s in range(out_size - 10, out_size + 11, 2):
        for o in range(-7, 8, 1):
            score = _conf(a, o, o, s)
            if score > best[0]:
                best = (score, o, s)
    score, o, s = best
    if o == 0 and s == out_size:
        return canon
    quad = (o, o, o, o + s, o + s, o + s, o + s, o)
    return canon.transform((out_size, out_size), Image.QUAD, quad, Image.BILINEAR)


def rectify(img, out_size=160):
    """Grid photo -> canonical square. De-rotate a rotation-fill frame, then
    mask path vs anchored lattice quad, picked by confident cells minus a
    laminate-outside penalty; tie-break by grid-wall darkness."""
    d = _derotate(img)
    sources = [img] if d is img else [img, d]
    best = _mask_rectify(img, out_size)
    a = np.asarray(best, dtype=np.float32)
    K, B, P = 20.0, 3.0, 6.0
    cf = _conf(a, 0, 0, out_size)
    w = _walls(a)
    # walls bonus: _conf saturates at 100 for whole-cell shifts (white counts
    # as confident), and the outside-white penalty punishes CORRECT windows on
    # bordered sheets. Wall darkness sees the printed lines, so it outweighs
    # both when they disagree (miss idx 217/561/2028: mask beat true quad).
    best_score = (round(cf + K * w, 2), cf, w)
    mask_cf, mask_w = cf, w
    seen = False
    for src in sources:
        for corners, outside, minn in _candidates(src):
            seen = True
            canon = _finish(_grid_crop(_warp(src, corners, out_size)), out_size)
            a = np.asarray(canon, dtype=np.float32)
            cf = _conf(a, 0, 0, out_size)
            w = _walls(a)
            # lattice bonus only when the lattice is trustworthy: full-span
            # (n>=11) OR a bordered sheet (outside>=0.3, where the mask quad is
            # the laminate not the grid). A sparse low-outside lattice (n5-10)
            # extrapolates a whole-cell-shifted quad that _conf scores 100; there
            # the mask is right (miss 1529 lv5 / 2395 n10 / 6691 n8).
            b = B if (minn >= 11 or outside >= 0.3) else 0.0
            # shortcut: a confident mask (cf>=98) with washed-out walls (w<=0.30)
            # under caustics marks the true grid while a sparse lattice drifted
            # onto a fake line (miss 2395). Narrow walls window separates it from
            # the lattice-correct twin 2177 (mask w0.42); upgrade if a caustics-
            # robust anchor signal appears.
            pen = 5.0 if (b == 0 and mask_cf >= 98 and mask_w <= 0.30) else 0.0
            s = (round(cf - P * outside + K * w + b - pen, 2), cf, w)
            if s > best_score:
                best, best_score = canon, s
    if not seen:
        best = _mask_refine(img, out_size, K)
    # exposure gain: dark-rendered green cells (G-R~25-35) fall under the
    # reader's absolute G-R>40 threshold; gain lifts them while cyan-tinted
    # whites keep G-B<=0 and stay non-green even clipped
    from PIL import ImageFilter
    G, T = 2.5, 190.0
    a = np.asarray(best, dtype=np.float32)
    br = np.asarray(Image.fromarray(a.max(2).astype(np.uint8)).filter(ImageFilter.BoxBlur(3)), dtype=np.float32)
    # Lift only sub-threshold dark GREEN (G-R in 8..40): bright greens are
    # already read, neutral whites and greenish-whites (G-R>=40, e.g. miss
    # 6483 cell 9,9 with G-B~19) must not be amplified across G-B>20.
    gd = a[:, :, 1] - a[:, :, 0]
    gdb = np.asarray(Image.fromarray(np.clip(gd, 0, 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(1)), dtype=np.float32)
    mask = ((gdb > 8) & (gdb < 40)).astype(np.float32)
    gain = 1.0 + (np.clip(T / np.maximum(br, 1), 1.0, G) - 1.0) * mask
    return Image.fromarray(np.clip(a * gain[..., None], 0, 255).astype(np.uint8))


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
