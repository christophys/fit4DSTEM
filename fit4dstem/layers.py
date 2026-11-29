# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Average patterns along the layers of a superlattice (tab 3, "layers").

In a cross-section of a superlattice, all patterns along a line parallel to the layers belong to the same position
in the layer stack.  Their sum has a far better signal-to-noise ratio than a single pattern (and no mixing of the
layers, unlike a square binning of the scan), so thickness and tilt can be fitted per line first; the patterns of
each line are then fitted individually (with the Ti displacement), starting from the result of their line.

* :func:`virtual_image` -- total counts (or a virtual detector) of every scan position;
* :func:`layer_orientation` -- angle of the layers in the scan (strongest periodicity of the virtual image), refined
  by maximizing the contrast of the profile across the layers; the layers need not run along a scan axis;
* :func:`line_groups` -- scan positions grouped into lines parallel to the layers (optionally cut into segments
  along the line, e.g. when the crystal is bent);
* :func:`average_patterns` -- the summed pattern of every line (with the mean beam position and lattice);
* :func:`fit_lines` -- fit of the line sums (neighbour seeding along the stack, a few global searches).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------------------------- virtual image
def virtual_image(ds, mask=None, progress=None, stop=None, block=8):
    """Total counts (or the counts inside the detector mask) of every scan position."""
    sy, sx = ds.scan_shape
    out = np.zeros((sy, sx))
    for y0, y1, blk in ds.iter_rows(block):
        b = np.asarray(blk, np.float32)
        out[y0:y1] = b.sum((2, 3)) if mask is None else b[:, :, mask].sum(-1)
        if progress:
            progress(y1 / sy, f"virtual image: row {y1}/{sy}")
        if stop and stop():
            raise InterruptedError("stopped")
    return out


# ---------------------------------------------------------------------------------------------- orientation
def _coords(scan_shape, angle_deg):
    """Coordinates across (s) and along (p) the layers for layer lines at angle_deg to the scan x axis (pixels,
    origin at the scan centre; angle measured from x towards y)."""
    sy, sx = scan_shape
    Y, X = np.mgrid[0:sy, 0:sx].astype(float)
    X -= (sx - 1) / 2
    Y -= (sy - 1) / 2
    a = np.radians(angle_deg)
    p = X * np.cos(a) + Y * np.sin(a)          # along the layer lines
    s = -X * np.sin(a) + Y * np.cos(a)         # across (along the growth direction for layers)
    return s, p


def profile_contrast(img, angle_deg, width=1.0):
    """Variance of the profile across the layers (mean of img in bins of the coordinate across the lines),
    relative to the variance of img: 1 for perfectly straight layers, small for the wrong angle."""
    s, _ = _coords(img.shape, angle_deg)
    k = np.floor((s - s.min()) / width).astype(int).ravel()
    v = np.asarray(img, float).ravel()
    ok = np.isfinite(v)
    n = np.bincount(k[ok])
    m = np.bincount(k[ok], weights=v[ok]) / np.maximum(n, 1)
    good = n >= max(3, 0.2 * np.median(n[n > 0]))
    prof = m[good]
    return float(np.var(prof) / max(np.var(v[ok]), 1e-30))


def layer_orientation(img, period_px=(4.0, None), refine=True, span_deg=4.0):
    """Angle (degrees, layer lines relative to the scan x axis) and period (pixels) of the layers in a virtual
    image: strongest peak of the power spectrum (Hann window, trend removed) in the given period range, then the
    angle that maximizes :func:`profile_contrast` (+- span_deg).  Returns (angle_deg, period_px, contrast)."""
    a = np.asarray(img, float)
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    sy, sx = a.shape
    from scipy import ndimage
    a = a - ndimage.gaussian_filter(a, max(sy, sx) / 6)              # remove slow trends (thickness wedge)
    w = np.hanning(sy)[:, None] * np.hanning(sx)[None, :]
    F = np.abs(np.fft.fft2((a - a.mean()) * w)) ** 2
    fy = np.fft.fftfreq(sy)[:, None]
    fx = np.fft.fftfreq(sx)[None, :]
    f = np.hypot(fy, fx)
    pmin, pmax = period_px
    pmax = pmax or max(sy, sx) / 3
    band = (f >= 1.0 / pmax) & (f <= 1.0 / pmin)
    F = np.where(band, F, 0)
    iy, ix = np.unravel_index(np.argmax(F), F.shape)
    ky, kx = fy[iy, 0], fx[0, ix]
    period = 1.0 / np.hypot(ky, kx)
    # the layer normal is along (kx, ky); the lines run perpendicular to it
    angle = np.degrees(np.arctan2(ky, kx)) - 90.0
    angle = (angle + 90.0) % 180.0 - 90.0
    if refine:
        # contrast of the layers only: remove variations slower than ~2 periods (vacuum, thickness), clip outliers
        img0 = np.asarray(img, float)
        img0 = np.where(np.isfinite(img0), img0, np.nanmean(img0))
        img0 = img0 - ndimage.gaussian_filter(img0, 1.0 * period)
        lo, hi = np.percentile(img0, [2, 98])
        img0 = np.clip(img0, lo, hi)
        cand = np.arange(angle - span_deg, angle + span_deg + 1e-9, 0.25)
        c = [profile_contrast(img0, t) for t in cand]
        i = int(np.argmax(c))
        if 0 < i < len(cand) - 1:                                       # parabolic refinement
            d = c[i - 1] - 2 * c[i] + c[i + 1]
            off = 0.5 * (c[i - 1] - c[i + 1]) / d if d < 0 else 0.0
            angle = float(cand[i] + np.clip(off, -1, 1) * 0.25)
        else:
            angle = float(cand[i])
        return float(angle), float(period), profile_contrast(img0, angle)
    return float(angle), float(period), np.nan


# ---------------------------------------------------------------------------------------------- grouping
@dataclass
class LineGroups:
    angle_deg: float
    width_px: float
    segments: int
    index: np.ndarray            # (sy, sx) group id of every scan position (-1: not used)
    s: np.ndarray                # (n,) coordinate across the layers of every group (scan px from the centre)
    seg: np.ndarray              # (n,) segment along the line
    line: np.ndarray             # (n,) line number
    n: np.ndarray                # (n,) number of patterns
    p: np.ndarray = None         # (n,) mean coordinate along the lines (scan px from the centre)
    cy: np.ndarray = None        # (n,) centroid (scan row)
    cx: np.ndarray = None        # (n,) centroid (scan column)

    @property
    def count(self):
        return len(self.s)

    def positions(self, g):
        return np.argwhere(self.index == g)


def line_groups(scan_shape, angle_deg=0.0, width_px=1.0, segments=1, roi=None, min_patterns=3):
    """Scan positions grouped into lines parallel to the layers (width_px across the layers), each cut into
    ``segments`` equal parts along the line.  roi: (y0, y1, x0, x1) or None."""
    s, p = _coords(scan_shape, angle_deg)
    use = np.ones(scan_shape, bool)
    if roi is not None:
        y0, y1, x0, x1 = roi
        use[:] = False
        use[y0:y1, x0:x1] = True
    line = np.floor((s - s[use].min()) / width_px).astype(int)
    pmin, pmax = p[use].min(), p[use].max()
    seg = np.clip(np.floor((p - pmin) / max(pmax - pmin, 1e-9) * segments).astype(int), 0, segments - 1)
    key = line * segments + seg
    key[~use] = -1
    keys, inv, counts = np.unique(key[use], return_inverse=True, return_counts=True)
    index = np.full(scan_shape, -1, int)
    gid = np.full(len(keys), -1, int)
    keep = counts >= min_patterns
    gid[keep] = np.arange(keep.sum())
    index[use] = gid[inv]
    kk = keys[keep]
    ln, sg = kk // segments, kk % segments
    ng = int(keep.sum())
    flat = index.ravel()
    ok = flat >= 0
    cnt = np.bincount(flat[ok], minlength=ng).astype(float)

    def mean_of(v):
        return np.bincount(flat[ok], weights=v.ravel()[ok], minlength=ng) / np.maximum(cnt, 1)
    Yc, Xc = np.mgrid[0:scan_shape[0], 0:scan_shape[1]].astype(float)
    return LineGroups(float(angle_deg), float(width_px), int(segments), index, mean_of(s), sg, ln, counts[keep],
                      mean_of(p), mean_of(Yc), mean_of(Xc))


def bin_groups(scan_shape, roi=None, bins=(1, 4)):
    """Scan positions binned in blocks of bins = (rows, columns) (default 4 horizontal x 1 vertical), as
    LineGroups (line = bin number), so that average_patterns / fit_lines work on them."""
    sy, sx = scan_shape
    y0, y1, x0, x1 = roi if roi is not None else (0, sy, 0, sx)
    by, bx = bins
    index = np.full(scan_shape, -1, int)
    cy, cx, n = [], [], []
    k = 0
    for y in range(y0, y1 - by + 1, by):
        for x in range(x0, x1 - bx + 1, bx):
            index[y:y + by, x:x + bx] = k
            cy.append(y + (by - 1) / 2)
            cx.append(x + (bx - 1) / 2)
            n.append(by * bx)
            k += 1
    z = np.zeros(k)
    return LineGroups(0.0, float(by), 1, index, z, z.astype(int), np.arange(k), np.array(n), z, np.array(cy),
                      np.array(cx))


# ---------------------------------------------------------------------------------------------- averaging
@dataclass
class LineAverages:
    groups: LineGroups
    sums: np.ndarray             # (n, ky, kx) summed patterns (counts)
    centre: np.ndarray           # (n, 2) mean beam position (undistorted px)
    lattice: np.ndarray          # (n, 2, 2) mean lattice
    spread_px: np.ndarray        # (n,) rms spread of the beam positions inside the group
    info: dict = field(default_factory=dict)


def average_patterns(ds, groups: LineGroups, cal=None, align="auto", progress=None, stop=None, block=8):
    """Summed pattern of every group.  With a calibration (centre_map, G_map) the mean beam position and lattice
    of every group are returned; ``align`` shifts each pattern by whole pixels to the mean beam position of its
    group before summing ('auto': when the spread of the beam positions in a group exceeds 0.5 px)."""
    sy, sx = ds.scan_shape
    ky, kx = ds.det_shape
    n = groups.count
    sums = np.zeros((n, ky, kx), np.float64)
    C = np.zeros((n, 2))
    Gs = np.zeros((n, 2, 2))
    spread = np.zeros(n)
    have = cal is not None and getattr(cal, "centre_map", None) is not None
    if have:
        for g in range(n):
            pos = groups.positions(g)
            c = cal.centre_map[pos[:, 0], pos[:, 1]]
            C[g] = np.nanmean(c, 0)
            Gs[g] = np.nanmean(cal.G_map[pos[:, 0], pos[:, 1]], 0)
            spread[g] = float(np.sqrt(np.nanmean(np.sum((c - C[g]) ** 2, 1))))
    elif cal is not None:
        C[:] = cal.centre0
        Gs[:] = cal.G0
    do_align = have and (align is True or (align == "auto" and np.nanmax(spread) > 0.5))
    t0 = time.time()
    for y0, y1, blk in ds.iter_rows(block):
        b = np.asarray(blk, np.float32)
        for a in range(y1 - y0):
            iy = y0 + a
            gid = groups.index[iy]
            for ix in np.nonzero(gid >= 0)[0]:
                g = gid[ix]
                f = b[a, ix]
                if do_align:
                    sh = np.round(C[g] - cal.centre_map[iy, ix]).astype(int)
                    if sh.any():
                        f = np.roll(f, tuple(sh), axis=(0, 1))
                sums[g] += f
        if progress:
            progress(y1 / sy, f"averaging along the layers: row {y1}/{sy}")
        if stop and stop():
            raise InterruptedError("stopped")
    return LineAverages(groups, sums, C, Gs, spread, dict(aligned=bool(do_align), seconds=time.time() - t0))


# ---------------------------------------------------------------------------------------------- fitting
@dataclass
class LineResult:
    params: np.ndarray           # (n, nparam)
    sigma: np.ndarray            # (n, nparam)
    chi2: np.ndarray             # (n,) reduced chi^2 (without the feature-size factor)
    feature_data: np.ndarray     # (n,) feature size of the discs (px), data
    feature_model: np.ndarray    # (n,) model
    names: tuple = ()
    info: dict = field(default_factory=dict)


def fit_lines(la: LineAverages, fitter, global_every=8, passes=1, progress=None, stop=None, log=None):
    """Fit the summed pattern of every group (``fitter``: fitting.PatternFitter; with ``fixed_uw`` in its options
    only thickness, tilt (and the SrTiO3 fraction) are fitted).  Groups are processed in the order of their
    coordinate across the layers; each starts from its fitted neighbours, every ``global_every``-th group also
    from a global search; then ``passes`` passes in alternating directions re-fit a group from its neighbours'
    solutions if these explain it better."""
    from . import fitting as fm
    n = la.groups.count
    npar = fitter.nparam
    P = np.full((n, npar), np.nan)
    S = np.full((n, npar), np.nan)
    cost = np.full(n, np.inf)
    reds = {}
    order = np.lexsort((la.groups.seg, la.groups.s))
    t0 = time.time()

    def red_of(g):
        if g not in reds:
            reds[g] = fm.reduce_frame(la.sums[g], la.centre[g], la.lattice[g], fitter.model, fitter.opt.gain)
        return reds[g]

    def neighbours(k):
        out = []
        for d in (-1, 1, -2, 2):
            if 0 <= k + d < n and np.isfinite(P[order[k + d]]).all():
                out.append(P[order[k + d]].copy())
        return out

    for k, g in enumerate(order):
        red = red_of(g)
        starts = neighbours(k)
        glob = not starts or k % max(1, global_every) == 0
        p, c, s = fitter.fit(red, starts, global_search=glob, n_local=2 if glob else 1)
        P[g], cost[g] = p, c
        if s is not None:
            S[g] = s
        if progress:
            progress((k + 1) / n / (1 + passes), f"line {k + 1}/{n}")
        if stop and stop():
            raise InterruptedError("stopped")
    for it in range(passes):
        seq = order[::-1] if it % 2 == 0 else order
        better = 0
        for k, g in enumerate(seq):
            red = red_of(g)
            kk = int(np.nonzero(order == g)[0][0])
            for q in neighbours(kk):
                cq = fitter.cost(red, q)
                if cq < cost[g] * 0.999:
                    p, c, s = fitter.local_fit(red, q)
                    if c < cost[g]:
                        P[g], cost[g] = p, c
                        if s is not None:
                            S[g] = s
                        better += 1
            if progress:
                progress((1 + it + (k + 1) / n) / (1 + passes), f"refinement pass {it + 1}: line {k + 1}/{n}")
            if stop and stop():
                raise InterruptedError("stopped")
        if log:
            log(f"line fits, refinement pass {it + 1}: {better} improved")
    chi = np.full(n, np.nan)
    Ld = np.full(n, np.nan)
    Lm = np.full(n, np.nan)
    for g in range(n):
        if np.isfinite(P[g]).all():
            chi[g], Ld[g], Lm[g] = fitter.chi2(red_of(g), P[g])
    if log:
        log(f"fitted {n} line sums in {time.time() - t0:.0f} s; median reduced chi2 {np.nanmedian(chi):.1f}")
    return LineResult(P, S, chi, Ld, Lm, fm.PARAMS[:npar], dict(seconds=time.time() - t0)), reds


def smooth_lines(la: LineAverages, fitter, result: LineResult, reds, window=15, sigma=(5.0, 1.0, 1.0),
                 weight=0.1, iterations=2, progress=None, stop=None, log=None):
    """Thickness and tilt change smoothly from line to line (0.3 nm apart), but the fit of a single line sum can
    end in one of several nearly equivalent minima (plateaus of thickness and tilt).  Each line is re-fitted with a
    penalty towards the running median of its neighbours (``window`` lines along the stack, per segment):
    cost x (1 + weight sum((p - p_median) / sigma)^2) for (thickness, tilt x, tilt y), starting from its own
    solution, the median and its neighbours' solutions; repeated ``iterations`` times.  Updates and returns the
    result (the median profile is in result.info['reference'])."""
    from scipy.ndimage import median_filter
    g = la.groups
    P = result.params.copy()
    n, npar = P.shape
    old = fitter.opt.prior_weight
    fitter.opt.prior_weight = weight
    sig = np.full(npar, np.inf)
    sig[:3] = sigma
    try:
        for it in range(iterations):
            ref = np.full_like(P, np.nan)
            for sgm in np.unique(g.seg):
                idx = np.nonzero(g.seg == sgm)[0]
                idx = idx[np.argsort(g.s[idx])]
                for j in range(3):
                    v = P[idx, j]
                    ok = np.isfinite(v)
                    if ok.sum():
                        vv = np.where(ok, v, np.nanmedian(v))
                        ref[idx, j] = median_filter(vv, size=window, mode="nearest")
                ref[idx, 3:] = P[idx, 3:]
            changed = 0
            order = np.lexsort((g.seg, g.s))
            for k, gi in enumerate(order):
                red = reds[gi]
                red._prior = (ref[gi], sig)
                starts = [P[gi].copy(), ref[gi].copy()]
                for d in (-1, 1):
                    if 0 <= k + d < n and np.isfinite(P[order[k + d]]).all():
                        starts.append(P[order[k + d]].copy())
                best = None
                for q in starts:
                    if not np.isfinite(q).all():
                        continue
                    p, c, s_ = fitter.local_fit(red, q)
                    if best is None or c < best[1]:
                        best = (p, c, s_)
                if best is not None:
                    if np.abs(best[0][:3] - P[gi, :3]).max() > 0.5:
                        changed += 1
                    P[gi] = best[0]
                    if best[2] is not None:
                        result.sigma[gi] = best[2]
                red._prior = None
                if progress:
                    progress((it + (k + 1) / n) / iterations, f"smoothing pass {it + 1}: line {k + 1}/{n}")
                if stop and stop():
                    raise InterruptedError("stopped")
            if log:
                log(f"line smoothing pass {it + 1}: {changed} lines moved by more than 0.5 (nm / mrad)")
    finally:
        fitter.opt.prior_weight = old
    result.params = P
    for gi in range(n):
        if np.isfinite(P[gi]).all():
            result.chi2[gi], result.feature_data[gi], result.feature_model[gi] = fitter.chi2(reds[gi], P[gi])
    result.info["reference"] = ref
    result.info["smoothing"] = dict(window=window, sigma=list(sigma), weight=weight, iterations=iterations)
    return result


def local_library_parameters(result: LineResult, alpha_mrad, t_margin_nm=5.0, tilt_margin_mrad=1.0,
                             quantile=(0.02, 0.98)):
    """Parameters of a library around the fitted thickness and tilt of the lines: tilt centre (median), radius
    (alpha + spread of the tilts + margin + 1 mrad for the disc edge), thickness range."""
    P = result.params
    ok = np.isfinite(P[:, :3]).all(1)
    if not ok.any():
        raise ValueError("no fitted lines")
    t = P[ok, 0]
    tx, ty = P[ok, 1], P[ok, 2]
    cx, cy = float(np.median(tx)), float(np.median(ty))
    q0, q1 = quantile
    spread = float(np.quantile(np.hypot(tx - cx, ty - cy), q1))
    tmin = max(0.0, float(np.quantile(t, q0)) - t_margin_nm)
    tmax = float(np.quantile(t, q1)) + t_margin_nm
    return dict(k_centre_mrad=(round(cx, 2), round(cy, 2)),
                radius_mrad=float(np.ceil((alpha_mrad + spread + tilt_margin_mrad + 1.0) * 2) / 2),
                min_thickness_nm=round(tmin, 1), max_thickness_nm=round(tmax, 1),
                max_tilt_mrad=round(spread + tilt_margin_mrad, 2))


# ---------------------------------------------------------------------------------------------- all patterns
def line_prior(groups: LineGroups, result: LineResult):
    """Start parameters of every scan position from the fit of its line: callable (iy, ix) -> list."""
    P = result.params

    def prior(iy, ix):
        g = groups.index[iy, ix]
        if g < 0 or not np.isfinite(P[g]).all():
            return []
        return [P[g].copy()]
    return prior


def fit_patterns_streaming(ds, cal, fitter, prior, roi=None, block=16, n_threads=1, progress=None, stop=None,
                           log=None, refine_lattice=None, reference=None, prior_weight=0.2):
    """Fit every pattern (no binning) of the ROI, row block by row block (only one block of reduced patterns is
    held in memory, so whole 4D data sets can be fitted).  Each pattern starts from ``prior(iy, ix)`` (e.g. the fit
    of its line, :func:`line_prior`) and from its already fitted neighbours (left / right in its row, the row
    above); the best start is refined by a local fit.  ``reference(iy, ix)`` -> (p_ref, sigma) adds a penalty
    towards p_ref (e.g. the thickness ramp and the tilt field; NaN / inf: no constraint) with ``prior_weight``.
    Returns a fitting.MapResult (bin 1)."""
    import threading

    from . import fitting as fm
    sy, sx = ds.scan_shape
    y0, y1, x0, x1 = roi or (0, sy, 0, sx)
    n = fitter.nparam
    Y, X = y1 - y0, x1 - x0
    R = fm.MapResult((Y, X), np.full((Y, X, n), np.nan), np.full((Y, X, n), np.nan), np.full((Y, X), np.nan),
                     np.zeros((Y, X), int), np.full((Y, X), np.nan), np.full((Y, X), np.nan), np.zeros((Y, X), bool),
                     fm.PARAMS[:n], bin=1, centre=np.full((Y, X, 2), np.nan), lattice=np.full((Y, X, 2, 2), np.nan),
                     centre_sigma=np.full((Y, X, 2), np.nan))
    R.info.update(roi=(y0, y1, x0, x1), scan_bin=1, mode="per line")
    refine = fitter.opt.refine_lattice if refine_lattice is None else refine_lattice
    lock = threading.Lock()
    done = [0]
    total = Y * X
    t0 = time.time()

    def fit_one(frame, iy, ix):
        a, b = iy - y0, ix - x0
        c = cal.centre_map[iy, ix] if cal.centre_map is not None else cal.centre0
        G = cal.G_map[iy, ix] if cal.G_map is not None else cal.G0
        red = fm.reduce_frame(frame, c, G, fitter.model, fitter.opt.gain)
        if reference is not None:
            ref, sig = reference(iy, ix)
            if ref is not None:
                ref = np.asarray(ref, float)
                sig = np.asarray(sig, float)
                keep = np.isfinite(ref) & np.isfinite(sig)
                red._prior = (np.where(keep, ref, 0.0), np.where(keep, sig, np.inf))
        starts = list(prior(iy, ix))
        for da, db in ((0, -1), (0, 1), (-1, 0), (-1, -1), (-1, 1)):
            aa, bb = a + da, b + db
            if 0 <= aa < Y and 0 <= bb < X and R.done[aa, bb]:
                starts.append(R.params[aa, bb].copy())
        if not starts:
            p, cst, s = fitter.fit(red, None, global_search=True, n_local=2)
        else:
            p, cst, s = fitter.fit(red, starts, global_search=False, n_local=1)
        if refine and red.c is not None:
            c2, G2, sg = fitter.refine_lattice(red, p, red.c, red.G)
            red.c, red.G = c2, G2
            p2, cst2, s2 = fitter.local_fit(red, p)
            if cst2 <= cst * 1.001:
                p, cst, s = p2, cst2, s2
            if sg is not None:
                R.centre_sigma[a, b] = sg[:2]
        R.params[a, b] = p[:n]
        if s is not None:
            R.sigma[a, b] = s[:n]
        R.cost[a, b] = cst
        R.npix[a, b] = len(red.y)
        R.centre[a, b] = red.c
        R.lattice[a, b] = red.G
        R.done[a, b] = True

    old_w = fitter.opt.prior_weight
    if reference is not None:
        fitter.opt.prior_weight = prior_weight
    for by0 in range(y0, y1, block):
        by1 = min(y1, by0 + block)
        blk = np.asarray(ds.rows(by0, by1, x0, x1), np.float32)
        edges = np.linspace(x0, x1, n_threads + 1).astype(int)

        def work(c0, c1):
            for iy in range(by0, by1):
                xs = range(c0, c1) if (iy - y0) % 2 == 0 else range(c1 - 1, c0 - 1, -1)
                for ix in xs:
                    if stop and stop():
                        return
                    fit_one(blk[iy - by0, ix - x0], iy, ix)
                    with lock:
                        done[0] += 1
                        if progress and done[0] % 10 == 0:
                            el = time.time() - t0
                            progress(done[0] / total, f"pattern {done[0]}/{total}, about "
                                                      f"{el / done[0] * (total - done[0]) / 60:.0f} min left")
        th = [threading.Thread(target=work, args=(edges[i], edges[i + 1])) for i in range(n_threads)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        if stop and stop():
            fitter.opt.prior_weight = old_w
            raise InterruptedError("stopped")
    fitter.opt.prior_weight = old_w
    if log:
        log(f"fitted {done[0]} patterns in {time.time() - t0:.0f} s")
    return R
