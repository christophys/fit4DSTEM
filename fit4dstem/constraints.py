# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Physical constraints between patterns (tab 3, "layers").

A fit of a single pattern (or line sum) of a thick crystal can end in one of several nearly equivalent minima of
thickness and tilt.  Neighbouring patterns are not independent, however:

* **thickness ramp** -- a FIB lamella of surface layers is thinnest at the surface and thickens roughly linearly
  into the bulk: :func:`thickness_profiles` computes the cost of every line sum as a function of the thickness
  (tilt and SrTiO3 fraction optimized), :func:`fit_ramp` selects the linear ramp (roughly perpendicular to the
  layers, thinnest at the surface) that is most consistent with the local minima of all lines;
* **tilt field** -- the crystal tilt varies smoothly (bending) and only changes abruptly at dislocations:
  :class:`TiltField` is a cubic B-spline with about 6 x 6 control points across the field of view, fitted robustly
  and separately in the regions bounded by dislocations;
* **dislocations** -- patterns with much diffuse scattering between the discs (strain field of a dislocation):
  :func:`diffuse_map` (ratio of the counts between the discs to the counts inside them) and
  :func:`find_dislocations` (robust local outliers).

The constraints enter the fits as a penalty towards a reference (fitting.FitOptions.prior_weight and the
reference on the reduced pattern): the cost is multiplied by 1 + w * sum(((p - p_ref) / sigma)^2).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------------------------------------- dislocations
def diffuse_map(ds, cal, orders=4, progress=None, stop=None, block=8):
    """Ratio of the mean counts between the discs (gaps; outside the discs + margin) to the mean counts inside the
    discs (r < 0.8 radius), within ``orders`` disc spacings of the beam, for every pattern.  The disc positions of
    the calibration (mean beam position and lattice) are used for all patterns; large values: much diffuse
    scattering (dislocations, amorphous material, thick regions)."""
    c = np.nanmean(cal.centre_map.reshape(-1, 2), 0) if cal.centre_map is not None else cal.centre0
    G = np.nanmean(cal.G_map.reshape(-1, 2, 2), 0) if cal.G_map is not None else cal.G0
    U = cal.ensure_U()
    disc = cal.disc_mask(c, G)
    hk, pts = cal.lattice_points(c, G)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(U.reshape(-1, 2))
    d = d.reshape(cal.det_shape)
    rmax = orders * min(np.linalg.norm(G[:, 0]), np.linalg.norm(G[:, 1]))
    field_ = np.hypot(*(U - c).transpose(2, 0, 1)) <= rmax
    core = (d <= 0.8 * cal.radius_px) & field_
    gaps = (~disc) & field_
    if gaps.sum() < 10 or core.sum() < 10:
        raise ValueError("too few gap or disc pixels for the diffuse map")
    sy, sx = ds.scan_shape
    out = np.zeros((sy, sx))
    for y0, y1, blk in ds.iter_rows(block):
        b = np.asarray(blk, np.float32)
        out[y0:y1] = b[:, :, gaps].mean(-1) / np.maximum(b[:, :, core].mean(-1), 1e-6)
        if progress:
            progress(y1 / sy, f"diffuse map: row {y1}/{sy}")
        if stop and stop():
            raise InterruptedError("stopped")
    return out


def remove_layer_profile(img, angle_deg, exclude=None):
    """img minus its mean along the layer lines (1 px wide): what remains are features that are not parallel to
    the layers (e.g. threading dislocations)."""
    from .layers import _coords
    s, _ = _coords(img.shape, angle_deg)
    k = np.floor(s - s.min()).astype(int).ravel()
    v = np.asarray(img, float).ravel()
    ok = np.isfinite(v) if exclude is None else (np.isfinite(v) & ~exclude.ravel())
    n = np.bincount(k[ok], minlength=k.max() + 1)
    m = np.bincount(k[ok], weights=v[ok], minlength=k.max() + 1) / np.maximum(n, 1)
    return (v - m[k]).reshape(img.shape)


def find_dislocations(dmap, size=15, z=4.0, min_area=6, dilate=2, exclude=None, layer_angle_deg=None):
    """Dislocation candidates: patterns whose diffuse ratio exceeds its surroundings by more than z robust standard
    deviations.  With ``layer_angle_deg`` the mean along the layer lines is removed first (interfaces and the
    thickness gradient are parallel to the layers); then the local median (window ``size`` scan px).  Components
    smaller than min_area are dropped, the rest is dilated.  ``exclude``: positions to ignore (e.g. vacuum)."""
    m = np.asarray(dmap, float)
    if layer_angle_deg is not None:
        m = remove_layer_profile(m, layer_angle_deg, exclude)
    base = ndimage.median_filter(m, size=size, mode="nearest")
    hp = ndimage.uniform_filter(m - base, 3)
    ok = np.isfinite(hp) if exclude is None else (np.isfinite(hp) & ~exclude)
    mad = 1.4826 * np.median(np.abs(hp[ok] - np.median(hp[ok])))
    mask = (hp > z * max(mad, 1e-12)) & ok
    lab, n = ndimage.label(mask)
    if n:
        area = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = area >= min_area
        mask = keep[lab]
    if dilate:
        mask = ndimage.binary_dilation(mask, iterations=int(dilate))
    return mask


# ---------------------------------------------------------------------------------------------- tilt field
def _bspline_basis(x, lo, hi, n_coef, k=3):
    from scipy.interpolate import BSpline
    n_int = n_coef - k - 1
    t = np.concatenate([[lo] * (k + 1), np.linspace(lo, hi, n_int + 2)[1:-1], [hi] * (k + 1)])
    x = np.clip(np.asarray(x, float), lo, hi - 1e-9 * (hi - lo))
    return BSpline.design_matrix(x, t, k).toarray()


class TiltField:
    """Smooth crystal tilt (tilt x, tilt y in mrad) over the scan: a cubic tensor B-spline with n x n control points
    across the field of view (P-spline: a small second-difference penalty keeps it defined where there are no data),
    fitted robustly (Huber weights).  With a dislocation mask, the scan is cut into the regions bounded by the
    dislocations and every region gets its own spline: the tilt may change abruptly only at dislocations.  Inside
    the dislocation mask the field is undefined (NaN: no tilt constraint there)."""

    def __init__(self, scan_shape, n_knots=6, penalty=1e-2, huber=1.5):
        self.scan_shape = tuple(scan_shape)
        self.n = int(n_knots)
        self.penalty = float(penalty)
        self.huber = float(huber)
        self.regions = None
        self.coef = {}
        self.rms = {}
        self.bbox = {}

    def _basis(self, y, x):
        sy, sx = self.scan_shape
        By = _bspline_basis(y, 0.0, max(sy - 1, 1), self.n)
        Bx = _bspline_basis(x, 0.0, max(sx - 1, 1), self.n)
        return (By[:, :, None] * Bx[:, None, :]).reshape(len(y), -1)

    def _penalty(self):
        n = self.n
        D = np.diff(np.eye(n), 2, axis=0)
        I = np.eye(n)
        return np.kron(D.T @ D, I) + np.kron(I, D.T @ D)

    def fit(self, y, x, tilt, weights=None, dislocations=None, min_samples=12):
        y, x = np.asarray(y, float), np.asarray(x, float)
        tilt = np.asarray(tilt, float).reshape(len(y), 2)
        w0 = np.ones(len(y)) if weights is None else np.asarray(weights, float)
        ok = np.isfinite(tilt).all(1) & np.isfinite(w0) & (w0 > 0)
        if dislocations is not None:
            lab, nreg = ndimage.label(~dislocations)
        else:
            lab, nreg = np.ones(self.scan_shape, int), 1
        self.regions = lab
        iy = np.clip(np.round(y).astype(int), 0, self.scan_shape[0] - 1)
        ix = np.clip(np.round(x).astype(int), 0, self.scan_shape[1] - 1)
        reg = lab[iy, ix]
        Pn = self._penalty()
        self.coef, self.rms, self.bbox = {}, {}, {}
        for r in range(1, nreg + 1):
            sel = ok & (reg == r)
            if sel.sum() < min_samples:
                continue
            B = self._basis(y[sel], x[sel])
            lam = self.penalty * np.trace(B.T @ B) / B.shape[1]
            C = np.zeros((B.shape[1], 2))
            for j in range(2):
                z = tilt[sel, j]
                w = w0[sel].copy()
                for _ in range(6):                     # Huber reweighting
                    A = B.T @ (B * w[:, None]) + lam * Pn
                    c = np.linalg.solve(A, B.T @ (w * z))
                    r_ = z - B @ c
                    s = 1.4826 * np.median(np.abs(r_)) + 1e-6
                    a = np.abs(r_) / (self.huber * s)
                    w = w0[sel] * np.where(a <= 1, 1.0, 1.0 / np.maximum(a, 1e-9))
                C[:, j] = c
            self.coef[r] = C
            self.bbox[r] = (y[sel].min(), y[sel].max(), x[sel].min(), x[sel].max())
            self.rms[r] = float(np.sqrt(np.mean(np.sum((tilt[sel] - B @ C) ** 2, 1))))
        return self

    def __call__(self, y, x):
        y = np.atleast_1d(np.asarray(y, float))
        x = np.atleast_1d(np.asarray(x, float))
        out = np.full((len(y), 2), np.nan)
        if self.regions is None:
            return out
        iy = np.clip(np.round(y).astype(int), 0, self.scan_shape[0] - 1)
        ix = np.clip(np.round(x).astype(int), 0, self.scan_shape[1] - 1)
        reg = self.regions[iy, ix]
        for r, C in self.coef.items():
            sel = reg == r
            if sel.any():
                y0, y1, x0, x1 = self.bbox.get(r, (-np.inf, np.inf, -np.inf, np.inf))
                # no extrapolation beyond the data: constant continuation from the outermost samples
                out[sel] = self._basis(np.clip(y[sel], y0, y1), np.clip(x[sel], x0, x1)) @ C
        return out

    def image(self):
        sy, sx = self.scan_shape
        Y, X = np.mgrid[0:sy, 0:sx]
        return self(Y.ravel(), X.ravel()).reshape(sy, sx, 2)


# ---------------------------------------------------------------------------------------------- thickness ramp
@dataclass
class Ramp:
    """Thickness t = a + b * d + c * q (nm) with d the distance from the surface across the layers and q the
    coordinate along the layers (both in nm, scan centre at 0)."""
    a: float
    b: float
    c: float
    surface_sign: int            # +1: the surface is at small s (top of the stack), -1: at large s
    step_nm: float
    score: float = np.nan
    info: dict = field(default_factory=dict)

    def __call__(self, s_px, p_px):
        d = self.surface_sign * np.asarray(s_px, float) * self.step_nm
        q = np.asarray(p_px, float) * self.step_nm
        return self.a + self.b * d + self.c * q

    def at_scan(self, groups_angle_deg, scan_shape, iy, ix):
        from .layers import _coords
        s, p = _coords(scan_shape, groups_angle_deg)
        return self(s[iy, ix], p[iy, ix])


def surface_side(groups, counts_per_group):
    """+1 if the thinner end (more transmitted counts) is at small s, else -1."""
    s = np.asarray(groups.s, float)
    v = np.asarray(counts_per_group, float)
    lo = s <= np.quantile(s, 0.25)
    hi = s >= np.quantile(s, 0.75)
    return 1 if np.nanmean(v[lo]) >= np.nanmean(v[hi]) else -1


def thickness_profiles(reds, fitter, result, t_grid, subset=None, progress=None, stop=None, log=None):
    """Cost of every selected group as a function of the thickness: at each thickness of t_grid, tilt and fraction
    (and nothing else) are optimized by a local fit, starting from the solution at the previous thickness and from
    the group's own solution.  Returns (indices, C[n, nt], tilts[n, nt, 2])."""
    P = result.params
    idx = np.arange(len(P)) if subset is None else np.asarray(subset)
    idx = idx[np.isfinite(P[idx]).all(1)]
    nt = len(t_grid)
    C = np.full((len(idx), nt), np.nan)
    T = np.full((len(idx), nt, 2), np.nan)
    base = dict(fitter.lim)
    t0 = time.time()
    try:
        for k, g in enumerate(idx):
            red = reds[g]
            own = P[g].copy()
            # ascending and descending sweeps from the own solution (continuity in t)
            j0 = int(np.argmin(np.abs(np.asarray(t_grid) - own[0])))
            for order in (range(j0, nt), range(j0 - 1, -1, -1)):
                prev = own.copy()
                for j in order:
                    t = float(t_grid[j])
                    fitter.lim = dict(base)
                    fitter.lim["t"] = (t - 1e-3, t + 1e-3)
                    best = None
                    for q in (prev, own):
                        q = q.copy()
                        q[0] = t
                        p, c, _ = fitter.local_fit(red, q)
                        if best is None or c < best[1]:
                            best = (p, c)
                    C[k, j] = best[1]
                    T[k, j] = best[0][1:3]
                    prev = best[0]
            if progress:
                el = time.time() - t0
                progress((k + 1) / len(idx), f"thickness profile {k + 1}/{len(idx)}, about "
                                             f"{el / (k + 1) * (len(idx) - k - 1) / 60:.0f} min left")
            if stop and stop():
                raise InterruptedError("stopped")
    finally:
        fitter.lim = base
    if log:
        log(f"thickness profiles of {len(idx)} groups at {nt} thicknesses in {time.time() - t0:.0f} s")
    return idx, C, T


def fit_ramp(s_px, p_px, t_grid, C, surface_sign, step_nm, slope_max=1.5, cross_max=0.15, clip=0.5,
             min_increase=0.1):
    """Linear thickness ramp most consistent with the local minima of all groups: minimizes the sum over the groups
    of the relative excess cost C_i(t) / min_t C_i - 1 (clipped at ``clip``) at t = a + b d + c q, with d >= 0 the
    distance from the surface (thinnest there: b >= 0) and |c| <= cross_max (roughly perpendicular to the layers).
    Brute-force grid over (b, c), a minimized for each.  The lines' cost profiles have several local minima
    (pendellosung), so ramps of nearly equal quality exist at different levels; ``min_increase`` requires the
    thickness to grow by at least that fraction from the group nearest the surface to the farthest one (the sample
    is thinnest at the surface; e.g. 0.4 for EELS t/lambda 0.8 -> 1.1).  Returns Ramp (info['landscape']: the
    objective over thickness at the surface and slope)."""
    t_grid = np.asarray(t_grid, float)
    R = C / np.nanmin(C, 1, keepdims=True) - 1.0
    R = np.clip(np.nan_to_num(R, nan=clip), 0, clip)
    d = surface_sign * np.asarray(s_px, float) * step_nm
    q = np.asarray(p_px, float) * step_nm
    a_grid = np.arange(t_grid[0] - 20, t_grid[-1] + 0.01, 1.0)
    best = (np.inf, None)
    dt = t_grid[1] - t_grid[0]

    def cost_of(tt):
        """sum over the groups of R interpolated at tt (n_cand, n_groups); outside the grid: clip."""
        f = (tt - t_grid[0]) / dt
        i0 = np.floor(f).astype(int)
        inside = (i0 >= 0) & (i0 < len(t_grid) - 1)
        i0c = np.clip(i0, 0, len(t_grid) - 2)
        fr = f - i0c
        rows = np.arange(R.shape[0])[None, :]
        v = (1 - fr) * R[rows, i0c] + fr * R[rows, i0c + 1]
        return np.where(inside, v, clip).sum(1)
    d_near, d_far = d.min(), d.max()

    def allowed(a, b, c):
        return (a + b * d_far) >= (1.0 + min_increase) * (a + b * d_near)
    for b in np.arange(0.0, slope_max + 1e-9, 0.02):
        for c in np.arange(-cross_max, cross_max + 1e-9, 0.025):
            tt = a_grid[:, None] + b * d[None, :] + c * q[None, :]
            v = cost_of(tt)
            v = np.where(allowed(a_grid, b, c), v, np.inf)
            i = int(np.argmin(v))
            if v[i] < best[0]:
                best = (float(v[i]), (float(a_grid[i]), float(b), float(c)))
    if best[1] is None:
        raise ValueError("no ramp satisfies the minimum thickness increase")
    a, b, c = best[1]
    # refine a, b, c locally on a finer grid
    for _ in range(2):
        cand = [(a + da, b + db, c + dc) for da in (-0.5, 0, 0.5) for db in (-0.01, 0, 0.01)
                for dc in (-0.0125, 0, 0.0125) if b + db >= 0 and abs(c + dc) <= cross_max
                and allowed(a + da, b + db, c + dc)]
        tt = np.array([[aa + bb * d + cc * q] for aa, bb, cc in cand])[:, 0, :]
        v = cost_of(tt)
        i = int(np.argmin(v))
        a, b, c = cand[i]
        best = (float(v[i]), cand[i])
    # landscape over (thickness nearest the surface, slope) for c = 0: the competing ramp families
    t0s = np.arange(max(1.0, t_grid[0] - 10), t_grid[-1] + 0.01, 1.0)
    bs = np.arange(0.0, slope_max + 1e-9, 0.02)
    land = np.array([cost_of(t0s[:, None] - bb * d_near + bb * d[None, :]) for bb in bs]).T / len(d)
    return Ramp(a, b, c, int(surface_sign), float(step_nm), best[0] / len(d),
                dict(n_groups=len(d), mean_excess=best[0] / len(d), min_increase=min_increase,
                     landscape=land, landscape_t0=t0s, landscape_slope=bs,
                     t_surface=a + b * d_near, t_far=a + b * d_far))


# ---------------------------------------------------------------------------------------------- constrained fits
def refit_with_priors(reds, fitter, result, ref, sigma, weight=0.2, neighbours=None, progress=None, stop=None,
                      log=None):
    """Re-fit every group with a penalty towards ref (n, nparam; NaN = no constraint for that parameter) with the
    given sigma (nparam,): cost x (1 + weight sum(((p - ref) / sigma)^2)).  Starts: own solution, the reference
    (own values where it is NaN) and the solutions of ``neighbours[g]`` (list of group indices).  Updates result."""
    P = result.params.copy()
    n, npar = P.shape
    old = fitter.opt.prior_weight
    fitter.opt.prior_weight = weight
    moved = 0
    t0 = time.time()
    L = fitter.lim
    lo, hi = fitter._bounds()
    try:
        for g in range(n):
            if not np.isfinite(P[g]).all():
                continue
            red = reds[g]
            r = np.asarray(ref[g], float)
            red._prior = (np.where(np.isfinite(r), r, P[g]), np.where(np.isfinite(r), sigma, np.inf))
            starts = [P[g].copy(), np.clip(np.where(np.isfinite(r), r, P[g]), lo + 1e-6, hi - 1e-6)]
            for h in (neighbours[g] if neighbours is not None else []):
                if np.isfinite(P[h]).all():
                    starts.append(P[h].copy())
            best = None
            for q in starts:
                p, c, s_ = fitter.local_fit(red, q)
                if best is None or c < best[1]:
                    best = (p, c, s_)
            if np.abs(best[0][:3] - P[g, :3]).max() > 0.5:
                moved += 1
            P[g] = best[0]
            if best[2] is not None:
                result.sigma[g] = best[2]
            red._prior = None
            if progress:
                progress((g + 1) / n, f"constrained re-fit {g + 1}/{n}")
            if stop and stop():
                raise InterruptedError("stopped")
    finally:
        fitter.opt.prior_weight = old
    result.params = P
    for g in range(n):
        if np.isfinite(P[g]).all():
            result.chi2[g], result.feature_data[g], result.feature_model[g] = fitter.chi2(reds[g], P[g])
    if log:
        log(f"constrained re-fit of {n} groups ({time.time() - t0:.0f} s): {moved} moved by more than 0.5 nm/mrad")
    del L
    return result


def group_neighbours(groups, k=2):
    """Indices of the neighbouring groups (same segment, +-k lines; same line, +-1 segment)."""
    out = []
    key = {(int(l_), int(s_)): i for i, (l_, s_) in enumerate(zip(groups.line, groups.seg))}
    for l_, s_ in zip(groups.line, groups.seg):
        nb = []
        for dl in range(-k, k + 1):
            for ds in (-1, 0, 1):
                if (dl, ds) == (0, 0) or (dl != 0 and ds != 0):
                    continue
                j = key.get((int(l_) + dl, int(s_) + ds))
                if j is not None:
                    nb.append(j)
        out.append(nb)
    return out


# ---------------------------------------------------------------------------------------------- layer purity
@dataclass
class LayerModel:
    """Expected SrTiO3 fraction across the layers: a square wave (period, SrTiO3 share ``duty``, phase) blurred by a
    Gaussian (probe size, beam spreading); pure layers, mixtures only at the interfaces."""
    period_nm: float
    duty: float
    phase_nm: float
    blur_nm: float
    lo: float = 0.0
    hi: float = 1.0

    def __call__(self, s_nm):
        s = np.asarray(s_nm, float)
        x = np.linspace(-3 * self.blur_nm - 1e-6, 3 * self.blur_nm + 1e-6, 31)
        k = np.exp(-x ** 2 / (2 * max(self.blur_nm, 1e-3) ** 2))
        k /= k.sum()
        ph = np.mod((s[..., None] - x - self.phase_nm) / self.period_nm, 1.0)
        sq = (ph < self.duty).astype(float)
        return self.lo + (self.hi - self.lo) * (sq * k).sum(-1)


def fit_layer_model(s_nm, f, period_nm, duty=0.29, blur_nm=0.5):
    """Fit of :class:`LayerModel` to the SrTiO3 fractions of the line sums (robust; period within +-5 %)."""
    from scipy.optimize import least_squares
    s_nm, f = np.asarray(s_nm, float), np.asarray(f, float)
    ok = np.isfinite(f)
    s_nm, f = s_nm[ok], f[ok]
    best = None
    for ph in np.linspace(0, period_nm, 24, endpoint=False):
        def res(q):
            m = LayerModel(q[0], q[1], q[2], q[3], q[4], q[5])
            return m(s_nm) - f
        q0 = [period_nm, duty, ph, blur_nm, np.quantile(f, 0.05), np.quantile(f, 0.95)]
        lo = [0.95 * period_nm, 0.05, ph - period_nm, 0.05, -0.2, 0.3]
        hi = [1.05 * period_nm, 0.95, ph + period_nm, 3.0, 0.7, 1.2]
        r = least_squares(res, q0, bounds=(lo, hi), loss="soft_l1", f_scale=0.1)
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    return LayerModel(*[float(v) for v in q])
