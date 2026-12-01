# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Which pixels of the pattern determine thickness, tilt and Ti displacement without local minima?

A pixel of the detector belongs to one disc (fixed g) and one incident direction k (relative to the crystal:
pixel direction - crystal tilt).  Its intensity I_g(k; t, u, w) depends on the thickness, and on the tilt through
the excitation error s_g (the tilt component along g changes s_g).  A pixel whose intensity changes monotonically
with a parameter over the plausible range pins that parameter down without the local minima that make the fit of
thick crystals ambiguous.

* :func:`bloch_rocking` -- rocking curves of the zone cell by Bloch waves (abTEM) for many thicknesses at once
  (one diagonalization per incident direction; independent of the multislice libraries);
* :func:`strongest_discs` -- the strongest discs of an experimental pattern (integrated, background subtracted);
* :func:`monotonic_interval` -- length of the monotonic stretch around the current estimate (thickness: no
  pixel is monotonic over 0-150 nm at 60 kV, the pendellösung periods are 20-40 nm);
* :func:`monotonicity` -- monotonicity M = |I(end) - I(start)| / total variation (1: monotonic) and relative
  sensitivity S = total variation / mean along a parameter; score = M * min(1, S / S0);
* :class:`MonotonicityMaps` -- scores on the direction grid for every strong disc: thickness (along t at fixed k),
  tilt (k moved along g, i.e. the excitation error, at the thickness of interest), u and w; per (g, s_g) summaries;
* :func:`pixel_weights` -- weights 1 + alpha * score for the pixels of a reduced pattern at a given tilt; alpha is
  annealed towards 0 as the fit improves (fitting.PatternFitter with red._w).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import crystal as cr


# ---------------------------------------------------------------------------------------------- Bloch waves
def _rotation(kx_mrad, ky_mrad):
    """Crystal rotation for an incident direction (kx, ky) mrad relative to the zone axis (abTEM rotates the cell:
    the beam direction relative to the crystal is minus the rotation; checked against the multislice)."""
    ax, ay = -kx_mrad * 1e-3, -ky_mrad * 1e-3
    Ry = np.array([[np.cos(ax), 0, np.sin(ax)], [0, 1, 0], [-np.sin(ax), 0, np.cos(ax)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(ay), np.sin(ay)], [0, -np.sin(ay), np.cos(ay)]])
    return Rx @ Ry


def bloch_rocking(material, zone, energy_eV, dirs_mrad, hk, thickness_nm, u_pm=0.0, w_pm=0.0, B=None,
                  g_max=2.5, sg_max=0.15, progress=None, stop=None, parametrization="lobato"):
    """I[n_dir, n_t, n_hk] (fraction of the incident beam) by abTEM Bloch waves."""
    from abtem.bloch import BlochWaves, StructureFactor
    atoms = cr.zone_cell(material, zone, u_pm, w_pm)
    Bd = B or {material.A: 0.35, "Ti": 0.4, "O": 0.6}
    sig = {s: float(np.sqrt(Bd.get(s, 0.5) / (8 * np.pi ** 2))) for s in set(atoms.get_chemical_symbols())}
    sf = StructureFactor(atoms, g_max=2 * g_max + 0.2, thermal_sigma=sig, parametrization=parametrization)
    ths = np.asarray(thickness_nm, float) * 10.0
    hk = np.asarray(hk, int)
    out = np.full((len(dirs_mrad), len(ths), len(hk)), np.nan, np.float32)
    t0 = time.time()
    for i, (kx, ky) in enumerate(np.asarray(dirs_mrad, float)):
        bw = BlochWaves(sf, energy_eV, sg_max=sg_max, g_max=g_max, orientation_matrix=_rotation(kx, ky))
        dp = bw.calculate_diffraction_patterns(ths, lazy=False)
        mi = np.asarray(dp.miller_indices)
        I = np.asarray(dp.array).reshape(len(ths), -1)
        key = {(int(a), int(b)): j for j, (a, b, c) in enumerate(mi) if c == 0}
        for n, (h, k) in enumerate(hk):
            j = key.get((int(h), int(k)))
            out[i, :, n] = I[:, j] if j is not None else 0.0
        if progress and i % 20 == 0:
            el = time.time() - t0
            progress((i + 1) / len(dirs_mrad), f"Bloch waves: direction {i + 1}/{len(dirs_mrad)}, about "
                                               f"{el / (i + 1) * (len(dirs_mrad) - i - 1) / 60:.0f} min left")
        if stop and stop():
            raise InterruptedError("stopped")
    return out


# ---------------------------------------------------------------------------------------------- strong discs
def strongest_discs(red, model, n=35):
    """Indices (into model.hk) of the n discs with the largest integrated intensity above the background in the
    reduced pattern (inner pixels)."""
    geo = red.geo
    inner = geo.ap > 0.9
    net = np.clip(red.y[inner] - red.B[inner] * np.median(red.y[~inner] / np.maximum(red.B[~inner], 1e-9))
                  if (~inner).any() else red.y[inner], 0, None)
    tot = np.bincount(geo.gi[inner], weights=net, minlength=len(model.hk))
    order = np.argsort(tot)[::-1]
    return order[:n][tot[order[:n]] > 0]


# ---------------------------------------------------------------------------------------------- monotonicity
def monotonicity(curves, axis=-1, s0=0.3):
    """Monotonicity M (|end - start| / total variation), relative sensitivity S (total variation / mean) and the
    score M * min(1, S / s0) of curves along ``axis``."""
    c = np.moveaxis(np.asarray(curves, float), axis, -1)
    tv = np.sum(np.abs(np.diff(c, axis=-1)), -1)
    end = np.abs(c[..., -1] - c[..., 0])
    M = np.where(tv > 0, end / np.maximum(tv, 1e-30), 0.0)
    S = tv / np.maximum(np.mean(np.abs(c), -1), 1e-12)
    return M, S, M * np.minimum(1.0, S / s0)


def monotonic_interval(curves, x, x0, axis=-1, L0=None, s0=0.3, rel_tol=1e-3):
    """Length of the monotonic stretch of every curve around x0 (in units of x; tiny changes below rel_tol of the
    mean do not break it), the relative change across it and the score min(1, L / L0) * min(1, S / s0); and the
    number of local extrema over the whole range.  A pixel with a long monotonic stretch around the current
    estimate determines the parameter without nearby local minima."""
    c = np.moveaxis(np.asarray(curves, float), axis, -1)
    x = np.asarray(x, float)
    L0 = L0 if L0 is not None else 0.3 * (x[-1] - x[0])
    d = np.diff(c, axis=-1)
    tol = rel_tol * np.maximum(np.mean(np.abs(c), -1, keepdims=True), 1e-12)
    sg = np.where(d > tol, 1, np.where(d < -tol, -1, 0))
    # carry the last non-zero sign through flat steps
    for i in range(1, sg.shape[-1]):
        sg[..., i] = np.where(sg[..., i] == 0, sg[..., i - 1], sg[..., i])
    j0 = int(np.clip(np.searchsorted(x, x0) - 1, 0, sg.shape[-1] - 1))
    s_ref = sg[..., j0:j0 + 1]
    right = sg[..., j0:] != s_ref
    jr = np.where(right.any(-1), j0 + np.argmax(right, -1), sg.shape[-1])          # first step beyond the stretch
    left = (sg[..., :j0 + 1] != s_ref)[..., ::-1]
    jl = np.where(left.any(-1), j0 - np.argmax(left, -1) + 1, 0)                   # first step of the stretch
    L = x[np.clip(jr, 0, len(x) - 1)] - x[jl]
    ia = np.take_along_axis(c, jl[..., None], -1)[..., 0]
    ib = np.take_along_axis(c, np.clip(jr, 0, len(x) - 1)[..., None], -1)[..., 0]
    S = np.abs(ib - ia) / np.maximum(np.mean(np.abs(c), -1), 1e-12)
    n_ext = np.sum(np.abs(np.diff(sg, axis=-1)) > 0, -1)
    score = np.minimum(1.0, L / L0) * np.minimum(1.0, S / s0)
    return L, S, score, n_ext


def _thickness_scores(grid, ts, t_fit, t_window, t_smooth_nm):
    """Monotonic stretch around t_fit of I(t) smoothed by a Gaussian of t_smooth_nm (the intensities of thick
    crystals at 60 kV also carry small, fast ripples from weakly excited Bloch states that no fit resolves)."""
    from scipy.ndimage import gaussian_filter1d
    g = np.nan_to_num(grid)
    if t_smooth_nm:
        g = gaussian_filter1d(g, t_smooth_nm / (ts[1] - ts[0]), axis=1, mode="nearest")
    return monotonic_interval(g, ts, t_fit, axis=1, L0=t_window)


def rescore_thickness(maps, t_fit, t_window=15.0, t_smooth_nm=2.0):
    """Thickness scores of stored curves (analyse(keep_curves=True)) for another thickness estimate."""
    ts = maps.info["thickness_axis"]
    L, S, sc, n = _thickness_scores(maps.curves_t, ts, t_fit, t_window, t_smooth_nm)
    sc[np.isnan(maps.thickness)] = np.nan
    maps.thickness = sc
    maps.info.update(t_fit=t_fit, t_window=t_window, t_smooth_nm=t_smooth_nm, thickness_stretch_nm=L,
                     thickness_change=S, thickness_extrema=n)
    return maps


@dataclass
class MonotonicityMaps:
    """Scores on a square direction grid (k_axis around k_centre, directions relative to the crystal) for the
    discs ``gi`` (indices into the model's reflections)."""
    k_axis: np.ndarray
    k_centre: tuple
    gi: np.ndarray
    g_inv_A: np.ndarray          # (n, 2) projection-frame g vectors
    thickness: np.ndarray        # (n, nk, nk) score along t
    tilt: np.ndarray             # (n, nk, nk) score along the tilt component parallel to g
    u: np.ndarray = None
    w: np.ndarray = None
    info: dict = field(default_factory=dict)

    def score(self, kind, gi, kx, ky):
        """Bilinear lookup of the score of pixels (disc gi, direction kx, ky relative to the crystal); 0 for discs
        that were not analysed or directions outside the grid."""
        arr = getattr(self, kind)
        if arr is None:
            return np.zeros(len(gi))
        pos = {int(g): i for i, g in enumerate(self.gi)}
        idx = np.array([pos.get(int(g), -1) for g in gi])
        k = self.k_axis
        dk = k[1] - k[0]
        fx = (np.asarray(kx) - self.k_centre[0] - k[0]) / dk
        fy = (np.asarray(ky) - self.k_centre[1] - k[0]) / dk
        inside = (idx >= 0) & (fx >= 0) & (fy >= 0) & (fx <= len(k) - 1) & (fy <= len(k) - 1)
        out = np.zeros(len(gi))
        if inside.any():
            i0 = np.clip(np.floor(fx[inside]).astype(int), 0, len(k) - 2)
            j0 = np.clip(np.floor(fy[inside]).astype(int), 0, len(k) - 2)
            a, b = fx[inside] - i0, fy[inside] - j0
            A = arr[idx[inside]]
            n = np.arange(inside.sum())
            out[inside] = ((1 - a) * (1 - b) * A[n, i0, j0] + a * (1 - b) * A[n, i0 + 1, j0]
                           + (1 - a) * b * A[n, i0, j0 + 1] + a * b * A[n, i0 + 1, j0 + 1])
        return np.nan_to_num(out)

    def by_excitation_error(self, kind, wavelength_A, n_bins=12):
        """Mean score per disc as a function of the excitation error s_g of the grid directions (table rows:
        disc index, s_g bin centre (1/A), mean score)."""
        arr = getattr(self, kind)
        k = self.k_axis
        KX, KY = np.meshgrid(k + self.k_centre[0], k + self.k_centre[1], indexing="ij")
        rows = []
        for n, (gx, gy) in enumerate(self.g_inv_A):
            kv = np.stack([KX, KY], -1) * 1e-3 / wavelength_A              # 1/A
            s = -(2 * (kv[..., 0] * gx + kv[..., 1] * gy) + gx ** 2 + gy ** 2) * wavelength_A / 2
            ok = np.isfinite(arr[n])
            edges = np.linspace(s[ok].min(), s[ok].max(), n_bins + 1)
            which = np.clip(np.digitize(s[ok], edges) - 1, 0, n_bins - 1)
            m = np.bincount(which, weights=arr[n][ok], minlength=n_bins) / np.maximum(
                np.bincount(which, minlength=n_bins), 1)
            for b in range(n_bins):
                rows.append((int(self.gi[n]), 0.5 * (edges[b] + edges[b + 1]), float(m[b])))
        return rows


def analyse(material, zone, energy_eV, model, gi, tilt_centre, radius_mrad, t_range=(20.0, 150.0), t_fit=None,
            tilt_window=3.0, step_mrad=0.5, uw_range=40.0, uw_steps=5, do_displacement=False, uw0=(0.0, 0.0),
            t_window=15.0, t_smooth_nm=2.0, keep_curves=False, progress=None, stop=None, log=None):
    """Monotonicity maps of the discs gi for crystal tilts around ``tilt_centre`` (directions relative to the
    crystal: around -tilt_centre, within radius_mrad = alpha + edge + tilt_window).

    thickness: length of the monotonic stretch of I(t) around t_fit (score 1 for >= t_window nm with a relative
    change >= 0.3; info holds the number of extrema over the whole t_range); tilt: I along the direction moved parallel to g by
    +-tilt_window (s_g changes) at thickness t_fit; displacement (do_displacement): I(u) and I(w) over +-uw_range at
    t_fit (Bloch waves of displaced structures)."""
    hk = model.hk[np.asarray(gi)]
    g = model.g[np.asarray(gi)]
    c = (-float(tilt_centre[0]), -float(tilt_centre[1]))
    k = np.arange(-np.ceil(radius_mrad / step_mrad) * step_mrad, np.ceil(radius_mrad / step_mrad) * step_mrad + 1e-9,
                  step_mrad)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    inside = KX ** 2 + KY ** 2 <= radius_mrad ** 2
    dirs = np.stack([KX[inside] + c[0], KY[inside] + c[1]], 1)
    ts = np.arange(t_range[0], t_range[1] + 1e-9, 1.0)
    t_fit = float(t_fit if t_fit is not None else np.mean(t_range))
    if t_fit not in ts:
        ts = np.sort(np.append(ts, t_fit))
    t0 = time.time()
    I = bloch_rocking(material, zone, energy_eV, dirs, hk, ts, progress=progress, stop=stop)   # [nd, nt, ng]
    if log:
        log(f"Bloch waves: {len(dirs)} directions x {len(ts)} thicknesses x {len(hk)} discs in {time.time() - t0:.0f} s")
    nk = len(k)
    grid = np.full((len(hk), len(ts), nk, nk), np.nan, np.float32)
    grid[:, :, inside] = np.transpose(I, (2, 1, 0))
    jt = int(np.argmin(np.abs(ts - t_fit)))
    L_t, S_t, sc_t, n_ext = _thickness_scores(grid, ts, t_fit, t_window, t_smooth_nm)
    sc_t[:, ~inside] = np.nan
    # tilt: move the direction along g (changes s_g) by +-tilt_window at t_fit
    It = grid[:, jt]                                                        # (ng, nk, nk)
    taus = np.linspace(-tilt_window, tilt_window, 13)
    sc_tilt = np.full((len(hk), nk, nk), np.nan, np.float32)
    from scipy.ndimage import map_coordinates
    for n, gv in enumerate(g):
        img = np.nan_to_num(It[n])
        # direction of the tilt that changes s_g: along g (both in-plane directions for the central disc)
        dirs_e = [gv / np.linalg.norm(gv)] if np.linalg.norm(gv) > 1e-9 else [np.array([1.0, 0]), np.array([0, 1.0])]
        s_ = None
        for e in dirs_e:
            curves = []
            for tau in taus:
                fx = (KX + tau * e[0] - k[0]) / step_mrad
                fy = (KY + tau * e[1] - k[0]) / step_mrad
                curves.append(map_coordinates(img, [fx.ravel(), fy.ravel()], order=1, mode="nearest").reshape(nk, nk))
            _, _, s1 = monotonicity(np.array(curves), axis=0)
            s_ = s1 if s_ is None else np.maximum(s_, s1)
        shrink = (np.abs(KX) + tilt_window <= radius_mrad) & (np.abs(KY) + tilt_window <= radius_mrad) & inside
        sc_tilt[n] = np.where(shrink, s_, np.nan)
    maps = MonotonicityMaps(k, c, np.asarray(gi), g, sc_t, sc_tilt,
                            info=dict(t_range=t_range, t_fit=t_fit, t_window=t_window, tilt_window=tilt_window,
                                      step_mrad=step_mrad, n_directions=len(dirs), tilt_centre=tuple(tilt_centre),
                                      t_smooth_nm=t_smooth_nm, thickness_stretch_nm=L_t, thickness_change=S_t, thickness_extrema=n_ext,
                                      thickness_axis=ts))
    maps.curves_t = grid if keep_curves else None
    if do_displacement:
        maps.u, maps.w = displacement_maps(material, zone, energy_eV, model, gi, dirs, inside, k, t_fit, uw_range,
                                           uw_steps, uw0, progress, stop, log)
    return maps


def displacement_maps(material, zone, energy_eV, model, gi, dirs, inside, k, t_fit, uw_range=40.0, steps=5,
                      uw0=(0.0, 0.0), progress=None, stop=None, log=None):
    """Monotonicity of I against u (w fixed at uw0[1]) and against w (u fixed at uw0[0]) at thickness t_fit."""
    hk = model.hk[np.asarray(gi)]
    vals = np.linspace(-uw_range, uw_range, steps)
    nk = len(k)
    out = []
    for name in ("u", "w"):
        curves = []
        for v in vals:
            u, w = (v, uw0[1]) if name == "u" else (uw0[0], v)
            I = bloch_rocking(material, zone, energy_eV, dirs, hk, [t_fit], u, w, stop=stop)[:, 0]   # (nd, ng)
            grid = np.full((len(hk), nk, nk), np.nan, np.float32)
            grid[:, inside] = I.T
            curves.append(grid)
            if progress:
                progress(0.5 * (name == "w") + 0.5 * (len(curves) / steps), f"Bloch waves: {name} = {v:.0f} pm")
        _, _, s_ = monotonicity(np.array(curves), axis=0)
        s_[:, ~inside] = np.nan
        out.append(s_)
        if log:
            log(f"displacement monotonicity along {name}: {steps} structures")
    return out


def pixel_weights(maps: MonotonicityMaps, red, tilt, kinds=("thickness", "tilt"), alpha=9.0):
    """Weights 1 + alpha * mean score of the pixels of a reduced pattern at the given crystal tilt (directions
    relative to the crystal: pixel direction - tilt)."""
    kx = red.geo.kx - tilt[0]
    ky = red.geo.ky - tilt[1]
    s = np.mean([maps.score(kd, red.geo.gi, kx, ky) for kd in kinds], 0)
    return 1.0 + float(alpha) * np.clip(s, 0, 1)


# ---------------------------------------------------------------------------------------------- annealed fits
def annealed_fit(fitter, red, starts, maps, kinds=("thickness", "tilt"), alphas=(9.0, 3.0, 1.0, 0.0), n_best=3):
    """Fit with pixel weights 1 + alpha * score that become equal as the fit proceeds.

    The first (most strongly weighted) stage ranks all ``starts`` by the weighted cost and runs local fits from the
    n_best of them; every further stage starts from the previous solution with smaller alpha.  A stage is accepted
    only when the unweighted reduced chi2 does not get worse (> 0.2 %).  Returns (p, chi2, history[(alpha, chi2,
    p)])."""
    from . import fitting as fm
    q, c_prev, hist = None, np.inf, []
    for a in alphas:
        if q is None:
            tilt = np.nanmedian([np.asarray(s)[1:3] for s in starts], 0)
            fm.set_weights(red, pixel_weights(maps, red, tilt, kinds, a) if a > 0 else None)
            cw = [fitter.cost(red, s) for s in starts]
            cands = [starts[j] for j in np.argsort(cw)[:n_best]]
        else:
            fm.set_weights(red, pixel_weights(maps, red, q[1:3], kinds, a) if a > 0 else None)
            cands = [q]
        best = min((fitter.local_fit(red, s) for s in cands), key=lambda r: r[1])
        fm.set_weights(red, None)
        c2 = fitter.chi2(red, best[0])[0]
        hist.append((float(a), float(c2), best[0].copy()))
        if q is None or c2 <= c_prev * 1.002:
            q, c_prev = best[0], c2
    return q, c_prev, hist


# ---------------------------------------------------------------------------------------------- binned pipeline
def displacement_analysis(material, zone, energy_eV, model, gi, tilt_centre, radius_mrad, t_fit, step_mrad=0.8,
                          uw_range=40.0, steps=9, progress=None, stop=None, log=None):
    """MonotonicityMaps with the u and w scores (Bloch waves at thickness t_fit) for the discs gi."""
    c = (-float(tilt_centre[0]), -float(tilt_centre[1]))
    k = np.arange(-np.ceil(radius_mrad / step_mrad) * step_mrad, np.ceil(radius_mrad / step_mrad) * step_mrad + 1e-9,
                  step_mrad)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    inside = KX ** 2 + KY ** 2 <= radius_mrad ** 2
    dirs = np.stack([KX[inside] + c[0], KY[inside] + c[1]], 1)
    U, W = displacement_maps(material, zone, energy_eV, model, gi, dirs, inside, k, t_fit, uw_range, steps,
                             progress=progress, stop=stop, log=log)
    z = np.zeros_like(U)
    return MonotonicityMaps(k, c, np.asarray(gi), model.g[np.asarray(gi)], z, z, U, W,
                            info=dict(t_fit=t_fit, uw_range=uw_range, steps=steps, step_mrad=step_mrad))


def _ref_of(reference, key):
    if reference is None:
        return None
    ref, sig = reference(key)
    ref, sig = np.asarray(ref, float), np.asarray(sig, float)
    keep = np.isfinite(ref) & np.isfinite(sig)
    return np.where(keep, ref, 0.0), np.where(keep, sig, np.inf)


def fit_bins(reds, fitter, starts, maps, kinds, alphas, reference=None, prior_weight=0.2, progress=None, stop=None,
             log=None, label="bins"):
    """annealed_fit of every reduced pattern (reds: list); starts(k) -> list of start vectors; reference(k) ->
    (ref, sigma) for the prior.  Returns (P, chi2, histories)."""
    n = len(reds)
    P = np.full((n, fitter.nparam), np.nan)
    chi = np.full(n, np.nan)
    hist = []
    old = fitter.opt.prior_weight
    fitter.opt.prior_weight = prior_weight if reference is not None else old
    t0 = time.time()
    try:
        for k, red in enumerate(reds):
            pr = _ref_of(reference, k)
            if pr is not None:
                red._prior = pr
            st = [np.asarray(s, float)[:fitter.nparam] for s in starts(k)]
            if fitter.nparam == 6:
                st = [np.append(s, 0.5) if len(s) == 5 else s for s in st]
            p, c, h = annealed_fit(fitter, red, st, maps, kinds, alphas)
            P[k], chi[k] = p, c
            hist.append(h)
            if progress:
                progress((k + 1) / n, f"{label}: {k + 1}/{n} ({(time.time() - t0) / (k + 1):.1f} s each)")
            if stop and stop():
                raise InterruptedError("stopped")
    finally:
        fitter.opt.prior_weight = old
    if log:
        log(f"{label}: {n} fits in {time.time() - t0:.0f} s, median reduced chi2 {np.nanmedian(chi):.2f}")
    return P, chi, hist


def sign_check(reds, fitter, P, chi, prior_weight=0.2, stop=None):
    """Re-fit every pattern from (-u, w), (u, -w) and (-u, -w) with equal weights and its prior (red._prior) and
    keep the lowest cost: the sign of the displacement changes chi2 by only ~1 % in thick BaTiO3, and the strongly
    weighted first stages can settle on either sign.  Updates P, chi in place; returns the flipped mask."""
    old = fitter.opt.prior_weight
    fitter.opt.prior_weight = prior_weight
    flipped = np.zeros(len(reds), bool)
    try:
        for k, red in enumerate(reds):
            if not np.isfinite(P[k]).all():
                continue
            fm_ = __import__("fit4dstem.fitting", fromlist=["x"])
            fm_.set_weights(red, None)
            best_p, best_c, _ = fitter.local_fit(red, P[k])
            for su, sw in ((-1, 1), (1, -1), (-1, -1)):
                q = P[k].copy()
                q[3], q[4] = su * q[3], sw * q[4]
                p, c, _ = fitter.local_fit(red, q)
                if c < best_c * 0.999 and (np.sign(p[3]) != np.sign(P[k, 3]) or np.sign(p[4]) != np.sign(P[k, 4])):
                    best_p, best_c, flipped[k] = p, c, True
            P[k] = best_p
            chi[k] = fitter.chi2(red, best_p)[0]
            if stop and stop():
                raise InterruptedError("stopped")
    finally:
        fitter.opt.prior_weight = old
    return flipped


def binned_pipeline(ds, cal, fitter, groups, maps_tt, start_of, reference_of, material=None, zone="[100]",
                    energy_eV=60e3, maps_uw=None, alphas_tt=(9.0, 3.0, 1.0, 0.0), alphas_uw=(30.0, 3.0, 0.0),
                    alphas_single=(3.0, 0.0), t_ladder=(-20, -12, -6, 6, 12, 20), dissolve=True, prior_weight=0.2,
                    sig_uw_stage=(2.0, 0.3, 0.3), sig_single=(3.0, 0.3, 0.3, 15.0, 15.0), progress=None, stop=None,
                    log=None):
    """Binned fit with monotonic pixels first.

    1. sum the patterns of every bin (groups: layers.bin_groups, e.g. 4 x 1 positions);
    2. thickness, tilt (and f) of the bins with u = w = 0 and the thickness/tilt monotonicity weights (maps_tt),
       starting from start_of(cy, cx) and a thickness ladder around it; reference_of(cy, cx) -> (ref, sigma) holds
       the ramp / tilt-field / layer-purity priors;
    3. Ti displacement monotonicity at the median thickness (if maps_uw is None and a material is given), then
       u, w (+ t, tilt, f near stage 2) of the bins with the u/w weights;
    4. (dissolve) every single pattern of the bins, starting from its bin with priors towards it.
    Returns (bins dict, fitting.MapResult or None)."""
    from dataclasses import replace
    from . import fitting as fm
    from . import layers as ly
    la = ly.average_patterns(ds, groups, cal, progress=progress, stop=stop)
    model = fitter.model
    reds = [fm.reduce_frame(la.sums[k], la.centre[k], la.lattice[k], model, fitter.opt.gain)
            for k in range(groups.count)]
    ftt = fm.PatternFitter(model, replace(fitter.opt, fixed_uw=(0.0, 0.0)))
    npar = ftt.nparam
    L = model.limits()

    def starts_tt(k):
        p0 = np.asarray(start_of(groups.cy[k], groups.cx[k]), float)[:npar].copy()
        p0[3:5] = 0.0
        out = [p0]
        for dt in t_ladder:
            q = p0.copy()
            q[0] = np.clip(p0[0] + dt, L["t"][0] + 0.5, L["t"][1] - 0.5)
            out.append(q)
        if k > 0 and np.isfinite(P_tt[k - 1]).all():
            out.append(P_tt[k - 1].copy())
        return out
    P_tt = np.full((groups.count, npar), np.nan)

    def ref_tt(k):
        return reference_of(groups.cy[k], groups.cx[k])
    # stage 2 fills P_tt progressively (the previous bin is a start of the next)
    chi_tt = np.full(groups.count, np.nan)
    hist_tt = []
    for k in range(groups.count):
        p, c, h = fit_bins([reds[k]], ftt, lambda _: starts_tt(k), maps_tt, ("thickness", "tilt"), alphas_tt,
                           (lambda _: ref_tt(k)), prior_weight, stop=stop)
        P_tt[k], chi_tt[k] = p[0], c[0]
        hist_tt.append(h[0])
        if progress:
            progress((k + 1) / groups.count, f"bins, thickness + tilt: {k + 1}/{groups.count}")
    if log:
        log(f"bins: thickness {np.nanmin(P_tt[:, 0]):.1f}-{np.nanmax(P_tt[:, 0]):.1f} nm, median reduced chi2 "
            f"{np.nanmedian(chi_tt):.2f}")
    if maps_uw is None and material is not None:
        tc = np.nanmedian(P_tt[:, 1:3], 0)
        spread = float(np.nanmax(np.hypot(*(P_tt[:, 1:3] - tc).T)))
        cal_ = model.cal
        alpha = float(cal_.radius_px * cal_.mrad_per_px) if getattr(cal_, "radius_px", None) else 5.5
        radius = alpha + 1.0 + spread + 1.0
        maps_uw = displacement_analysis(material, zone, energy_eV, model, maps_tt.gi, tc, radius,
                                        float(np.nanmedian(P_tt[:, 0])), progress=progress, stop=stop, log=log)
    uwu = [(-20, -20), (-20, 0), (-20, 20), (0, -20), (0, 0), (0, 20), (20, -20), (20, 0), (20, 20)]

    def starts_uw(k):
        out = []
        for u, w in uwu:
            q = P_tt[k].copy()
            q[3], q[4] = np.clip(u, *L["u"]), np.clip(w, *L["w"])
            out.append(q)
        return out

    def ref_uw(k):
        r = _ref_of(lambda _: reference_of(groups.cy[k], groups.cx[k]), k)
        ref, sig = (np.full(npar, 0.0), np.full(npar, np.inf)) if r is None else r
        ref = ref.copy()
        sig = sig.copy()
        ref[:3], sig[:3] = P_tt[k, :3], sig_uw_stage
        return ref, sig
    P_uw, chi_uw, hist_uw = fit_bins(reds, fitter, starts_uw, maps_uw, ("u", "w"), alphas_uw, ref_uw, prior_weight,
                                     progress, stop, log, "bins, Ti displacement")
    flipped = sign_check(reds, fitter, P_uw, chi_uw, prior_weight, stop=stop)
    if log:
        log(f"sign check of (u, w): {int(flipped.sum())} of {len(flipped)} bins changed to the opposite sign")
    bins = dict(groups=groups, sums=la.sums, centre=la.centre, lattice=la.lattice, P_tt=P_tt, chi_tt=chi_tt,
                flipped=flipped,
                hist_tt=hist_tt, P=P_uw, chi=chi_uw, hist_uw=hist_uw, maps_uw=maps_uw)
    if not dissolve:
        return bins, None
    pos = np.argwhere(groups.index >= 0)
    y0, x0 = pos.min(0)
    y1, x1 = pos.max(0) + 1
    Y, X = y1 - y0, x1 - x0
    n = fitter.nparam
    R = fm.MapResult((Y, X), np.full((Y, X, n), np.nan), np.full((Y, X, n), np.nan), np.full((Y, X), np.nan),
                     np.zeros((Y, X), int), np.full((Y, X), np.nan), np.full((Y, X), np.nan), np.zeros((Y, X), bool),
                     fm.PARAMS[:n], bin=1, centre=np.full((Y, X, 2), np.nan), lattice=np.full((Y, X, 2, 2), np.nan),
                     centre_sigma=np.full((Y, X, 2), np.nan))
    R.info.update(roi=(int(y0), int(y1), int(x0), int(x1)), scan_bin=1, mode="binned, dissolved")
    old = fitter.opt.prior_weight
    fitter.opt.prior_weight = prior_weight
    t0 = time.time()
    try:
        for i, (iy, ix) in enumerate(pos):
            k = groups.index[iy, ix]
            frame = ds.frame(iy, ix)
            c = cal.centre_map[iy, ix] if cal.centre_map is not None else cal.centre0
            G = cal.G_map[iy, ix] if cal.G_map is not None else cal.G0
            red = fm.reduce_frame(np.asarray(frame, np.float64), c, G, model, fitter.opt.gain)
            r = _ref_of(lambda _: reference_of(iy, ix), 0)
            ref, sig = (np.full(n, 0.0), np.full(n, np.inf)) if r is None else (r[0].copy(), r[1].copy())
            ref[:5], sig[:5] = P_uw[k, :5], sig_single
            red._prior = (ref, sig)
            p, cst, h = annealed_fit(fitter, red, [P_uw[k].copy()], maps_uw, ("u", "w"), alphas_single, n_best=1)
            a, b = iy - y0, ix - x0
            R.params[a, b] = p
            R.cost[a, b] = cst
            R.npix[a, b] = len(red.y)
            R.centre[a, b], R.lattice[a, b] = c, G
            R.done[a, b] = True
            if progress and i % 4 == 0:
                progress((i + 1) / len(pos), f"single patterns: {i + 1}/{len(pos)} "
                                             f"({(time.time() - t0) / (i + 1):.1f} s each)")
            if stop and stop():
                raise InterruptedError("stopped")
    finally:
        fitter.opt.prior_weight = old
    R.info["reduced_chi2"] = R.cost.copy()
    if log:
        log(f"dissolved {len(pos)} patterns in {time.time() - t0:.0f} s; median reduced chi2 "
            f"{np.nanmedian(R.cost):.2f}")
    return bins, R
