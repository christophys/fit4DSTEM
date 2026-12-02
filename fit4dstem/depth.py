# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Variation of the Ti displacement along the beam (depth) from a group of patterns (tab 3, advanced).

The crystal is divided into N slabs along the beam (equal thicknesses, or for N = 2 a free boundary), each with its
own Ti displacement (u_i, w_i).  Because the rocking curves of a stack are not a function of the rocking curves of
its parts, the model is computed with the plane-wave multislice (:class:`multislice.Engine`) for every parameter
set; perturbations of a lower slab restart from the cached wave at its top (the Jacobian needs only partial
propagations).  All patterns of a small region (e.g. one binned map pixel or a user-defined area) are fitted jointly
with their own scale, background, thickness and tilt (from the single-slab maps).  A weak regularization pulls the
slabs towards their mean; the Cramer-Rao bounds and correlations of the slab displacements tell how well the depth
profile is determined (strong anticorrelation = only the mean is determined).

The sensitivity to the depth profile is limited: it comes from dynamical scattering (the order in which the electrons
meet the slabs), and is best for thicknesses of one to a few extinction distances (see the CBED notebooks: two
opposite domains on top of each other are distinguished at >100 sigma at 10^6 electrons, but the slab displacements
are less precise than the single-slab mean by about one order of magnitude).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import crystal as cr
from . import fitting as fm
from . import multislice as ms


class SlabPropagator:
    """Rocking curves of a slab stack on the k grid of a library, with prefix caching."""

    def __init__(self, engine: ms.Engine, k_axis, hk, radius_mrad, cache=16, centre=(0.0, 0.0)):
        """Directions: centre + (k_axis x k_axis) within radius_mrad (mrad)."""
        self.eng = engine
        self.k = np.asarray(k_axis, float)
        self.centre = np.asarray(centre, float)
        KX, KY = np.meshgrid(self.k, self.k, indexing="ij")
        self.mask = KX ** 2 + KY ** 2 <= (radius_mrad + 1.5 * (self.k[1] - self.k[0])) ** 2
        self.dirs = np.stack([KX[self.mask], KY[self.mask]], 1) + self.centre[None]
        self.hk = np.asarray(hk, int)
        self.ix, self.iy = engine.reflection_index(self.hk)
        self.P = engine._propagators(self.dirs)
        self.cache = {}
        self.cache_size = cache
        self.n_runs = 0
        self.cells_propagated = 0

    def _propagate(self, psi, n, u, w):
        eng, xp = self.eng, self.eng.xp
        T = eng.transmission(u, w)
        sf = ms._fft() if xp is np else None
        for _ in range(int(n)):
            for s in range(eng.ns):
                psi = psi * T[s][None]
                if sf is not None:
                    psi = sf.ifft2(sf.fft2(psi, axes=(1, 2), workers=-1) * self.P, axes=(1, 2), workers=-1)
                else:
                    psi = xp.fft.ifft2(xp.fft.fft2(psi, axes=(1, 2)) * self.P, axes=(1, 2))
        self.cells_propagated += int(n)
        return psi

    def curves(self, segments):
        """segments: list of (n_cells, u, w).  Returns rocking curves [ng, nk, nk]."""
        eng, xp = self.eng, self.eng.xp
        key = (round(float(eng.absorption), 7),) + tuple((int(n), round(float(u), 5), round(float(w), 5))
                                                         for n, u, w in segments)
        start, psi = 0, None
        for j in range(len(key), 1, -1):
            if key[:j] in self.cache:
                start, psi = j - 1, self.cache[key[:j]]
                break
        if psi is None:
            psi = xp.ones((len(self.dirs), eng.nx, eng.ny), np.complex64)
        segs = key[1:]
        for j in range(start, len(segs)):
            n, u, w = segs[j]
            psi = self._propagate(psi, n, u, w)
            if j < len(segs) - 1:
                self.cache[key[:j + 2]] = psi
                while len(self.cache) > self.cache_size:
                    self.cache.pop(next(iter(self.cache)))
        F = xp.fft.fft2(psi, axes=(1, 2))
        amp = F[:, self.ix, self.iy] / (eng.nx * eng.ny)
        I = amp.real ** 2 + amp.imag ** 2
        I = I.get() if hasattr(I, "get") else np.asarray(I)
        nk = len(self.k)
        out = np.zeros((len(self.hk), nk, nk), np.float32)
        out[:, self.mask] = I.T
        self.n_runs += 1
        return out


@dataclass
class DepthResult:
    n_slabs: int
    params: np.ndarray            # (N, 2) u, w per slab (pm), slab 0 = beam entrance
    sigma: np.ndarray             # (N, 2)
    boundaries_cells: list
    corr: np.ndarray
    cost: float
    cost_single: float
    n_pix: int
    polarization: np.ndarray = None   # (N, 2) uC/cm^2
    info: dict = field(default_factory=dict)

    def significance(self):
        """sqrt of the cost reduction relative to a single slab (approximate sigma)."""
        return float(np.sqrt(max(self.cost_single - self.cost, 0)))


def slab_segments(n_total, params, fractions):
    edges = np.round(np.concatenate([[0], np.cumsum(fractions)]) / np.sum(fractions) * n_total).astype(int)
    segs = []
    for i, (u, w) in enumerate(params):
        n = edges[i + 1] - edges[i]
        if n > 0:
            segs.append((int(n), float(u), float(w)))
    return segs, edges


def fit_depth(patterns, model: fm.DetectorModel, material, n_slabs=2, thickness_nm=None, tilts=None,
              start=None, regularization=0.02, sigma_depth_pm=None, free_boundary=False, sampling=0.08, slices_per_cell=None,
              absorption=None, B=None, device="cpu", max_nfev=12, log=None, progress=None, stop=None,
              fit_background=True):
    """Joint slab fit of a group of reduced patterns (fitting.Reduced) of one material.

    thickness_nm: common thickness; tilts: list of (tx, ty) per pattern; start: (u, w) start for all slabs."""
    lib = model.libs[material] if material in model.libs else model.libs[model.names[0]]
    meta = lib.meta
    mat = cr.Material(**meta["material"])
    eng = ms.Engine(mat, meta["zone"], meta["energy_eV"], sampling, slices_per_cell or meta.get("slices_per_cell"),
                    B if B is not None else meta.get("debye_waller_B"),
                    absorption if absorption is not None else meta.get("absorption", 0.0), device)
    radius = float(lib.k[-1])
    prop = SlabPropagator(eng, lib.k, model.hk, radius)
    n_total = int(round(thickness_nm * 10 / eng.Lz))
    tilts = tilts or [(0.0, 0.0)] * len(patterns)
    u0, w0 = start if start is not None else (0.0, 0.0)
    N = int(n_slabs)
    p0 = np.tile([u0, w0], N).astype(float)
    if free_boundary and N == 2:
        p0 = np.append(p0, 0.5)
    y_a = [fm._anscombe(r.y) for r in patterns]
    t0 = time.time()

    def unpack(p):
        par = p[:2 * N].reshape(N, 2)
        fr = [p[2 * N], 1 - p[2 * N]] if (free_boundary and N == 2) else [1.0] * N
        return par, fr

    def residual(p):
        par, fr = unpack(p)
        segs, _ = slab_segments(n_total, par, fr)
        C = prop.curves(segs)
        res = []
        for red, ya, (tx, ty) in zip(patterns, y_a, tilts):
            I = ms.sample_curves(C, lib.k, red.geo.gi, red.geo.kx - tx, red.geo.ky - ty) * red.geo.ap
            _, _, M = fm.linear_scale(I, red.B, red.y, fit_background)
            res.append(ya - fm._anscombe(M))
        mean = par.mean(0)
        reg = np.sqrt(regularization) * (par - mean).ravel() / 1.0
        if sigma_depth_pm:                         # smoothness: neighbouring slabs pulled towards equal values
            nres = sum(len(x) for x in res)
            reg = np.concatenate([reg, np.diff(par, axis=0).ravel() / sigma_depth_pm * np.sqrt(nres / 100.0)])
        if progress:
            progress(min(0.99, prop.n_runs / (max_nfev * (len(p) + 1))), f"depth fit: {prop.n_runs} multislice runs, "
                     f"{time.time() - t0:.0f} s")
        if stop and stop():
            raise InterruptedError("stopped")
        return np.concatenate(res + [reg])

    lo = np.full(len(p0), -60.0)
    hi = np.full(len(p0), 60.0)
    if free_boundary and N == 2:
        lo[-1], hi[-1] = 0.1, 0.9

    # stage 1: one slab (common displacement) -> reference cost and start point
    def residual1(q):
        p = np.tile(q, N)
        if free_boundary and N == 2:
            p = np.append(p, 0.5)
        return residual(p)
    s1 = least_squares(residual1, p0[:2], bounds=(lo[:2], hi[:2]), diff_step=np.full(2, 0.02), x_scale=5.0,
                       max_nfev=max_nfev, method="trf")
    cost_single = float(2 * s1.cost)
    p0[:2 * N] = np.tile(s1.x, N)
    sol = least_squares(residual, p0, bounds=(lo, hi), diff_step=np.full(len(p0), 0.02), x_scale=5.0,
                        max_nfev=max_nfev, method="trf")
    J = sol.jac
    npix = sum(len(r.y) for r in patterns)
    chi = 2 * sol.cost / max(npix - len(p0), 1)
    cov = np.linalg.pinv(J.T @ J) * max(1.0, chi)
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    corr = cov / np.outer(d, d)
    par, fr = unpack(sol.x)
    _, edges = slab_segments(n_total, par, fr)
    P = cr.polarization(mat, meta["zone"], par[:, 0], par[:, 1])
    res = DepthResult(N, par, sig[:2 * N].reshape(N, 2), edges.tolist(), corr, float(2 * sol.cost), cost_single,
                      npix, P, dict(thickness_nm=thickness_nm, n_cells=n_total, multislice_runs=prop.n_runs,
                                    seconds=time.time() - t0, regularization=regularization,
                                    boundary_fraction=float(fr[0]) if free_boundary and N == 2 else None))
    if log:
        log(f"depth fit ({N} slabs, {len(patterns)} patterns): {prop.n_runs} multislice runs, "
            f"{time.time() - t0:.0f} s; slab displacements (pm): "
            + "; ".join(f"({a:.1f}+-{sa:.1f}, {b:.1f}+-{sb:.1f})" for (a, b), (sa, sb) in zip(par, res.sigma)))
    return res


def fit_depth_pattern(red, model: fm.DetectorModel, p, n_slabs=3, material=None, regularization=0.02, max_nfev=15,
                      sigma_depth_pm=None,
                      sampling=None, log=None, progress=None, stop=None, fit_background=True, gradient_weight=0.0,
                      fit_absorption=False, absorption=None, absorption_range=(0.0, 0.25), fit_tilt=False,
                      tilt_range_mrad=0.5, single_only=False, max_nfev_single=None):
    """Ti displacement in ``n_slabs`` equally thick layers along the beam for ONE pattern (reduced pattern
    ``red``), with the thickness fixed at the single-displacement fit ``p`` (t, tilt x, tilt y, u, w[, f]); every
    layer has the same number of unit cells (round(t / N / c)), the thickness used is N times that.  The multislice is
    computed only for the incident directions this pattern needs (a window around its tilt).

    gradient_weight: lambda of the combined criterion (1 - lambda) chi2(I) + lambda chi2(dI/dtheta) (differential
    QCBED); fit_absorption: the absorption factor kappa = V'/V is fitted (start: ``absorption`` or the library's);
    fit_tilt: small tilt corrections (+-tilt_range_mrad) are fitted.  The first stage (all slabs equal: a single
    displacement, with the same absorption / tilt freedom) gives the reference; the result's significance() is the
    square root of the cost reduction.  info holds the model intensities of both stages (M_single, M) and the
    reduced chi2 of intensities and gradients."""
    p = np.asarray(p, float)
    t_nm, tx, ty, u0, w0 = p[:5]
    f = p[5] if len(p) > 5 else None
    names = model.names
    if material is None:
        material = names[1] if (f is not None and f > 0.5 and len(names) > 1) else names[0]
    lib = model.libs[material]
    meta = lib.meta
    mat = cr.Material(**meta["material"])
    kap0 = float(absorption if absorption is not None else meta.get("absorption", 0.0))
    eng = ms.Engine(mat, meta["zone"], meta["energy_eV"], sampling or meta.get("sampling", 0.08),
                    meta.get("slices_per_cell"), meta.get("debye_waller_B"), kap0, "cpu")
    step = float(lib.k[1] - lib.k[0])
    # directions relative to the crystal: pixel direction - tilt, i.e. a window centred on -tilt; on that window
    # the pixel at direction k sits at k (relative to the window centre); fitted tilt corrections shift it
    kx, ky = red.geo.kx, red.geo.ky
    need = red.geo.ap > 0.01                       # directions are only needed where the disc aperture is open
    R = float(np.max(np.hypot(kx[need], ky[need]))) + step + (tilt_range_mrad if fit_tilt else 0.0)
    k_axis = np.arange(-np.ceil(R / step) * step, np.ceil(R / step) * step + 1e-9, step)
    prop = SlabPropagator(eng, k_axis, model.hk, R, centre=(-tx, -ty))
    N = int(n_slabs)
    # all N layers equally thick: n_layer unit cells each (the total thickness is rounded to a multiple of N cells)
    n_layer = max(1, int(round(t_nm * 10 / eng.Lz / N)))
    n_total = N * n_layer
    lam = float(gradient_weight or 0.0)
    pairs = fm.gradient_pairs(red.geo, model.cal.det_shape)
    ya = fm._anscombe(red.y)
    t0 = time.time()
    n_extra = (1 if fit_absorption else 0) + (2 if fit_tilt else 0)

    def split(q, n):
        par = np.asarray(q[:2 * n]).reshape(n, 2)
        j = 2 * n
        kap = kap0
        if fit_absorption:
            kap = q[j] / 100.0            # fitted in percent (numerical steps)
            j += 1
        dt = (q[j], q[j + 1]) if fit_tilt else (0.0, 0.0)
        return par, kap, dt

    def model_of(q, n):
        par, kap, dt = split(q, n)
        eng.set_absorption(kap)
        segs = [(n_total // n, float(a), float(b)) for a, b in par]
        C = prop.curves(segs)
        # a tilt correction d moves the pixel directions relative to the crystal by -d
        I = ms.sample_curves(C, k_axis, red.geo.gi, kx - dt[0], ky - dt[1]) * red.geo.ap
        _, _, M = fm.linear_scale_combined(I, red.B, red.y, pairs, lam, fit_background)
        return M, par

    def residual(q, n):
        M, par = model_of(q, n)
        r = ya - fm._anscombe(M)
        if lam:
            rg = fm.gradient_residuals(red.y, M, *pairs)
            r = np.concatenate([np.sqrt(1 - lam) * r, np.sqrt(lam) * rg])
        reg = np.sqrt(regularization) * (par - par.mean(0)).ravel() if n > 1 else np.zeros(0)
        if sigma_depth_pm and n > 1:               # smoothness: neighbouring layers pulled towards equal values
            reg = np.concatenate([reg, np.diff(par, axis=0).ravel() / sigma_depth_pm * np.sqrt(len(r) / 100.0)])
        if progress:
            progress(min(0.99, prop.n_runs / (max_nfev * (2 * N + n_extra + 3) + 3)),
                     f"depth fit: {prop.n_runs} multislice runs, {time.time() - t0:.0f} s")
        if stop and stop():
            raise InterruptedError("stopped")
        return np.concatenate([r, reg])

    def bounds(n):
        lo, hi = [-60.0] * (2 * n), [60.0] * (2 * n)
        if fit_absorption:
            lo.append(100 * absorption_range[0])
            hi.append(100 * absorption_range[1])
        if fit_tilt:
            lo += [-tilt_range_mrad] * 2
            hi += [tilt_range_mrad] * 2
        return np.array(lo), np.array(hi)

    def extras():
        e = []
        if fit_absorption:
            e.append(float(np.clip(100 * kap0, 100 * absorption_range[0], 100 * absorption_range[1])))
        if fit_tilt:
            e += [0.0, 0.0]
        return e

    def parts(M):
        r = ya - fm._anscombe(M)
        rg = fm.gradient_residuals(red.y, M, *pairs)
        return float(r @ r) / max(len(r) - 2, 1), float(rg @ rg) / max(len(rg) - 2, 1)
    xs = np.array([1.0, 1.0] + ([1.0] if fit_absorption else []) + ([0.3, 0.3] if fit_tilt else []))
    q1 = np.concatenate([np.clip([u0, w0], -59, 59), extras()])
    lo1, hi1 = bounds(1)
    s1 = least_squares(lambda q: residual(q, 1), np.clip(q1, lo1 + 1e-9, hi1 - 1e-9), bounds=(lo1, hi1),
                       diff_step=np.full(len(q1), 0.02), x_scale=5.0 * xs, max_nfev=max_nfev_single or max_nfev,
                       method="trf")
    cost_single = float(2 * s1.cost)
    M1, _ = model_of(s1.x, 1)
    c1 = parts(M1)
    par1, kap1, dt1 = split(s1.x, 1)
    if single_only or N == 1:
        sol, Mn, q_n, cn = s1, M1, s1.x, c1
        N = 1
    else:
        q0 = np.concatenate([np.tile(s1.x[:2], N), s1.x[2:]])
        lo, hi = bounds(N)
        sol = least_squares(lambda q: residual(q, N), q0, bounds=(lo, hi), diff_step=np.full(len(q0), 0.02),
                            x_scale=5.0 * np.concatenate([np.ones(2 * N), xs[2:]]), max_nfev=max_nfev, method="trf")
        q_n = sol.x
        Mn, _ = model_of(q_n, N)
        cn = parts(Mn)
    J = sol.jac
    npar = len(q_n)
    nres = len(J)
    chi = 2 * sol.cost / max(nres - npar, 1)
    cov = np.linalg.pinv(J.T @ J) * max(1.0, chi)
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    dd = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    par, kap, dt = split(q_n, N)
    edges = np.arange(N + 1) * n_layer
    P = cr.polarization(mat, meta["zone"], par[:, 0], par[:, 1])
    j = 2 * N
    sig_kap = sig[j] / 100.0 if fit_absorption else None
    res = DepthResult(N, par, sig[:2 * N].reshape(N, 2), edges.tolist(), cov / np.outer(dd, dd), float(2 * sol.cost),
                      cost_single, len(red.y), P,
                      dict(thickness_nm=float(t_nm), tilt=(float(tx), float(ty)), material=material,
                           n_cells=n_total, cells_per_layer=n_layer, layer_thickness_nm=n_layer * eng.Lz / 10,
                           thickness_used_nm=n_total * eng.Lz / 10, multislice_runs=prop.n_runs, directions=len(prop.dirs),
                           seconds=time.time() - t0, single=(float(par1[0, 0]), float(par1[0, 1])),
                           gradient_weight=lam, absorption=float(kap), absorption_sigma=sig_kap,
                           absorption_single=float(kap1), tilt_correction=tuple(float(v) for v in dt),
                           tilt_correction_single=tuple(float(v) for v in dt1),
                           reduced_chi2_single=cost_single / max(nres - len(s1.x) - (2 * N - 2), 1),
                           reduced_chi2=chi, chi2_I_single=c1[0], chi2_grad_single=c1[1], chi2_I=cn[0],
                           chi2_grad=cn[1], M_single=M1.astype(np.float32), M=Mn.astype(np.float32)))
    if log:
        log(f"depth fit ({N} slabs, {material}, {t_nm:.1f} nm, lambda {lam:.2f}): {prop.n_runs} multislice runs, "
            f"{time.time() - t0:.0f} s; single ({par1[0, 0]:.1f}, {par1[0, 1]:.1f}) pm, kappa {kap1:.3f}; slabs "
            "(entrance first): " + "; ".join(f"({a:.1f}+-{sa:.1f}, {b:.1f}+-{sb:.1f})"
                                             for (a, b), (sa, sb) in zip(par, res.sigma))
            + f"; kappa {kap:.3f}; chi2(I) {c1[0]:.2f} -> {cn[0]:.2f}, chi2(dI) {c1[1]:.2f} -> {cn[1]:.2f}")
    return res
