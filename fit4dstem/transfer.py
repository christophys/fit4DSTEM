# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Layer transfer matrices: the Ti displacement of N equally thick layers from precomputed layers.

For a fixed layer thickness (n_layer unit cells) and incident direction k, a layer with Ti displacement (u, w) acts
linearly on the diffracted beams: psi_out = S_k(u, w) psi_in.  S is computed once per (u, w) by the multislice
(exact inside the layer; every beam of a basis is used as input once) and the exit wave of a stack is a product of
matrices,

    psi_exit = S_k(u_N, w_N) ... S_k(u_1, w_1) e_0 ,

i.e. a few matrix-vector products per direction instead of a multislice through the whole stack.  Displacements
between the grid points of a precomputed (u, w) grid are interpolated (bicubic Catmull-Rom of the complex matrix
elements; 10 pm grid steps: ~1-3 % rms intensity error for 20 nm BaTiO3 layers at 60 kV).

Limits (measured for 80 nm BaTiO3 [100], 60 kV, 4 layers, ``benchmark``):

* the beam basis is truncated between the layers: the exit wave of a thick crystal is concentrated on the atom
  columns (channelling) and has a broad spectrum, so 69 interface beams (|g| <= 1.2 1/A) give ~7 % rms intensity
  error and 137 beams (|g| <= 1.6 1/A) ~5 %;
* one layer matrix needs a multislice with every basis beam as input: ~8 min (69 beams) to ~16 min (137 beams) for
  420 directions on 2 CPU cores, i.e. hours for a (u, w) grid -- worthwhile on a GPU, at higher voltage / for
  lighter crystals (fewer beams), or when one grid serves many fits (same direction window and layer thickness).

The exact alternative is :func:`depth.fit_depth_pattern` (multislice of the whole stack with prefix caching).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from . import fitting as fm
from . import multislice as ms


class LayerTransfer:
    """Transfer matrices of one layer (n_layer cells) for the incident directions ``dirs`` (mrad, relative to the
    crystal) in a beam basis: all beams with |g| <= g_max_inv_A inside the band limit, plus the reflections hk."""

    def __init__(self, engine: ms.Engine, dirs, hk, n_layer, g_max_inv_A=1.2, chunk=16):
        self.eng = engine
        self.dirs = np.asarray(dirs, float)
        self.P = engine._propagators(self.dirs)
        self.n_layer = int(n_layer)
        self.chunk = int(chunk)
        e = engine
        gx = np.fft.fftfreq(e.nx) * e.nx
        gy = np.fft.fftfreq(e.ny) * e.ny
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        gabs = np.sqrt((GX / e.Lx) ** 2 + (GY / e.Ly) ** 2).ravel()
        hk = np.asarray(hk, int)
        self.hkflat = (hk[:, 0] % e.nx) * e.ny + (hk[:, 1] % e.ny)
        self.basis = np.union1d(np.nonzero((gabs <= g_max_inv_A) & e.aperture.ravel())[0], self.hkflat)
        self.i0 = int(np.nonzero(self.basis == 0)[0][0])
        self.i_hk = np.searchsorted(self.basis, self.hkflat)
        self.cache = {}
        self.grid = None
        self.seconds = 0.0

    @property
    def n_beams(self):
        return len(self.basis)

    def nbytes_per_matrix(self):
        return len(self.dirs) * self.n_beams ** 2 * 8

    # ---------------------------------------------------------------- one layer
    def matrix(self, u, w, progress=None, stop=None):
        """S[dir, out, in] of a layer with displacement (u, w) (multislice; cached)."""
        key = (round(float(u), 4), round(float(w), 4), round(float(self.eng.absorption), 7))
        S = self.cache.get(key)
        if S is not None:
            return S
        e, sf = self.eng, ms._fft()
        N2 = e.nx * e.ny
        nb, nd = self.n_beams, len(self.dirs)
        T = e.transmission(u, w)
        S = np.zeros((nd, nb, nb), np.complex64)
        t0 = time.time()
        for c0 in range(0, nd, self.chunk):
            c1 = min(nd, c0 + self.chunk)
            m = c1 - c0
            psi = np.zeros((m, nb, N2), np.complex64)
            psi[:, np.arange(nb), self.basis] = N2
            psi = sf.ifft2(psi.reshape(m, nb, e.nx, e.ny), axes=(2, 3), workers=-1)
            P = self.P[c0:c1, None]
            for _ in range(self.n_layer):
                for s in range(e.ns):
                    psi = sf.ifft2(sf.fft2(psi * T[s][None, None], axes=(2, 3), workers=-1) * P, axes=(2, 3),
                                   workers=-1)
            F = sf.fft2(psi, axes=(2, 3), workers=-1).reshape(m, nb, N2)[:, :, self.basis] / N2
            S[c0:c1] = np.transpose(F, (0, 2, 1))
            if progress:
                progress(c1 / nd, f"layer matrix ({u:.1f}, {w:.1f}) pm: {c1}/{nd} directions")
            if stop and stop():
                raise InterruptedError("stopped")
        self.seconds += time.time() - t0
        self.cache[key] = S
        return S

    # ---------------------------------------------------------------- grid + interpolation
    def precompute(self, u_grid, w_grid, progress=None, stop=None, log=None):
        """Layer matrices on the (u, w) grid (memory: len(u) * len(w) * nbytes_per_matrix())."""
        u_grid, w_grid = np.asarray(u_grid, float), np.asarray(w_grid, float)
        n = len(u_grid) * len(w_grid)
        t0 = time.time()
        G = np.zeros((len(u_grid), len(w_grid), len(self.dirs), self.n_beams, self.n_beams), np.complex64)
        k = 0
        for i, u in enumerate(u_grid):
            for j, w in enumerate(w_grid):
                G[i, j] = self.matrix(u, w, stop=stop)
                self.cache.pop((round(float(u), 4), round(float(w), 4), round(float(self.eng.absorption), 7)), None)
                k += 1
                if progress:
                    progress(k / n, f"layer matrices {k}/{n} ({(time.time() - t0) / k / 60:.1f} min each)")
        self.grid = (u_grid, w_grid, G)
        if log:
            log(f"layer transfer: {n} matrices of {self.n_beams} beams x {len(self.dirs)} directions, "
                f"{G.nbytes / 1e9:.2f} GB, {time.time() - t0:.0f} s")
        return G

    @staticmethod
    def _cr_weights(x, axis):
        """Indices and Catmull-Rom weights of the 4 grid points around x (clamped at the ends)."""
        n = len(axis)
        f = float(np.clip(np.interp(x, axis, np.arange(n)), 0, n - 1 - 1e-9))
        i = int(np.floor(f))
        t = f - i
        idx = np.clip([i - 1, i, i + 1, i + 2], 0, n - 1)
        wts = 0.5 * np.array([-t ** 3 + 2 * t ** 2 - t, 3 * t ** 3 - 5 * t ** 2 + 2, -3 * t ** 3 + 4 * t ** 2 + t,
                              t ** 3 - t ** 2])
        return idx, wts

    def interpolated(self, u, w):
        """Layer matrix at (u, w) from the precomputed grid (exact multislice if no grid)."""
        if self.grid is None:
            return self.matrix(u, w)
        ug, wg, G = self.grid
        iu, au = self._cr_weights(u, ug)
        iw, aw = self._cr_weights(w, wg)
        S = np.zeros(G.shape[2:], np.complex64)
        for a, i in zip(au, iu):
            for b, j in zip(aw, iw):
                if a * b:
                    S += np.complex64(a * b) * G[i, j]
        return S

    # ---------------------------------------------------------------- stacks
    def stack_amplitudes(self, layers):
        """Exit amplitudes [dir, beam] of a stack (layers: list of (u, w), entrance first)."""
        v = np.zeros((len(self.dirs), self.n_beams), np.complex64)
        v[:, self.i0] = 1.0
        for u, w in layers:
            S = self.interpolated(u, w)
            v = np.einsum("dij,dj->di", S, v)
        return v

    def stack_intensities(self, layers):
        """Intensities [n_hk, dir] of the reflections hk."""
        v = self.stack_amplitudes(layers)
        return (np.abs(v[:, self.i_hk]) ** 2).T


def benchmark(engine, dirs, hk, n_layer, layers, g_max_inv_A=1.2):
    """Relative rms intensity error of the transfer-matrix stack against the multislice of the whole stack, and
    the time per layer matrix."""
    lt = LayerTransfer(engine, dirs, hk, n_layer, g_max_inv_A)
    t0 = time.time()
    I = lt.stack_intensities(layers)
    t_mat = (time.time() - t0) / len({(round(u, 4), round(w, 4)) for u, w in layers})
    ref = engine.run([(lt.n_layer, u, w) for u, w in layers], lt.dirs, hk)[0].T      # [n_hk, dir]
    err = float(np.sqrt(np.mean((I - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
    return dict(beams=lt.n_beams, rel_rms_error=err, seconds_per_matrix=t_mat)


def fit_layers_transfer(red, model: fm.DetectorModel, p, transfer: LayerTransfer, k_axis, mask, n_layers,
                        gradient_weight=0.0, fit_tilt=False, tilt_range_mrad=0.5, regularization=0.02, max_nfev=30,
                        sigma_depth_pm=None,
                        fit_background=True, log=None):
    """Ti displacement of n_layers equally thick layers of a pattern with the layer transfer matrices of
    ``transfer`` (directions = the grid points k_axis x k_axis inside ``mask``, centred on -tilt; thickness =
    n_layers * transfer.n_layer cells; absorption = the engine's).  First one common displacement (all layers
    equal), then one per layer.  Returns a dict like DepthResult.info with params (N, 2)."""
    p = np.asarray(p, float)
    kx, ky = red.geo.kx, red.geo.ky
    lam = float(gradient_weight or 0.0)
    pairs = fm.gradient_pairs(red.geo, model.cal.det_shape)
    ya = fm._anscombe(red.y)
    nk = len(k_axis)
    N = int(n_layers)
    t0 = time.time()

    def model_of(q, n):
        par = np.asarray(q[:2 * n]).reshape(n, 2)
        dt = (q[2 * n], q[2 * n + 1]) if fit_tilt else (0.0, 0.0)
        layers = [tuple(par[0])] * N if n == 1 else [tuple(a) for a in par]
        I = transfer.stack_intensities(layers)
        C = np.zeros((I.shape[0], nk, nk), np.float32)
        C[:, mask] = I
        Ip = ms.sample_curves(C, k_axis, red.geo.gi, kx - dt[0], ky - dt[1]) * red.geo.ap
        _, _, M = fm.linear_scale_combined(Ip, red.B, red.y, pairs, lam, fit_background)
        return M, par

    def residual(q, n):
        M, par = model_of(q, n)
        r = ya - fm._anscombe(M)
        if lam:
            r = np.concatenate([np.sqrt(1 - lam) * r, np.sqrt(lam) * fm.gradient_residuals(red.y, M, *pairs)])
        if n > 1:
            nr = len(r)
            r = np.concatenate([r, np.sqrt(regularization) * (par - par.mean(0)).ravel()])
            if sigma_depth_pm:                     # smoothness: neighbouring layers pulled towards equal values
                r = np.concatenate([r, np.diff(par, axis=0).ravel() / sigma_depth_pm * np.sqrt(nr / 100.0)])
        return r

    def parts(M):
        r = ya - fm._anscombe(M)
        rg = fm.gradient_residuals(red.y, M, *pairs)
        return float(r @ r) / max(len(r) - 2, 1), float(rg @ rg) / max(len(rg) - 2, 1)
    ug, wg = (transfer.grid[0], transfer.grid[1]) if transfer.grid is not None else ((-60, 60), (-60, 60))
    ext = [0.0, 0.0] if fit_tilt else []
    lo1 = np.array([min(ug), min(wg)] + [-tilt_range_mrad] * len(ext))
    hi1 = np.array([max(ug), max(wg)] + [tilt_range_mrad] * len(ext))
    q1 = np.clip(np.r_[p[3:5], ext], lo1 + 1e-6, hi1 - 1e-6)
    s1 = least_squares(lambda q: residual(q, 1), q1, bounds=(lo1, hi1), diff_step=0.01, x_scale=5.0,
                       max_nfev=max_nfev)
    M1, _ = model_of(s1.x, 1)
    lo = np.r_[np.tile(lo1[:2], N), lo1[2:]]
    hi = np.r_[np.tile(hi1[:2], N), hi1[2:]]
    q0 = np.r_[np.tile(s1.x[:2], N), s1.x[2:]]
    sol = least_squares(lambda q: residual(q, N), q0, bounds=(lo, hi), diff_step=0.01, x_scale=5.0, max_nfev=max_nfev)
    Mn, par = model_of(sol.x, N)
    J = sol.jac
    cov = np.linalg.pinv(J.T @ J) * max(1.0, 2 * sol.cost / max(len(J) - len(sol.x), 1))
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    c1, cn = parts(M1), parts(Mn)
    out = dict(params=par, sigma=sig[:2 * N].reshape(N, 2), single=tuple(s1.x[:2]),
               tilt_correction=tuple(sol.x[2 * N:]) if fit_tilt else (0.0, 0.0), chi2_I_single=c1[0],
               chi2_grad_single=c1[1], chi2_I=cn[0], chi2_grad=cn[1], M_single=M1, M=Mn,
               cost_single=float(2 * s1.cost), cost=float(2 * sol.cost), seconds=time.time() - t0,
               cells_per_layer=transfer.n_layer, absorption=transfer.eng.absorption, gradient_weight=lam)
    if log:
        log(f"transfer-matrix layer fit ({N} layers, {transfer.n_beams} beams): single ({s1.x[0]:.1f}, "
            f"{s1.x[1]:.1f}) pm; layers " + "; ".join(f"({a:.1f}, {b:.1f})" for a, b in par)
            + f"; chi2(I) {c1[0]:.2f} -> {cn[0]:.2f}, chi2(dI) {c1[1]:.2f} -> {cn[1]:.2f}; {out['seconds']:.0f} s")
    return out


def window_for(red, model, tilt, step_mrad, margin_mrad=0.5):
    """Direction grid (k_axis, mask, dirs) of a pattern: the directions its open disc pixels need, centred on
    -tilt (as in depth.fit_depth_pattern)."""
    need = red.geo.ap > 0.01
    R = float(np.max(np.hypot(red.geo.kx[need], red.geo.ky[need]))) + step_mrad + margin_mrad
    k = np.arange(-np.ceil(R / step_mrad) * step_mrad, np.ceil(R / step_mrad) * step_mrad + 1e-9, step_mrad)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    mask = KX ** 2 + KY ** 2 <= (R + 1.5 * step_mrad) ** 2
    dirs = np.stack([KX[mask], KY[mask]], 1) + np.array([-tilt[0], -tilt[1]])[None]
    return k, mask, dirs
