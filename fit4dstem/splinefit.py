# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Coarse 3D cubic B-spline parametrization of the Ti displacements (and a 2D one of the specimen tilt).

The fitted parameters of the reconstruction live on a grid of control points that is coarser than the unit
cells: the Ti displacement (u, w) of every column and depth slab is a tensor-product cubic B-spline in
(line j, column i, slab L) -- the free-form-deformation model of image registration (Rueckert et al. 1999) --
and the tilt is a 2D cubic B-spline with its own, coarser spacing.  With spacings of a few unit cells the model
can still represent the polar vortices of BaTiO3/SrTiO3 superlattices (Hevelke et al., Nat. Commun. 2026:
period ~6.5-7 nm along the layers, vortex size ~3.5 nm, 12 u.c. BaTiO3 layers) with far fewer parameters,
which stabilizes the fit; the unit-cell values are refined afterwards.

Priors (as least-squares penalties, weights relative to the number of detector pixels like the other priors):

* smoothness along the beam: neighbouring slabs of a column pulled towards equal displacements (as before);
* optional roughness of the control points (second differences, P-spline);
* tilt: variations on length scales below ``tilt_length_nm`` (default: the vortex period) are penalized -- the
  high-pass part t - G*t of the tilt field (G: Gaussian low-pass with sigma = L / 4, sampled at the tilt
  control points) -- so that tilt cannot mimic the Ti displacement pattern of a vortex.
"""
from dataclasses import dataclass

import numpy as np

from . import ptycho as pt


def bspline3(t):
    """Uniform cubic B-spline kernel (support |t| < 2)."""
    a = np.abs(t)
    out = np.where(a < 1, 2 / 3 - a ** 2 + a ** 3 / 2, 0.0)
    return np.where((a >= 1) & (a < 2), (2 - a) ** 3 / 6, out)


def basis(n, h):
    """(n, K) matrix of uniform cubic B-splines with spacing h (in grid units) on the points 0 ... n-1; control
    point k sits at (k - 1) h, so that the points are covered by full support (K = ceil((n-1)/h) + 3)."""
    h = float(max(h, 1.0))
    K = int(np.ceil((n - 1) / h)) + 3
    x = np.arange(n)[:, None]
    c = (np.arange(K)[None, :] - 1) * h
    return bspline3((x - c) / h), c[0]


def depth_matrix(N, M):
    """(N, M): slab values from M control values along the beam (natural cubic spline interpolation; identity for
    M = N; linear for M = 2; constant for M = 1)."""
    if M >= N:
        return np.eye(N)
    if M == 1:
        return np.ones((N, 1))
    zs = (np.arange(N) + 0.5) / N
    zc = np.linspace(0.5 / N, 1 - 0.5 / N, M)
    if M == 2:
        return np.stack([np.interp(zs, zc, e) for e in np.eye(2)], 1)
    from scipy.interpolate import CubicSpline
    return np.stack([CubicSpline(zc, e, bc_type="natural")(zs) for e in np.eye(M)], 1)


def gauss_matrix(P, sigma):
    """(P, P) row-normalized Gaussian smoothing matrix (sigma in sample units)."""
    if sigma <= 0:
        return np.eye(P)
    x = np.arange(P)
    G = np.exp(-0.5 * ((x[:, None] - x[None, :]) / sigma) ** 2)
    return G / G.sum(1, keepdims=True)


@dataclass
class SplineOptions:
    spacing_cells: tuple = (3.0, 4.0)     # control-point spacing (growth direction j, along the layers i) in u.c.
    depth_knots: int = 0                  # control values along the beam (0: one per slab)
    tilt_length_nm: float = 7.0           # tilt variations below this length are penalized (vortex period)
    tilt_sigma_mrad: float = 0.2          # ... with this tolerance (rms of the high-pass part)
    tilt_spacing_frac: float = 0.25       # tilt control-point spacing = this x tilt_length_nm
    roughness_pm: float = 0.0             # optional second-difference prior of the displacement control points
    iterations: int = 6                   # L-BFGS iterations per tile visit
    sample_density: float = 3.0           # patterns per displacement control point, drawn at random per visit
    #                                       (at most one per unit cell); 0: every sample_stride-th line / column
    sample_stride: int = 2
    seed: int = 0                         # random selection: different for every epoch and tile
    tile_knots: int = 2                   # tile = tile_knots x tile_knots displacement control cells
    refine_tilt: bool = True


class SplineModel:
    """Ti displacements uw[j, i, L, 2] = sum Bj[j, a] Bi[i, b] Dz[L, c] C[a, b, c, :] and
    tilt[j, i, 2] = sum Tj[j, a] Ti[i, b] T[a, b, :] on the column grid of a SampleModel."""

    def __init__(self, shape, n_layers, a_nm, opt: SplineOptions):
        J, I = shape
        self.shape, self.N, self.opt = (J, I), n_layers, opt
        hy, hx = opt.spacing_cells
        self.Bj, self.cj = basis(J, hy)
        self.Bi, self.ci = basis(I, hx)
        self.h = (max(float(hy), 1.0), max(float(hx), 1.0))
        M = opt.depth_knots or n_layers
        self.Dz = depth_matrix(n_layers, M)
        ht = max(1.0, opt.tilt_length_nm * opt.tilt_spacing_frac / a_nm)
        self.ht = ht
        self.Tj, _ = basis(J, ht)
        self.Ti, _ = basis(I, ht)
        self.C = np.zeros((self.Bj.shape[1], self.Bi.shape[1], self.Dz.shape[1], 2))
        self.T = np.zeros((self.Tj.shape[1], self.Ti.shape[1], 2))
        # tilt high-pass operator on the tilt control grid: Gaussian low-pass with sigma = L / 4 (transfer 0.29
        # at the wavelength L, 0.74 at 2 L, 0.99 at 5 L), in units of the tilt spacing
        sg = opt.tilt_length_nm / a_nm / 4.0 / ht
        self.Gtj = gauss_matrix(self.T.shape[0], sg)
        self.Gti = gauss_matrix(self.T.shape[1], sg)

    # ------------------------------------------------------------------ fields
    def uw(self, jj=None, ii=None):
        Bj = self.Bj if jj is None else self.Bj[np.asarray(jj)]
        Bi = self.Bi if ii is None else self.Bi[np.asarray(ii)]
        return np.einsum("ja,ib,lc,abcd->jild", Bj, Bi, self.Dz, self.C, optimize=True)

    def tilt(self, jj=None, ii=None):
        Tj = self.Tj if jj is None else self.Tj[np.asarray(jj)]
        Ti = self.Ti if ii is None else self.Ti[np.asarray(ii)]
        return np.einsum("ja,ib,abd->jid", Tj, Ti, self.T, optimize=True)

    def grad_C(self, jj, ii, g):
        """d/dC of sum(g * uw[jj, ii]) (g: (len jj, len ii, N, 2))."""
        return np.einsum("ja,ib,lc,jild->abcd", self.Bj[np.asarray(jj)], self.Bi[np.asarray(ii)], self.Dz, g,
                         optimize=True)

    def grad_T(self, jj, ii, g):
        return np.einsum("ja,ib,jid->abd", self.Tj[np.asarray(jj)], self.Ti[np.asarray(ii)], g, optimize=True)

    def fit(self, uw=None, tilt=None):
        """Least-squares control values from fields on the full grid (separable pseudo-inverses)."""
        if uw is not None:
            self.C = np.einsum("aj,bi,cl,jild->abcd", np.linalg.pinv(self.Bj), np.linalg.pinv(self.Bi),
                               np.linalg.pinv(self.Dz), uw, optimize=True)
        if tilt is not None:
            self.T = np.einsum("aj,bi,jid->abd", np.linalg.pinv(self.Tj), np.linalg.pinv(self.Ti), tilt,
                               optimize=True)

    # ------------------------------------------------------------------ priors
    def tilt_penalty(self, T, weight):
        """weight * sum |T - G T|^2 / sigma^2 over the tilt control grid, and its gradient."""
        if weight <= 0 or self.opt.tilt_sigma_mrad <= 0:
            return 0.0, np.zeros_like(T)
        Ht = T - np.einsum("ab,bcd,ec->aed", self.Gtj, T, self.Gti)
        c = weight / self.opt.tilt_sigma_mrad ** 2
        g = Ht - np.einsum("ba,bcd,ce->aed", self.Gtj, Ht, self.Gti)       # H^T Ht
        return float(c * np.sum(Ht ** 2)), 2 * c * g

    def roughness(self, C, weight):
        """weight * sum of squared second differences of the control points (lateral) / roughness^2."""
        if weight <= 0 or self.opt.roughness_pm <= 0:
            return 0.0, np.zeros_like(C)
        f, g = 0.0, np.zeros_like(C)
        c = weight / self.opt.roughness_pm ** 2
        for ax in (0, 1):
            n = C.shape[ax]
            if n < 3:
                continue
            D = np.diff(np.eye(n), 2, axis=0)                     # (n-2, n)
            Cm = np.moveaxis(C, ax, 0)
            R = np.tensordot(D, Cm, axes=(1, 0))
            f += c * np.sum(R ** 2)
            g += np.moveaxis(2 * c * np.tensordot(D.T, R, axes=(1, 0)), 0, ax)
        return f, g

    # ------------------------------------------------------------------ tiles
    def tiles(self, cells):
        """Tiles of tile_knots x tile_knots control cells: {(tj, ti): dict(cells, C_idx, T_idx)}.  Every
        displacement / tilt control point belongs to exactly one tile (the one containing its position, clipped
        into the grid)."""
        J, I = self.shape
        tk = max(1, int(self.opt.tile_knots))
        sy, sx = tk * self.h[0], tk * self.h[1]
        out = {}
        for (j, i) in cells:
            out.setdefault((int(j // sy), int(i // sx)), dict(cells=[], C_idx=[], T_idx=[]))["cells"].append((j, i))
        for a in range(self.C.shape[0]):
            for b in range(self.C.shape[1]):
                y = np.clip((a - 1) * self.h[0], 0, J - 1)
                x = np.clip((b - 1) * self.h[1], 0, I - 1)
                k = (int(y // sy), int(x // sx))
                if k in out:
                    out[k]["C_idx"].append((a, b))
        for a in range(self.T.shape[0]):
            for b in range(self.T.shape[1]):
                y = np.clip((a - 1) * self.ht, 0, J - 1)
                x = np.clip((b - 1) * self.ht, 0, I - 1)
                k = (int(y // sy), int(x // sx))
                if k in out:
                    out[k]["T_idx"].append((a, b))
        return out

    # ------------------------------------------------------------------ storage
    def save(self, path):
        np.savez(path, C=self.C, T=self.T)

    def load(self, path):
        with np.load(path) as d:
            self.C, self.T = np.array(d["C"]), np.array(d["T"])


def sample_columns(sp: SplineModel, cells, seed=0):
    """Columns (probe positions) a tile visit fits: with sample_density > 0 a random subset whose density is
    sample_density x the density of displacement control points (1 / (h_j h_i) per cell), at most every cell --
    a new draw for every seed (epoch, tile), so that successive epochs see different patterns (stochastic
    subsampling against local minima, and faster); otherwise every sample_stride-th line and column."""
    o = sp.opt
    cells = [tuple(c) for c in cells]
    if not cells:
        return []
    if o.sample_density and o.sample_density > 0:
        n = int(round(len(cells) * min(1.0, o.sample_density / (sp.h[0] * sp.h[1]))))
        n = max(1, min(len(cells), n))
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        idx = np.sort(rng.choice(len(cells), n, replace=False))
        return [cells[k] for k in idx]
    st = max(1, int(o.sample_stride))
    return [c for c in cells if c[0] % st == 0 and c[1] % st == 0] or cells[:1]


def refine_tile(ref, sp: SplineModel, tile, log=None, write=True):
    """Fit the control points of one tile (displacements of its C_idx, tilt of its T_idx; all others fixed) to the
    sampled columns of the tile with L-BFGS and adjoint gradients.  Thickness and strain: from ref.sm.
    Returns dict(C_idx, C, T_idx, T, chi2_start, chi2, columns, evaluations, seconds)."""
    import time
    from scipy.optimize import minimize
    t0 = time.time()
    sm, sim, opt_p = ref.sm, ref.sim, ref.opt
    o = sp.opt
    n = sim.n_sc
    cols = sample_columns(sp, tile["cells"], o.seed)
    Ci = np.array(tile["C_idx"], int).reshape(-1, 2)
    Ti_ = np.array(tile["T_idx"], int).reshape(-1, 2) if o.refine_tilt else np.zeros((0, 2), int)
    data = []
    for (j, i) in cols:
        Y, X = sm.scan_position(j, i)
        red = ref.exp.reduced(Y, X)
        sel = ref._select(red) if hasattr(ref, "_select") else np.ones(len(red.y), bool)
        jj, ii = sm.block(j, i, n)
        nc = max(sm.n_layers, int(round(sm.t_nm[j, i] * 10 / sim.Lz)))
        data.append((j, i, red, sel, jj, ii, nc, ref.probe_offset(j, i)))
    npx = np.mean([d[3].sum() for d in data])
    wreg = npx / 100.0
    C0, T0 = sp.C.copy(), sp.T.copy()
    nC, nT = len(Ci) * sp.C.shape[2] * 2, len(Ti_) * 2
    st_u, st_t = 5.0, 0.1
    hist = []

    def unpack(x):
        C, T = C0.copy(), T0.copy()
        if nC:
            C[Ci[:, 0], Ci[:, 1]] += (x[:nC] * st_u).reshape(len(Ci), sp.C.shape[2], 2)
        if nT:
            T[Ti_[:, 0], Ti_[:, 1]] += (x[nC:] * st_t).reshape(len(Ti_), 2)
        return C, T

    def fun(x):
        C, T = unpack(x)
        sp.C, sp.T = C, T
        f, gC, gT = 0.0, np.zeros_like(C), np.zeros_like(T)
        loss_sum = 0.0
        for (j, i, red, sel, jj, ii, nc, off) in data:
            ub = sp.uw(jj, ii)
            tl = sp.tilt([j], [i])[0, 0]
            loss, r, gt, gu = ref.evaluate(j, i, red, sel, tl, ub, sm.strain[np.ix_(jj, ii)], nc, grad=True,
                                           offset=off)
            f += loss
            loss_sum += loss / max(sel.sum(), 1)
            gC += sp.grad_C(jj, ii, gu)
            gT += sp.grad_T([j], [i], gt[None, None, :])
            # smoothness along the beam of this column
            fd, gd = pt.depth_smoothness(ub[n // 2, n // 2], opt_p.sigma_depth_pm, wreg * opt_p.reg_depth)
            g_full = np.zeros_like(ub)
            g_full[n // 2, n // 2] = gd
            f += fd
            gC += sp.grad_C(jj, ii, g_full)
        fr, gr = sp.roughness(C, wreg * len(data))
        ft, gtp = sp.tilt_penalty(T, wreg * len(data))
        f += fr + ft
        gC += gr
        gT += gtp
        hist.append(loss_sum / len(data))
        g = np.concatenate([gC[Ci[:, 0], Ci[:, 1]].ravel() * st_u, gT[Ti_[:, 0], Ti_[:, 1]].ravel() * st_t])
        return f, g

    x0 = np.zeros(nC + nT)
    if len(x0) == 0:
        return None
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=o.iterations, maxfun=o.iterations + 4))
    C, T = unpack(res.x)
    fun(res.x)                                     # final misfit
    if write:
        sp.C, sp.T = C, T
    else:
        sp.C, sp.T = C0, T0
    out = dict(C_idx=Ci.tolist(), C=C[Ci[:, 0], Ci[:, 1]].tolist(), T_idx=Ti_.tolist(),
               T=T[Ti_[:, 0], Ti_[:, 1]].tolist() if len(Ti_) else [], chi2_start=hist[0], chi2=hist[-1],
               columns=len(cols), evaluations=len(hist), seconds=time.time() - t0)
    if log:
        log(f"spline tile: {len(cols)} columns, {len(Ci)} + {len(Ti_)} control points, chi2 {hist[0]:.3f} -> "
            f"{hist[-1]:.3f} ({len(hist)} evaluations, {out['seconds']:.0f} s)")
    return out


def apply(sp: SplineModel, rec):
    """Replay a tile record onto the spline model."""
    Ci = np.array(rec["C_idx"], int).reshape(-1, 2)
    if len(Ci):
        sp.C[Ci[:, 0], Ci[:, 1]] = np.array(rec["C"], float).reshape(len(Ci), sp.C.shape[2], 2)
    Ti_ = np.array(rec.get("T_idx", []), int).reshape(-1, 2)
    if len(Ti_):
        sp.T[Ti_[:, 0], Ti_[:, 1]] = np.array(rec["T"], float).reshape(len(Ti_), 2)


def to_model(sp: SplineModel, sm):
    """Write the spline fields into the SampleModel (uw for every column and slab, tilt for every column)."""
    sm.uw = sp.uw()
    sm.tilt = sp.tilt()
    return sm
