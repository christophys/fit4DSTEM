# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""3D sample model on the unit-cell grid and probe propagation through supercells built from it.

The sample is a grid of unit-cell columns covering the scanned field of view (plus a margin).  Every column stores
its thickness, its crystal tilt, its A-site species (BaTiO3 / SrTiO3) and the Ti displacement (u, w) in N equally
thick layers along the beam.  For a probe focused on one column, a periodic supercell of n_sc x n_sc columns
centred on it is built on the fly: every column gets its own displacements in each of the N layers (the
potential of a column is the sum of its five rigid sublattices A, Ti, O_x, O_y, O_z, each shifted by its
displacement -- a phase factor in reciprocal space, so building a supercell costs little); thickness and tilt of
the central column apply to the whole supercell.  The convergent probe (semi-angle alpha, centred on -tilt relative
to the crystal) is propagated by the multislice; the exit intensities on the supercell's reciprocal grid are
interpolated to the detector pixels.

Refinement (:func:`refine_region`): unit cell by unit cell, a few least-squares iterations of tilt and the N
layer displacements of the central column against the experimental pattern interpolated bilinearly from the 4
nearest probe positions (thickness: the best of n_layer - 1, n_layer, n_layer + 1 cells per layer).  The
displacements are regularized towards the mean of the neighbouring columns (same layer); a tilt change of the
central column is passed on to the neighbours, weighted by exp(-d^2 / (2 sigma_tilt^2)).  Optionally the central
(undiffracted) disc is left out of chi2.

Notes:
* the periodic supercell samples incident directions on a grid of lambda / (n_sc a) (9 cells: 1.36 mrad at 60 kV,
  BaTiO3); the detector pixels are interpolated from that grid, which costs ~15-20 % rms intensity against a
  dense plane-wave calculation of a perfect crystal (16 cells: ~10 %) -- the price of the local structure;
* all columns share the lattice of the first material (BaTiO3); SrTiO3 columns differ by the A-site species.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.special import erf

from . import crystal as cr
from . import fitting as fm
from . import multislice as ms


# ---------------------------------------------------------------------------------------------- sample model
@dataclass
class SampleModel:
    """Unit-cell columns on a grid along (p, index i) and across (s, index j) the layers.

    Positions in scan pixels: X = cx + p cos(phi) - s sin(phi), Y = cy + p sin(phi) + s cos(phi) with p = p0 + i d,
    s = s0 + j d, d = a / step (cell size in scan pixels), (cx, cy) the scan centre, phi the layer angle (the
    convention of layers._coords).  Projection x is along the layers (p), projection y along the growth (s)."""
    scan_shape: tuple
    step_nm: float
    a_nm: float
    angle_deg: float
    p0: float
    s0: float
    t_nm: np.ndarray            # (nj, ni)
    tilt: np.ndarray            # (nj, ni, 2) mrad
    uw: np.ndarray              # (nj, ni, N, 2) pm, entrance layer first
    sto: np.ndarray             # (nj, ni) bool: SrTiO3 column
    info: dict = field(default_factory=dict)

    @property
    def d(self):
        return self.a_nm / self.step_nm

    @property
    def shape(self):
        return self.t_nm.shape

    @property
    def n_layers(self):
        return self.uw.shape[2]

    def scan_position(self, j, i):
        """(Y, X) scan pixel coordinates of the column (j, i)."""
        sy, sx = self.scan_shape
        a = np.radians(self.angle_deg)
        p = self.p0 + np.asarray(i) * self.d
        s = self.s0 + np.asarray(j) * self.d
        return (sy - 1) / 2 + p * np.sin(a) + s * np.cos(a), (sx - 1) / 2 + p * np.cos(a) - s * np.sin(a)

    def cells_in(self, roi):
        """Columns whose centres lie inside the scan region roi = (y0, y1, x0, x1)."""
        y0, y1, x0, x1 = roi
        J, I = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        Y, X = self.scan_position(J, I)
        ok = (Y >= y0) & (Y <= y1 - 1) & (X >= x0) & (X <= x1 - 1)
        return [(int(j), int(i)) for j, i in zip(J[ok], I[ok])]

    def block(self, j, i, n):
        """Indices (jj, ii) of the n x n columns centred on (j, i) (clamped at the model edge)."""
        h = n // 2
        jj = np.clip(np.arange(j - h, j - h + n), 0, self.shape[0] - 1)
        ii = np.clip(np.arange(i - h, i - h + n), 0, self.shape[1] - 1)
        return jj, ii

    @classmethod
    def from_maps(cls, scan_shape, step_nm, a_nm, angle_deg, roi, params_map, n_layers=4, margin_cells=5,
                  sto_threshold=0.5):
        """Model covering roi (+ margin) initialised from a per-probe-position parameter map params_map (sy, sx,
        6: t, tilt x, tilt y, u, w, f; NaN outside the fitted region): bilinear at the column centres, nearest
        valid value outside; all layers start with the single displacement."""
        from scipy.interpolate import griddata
        y0, y1, x0, x1 = roi
        sy, sx = scan_shape
        a = np.radians(angle_deg)
        Y, X = np.mgrid[y0:y1, x0:x1].astype(float)
        p = (X - (sx - 1) / 2) * np.cos(a) + (Y - (sy - 1) / 2) * np.sin(a)
        s = -(X - (sx - 1) / 2) * np.sin(a) + (Y - (sy - 1) / 2) * np.cos(a)
        d = a_nm / step_nm
        p0, s0 = p.min() - margin_cells * d, s.min() - margin_cells * d
        ni = int(np.ceil((p.max() - p0) / d + margin_cells)) + 1
        nj = int(np.ceil((s.max() - s0) / d + margin_cells)) + 1
        m = cls(scan_shape, step_nm, a_nm, angle_deg, p0, s0, np.zeros((nj, ni)), np.zeros((nj, ni, 2)),
                np.zeros((nj, ni, n_layers, 2)), np.zeros((nj, ni), bool))
        J, I = np.mgrid[0:nj, 0:ni]
        YC, XC = m.scan_position(J, I)
        sub = params_map[y0:y1, x0:x1]
        ok = np.isfinite(sub).all(-1)
        pts = np.c_[Y[ok], X[ok]]
        vals = []
        for k in range(sub.shape[-1]):
            v = griddata(pts, sub[..., k][ok], (YC, XC), method="linear")
            vn = griddata(pts, sub[..., k][ok], (YC, XC), method="nearest")
            vals.append(np.where(np.isfinite(v), v, vn))
        m.t_nm = vals[0]
        m.tilt = np.stack([vals[1], vals[2]], -1)
        m.uw[:] = np.stack([vals[3], vals[4]], -1)[:, :, None, :]
        m.sto = vals[5] > sto_threshold
        m.info.update(roi=roi, margin_cells=margin_cells)
        return m


# ---------------------------------------------------------------------------------------------- supercells
class SupercellSimulator:
    """Probe multislice through n_sc x n_sc columns of a SampleModel (one engine, unit-cell grid of the lattice
    material; slices and band limit as the libraries)."""

    def __init__(self, materials, zone, energy_eV, sampling=0.08, slices_per_cell=None, B=None, absorption=0.0,
                 n_sc=9, alpha_mrad=5.4):
        """materials: (BaTiO3, SrTiO3) Material objects; the first defines the lattice."""
        self.materials = materials
        self.zone = zone
        self.n_sc = int(n_sc)
        self.alpha = float(alpha_mrad)
        e = self.eng = ms.Engine(materials[0], zone, energy_eV, sampling, slices_per_cell, B, absorption, "cpu")
        self.lam = e.lam
        self.R = cr.zone_axes(zone)[0]
        self._group_potentials()
        n = self.n_sc
        self.NX, self.NY = n * e.nx, n * e.ny
        self.Lx, self.Ly = n * e.Lx, n * e.Ly
        qx = np.fft.fftfreq(self.NX, self.Lx / self.NX)
        qy = np.fft.fftfreq(self.NY, self.Ly / self.NY)
        self.QX, self.QY = np.meshgrid(qx, qy, indexing="ij")
        q2 = self.QX ** 2 + self.QY ** 2
        kmax = min(np.abs(qx).max(), np.abs(qy).max()) * 2 / 3
        self.band = np.sqrt(q2) <= kmax
        self.P = (np.exp(-1j * np.pi * self.lam * e.dz * q2) * self.band).astype(np.complex64)
        self.tcache = {}
        self.wcache = {}
        self.n_runs = 0
        self.seconds = 0.0

    # ---------------------------------------------------------------- potentials
    def _group_potentials(self):
        """Fourier coefficients of the slice potentials of the five sublattices (tags A, Ti, O_x, O_y, O_z) of
        each material without displacement: V[m][tag] (ns, nx, ny)."""
        e = self.eng
        edges = np.arange(e.ns + 1) * e.dz
        area = e.Lx * e.Ly
        self.V = []
        for mat in self.materials:
            at = cr.zone_cell(mat, self.zone, 0.0, 0.0)
            pos, sym, tags = at.get_positions(), at.get_chemical_symbols(), at.get_tags()
            V = np.zeros((5, e.ns, e.nx, e.ny), complex)
            for n_ in range(len(at)):
                el = sym[n_]
                a, b = (np.array(v) for v in ms.PENG[el])
                beta = b / 4.0 + e.B.get(el, 0.0) / 4.0
                x, y, z = pos[n_]
                phase = np.exp(-2j * np.pi * (e.gx * x + e.gy * y))
                for k in range(len(a)):
                    sb = np.sqrt(beta[k])
                    fz = np.zeros(e.ns)
                    for mm in (-1, 0, 1):
                        zz = z + mm * e.Lz
                        fz += 0.5 * (erf(np.pi * (edges[1:] - zz) / sb) - erf(np.pi * (edges[:-1] - zz) / sb))
                    V[tags[n_]] += fz[:, None, None] * (a[k] * np.exp(-beta[k] * e.g2) * phase)[None]
            self.V.append(V * ms.KAPPA_V * (e.nx * e.ny) / area)

    def _shifts(self, mat, u, w):
        """Lateral displacements (A, projection frame) of the five sublattices for a Ti displacement (u, w)."""
        d = cr.cubic_displacements(mat, cr.proj_to_cubic(self.zone, u, w))
        return np.array([(self.R @ dd)[:2] for dd in d])

    def cell_potential(self, sto, u, w):
        """Real slice potentials (ns, nx, ny) of one column."""
        e = self.eng
        m = int(bool(sto))
        sh = self._shifts(self.materials[m], u, w)
        V = np.zeros((e.ns, e.nx, e.ny), complex)
        for t in range(5):
            V += self.V[m][t] * np.exp(-2j * np.pi * (e.gx * sh[t, 0] + e.gy * sh[t, 1]))[None]
        return np.fft.ifft2(V, axes=(1, 2)).real

    def layer_transmission(self, uw_block, sto_block):
        """Transmission functions (ns, NX, NY) of one layer of the supercell: uw_block (n_sc, n_sc, 2) pm,
        sto_block (n_sc, n_sc) -- block index [j, i] = [projection y, projection x]."""
        key = (tuple(np.round(np.asarray(uw_block), 3).ravel()), tuple(np.asarray(sto_block).ravel()),
               round(self.eng.absorption, 7))
        T = self.tcache.get(key)
        if T is not None:
            return T
        e = self.eng
        n = self.n_sc
        v = np.zeros((e.ns, self.NX, self.NY))
        for j in range(n):
            for i in range(n):
                v[:, i * e.nx:(i + 1) * e.nx, j * e.ny:(j + 1) * e.ny] = self.cell_potential(
                    sto_block[j, i], *uw_block[j, i])
        t = np.exp(1j * e.sigma * v * (1 + 1j * e.absorption))
        t = np.fft.ifft2(np.fft.fft2(t, axes=(1, 2)) * self.band[None], axes=(1, 2)).astype(np.complex64)
        if len(self.tcache) > 48:
            self.tcache.pop(next(iter(self.tcache)))
        self.tcache[key] = t
        return t

    # ---------------------------------------------------------------- probe
    def exit_intensity(self, n_layer, tilt, layer_keys, transmissions, defocus_A=0.0):
        """|Psi_exit(q)|^2 on the supercell's reciprocal grid for a probe focused (defocus 0) on the centre of the
        central column at the entrance surface, through len(transmissions) layers of n_layer cells each.  The
        waves after each layer are cached (keys: tilt, n_layer, layer keys), so changing a deep layer re-uses the
        entrance part."""
        sf = ms._fft()
        e = self.eng
        base = (round(float(tilt[0]), 5), round(float(tilt[1]), 5), int(n_layer), round(float(defocus_A), 3))
        keys = [base + tuple(layer_keys[:j + 1]) for j in range(len(transmissions))]
        start, psi = 0, None
        for j in range(len(keys), 0, -1):
            if keys[j - 1] in self.wcache:
                start, psi = j, self.wcache[keys[j - 1]]
                break
        t0 = time.time()
        if psi is None:
            c = np.array([-tilt[0], -tilt[1]]) * 1e-3 / self.lam
            A = np.hypot(self.QX - c[0], self.QY - c[1]) <= self.alpha * 1e-3 / self.lam
            h = self.n_sc // 2
            r0 = ((h + 0.5) * e.Lx, (h + 0.5) * e.Ly)            # centre of the central column (Ti column)
            ph = -2 * np.pi * (self.QX * r0[0] + self.QY * r0[1]) - np.pi * self.lam * defocus_A * (
                self.QX ** 2 + self.QY ** 2)
            psi = sf.ifft2((A * np.exp(1j * ph)).astype(np.complex64)) * (self.NX * self.NY)
        for j in range(start, len(transmissions)):
            T = transmissions[j]
            for _ in range(n_layer):
                for s in range(e.ns):
                    psi = sf.ifft2(sf.fft2(psi * T[s], workers=-1) * self.P, workers=-1)
            self.wcache[keys[j]] = psi
            if len(self.wcache) > 64:
                self.wcache.pop(next(iter(self.wcache)))
        self.n_runs += 1
        self.seconds += time.time() - t0
        return np.abs(sf.fft2(psi, workers=-1) / (self.NX * self.NY)) ** 2

    def render(self, Ip, red, model: fm.DetectorModel, tilt):
        """Detector-pixel intensities of a reduced pattern: pixel (disc g, direction k) <- exit intensity at
        q = (k - tilt) / lambda + g (bilinear on the supercell grid)."""
        gx, gy = model.g[red.geo.gi].T
        fx = ((red.geo.kx - tilt[0]) * 1e-3 / self.lam + gx) * self.Lx
        fy = ((red.geo.ky - tilt[1]) * 1e-3 / self.lam + gy) * self.Ly
        Is = np.fft.fftshift(Ip)
        return map_coordinates(Is, [fx + self.NX // 2, fy + self.NY // 2], order=1, mode="constant") * red.geo.ap

    # ---------------------------------------------------------------- one column of a model
    def simulate(self, sm: SampleModel, j, i, red, model, tilt=None, uw_centre=None, n_layer=None):
        """Detector-pixel intensities for the probe on column (j, i) of the sample model (optionally with the
        central column's tilt / displacements / cells per layer replaced)."""
        jj, ii = sm.block(j, i, self.n_sc)
        uw = sm.uw[np.ix_(jj, ii)].copy()                     # (n, n, N, 2)
        sto = sm.sto[np.ix_(jj, ii)]
        h = self.n_sc // 2
        if uw_centre is not None:
            uw[h, h] = np.asarray(uw_centre).reshape(-1, 2)
        tilt = sm.tilt[j, i] if tilt is None else tilt
        if n_layer is None:
            n_layer = cells_per_layer(sm.t_nm[j, i], sm.n_layers, self.eng.Lz)
        Ts, keys = [], []
        for L in range(sm.n_layers):
            Ts.append(self.layer_transmission(uw[:, :, L], sto))
            keys.append(hash((tuple(np.round(uw[:, :, L], 3).ravel()), tuple(sto.ravel()))))
        Ip = self.exit_intensity(n_layer, tilt, keys, Ts)
        return self.render(Ip, red, model, tilt)


def cells_per_layer(t_nm, n_layers, Lz_A):
    return max(1, int(round(float(t_nm) * 10 / Lz_A / n_layers)))


# ---------------------------------------------------------------------------------------------- experiment
class ExperimentInterpolator:
    """Experimental pattern at an arbitrary scan position: bilinear interpolation of the 4 nearest probe positions
    (frames, descan centres and lattices), or (mode "nearest") the measured frame closest to it -- then the
    simulation places the probe at that frame's position (:meth:`offset`)."""

    def __init__(self, ds, cal, model, mode="interpolate"):
        self.ds, self.cal, self.model = ds, cal, model
        self.mode = mode
        self.cache = {}

    def nearest(self, Y, X):
        sy, sx = self.ds.scan_shape
        return int(np.clip(np.rint(Y), 0, sy - 1)), int(np.clip(np.rint(X), 0, sx - 1))

    def offset(self, Y, X):
        """Scan offset (dY, dX) px of the pattern used from the requested position (0 when interpolating)."""
        if self.mode != "nearest":
            return 0.0, 0.0
        yn, xn = self.nearest(Y, X)
        return float(yn - Y), float(xn - X)

    def _frame(self, y, x):
        k = (int(y), int(x))
        f = self.cache.get(k)
        if f is None:
            f = self.cache[k] = np.asarray(self.ds.frame(*k), np.float64)
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
        return f

    def reduced(self, Y, X):
        if self.mode == "nearest":
            yn, xn = self.nearest(Y, X)
            return fm.reduce_frame(self._frame(yn, xn), self.cal.centre_map[yn, xn], self.cal.G_map[yn, xn],
                                   self.model)
        sy, sx = self.ds.scan_shape
        Y = float(np.clip(Y, 0, sy - 1 - 1e-9))
        X = float(np.clip(X, 0, sx - 1 - 1e-9))
        y0, x0 = int(np.floor(Y)), int(np.floor(X))
        fy, fx = Y - y0, X - x0
        fr = 0.0
        c = np.zeros(2)
        G = np.zeros((2, 2))
        for (dy, dx), wgt in (((0, 0), (1 - fy) * (1 - fx)), ((0, 1), (1 - fy) * fx), ((1, 0), fy * (1 - fx)),
                              ((1, 1), fy * fx)):
            yy, xx = min(y0 + dy, sy - 1), min(x0 + dx, sx - 1)
            fr = fr + wgt * self._frame(yy, xx)
            c += wgt * self.cal.centre_map[yy, xx]
            G += wgt * self.cal.G_map[yy, xx]
        return fm.reduce_frame(fr, c, G, self.model)


# ---------------------------------------------------------------------------------------------- refinement
def depth_smoothness_residuals(uw, sigma_pm, scale=1.0):
    """Differences of the displacements of neighbouring layers / sigma * scale (least-squares residuals of the
    smoothness along the beam); empty for sigma <= 0 or one layer."""
    uw = np.asarray(uw, float)
    if not sigma_pm or sigma_pm <= 0 or uw.shape[-2] < 2:
        return np.zeros(0)
    return (np.diff(uw, axis=-2) / float(sigma_pm) * scale).ravel()


@dataclass
class RefineOptions:
    iterations: int = 3                 # least-squares iterations per column
    exclude_central: bool = False       # leave the undiffracted (000) disc out of chi2
    gradient_weight: float = 0.0        # lambda of the differential criterion
    reg_uw: float = 1.0                 # weight of the neighbour-mean term of the displacements ...
    sigma_uw_pm: float = 10.0           # ... with this scale
    sigma_tilt_prior: float = 0.5       # mrad, prior of the tilt around the model value
    sigma_tilt_cells: float = 1.5       # width of the tilt correlation passed on to the neighbours
    refine_thickness: bool = True       # try n_layer - 1, n_layer, n_layer + 1 cells per layer
    tilt_bound: float = 1.0             # mrad around the model value
    uw_bound: float = 60.0
    sigma_depth_pm: float = 10.0        # neighbouring layers pulled towards equal displacements (0 = off)
    reg_depth: float = 1.0


def _neighbour_mean(sm, j, i):
    js = [j - 1, j + 1, j, j]
    is_ = [i, i, i - 1, i + 1]
    v = [sm.uw[a, b] for a, b in zip(js, is_) if 0 <= a < sm.shape[0] and 0 <= b < sm.shape[1]]
    return np.mean(v, 0)                                          # (N, 2)


def refine_cell(sim: SupercellSimulator, sm: SampleModel, j, i, exp: ExperimentInterpolator,
                model: fm.DetectorModel, opt: RefineOptions):
    """A few least-squares iterations of tilt and the layer displacements of column (j, i); updates the model
    (displacements of the column, tilt spread to the neighbours, cells per layer).  Returns a dict of results."""
    Y, X = sm.scan_position(j, i)
    red = exp.reduced(Y, X)
    N = sm.n_layers
    sel = np.ones(len(red.y), bool)
    if opt.exclude_central:
        i0 = int(np.nonzero((model.hk == 0).all(1))[0][0])
        sel = red.geo.gi != i0
    a_, b_ = fm.gradient_pairs(red.geo, model.cal.det_shape)
    keep = sel[a_] & sel[b_]
    remap = -np.ones(len(sel), int)
    remap[sel] = np.arange(sel.sum())
    pairs = (remap[a_[keep]], remap[b_[keep]])                   # gradient pairs within the selected pixels
    ys = red.y[sel]
    Bs = red.B[sel] if red.B is not None else None
    lam = float(opt.gradient_weight or 0.0)
    ya = fm._anscombe(ys)
    nbm = _neighbour_mean(sm, j, i)
    tilt0 = sm.tilt[j, i].copy()
    t0 = time.time()

    def model_I(q, n_layer):
        return sim.simulate(sm, j, i, red, model, tilt=q[:2], uw_centre=q[2:], n_layer=n_layer)

    def scaled(q, n_layer):
        I = model_I(q, n_layer)[sel]
        return fm.linear_scale_combined(I, Bs, ys, pairs, lam, True)[2]

    def residual(q, n_layer):
        M = scaled(q, n_layer)
        r = ya - fm._anscombe(M)
        if lam:
            r = np.concatenate([np.sqrt(1 - lam) * r, np.sqrt(lam) * fm.gradient_residuals(ys, M, *pairs)])
        uw = np.asarray(q[2:]).reshape(N, 2)
        reg = np.sqrt(opt.reg_uw) * ((uw - nbm) / opt.sigma_uw_pm).ravel() * np.sqrt(len(r) / 100.0)
        tp = (np.asarray(q[:2]) - tilt0) / opt.sigma_tilt_prior * np.sqrt(len(r) / 100.0)
        dz = depth_smoothness_residuals(uw, opt.sigma_depth_pm, np.sqrt(opt.reg_depth * len(r) / 100.0))
        return np.concatenate([r, reg, tp, dz])

    q0 = np.r_[tilt0, sm.uw[j, i].ravel()]
    n0 = cells_per_layer(sm.t_nm[j, i], N, sim.eng.Lz)
    # thickness: best of n0-1, n0, n0+1 cells per layer at the current tilt / displacements
    cand = [n0 - 1, n0, n0 + 1] if opt.refine_thickness else [n0]
    costs = {n: float(np.sum(residual(q0, n) ** 2)) for n in cand if n > 0}
    n_best = min(costs, key=costs.get)
    lo = np.r_[tilt0 - opt.tilt_bound, np.full(2 * N, -opt.uw_bound)]
    hi = np.r_[tilt0 + opt.tilt_bound, np.full(2 * N, opt.uw_bound)]
    sol = least_squares(lambda q: residual(q, n_best), np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                        diff_step=np.r_[[0.02, 0.02], np.full(2 * N, 0.02)], x_scale=np.r_[[0.3, 0.3],
                                                                                            np.full(2 * N, 5.0)],
                        max_nfev=opt.iterations + 1, method="trf")
    q = sol.x
    M = scaled(q, n_best)
    r = ya - fm._anscombe(M)
    M0 = scaled(q0, n0)
    r0 = ya - fm._anscombe(M0)
    # update the model: displacements of the column, tilt spread to the neighbours, thickness
    dt = q[:2] - tilt0
    J, I = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
    wgt = np.exp(-((J - j) ** 2 + (I - i) ** 2) / (2 * opt.sigma_tilt_cells ** 2))
    sm.tilt += wgt[..., None] * dt[None, None]
    sm.uw[j, i] = q[2:].reshape(N, 2)
    sm.t_nm[j, i] = n_best * N * sim.eng.Lz / 10
    return dict(cell=(j, i), scan=(float(Y), float(X)), chi2=float(r @ r) / len(r), chi2_start=float(r0 @ r0) / len(r0),
                tilt=q[:2].copy(), dtilt=dt, uw=q[2:].reshape(N, 2).copy(), t_nm=float(sm.t_nm[j, i]),
                cells_per_layer=n_best, seconds=time.time() - t0, M=M.astype(np.float32), sel=sel)


def refine_region(sim, sm, cells, exp, model, opt: RefineOptions, sweeps=1, log=None, progress=None, stop=None):
    """refine_cell for every column in ``cells`` (in order), ``sweeps`` times.  Returns the list of results."""
    out = []
    n = len(cells) * sweeps
    k = 0
    for sw in range(sweeps):
        for (j, i) in cells:
            r = refine_cell(sim, sm, j, i, exp, model, opt)
            r["sweep"] = sw
            out.append(r)
            k += 1
            if log:
                log(f"column ({j}, {i}) sweep {sw}: chi2 {r['chi2_start']:.2f} -> {r['chi2']:.2f}, t {r['t_nm']:.1f} nm, "
                    f"tilt ({r['tilt'][0]:.2f}, {r['tilt'][1]:.2f}), u/w " +
                    " ".join(f"{a:.0f}/{b:.0f}" for a, b in r["uw"]) + f" ({r['seconds']:.0f} s)")
            if progress:
                progress(k / n, f"column {k}/{n}")
            if stop and stop():
                raise InterruptedError("stopped")
    return out
