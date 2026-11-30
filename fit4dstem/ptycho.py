# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Parametrized ptychographic refinement of the 3D sample model (after Diederichs et al., Nat. Commun. 15, 101
(2024)): the scattering potential of a supercell is built from atom positions, which are functions of a few
physical parameters per unit-cell column (Ti displacement (u, w) in each of N layers, a 2D strain tensor, tilt,
thickness), and the gradients of the misfit with respect to all of them are obtained exactly by back-propagating
the wave function through the multislice (adjoint method, the analogue of automatic differentiation).

Forward model for a probe focused on column (j, i) of a supercell.SampleModel:

* supercell of n_sc x n_sc columns around (j, i), periodic; box = n_sc reference cells, scaled by the normal strain
  of the central column; column centres on that grid; the atoms of every column at
  R = C + (1 + eps_column) r_ref + D_tag (u, w)_column,layer  (eps: 2D strain tensor, r_ref: reference position of
  the atom relative to the column centre, D_tag: displacement pattern of the sublattice for a Ti displacement);
* slice potentials from the atom positions directly in reciprocal space (Peng scattering factors with
  Debye-Waller damping, erf-integrated along the beam as in multislice.Engine), V = sum over (species, height)
  groups of F_group(q) * sum_atoms exp(-2 pi i q.R) (a matrix product of 1D phase factors);
* tilt: the incident probe gets a phase ramp exp(2 pi i k.r) (k = -tilt / lambda, the beam direction relative to
  the crystal) and the exit wave the opposite ramp; on the periodic grid this is carried out exactly by propagating
  the envelope psi exp(-2 pi i k.r) with the Fresnel propagator evaluated at q + k (no wrap-around
  discontinuity; the "tilted propagator" of the paper);
* thickness: an integer number of unit cells; the cells are distributed over the N layers by adding them in turn
  to layer 1, 2, ..., N, 1, ... (layer sizes differ by at most one cell);
* detector pixel (disc g, direction k) <- |Psi(k / lambda + g')|^2 (g' = (1 + eps_central)^-T g), bilinear;
  model M = s I + b B (scale and background optimal for the Anscombe misfit).

Gradients: loss = sum (A(y) - A(M))^2 (Anscombe) over the selected pixels.  The adjoint wave chi = dL/dpsi* is
propagated back through every slice (forward waves recomputed cell by cell from checkpoints); its overlap with the
forward wave gives the sensitivity of the loss to the potential of every slice, which is projected onto the atom
positions (one matrix product per group) and, by the chain rule, onto (u, w) of every column and layer and onto
the strain; the tilt gradient follows from the derivative of the Fresnel propagators.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from . import crystal as cr
from . import fitting as fm
from . import multislice as ms


def layer_sizes(n_cells, n_layers):
    """Cells per layer when the cells are added in turn to layer 1, 2, ..., N, 1, ..."""
    base, extra = divmod(int(n_cells), int(n_layers))
    return [base + (1 if L < extra else 0) for L in range(n_layers)]


def _anscombe(x):
    return 2.0 * np.sqrt(np.maximum(x, 0.0) + 0.375)


class PtychoSupercell:
    """Differentiable probe multislice through an atomistic supercell."""

    def __init__(self, materials, zone="[100]", energy_eV=60e3, n_sc=9, px_per_cell=(48, 50), slices_per_cell=6,
                 B=None, absorption=0.0, alpha_mrad=5.4):
        self.materials = tuple(materials)
        self.zone = zone
        self.E = float(energy_eV)
        self.lam = cr.wavelength_A(self.E)
        self.sigma = cr.interaction_sigma(self.E)
        self.n_sc = int(n_sc)
        self.px = tuple(int(v) for v in px_per_cell)
        self.ns = int(slices_per_cell)
        self.kappa = float(absorption)
        self.alpha = float(alpha_mrad)
        self.B = dict(ms.B_DEFAULT if B is None else B)
        ref = self.materials[0]
        self.Lref = np.array(cr.cell_lengths(ref, zone))          # (Lx, Ly, Lz) of the reference (BaTiO3) cell
        self.Lz = float(self.Lref[2])
        self.dz = self.Lz / self.ns
        self.R = cr.zone_axes(zone)[0]
        self._atoms()
        self._grid_cache = {}
        self.n_forward = 0
        self.n_backward = 0
        self.seconds = 0.0

    # ---------------------------------------------------------------- unit cell content
    def _atoms(self):
        """Reference atoms of each material relative to the column centre (fractions of the reference cell),
        species, height group and sublattice tag; displacement patterns D_tag (A per pm, lateral)."""
        self.cell_atoms = []
        heights = set()
        for m in self.materials:
            at = cr.zone_cell(m, self.zone, 0.0, 0.0)
            L = np.array(cr.cell_lengths(m, self.zone))
            frac = at.get_positions() / L
            rows = []
            for f, s, t in zip(frac, at.get_chemical_symbols(), at.get_tags()):
                z = round(float(f[2]) % 1.0, 4)
                heights.add(z)
                rows.append((s, z, int(t), (f[0] - 0.5) * self.Lref[0], (f[1] - 0.5) * self.Lref[1]))
            self.cell_atoms.append(rows)
        self.groups = sorted({(s, z) for rows in self.cell_atoms for (s, z, *_rest) in rows})
        self.D = []
        for m in self.materials:
            d1 = cr.cubic_displacements(m, cr.proj_to_cubic(self.zone, 1.0, 0.0))
            d2 = cr.cubic_displacements(m, cr.proj_to_cubic(self.zone, 0.0, 1.0))
            self.D.append(np.array([[(self.R @ a)[:2], (self.R @ b)[:2]] for a, b in zip(d1, d2)]).transpose(0, 2, 1))
            # D[m][tag] : 2x2 matrix, columns = displacement (A) for u = 1 pm and w = 1 pm

    # ---------------------------------------------------------------- grids (depend on the central strain)
    def grid(self, strain_c):
        """Grid, propagator ingredients and group form factors for a box scaled by the central normal strain."""
        key = (round(float(strain_c[0]), 6), round(float(strain_c[1]), 6))
        G = self._grid_cache.get(key)
        if G is not None:
            return G
        n = self.n_sc
        NX, NY = n * self.px[0], n * self.px[1]
        Lx = n * self.Lref[0] * (1 + strain_c[0])
        Ly = n * self.Lref[1] * (1 + strain_c[1])
        qx = np.fft.fftfreq(NX, Lx / NX)
        qy = np.fft.fftfreq(NY, Ly / NY)
        QX, QY = np.meshgrid(qx, qy, indexing="ij")
        q2 = QX ** 2 + QY ** 2
        kmax = min(np.abs(qx).max(), np.abs(qy).max()) * 2 / 3
        band = (np.sqrt(q2) <= kmax)
        edges = np.arange(self.ns + 1) * self.dz
        F = {}
        for (s, z) in self.groups:
            a, b = (np.array(v) for v in ms.PENG[s])
            beta = b / 4.0 + self.B.get(s, 0.0) / 4.0
            Fg = np.zeros((self.ns, NX, NY), np.complex64)
            for k in range(len(a)):
                sb = np.sqrt(beta[k])
                fz = np.zeros(self.ns)
                for mm in (-1, 0, 1):
                    zz = z * self.Lz + mm * self.Lz
                    fz += 0.5 * (erf(np.pi * (edges[1:] - zz) / sb) - erf(np.pi * (edges[:-1] - zz) / sb))
                Fg += (fz[:, None, None] * (a[k] * np.exp(-beta[k] * q2))[None]).astype(np.complex64)
            F[(s, z)] = Fg * np.complex64(ms.KAPPA_V * NX * NY / (Lx * Ly))
        G = dict(NX=NX, NY=NY, Lx=Lx, Ly=Ly, qx=qx, qy=qy, QX=QX, QY=QY, band=band, F=F)
        if len(self._grid_cache) > 6:
            self._grid_cache.pop(next(iter(self._grid_cache)))
        self._grid_cache[key] = G
        return G

    # ---------------------------------------------------------------- atoms of a supercell
    def atoms(self, sto, strain, uw, strain_c):
        """Atom list of one layer: sto (n, n) bool, strain (n, n, 3) [exx, eyy, exy], uw (n, n, 2) pm.
        Returns dict group -> (positions (m, 2), column index (m,), tag (m,), reference offsets (m, 2),
        material (m,)).  Block index [j, i] = [projection y, projection x]."""
        n = self.n_sc
        out = {g: [] for g in self.groups}
        sx, sy = (1 + strain_c[0]) * self.Lref[0], (1 + strain_c[1]) * self.Lref[1]
        for j in range(n):
            for i in range(n):
                m = int(bool(sto[j, i]))
                exx, eyy, exy = strain[j, i]
                E = np.array([[1 + exx, exy], [exy, 1 + eyy]])
                C = np.array([(i + 0.5) * sx, (j + 0.5) * sy])
                d = uw[j, i]
                for (s, z, t, rx, ry) in self.cell_atoms[m]:
                    r = np.array([rx, ry])
                    R = C + E @ r + self.D[m][t] @ d
                    out[(s, z)].append((R[0], R[1], j * n + i, t, rx, ry, m))
        res = {}
        for g, rows in out.items():
            if rows:
                a = np.array(rows, float)
                res[g] = (a[:, :2], a[:, 2].astype(int), a[:, 3].astype(int), a[:, 4:6], a[:, 6].astype(int))
        return res

    def _phases(self, G, pos):
        ex = np.exp(-2j * np.pi * np.outer(pos[:, 0], G["qx"])).astype(np.complex64)     # (m, NX)
        ey = np.exp(-2j * np.pi * np.outer(pos[:, 1], G["qy"])).astype(np.complex64)     # (m, NY)
        return ex, ey

    def layer(self, G, at):
        """Unbanded e = exp(i sigma v (1 + i kappa)) and transmission t = band(e) of one layer, (ns, NX, NY)."""
        X = np.zeros((self.ns, G["NX"], G["NY"]), np.complex64)
        for g, (pos, *_r) in at.items():
            ex, ey = self._phases(G, pos)
            S = ex.T @ ey                                      # (NX, NY) structure sum
            X += G["F"][g] * S[None]
        v = np.fft.ifft2(X, axes=(1, 2)).real
        e = np.exp(1j * self.sigma * v * (1 + 1j * self.kappa)).astype(np.complex64)
        t = np.fft.ifft2(np.fft.fft2(e, axes=(1, 2)) * G["band"][None], axes=(1, 2)).astype(np.complex64)
        return e, t

    # ---------------------------------------------------------------- propagation
    def _prop(self, G, k):
        QX, QY = G["QX"] + k[0], G["QY"] + k[1]
        return (np.exp(-1j * np.pi * self.lam * self.dz * (QX ** 2 + QY ** 2)) * G["band"]).astype(np.complex64)

    def probe(self, G, r0):
        A = np.sqrt(G["QX"] ** 2 + G["QY"] ** 2) <= self.alpha * 1e-3 / self.lam
        ph = np.exp(-2j * np.pi * (G["QX"] * r0[0] + G["QY"] * r0[1]))
        return (np.fft.ifft2(A * ph) * (G["NX"] * G["NY"])).astype(np.complex64)

    def forward(self, G, layers_t, sizes, k, r0, keep=True):
        """Exit spectrum Psi(q) (envelope frame = detector frame) and the checkpoints (wave at every cell start)."""
        sf = ms._fft()
        P = self._prop(G, k)
        psi = self.probe(G, r0)
        cps = []
        t0 = time.time()
        for L, n in enumerate(sizes):
            T = layers_t[L]
            for _ in range(n):
                if keep:
                    cps.append((L, psi))
                for s in range(self.ns):
                    psi = sf.ifft2(sf.fft2(psi * T[s], workers=-1) * P, workers=-1)
        Psi = sf.fft2(psi, workers=-1) / (G["NX"] * G["NY"])
        self.n_forward += 1
        self.seconds += time.time() - t0
        return Psi, cps, P

    def backward(self, G, layers_t, layers_e, cps, P, k, chi_Psi):
        """Adjoint propagation.  chi_Psi = dL/dPsi*.  Returns the potential sensitivity G_L,s(r) (real,
        (N, ns, NX, NY)) and dL/dk (2,)."""
        sf = ms._fft()
        N = len(layers_t)
        NXY = G["NX"] * G["NY"]
        chi = sf.ifft2(chi_Psi, workers=-1)                    # dL/dpsi_exit*
        sens = np.zeros((N, self.ns, G["NX"], G["NY"]), np.complex64)
        dP = [-2j * np.pi * self.lam * self.dz * (G["QX"] + k[0]) * P,
              -2j * np.pi * self.lam * self.dz * (G["QY"] + k[1]) * P]
        gk = np.zeros(2)
        Pc = np.conj(P)
        t0 = time.time()
        for (L, psi0) in reversed(cps):
            T = layers_t[L]
            psis, Phis = [psi0], []
            for s in range(self.ns):
                Phi = sf.fft2(psis[-1] * T[s], workers=-1)
                Phis.append(Phi)
                if s < self.ns - 1:
                    psis.append(sf.ifft2(Phi * P, workers=-1))
            for s in range(self.ns - 1, -1, -1):
                X = sf.fft2(chi, workers=-1)
                for c in range(2):
                    gk[c] += 2.0 * np.real(np.sum(np.conj(X) * dP[c] * Phis[s])) / NXY
                chi_phi = sf.ifft2(Pc * X, workers=-1)
                sens[L, s] += chi_phi * np.conj(psis[s])
                chi = np.conj(T[s]) * chi_phi
        Gs = np.zeros((N, self.ns, G["NX"], G["NY"]), np.float32)
        fac = 1j * self.sigma * (1 + 1j * self.kappa)
        for L in range(N):
            Bchi = np.fft.ifft2(np.fft.fft2(sens[L], axes=(1, 2)) * G["band"][None], axes=(1, 2))
            Gs[L] = 2.0 * np.real(np.conj(Bchi) * layers_e[L] * fac)
        self.n_backward += 1
        self.seconds += time.time() - t0
        return Gs, gk

    def atom_gradients(self, G, Gs_layer, at):
        """dL/dR (A^-1 units of the loss) of every atom of one layer from its potential sensitivity."""
        Gh = np.fft.fft2(Gs_layer, axes=(1, 2))                 # (ns, NX, NY)
        out = {}
        for g, (pos, *_r) in at.items():
            H = np.sum(np.conj(Gh) * G["F"][g], 0)              # (NX, NY)
            ex, ey = self._phases(G, pos)
            grads = []
            for Qc in (G["QX"], G["QY"]):
                Mx = H * (-2j * np.pi * Qc)
                Tm = Mx @ ey.T                                  # (NX, m)
                val = np.einsum("ax,xa->a", ex, Tm)
                grads.append(np.real(val) / (G["NX"] * G["NY"]))
            out[g] = np.stack(grads, 1)
        return out

    # ---------------------------------------------------------------- detector
    def render(self, Psi, G, red, model, strain_c):
        """Pixel intensities and the bilinear sampling (for the adjoint)."""
        exx, eyy, exy = strain_c
        E = np.array([[1 + exx, exy], [exy, 1 + eyy]])
        g = model.g[red.geo.gi] @ np.linalg.inv(E)               # g' = E^-T g (row vectors)
        qx = red.geo.kx * 1e-3 / self.lam + g[:, 0]
        qy = red.geo.ky * 1e-3 / self.lam + g[:, 1]
        fx = np.mod(qx * G["Lx"], G["NX"])
        fy = np.mod(qy * G["Ly"], G["NY"])
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - x0, fy - y0
        x1, y1 = (x0 + 1) % G["NX"], (y0 + 1) % G["NY"]
        w = [(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]
        idx = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        Iq = np.abs(Psi) ** 2
        I = sum(wi * Iq[ix, iy] for wi, (ix, iy) in zip(w, idx)) * red.geo.ap
        return I, (w, idx)

    @staticmethod
    def render_adjoint(dI, samp, red, shape, Psi):
        w, idx = samp
        W = np.zeros(shape)
        for wi, (ix, iy) in zip(w, idx):
            np.add.at(W, (ix, iy), wi * red.geo.ap * dI)
        return W * Psi                                           # dL/dPsi* = W Psi

    # ---------------------------------------------------------------- loss
    @staticmethod
    def scale_background(I, Bv, y, n_iter=3):
        """s, b minimizing the Anscombe misfit (Gauss-Newton from the linear least-squares start)."""
        s, b, _ = fm.linear_scale(I, Bv, y, True)
        Bv = np.zeros_like(I) if Bv is None else Bv
        for _ in range(n_iter):
            M = s * I + b * Bv
            r = _anscombe(y) - _anscombe(M)
            d = 1.0 / np.sqrt(np.maximum(M, 0) + 0.375)
            J = np.stack([d * I, d * Bv], 1)
            try:
                step = np.linalg.lstsq(J, r, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            s, b = max(s + step[0], 1e-12), max(b + step[1], 0.0)
        return s, b


@dataclass
class PtychoOptions:
    iterations: int = 5                 # L-BFGS iterations per probe position
    exclude_central: bool = False       # leave the (000) disc out of the loss
    local: int = 3                      # displacements refined for the local x local columns around the probe
    reg_uw: float = 1.0                 # neighbour-mean regularization of the displacements ...
    sigma_uw_pm: float = 10.0           # ... with this scale
    sigma_tilt_prior: float = 0.5       # mrad
    sigma_tilt_cells: float = 1.5       # tilt correlation width (cells)
    refine_thickness: bool = True       # +-1 unit cell per visit
    refine_strain: bool = True          # Gauss-Newton step on the central column's strain
    sigma_strain: float = 0.02          # prior width of the strain around its start value
    uw_bound: float = 60.0
    tilt_bound: float = 1.0


class PtychoRefiner:
    """Probe-position-wise refinement of a supercell.SampleModel with strain (array sm.strain (nj, ni, 3))."""

    def __init__(self, sim: PtychoSupercell, sm, exp, model, opt: PtychoOptions):
        self.sim, self.sm, self.exp, self.model, self.opt = sim, sm, exp, model, opt
        if not hasattr(sm, "strain") or sm.strain is None:
            sm.strain = initial_strain(sm, sim.materials)

    def _block(self, j, i):
        sm, n = self.sm, self.sim.n_sc
        jj, ii = sm.block(j, i, n)
        return jj, ii

    def evaluate(self, j, i, red, sel, tilt, uw_block, strain_block, n_cells, grad=True):
        """Loss (Anscombe, selected pixels), residual vector, and (if grad) gradients w.r.t. tilt (2,) and the
        layer displacements of all block columns (n, n, N, 2)."""
        sim, sm, model = self.sim, self.sm, self.model
        n = sim.n_sc
        h = n // 2
        jj, ii = self._block(j, i)
        sto = sm.sto[np.ix_(jj, ii)]
        sc = strain_block[h, h]
        G = sim.grid(sc)
        N = sm.n_layers
        ats, ts, es = [], [], []
        for L in range(N):
            at = sim.atoms(sto, strain_block, uw_block[:, :, L], sc)
            e, t = sim.layer(G, at)
            ats.append(at)
            ts.append(t)
            es.append(e)
        k = -np.asarray(tilt, float) * 1e-3 / sim.lam
        r0 = ((h + 0.5) * G["Lx"] / n, (h + 0.5) * G["Ly"] / n)
        sizes = layer_sizes(n_cells, N)
        Psi, cps, P = sim.forward(G, ts, sizes, k, r0, keep=grad)
        I, samp = sim.render(Psi, G, red, model, (sc[0], sc[1], sc[2]))
        Is, ys = I[sel], red.y[sel]
        Bs = red.B[sel] if red.B is not None else None
        s, b = sim.scale_background(Is, Bs, ys)
        M = s * Is + (b * Bs if Bs is not None else 0.0)
        r = _anscombe(ys) - _anscombe(M)
        loss = float(r @ r)
        if not grad:
            return loss, r, None, None
        dM = -2.0 * r / np.sqrt(np.maximum(M, 0) + 0.375)       # dL/dM
        dI = np.zeros(len(red.y))
        dI[sel] = dM * s
        chi_Psi = sim.render_adjoint(dI, samp, red, (G["NX"], G["NY"]), Psi)
        Gs, gk = sim.backward(G, ts, es, cps, P, k, chi_Psi)
        g_tilt = -gk * 1e-3 / sim.lam
        g_uw = np.zeros((n, n, N, 2))
        for L in range(N):
            ga = sim.atom_gradients(G, Gs[L], ats[L])
            for g, (pos, col, tag, _rr, mat) in ats[L].items():
                for a in range(len(col)):
                    jc, ic = divmod(col[a], n)
                    g_uw[jc, ic, L] += sim.D[mat[a]][tag[a]].T @ ga[g][a]
        return loss, r, g_tilt, g_uw

    def refine(self, j, i):
        sim, sm, opt, model = self.sim, self.sm, self.opt, self.model
        n = sim.n_sc
        h = n // 2
        N = sm.n_layers
        Y, X = sm.scan_position(j, i)
        red = self.exp.reduced(Y, X)
        sel = np.ones(len(red.y), bool)
        if opt.exclude_central:
            i0 = int(np.nonzero((model.hk == 0).all(1))[0][0])
            sel = red.geo.gi != i0
        npx = int(sel.sum())
        wreg = npx / 100.0
        jj, ii = self._block(j, i)
        uw_block = sm.uw[np.ix_(jj, ii)].copy()
        strain_block = sm.strain[np.ix_(jj, ii)].copy()
        tilt0 = sm.tilt[j, i].copy()
        n_cells = max(N, int(round(sm.t_nm[j, i] * 10 / sim.Lz)))
        t0 = time.time()
        loss0 = self.evaluate(j, i, red, sel, tilt0, uw_block, strain_block, n_cells, grad=False)[0]
        # thickness: +-1 unit cell (added to / removed from the layers in turn)
        if opt.refine_thickness:
            best = (loss0, n_cells)
            for dn in (-1, 1):
                L_ = self.evaluate(j, i, red, sel, tilt0, uw_block, strain_block, n_cells + dn, grad=False)[0]
                if L_ < best[0]:
                    best = (L_, n_cells + dn)
            if best[1] != n_cells:
                for dn in (2 * (best[1] - n_cells),):
                    L_ = self.evaluate(j, i, red, sel, tilt0, uw_block, strain_block, n_cells + dn, grad=False)[0]
                    if L_ < best[0]:
                        best = (L_, n_cells + dn)
            n_cells = best[1]
        # local displacements (local x local columns, all layers) and the central tilt by L-BFGS with adjoint
        # gradients; neighbour-mean regularization (means from the current model)
        lo, hi = h - opt.local // 2, h + opt.local // 2 + 1
        nbm = np.zeros((opt.local, opt.local, N, 2))
        for a, jb in enumerate(range(lo, hi)):
            for b_, ib in enumerate(range(lo, hi)):
                nb = [uw_block[jb + dj, ib + di] for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1))
                      if 0 <= jb + dj < n and 0 <= ib + di < n]
                nbm[a, b_] = np.mean(nb, 0)
        st_t, st_u = 0.1, 5.0                                   # variable scales: 0.1 mrad, 5 pm

        def unpack(x):
            tilt = tilt0 + x[:2] * st_t
            ub = uw_block.copy()
            ub[lo:hi, lo:hi] = (uw_block[lo:hi, lo:hi].ravel() + x[2:] * st_u).reshape(opt.local, opt.local, N, 2)
            return tilt, ub
        hist = []

        def fun(x):
            tilt, ub = unpack(x)
            loss, r, gt, gu = self.evaluate(j, i, red, sel, tilt, ub, strain_block, n_cells, grad=True)
            loc = ub[lo:hi, lo:hi]
            reg_u = wreg * opt.reg_uw * np.sum(((loc - nbm) / opt.sigma_uw_pm) ** 2)
            reg_t = wreg * np.sum(((tilt - tilt0) / opt.sigma_tilt_prior) ** 2)
            f = loss + reg_u + reg_t
            g_loc = gu[lo:hi, lo:hi] + wreg * opt.reg_uw * 2 * (loc - nbm) / opt.sigma_uw_pm ** 2
            g_t = gt + wreg * 2 * (tilt - tilt0) / opt.sigma_tilt_prior ** 2
            hist.append((f, loss))
            return f, np.r_[g_t * st_t, g_loc.ravel() * st_u]
        nvar = 2 + opt.local ** 2 * N * 2
        bounds = [(-opt.tilt_bound / st_t, opt.tilt_bound / st_t)] * 2
        cur = uw_block[lo:hi, lo:hi].ravel()
        bounds += [((-opt.uw_bound - c) / st_u, (opt.uw_bound - c) / st_u) for c in cur]
        res = minimize(fun, np.zeros(nvar), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=opt.iterations, maxfun=opt.iterations + 3))
        tilt, ub = unpack(res.x)
        loss1 = self.evaluate(j, i, red, sel, tilt, ub, strain_block, n_cells, grad=False)[0]
        # strain of the central column: one damped Gauss-Newton step with a finite-difference Jacobian
        strain_c = strain_block[h, h].copy()
        if opt.refine_strain:
            r_base = self.evaluate(j, i, red, sel, tilt, ub, strain_block, n_cells, grad=False)[1]
            J = []
            dstep = 2e-3
            for c in range(3):
                sb = strain_block.copy()
                sb[h, h, c] += dstep
                J.append((self.evaluate(j, i, red, sel, tilt, ub, sb, n_cells, grad=False)[1] - r_base) / dstep)
            J = np.array(J).T
            s0 = initial_strain_value(sm, j, i, sim.materials)
            A = J.T @ J + np.eye(3) * (wreg / opt.sigma_strain ** 2)
            rhs = -(J.T @ r_base) - (wreg / opt.sigma_strain ** 2) * (strain_c - s0)
            step = np.clip(np.linalg.solve(A, rhs), -0.01, 0.01)
            sb = strain_block.copy()
            sb[h, h] = strain_c + step
            L_s = self.evaluate(j, i, red, sel, tilt, ub, sb, n_cells, grad=False)[0]
            if L_s < loss1:
                strain_block, loss1 = sb, L_s
        # update the model
        dt = tilt - tilt0
        J_, I_ = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
        wgt = np.exp(-((J_ - j) ** 2 + (I_ - i) ** 2) / (2 * opt.sigma_tilt_cells ** 2))
        sm.tilt += wgt[..., None] * dt[None, None]
        for a, jb in enumerate(range(lo, hi)):
            for b_, ib in enumerate(range(lo, hi)):
                sm.uw[jj[jb], ii[ib]] = ub[jb, ib]
        sm.strain[j, i] = strain_block[h, h]
        sm.t_nm[j, i] = n_cells * sim.Lz / 10
        return dict(cell=(j, i), scan=(float(Y), float(X)), chi2_start=loss0 / npx, chi2=loss1 / npx,
                    n_cells=n_cells, layer_cells=layer_sizes(n_cells, N), tilt=tilt.copy(), dtilt=dt,
                    uw_local=ub[lo:hi, lo:hi].copy(), uw=ub[h, h].copy(), strain=strain_block[h, h].copy(),
                    evaluations=len(hist), seconds=time.time() - t0)


def initial_strain_value(sm, j, i, materials):
    """Start value of the strain of a column: lattice of its material relative to the reference (first)
    material (SrTiO3 columns are contracted along the growth direction)."""
    ref = materials[0]
    m = materials[int(bool(sm.sto[j, i]))]
    Lr = cr.cell_lengths(ref, "[100]")
    Lm = cr.cell_lengths(m, "[100]")
    return np.array([Lm[0] / Lr[0] - 1.0, Lm[1] / Lr[1] - 1.0, 0.0])


def initial_strain(sm, materials):
    S = np.zeros(sm.shape + (3,))
    for j in range(sm.shape[0]):
        for i in range(sm.shape[1]):
            S[j, i] = initial_strain_value(sm, j, i, materials)
    return S


def refine_region(refiner: PtychoRefiner, cells, log=None, progress=None, stop=None):
    out = []
    for k, (j, i) in enumerate(cells):
        r = refiner.refine(j, i)
        out.append(r)
        if log:
            log(f"column ({j}, {i}): chi2 {r['chi2_start']:.2f} -> {r['chi2']:.2f}, {r['n_cells']} cells "
                f"{r['layer_cells']}, tilt ({r['tilt'][0]:.2f}, {r['tilt'][1]:.2f}), strain "
                f"({r['strain'][0] * 100:.2f}, {r['strain'][1] * 100:.2f}, {r['strain'][2] * 100:.2f}) %, u/w "
                + " ".join(f"{a:.0f}/{b:.0f}" for a, b in r["uw"]) + f" ({r['evaluations']} gradients, "
                f"{r['seconds']:.0f} s)")
        if progress:
            progress((k + 1) / len(cells), f"column {k + 1}/{len(cells)}")
        if stop and stop():
            raise InterruptedError("stopped")
    return out
