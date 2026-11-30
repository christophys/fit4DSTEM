"""Adjoint (back-propagation) gradients of the parametrized supercell model against finite differences."""
import types

import numpy as np

from fit4dstem import crystal as cr, ptycho as pt


def _setup():
    mats = (cr.MATERIALS["BaTiO3"], cr.MATERIALS["SrTiO3"])
    sim = pt.PtychoSupercell(mats, "[100]", 60e3, n_sc=3, px_per_cell=(12, 12), slices_per_cell=2,
                             absorption=0.05, alpha_mrad=5.0)
    L = sim.Lref
    hk = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1]])
    model = types.SimpleNamespace(hk=hk, g=hk / np.array([L[0], L[1]]))
    k = np.linspace(-4, 4, 7)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    m = KX ** 2 + KY ** 2 <= 16
    gi = np.repeat(np.arange(len(hk)), m.sum())
    geo = types.SimpleNamespace(gi=gi, kx=np.tile(KX[m], len(hk)), ky=np.tile(KY[m], len(hk)), ap=np.ones(len(gi)))
    red = types.SimpleNamespace(geo=geo, y=np.zeros(len(gi)), B=np.ones(len(gi)))
    sm = types.SimpleNamespace(sto=np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], bool), n_layers=2,
                               block=lambda j, i, n: (np.arange(3), np.arange(3)))
    R = pt.PtychoRefiner.__new__(pt.PtychoRefiner)
    R.sim, R.sm, R.model = sim, sm, model
    return sim, R, red, model, sm


def test_layer_sizes():
    assert pt.layer_sizes(10, 4) == [3, 3, 2, 2]
    assert pt.layer_sizes(11, 4) == [3, 3, 3, 2] and sum(pt.layer_sizes(201, 4)) == 201


def test_adjoint_gradients():
    sim, R, red, model, sm = _setup()
    rng = np.random.default_rng(0)
    uw_true = rng.normal(0, 10, (3, 3, 2, 2))
    strain = np.zeros((3, 3, 3))
    strain[0, 1] = (-0.002, -0.03, 0.0)                 # SrTiO3 column contracted along the growth direction
    tilt_true = np.array([1.0, -2.0])
    G = sim.grid(strain[1, 1])
    ts = [sim.layer(G, sim.atoms(sm.sto, strain, uw_true[:, :, L], strain[1, 1]))[1] for L in range(2)]
    Psi, _, _ = sim.forward(G, ts, pt.layer_sizes(7, 2), -tilt_true * 1e-3 / sim.lam,
                            (1.5 * sim.Lref[0], 1.5 * sim.Lref[1]))
    I, _ = sim.render(Psi, G, red, model, (0, 0, 0))
    red.y = 1e4 * I + 5.0
    sel = np.ones(len(red.y), bool)
    uw0 = uw_true + rng.normal(0, 4, uw_true.shape)
    t0 = tilt_true + np.array([0.3, -0.2])
    f0, _, gt, gu = R.evaluate(1, 1, red, sel, t0, uw0, strain, 7, grad=True)
    for (a, b, c, d) in [(1, 1, 0, 0), (1, 1, 1, 1), (2, 1, 1, 0), (0, 1, 0, 1)]:
        h = 0.5
        up, dn = uw0.copy(), uw0.copy()
        up[a, b, c, d] += h
        dn[a, b, c, d] -= h
        fd = (R.evaluate(1, 1, red, sel, t0, up, strain, 7, grad=False)[0]
              - R.evaluate(1, 1, red, sel, t0, dn, strain, 7, grad=False)[0]) / (2 * h)
        assert abs(gu[a, b, c, d] - fd) < 0.02 * max(abs(fd), 0.05 * np.abs(gu).max()), (a, b, c, d, gu[a, b, c, d], fd)
    for c in range(2):
        h = 0.05
        tp, tm = t0.copy(), t0.copy()
        tp[c] += h
        tm[c] -= h
        fd = (R.evaluate(1, 1, red, sel, tp, uw0, strain, 7, grad=False)[0]
              - R.evaluate(1, 1, red, sel, tm, uw0, strain, 7, grad=False)[0]) / (2 * h)
        assert abs(gt[c] - fd) < 0.01 * abs(fd) + 1e-3, (c, gt[c], fd)


def test_strained_atoms_and_tilted_probe_is_ramp():
    sim, R, red, model, sm = _setup()
    strain = np.zeros((3, 3, 3))
    strain[..., 1] = -0.03
    at = sim.atoms(np.zeros((3, 3), bool), strain, np.zeros((3, 3, 2)), strain[1, 1])
    G = sim.grid(strain[1, 1])
    assert np.isclose(G["Ly"], 3 * sim.Lref[1] * 0.97)
    # tilted propagator on the envelope == phase ramp in, opposite ramp out (for a commensurate tilt); the band
    # limit acts on q (envelope) vs. q + k (ramped wave): a fine grid makes the tilt small against the band
    sim = pt.PtychoSupercell((cr.MATERIALS["BaTiO3"], cr.MATERIALS["SrTiO3"]), "[100]", 60e3, n_sc=3,
                             px_per_cell=(40, 40), slices_per_cell=2, absorption=0.05, alpha_mrad=5.0)
    Gq = sim.grid((0.0, 0.0, 0.0))
    k = np.array([1.0 / Gq["Lx"], -1.0 / Gq["Ly"]])            # on the reciprocal grid: ramp is periodic
    ts = [sim.layer(Gq, sim.atoms(np.zeros((3, 3), bool), np.zeros((3, 3, 3)), np.zeros((3, 3, 2)),
                                  (0, 0, 0)))[1]]
    r0 = (1.5 * sim.Lref[0], 1.5 * sim.Lref[1])
    Psi_env, _, _ = sim.forward(Gq, ts, [4], k, r0)
    X, Yr = np.meshgrid(np.arange(Gq["NX"]) * Gq["Lx"] / Gq["NX"], np.arange(Gq["NY"]) * Gq["Ly"] / Gq["NY"],
                        indexing="ij")
    ramp = np.exp(2j * np.pi * (k[0] * X + k[1] * Yr))
    p0 = sim.probe
    sim.probe = lambda G_, r: p0(G_, r) * ramp
    Psi_r, _, _ = sim.forward(Gq, ts, [4], np.zeros(2), r0)
    sim.probe = p0
    Psi_r = np.fft.fft2(np.fft.ifft2(Psi_r) * np.conj(ramp))
    # equal up to the band limit (applied to q of the envelope vs. to q + k of the ramped wave)
    assert np.allclose(np.abs(Psi_env), np.abs(Psi_r), atol=1e-2 * np.abs(Psi_env).max())
