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
    ts = [[sim.layer(G, sim.atoms(sm.sto, strain, uw_true[:, :, L], strain[1, 1]))[1]] for L in range(2)]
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
    ts = [[sim.layer(Gq, sim.atoms(np.zeros((3, 3), bool), np.zeros((3, 3, 3)), np.zeros((3, 3, 2)),
                                   (0, 0, 0)))[1]]]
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


def test_adjoint_gradients_with_intermixing():
    """Mixed columns (Sr fraction between 0 and 1): several A-site configurations alternate cell by cell; the
    gradients stay exact."""
    sim, R, red, model, sm = _setup()
    sm.x_sr = np.array([[0.0, 0.9, 0.0], [0.1, 0.5, 0.0], [1.0, 0.3, 0.0]])
    R.opt = pt.PtychoOptions(configurations=3)
    rng = np.random.default_rng(2)
    uw = rng.normal(0, 10, (3, 3, 2, 2))
    strain = np.zeros((3, 3, 3))
    sel = np.ones(len(red.y), bool)
    red.y = rng.poisson(200, len(red.y)).astype(float)
    tilt = np.array([0.5, -1.0])
    f0, _, gt, gu = R.evaluate(1, 1, red, sel, tilt, uw, strain, 7, grad=True)
    for (a, b, c, d) in [(1, 1, 0, 0), (0, 1, 1, 1)]:
        h = 0.5
        up, dn = uw.copy(), uw.copy()
        up[a, b, c, d] += h
        dn[a, b, c, d] -= h
        fd = (R.evaluate(1, 1, red, sel, tilt, up, strain, 7, grad=False)[0]
              - R.evaluate(1, 1, red, sel, tilt, dn, strain, 7, grad=False)[0]) / (2 * h)
        assert abs(gu[a, b, c, d] - fd) < 0.02 * max(abs(fd), 0.05 * np.abs(gu).max()), (gu[a, b, c, d], fd)
    spec = pt.a_site_species(sm.x_sr, sm.sto, np.arange(3), np.arange(3), 0, 1, 3)
    assert spec[2, 0] == "Sr" and spec[0, 0] == "Ba"


def test_intermixing_profile_width():
    sm = types.SimpleNamespace(sto=np.zeros((20, 3), bool))
    sm.sto[8:13] = True
    x = pt.intermixing_profile(sm, 1.0)[:, 0]
    assert x[10] > 0.99 and x[3] < 0.01
    assert 0.85 < x[8] < 0.95 and 0.05 < x[7] < 0.15          # 90 % / 10 % half a cell from the interface


def test_gpu_backend_code_path(monkeypatch):
    """The cupy code path with a numpy stand-in for cupy (checks the backend logic, not CUDA): same loss and
    gradients as the CPU backend."""
    import sys

    class _Arr(np.ndarray):
        def get(self):
            return np.asarray(self)
    fake = types.ModuleType("cupy")
    for name in dir(np):
        if not name.startswith("__"):
            setattr(fake, name, getattr(np, name))
    fake.asarray = lambda a, dtype=None: np.asarray(a, dtype=dtype).view(_Arr)
    fake.fft = np.fft
    fakex = types.ModuleType("cupyx")
    fakex.scatter_add = np.add.at
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setitem(sys.modules, "cupyx", fakex)
    out = []
    for backend in ("cpu", "gpu"):
        sim, R, red, model, sm = _setup()
        sim = pt.PtychoSupercell(sim.materials, "[100]", 60e3, n_sc=3, px_per_cell=(12, 12), slices_per_cell=2,
                                 absorption=0.05, alpha_mrad=5.0, backend=backend)
        R.sim = sim
        rng = np.random.default_rng(3)
        uw = rng.normal(0, 10, (3, 3, 2, 2))
        red.y = rng.poisson(100, len(red.y)).astype(float)
        out.append(R.evaluate(1, 1, red, np.ones(len(red.y), bool), np.array([0.3, -0.4]), uw, np.zeros((3, 3, 3)),
                              5, grad=True))
    assert np.isclose(out[0][0], out[1][0], rtol=1e-5)
    assert np.allclose(out[0][2], out[1][2], rtol=1e-3) and np.allclose(out[0][3], out[1][3], rtol=1e-3, atol=1e-6)


def _data(sim, red, model, sm, uw, tilt, n_cells=7, offset=(0.0, 0.0)):
    strain = np.zeros((3, 3, 3))
    G = sim.grid(strain[1, 1])
    ts = [[sim.layer(G, sim.atoms(sm.sto, strain, uw[:, :, L], strain[1, 1]))[1]] for L in range(sm.n_layers)]
    Psi, _, _ = sim.forward(G, ts, pt.layer_sizes(n_cells, sm.n_layers), -np.asarray(tilt) * 1e-3 / sim.lam,
                            (1.5 * sim.Lref[0] + offset[0], 1.5 * sim.Lref[1] + offset[1]))
    I, _ = sim.render(Psi, G, red, model, (0, 0, 0))
    return 1e4 * I + 5.0


def test_probe_offset_in_the_forward_model():
    sim, R, red, model, sm = _setup()
    rng = np.random.default_rng(2)
    uw = rng.normal(0, 15, (3, 3, 2, 2))
    red.y = _data(sim, red, model, sm, uw, (0.5, -1.0), offset=(0.6, -0.4))
    sel = np.ones(len(red.y), bool)
    st = np.zeros((3, 3, 3))
    l_off = R.evaluate(1, 1, red, sel, np.array([0.5, -1.0]), uw, st, 7, grad=False, offset=(0.6, -0.4))[0]
    l_0 = R.evaluate(1, 1, red, sel, np.array([0.5, -1.0]), uw, st, 7, grad=False)[0]
    assert l_off < 1e-6 * len(red.y) < l_0


def test_tilt_starts_find_the_mirror_solution():
    """Data with tilt x = +2 mrad; the model starts at the mirror image (tilt x = -2, u reversed).  The L-BFGS
    step is bounded (tilt_bound 1 mrad), so only the mirror start reaches the right solution."""
    sim, R, red, model, sm = _setup()
    rng = np.random.default_rng(3)
    uw_true = np.zeros((3, 3, 2, 2))
    uw_true[..., 0] = 12.0
    uw_true += rng.normal(0, 2, uw_true.shape)
    tilt_true = np.array([2.0, -1.0])
    sm.sto = np.zeros((3, 3), bool)
    red.y = _data(sim, red, model, sm, uw_true, tilt_true)
    red.B = None

    def model_state():
        m = types.SimpleNamespace(**vars(sm))
        m.shape = (3, 3)
        m.uw = uw_true * np.array([-1.0, 1.0])
        m.tilt = np.tile(tilt_true * np.array([-1.0, 1.0]), (3, 3, 1))
        m.strain = np.zeros((3, 3, 3))
        m.t_nm = np.full((3, 3), 7 * sim.Lz / 10)
        m.x_sr = np.zeros((3, 3))
        m.angle_deg, m.d = 0.0, 1.0
        m.scan_position = lambda j, i: (float(j), float(i))
        return m
    out = {}
    for mode in ("none", "mirror_x"):
        R.sm = model_state()
        R.exp = types.SimpleNamespace(reduced=lambda Y, X: red, offset=lambda Y, X: (0.0, 0.0))
        R.opt = pt.PtychoOptions(iterations=8, refine_thickness=False, refine_strain=False, tilt_starts=mode,
                                 sigma_tilt_cells=0.3)
        out[mode] = R.refine(1, 1)
    assert out["mirror_x"]["tilt_start"] == "mirror_x" and abs(out["mirror_x"]["tilt"][0] - 2.0) < 0.3
    # the mirror image (-tilt x, -u) reproduces the data almost as well: only the better start finds the truth
    assert out["none"]["tilt"][0] < 0 and out["mirror_x"]["chi2"] < out["none"]["chi2"]
