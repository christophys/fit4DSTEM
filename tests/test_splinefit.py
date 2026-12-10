"""Coarse cubic B-spline parametrization of Ti displacements and tilt."""
import numpy as np

from fit4dstem import splinefit as sf


def _sp(J=30, I=40, N=3, **kw):
    return sf.SplineModel((J, I), N, 0.4, sf.SplineOptions(**kw))


def test_basis_partition_of_unity_and_vortex_representation():
    B, _ = sf.basis(50, 4.0)
    assert np.allclose(B.sum(1), 1.0)
    # a vortex-like field: period 7 nm along the layers (17.5 cells), one vortex across a 12-cell layer
    sp = _sp(J=24, I=70, spacing_cells=(3.0, 4.0))
    j, i = np.mgrid[0:24, 0:70]
    k = 2 * np.pi * i / 17.5
    u = 20 * np.sin(np.pi * j / 12) * np.cos(k)
    w = 20 * np.cos(np.pi * j / 12) * np.sin(k)
    uw = np.repeat(np.stack([u, w], -1)[:, :, None, :], 3, axis=2)
    sp.fit(uw=uw)
    err = sp.uw() - uw
    assert np.sqrt(np.mean(err[3:-3, 3:-3] ** 2)) < 1.5        # pm, interior
    sp4 = _sp(J=24, I=70, spacing_cells=(6.0, 8.0))               # too coarse: the vortex is lost
    sp4.fit(uw=uw)
    assert np.sqrt(np.mean((sp4.uw() - uw)[3:-3, 3:-3] ** 2)) > 4 * np.sqrt(np.mean(err[3:-3, 3:-3] ** 2))


def test_adjoint_gradients():
    rng = np.random.default_rng(0)
    sp = _sp(depth_knots=2, roughness_pm=5.0)
    sp.C = rng.normal(0, 5, sp.C.shape)
    sp.T = rng.normal(0, 1, sp.T.shape)
    jj, ii = [3, 4, 5], [10, 11, 12, 13]
    g = rng.normal(size=(3, 4, 3, 2))
    gC = sp.grad_C(jj, ii, g)
    d = rng.normal(size=sp.C.shape)
    f = lambda C: np.sum(g * np.einsum("ja,ib,lc,abcd->jild", sp.Bj[jj], sp.Bi[ii], sp.Dz, C))
    assert np.isclose(np.sum(gC * d), (f(sp.C + 1e-3 * d) - f(sp.C - 1e-3 * d)) / 2e-3)
    for fn, X in ((lambda T: sp.tilt_penalty(T, 3.0), sp.T), (lambda C: sp.roughness(C, 3.0), sp.C)):
        F, G = fn(X)
        d = rng.normal(size=X.shape)
        num = (fn(X + 1e-4 * d)[0] - fn(X - 1e-4 * d)[0]) / 2e-4
        assert np.isclose(np.sum(G * d), num, rtol=1e-5), (np.sum(G * d), num)


def test_tilt_penalty_acts_below_the_length_scale():
    sp = _sp(J=120, I=120, tilt_length_nm=7.0)
    j, i = np.mgrid[0:120, 0:120]
    for lam_nm, expect_small in ((40.0, True), (4.5, False)):
        t = np.stack([np.sin(2 * np.pi * i * 0.4 / lam_nm), np.zeros_like(i, float)], -1)
        sp.fit(tilt=t)
        f, _ = sp.tilt_penalty(sp.T, 1.0)
        n = sp.T.size
        rel = f * sp.opt.tilt_sigma_mrad ** 2 / max(np.sum(sp.T ** 2), 1e-9)
        assert (rel < 0.05) if expect_small else (rel > 0.2), (lam_nm, rel, n)


def test_tiles_cover_control_points_once():
    sp = _sp(J=30, I=40)
    cells = [(j, i) for j in range(30) for i in range(40)]
    T = sp.tiles(cells)
    ci = [tuple(c) for t in T.values() for c in t["C_idx"]]
    assert len(ci) == len(set(ci)) == sp.C.shape[0] * sp.C.shape[1]
    ti = [tuple(c) for t in T.values() for c in t["T_idx"]]
    assert len(ti) == len(set(ti)) == sp.T.shape[0] * sp.T.shape[1]
    assert sum(len(t["cells"]) for t in T.values()) == 1200


def test_refine_tile_reduces_misfit():
    """Synthetic data from a smooth displacement field on a 6 x 6 column grid; one tile visit from zero
    displacements lowers the misfit of the sampled columns."""
    import types
    from fit4dstem import ptycho as pt
    from test_ptycho import _setup
    sim, R, red0, model, _ = _setup()
    J = I = 6
    N = 2

    def block(j, i, n):
        h = n // 2
        return (np.clip(np.arange(j - h, j - h + n), 0, J - 1), np.clip(np.arange(i - h, i - h + n), 0, I - 1))
    sm = types.SimpleNamespace(sto=np.zeros((J, I), bool), n_layers=N, shape=(J, I), block=block,
                               strain=np.zeros((J, I, 3)), t_nm=np.full((J, I), 7 * sim.Lz / 10),
                               x_sr=np.zeros((J, I)), angle_deg=0.0, d=1.0, tilt=np.zeros((J, I, 2)),
                               uw=np.zeros((J, I, N, 2)), scan_position=lambda j, i: (float(j), float(i)))
    sp_true = sf.SplineModel((J, I), N, 0.4, sf.SplineOptions(spacing_cells=(3.0, 3.0)))
    rng = np.random.default_rng(5)
    sp_true.C = rng.normal(0, 10, sp_true.C.shape)
    uw_t = sp_true.uw()
    tilt_t = np.array([0.8, -0.5])

    def reduced(Y, X):
        j, i = int(Y), int(X)
        jj, ii = block(j, i, 3)
        r = types.SimpleNamespace(geo=red0.geo, B=None)
        st = np.zeros((3, 3, 3))
        G = sim.grid(st[1, 1])
        ts = [[sim.layer(G, sim.atoms(sm.sto[np.ix_(jj, ii)], st, uw_t[np.ix_(jj, ii)][:, :, L], st[1, 1]))[1]]
              for L in range(N)]
        Psi, _, _ = sim.forward(G, ts, pt.layer_sizes(7, N), -tilt_t * 1e-3 / sim.lam,
                                (1.5 * sim.Lref[0], 1.5 * sim.Lref[1]))
        r.y = 1e4 * sim.render(Psi, G, r, model, (0, 0, 0))[0] + 5.0
        return r
    R.sm = sm
    R.exp = types.SimpleNamespace(reduced=reduced)
    R.opt = pt.PtychoOptions(exclude_central=False)
    R.probe_offset = lambda j, i: None
    sp = sf.SplineModel((J, I), N, 0.4, sf.SplineOptions(spacing_cells=(3.0, 3.0), iterations=8, tile_knots=8,
                                                         tilt_length_nm=2.0))
    tiles = sp.tiles([(j, i) for j in range(J) for i in range(I)])
    assert len(tiles) == 1
    out = sf.refine_tile(R, sp, next(iter(tiles.values())))
    print(out["chi2_start"], out["chi2"], out["evaluations"], out["columns"])
    assert out["chi2"] < 0.5 * out["chi2_start"], out
    sf.to_model(sp, sm)
    assert sm.uw.shape == (J, I, N, 2) and sm.tilt.shape == (J, I, 2)


def test_random_pattern_selection():
    sp = _sp(J=40, I=40, spacing_cells=(3.0, 4.0), sample_density=3.0)
    cells = [(j, i) for j in range(24) for i in range(24)]
    a, b = sf.sample_columns(sp, cells, seed=1), sf.sample_columns(sp, cells, seed=2)
    assert len(a) == len(b) == round(576 * 3 / 12) and len(set(a)) == len(a) and set(a) != set(b)
    assert sf.sample_columns(sp, cells, seed=1) == a                       # reproducible (restarts)
    fine = _sp(J=40, I=40, spacing_cells=(1.0, 1.0), sample_density=3.0)
    assert len(sf.sample_columns(fine, cells, seed=1)) == 576               # never denser than the unit cells
