import numpy as np

from fit4dstem import crystal as cr, multislice as ms, supercell as sc


def _sim(n_sc=3):
    mats = (cr.MATERIALS["BaTiO3"], cr.MATERIALS["SrTiO3"])
    return sc.SupercellSimulator(mats, "[100]", 60e3, 0.15, 2, None, 0.03, n_sc=n_sc, alpha_mrad=5.0)


def test_cell_potential_equals_engine():
    sim = _sim()
    for u, w in ((0.0, 0.0), (15.0, -8.0)):
        v = sim.cell_potential(False, u, w)
        ref = sim.eng._real_potentials(u, w)
        assert np.allclose(v, ref, atol=1e-6 * np.abs(ref).max())


def test_uniform_supercell_equals_plane_waves():
    sim = _sim(3)
    e = sim.eng
    n = 3
    uw = np.zeros((n, n, 2))
    uw[..., 0], uw[..., 1] = 12.0, -5.0
    sto = np.zeros((n, n), bool)
    T = sim.layer_transmission(uw, sto)
    tilt = (1.0, -2.0)
    Ip = sim.exit_intensity(10, tilt, [1, 2], [T, T])
    # plane waves at the supercell's incident directions inside the probe aperture
    c = np.array([-tilt[0], -tilt[1]]) * 1e-3 / sim.lam
    A = np.hypot(sim.QX - c[0], sim.QY - c[1]) <= sim.alpha * 1e-3 / sim.lam
    ii, jj = np.nonzero(A)
    dirs = np.c_[sim.QX[ii, jj], sim.QY[ii, jj]] * sim.lam * 1e3
    hk = [(0, 0), (1, 0), (0, 1), (-1, 1)]
    Ipw = e.run([(20, 12.0, -5.0)], dirs, hk)[0]
    Isc = np.array([[Ip[(a + h * n) % sim.NX, (b + k * n) % sim.NY] for h, k in hk] for a, b in zip(ii, jj)])
    # equal up to the band limit (plane waves: |g| <= kmax around each beam; supercell: |k + g| <= kmax), which
    # matters only at this coarse test sampling (0.08 A: < 1e-5)
    assert np.abs(Isc - Ipw).max() < 2e-3 and np.sqrt(np.mean((Isc - Ipw) ** 2)) < 1e-2 * np.sqrt(np.mean(Ipw ** 2))


def test_local_displacement_changes_pattern_and_model_geometry():
    sim = _sim(3)
    n = 3
    sto = np.zeros((n, n), bool)
    uw = np.zeros((n, n, 2))
    T0 = sim.layer_transmission(uw, sto)
    uw2 = uw.copy()
    uw2[1, 1] = (20.0, 0.0)                    # only the central column displaced
    T1 = sim.layer_transmission(uw2, sto)
    I0 = sim.exit_intensity(10, (0.0, 0.0), [0], [T0])
    I1 = sim.exit_intensity(10, (0.0, 0.0), [1], [T1])
    assert not np.allclose(I0, I1)
    # sample model geometry: column centres advance by a / step along the layers
    pm = np.full((20, 30, 6), np.nan)
    pm[5:15, 5:25] = [50.0, 1.0, -2.0, 10.0, 3.0, 0.1]
    m = sc.SampleModel.from_maps((20, 30), 0.3, 0.4, 2.0, (5, 15, 5, 25), pm, n_layers=4, margin_cells=2)
    y0, x0 = m.scan_position(0, 0)
    y1, x1 = m.scan_position(0, 1)
    assert np.isclose(np.hypot(y1 - y0, x1 - x0), 0.4 / 0.3)
    assert np.allclose(m.uw[..., 0], 10.0) and np.allclose(m.t_nm, 50.0) and not m.sto.any()
    assert len(m.cells_in((5, 15, 5, 25))) > 0
