"""Differential QCBED criterion (lateral gradients) and the absorption factor."""
import numpy as np
import pytest

from fit4dstem import fitting as fm, multislice as ms, crystal as cr, depth as dp


def _toy_geometry(n=12, det=(20, 20)):
    yy, xx = np.mgrid[:det[0], :det[1]]
    inside = (yy - 10) ** 2 + (xx - 10) ** 2 <= 5 ** 2
    pix = np.nonzero(inside.ravel())[0]
    gi = np.zeros(len(pix), int)
    geo = fm.Geometry(pix, gi, xx.ravel()[pix].astype(float), yy.ravel()[pix].astype(float),
                      np.ones(len(pix), np.float32))
    return geo, det


def test_gradient_pairs_and_residuals():
    geo, det = _toy_geometry()
    a, b = fm.gradient_pairs(geo, det)
    assert len(a) == len(b) > 0
    nx = det[1]
    d = geo.pix[a] - geo.pix[b]
    assert set(np.unique(d)) == {2, 2 * nx}                 # +-1 along x, +-1 along y
    ramp = 3.0 * geo.kx + 100.0                              # slope 3 per pixel along x
    g = 0.5 * (ramp[a] - ramp[b])
    along_x = d == 2
    assert np.allclose(g[along_x], 3.0) and np.allclose(g[~along_x], 0.0)
    assert np.allclose(fm.gradient_residuals(ramp, ramp, a, b), 0.0)
    assert fm.gradient_pairs(geo, det)[0] is a                # cached


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_linear_scale_combined(lam):
    geo, det = _toy_geometry()
    rng = np.random.default_rng(0)
    I = 1 + np.sin(geo.kx / 2.0) ** 2 + 0.3 * rng.random(len(geo.pix))
    B = 1.0 + 0.05 * geo.ky                                     # smooth background with a gradient
    y = 400.0 * I + 30.0 * B
    s, b, M = fm.linear_scale_combined(I, B, y, fm.gradient_pairs(geo, det), lam)
    assert s == pytest.approx(400.0, rel=1e-3) and b == pytest.approx(30.0, rel=2e-2)
    assert np.allclose(M, y, rtol=1e-3)


def test_absorption_engine():
    eng = ms.Engine(cr.MATERIALS["SrTiO3"], "[100]", 60e3, 0.1, 2, None, 0.0, "cpu")
    hk = [(0, 0), (1, 0), (0, 1)]
    I0 = eng.run([(20, 0, 0)], [[0.0, 0.0]], hk)[0][0]
    eng.set_absorption(0.1)
    I1 = eng.run([(20, 0, 0)], [[0.0, 0.0]], hk)[0][0]
    assert I1.sum() < 0.9 * I0.sum()                      # absorption removes intensity
    eng.set_absorption(0.0)
    assert np.allclose(eng.run([(20, 0, 0)], [[0.0, 0.0]], hk)[0][0], I0, rtol=1e-5)
    assert len(eng._vcache) == 1                           # elastic potential kept, only transmission rebuilt


def test_slab_propagator_cache_keys_absorption():
    eng = ms.Engine(cr.MATERIALS["SrTiO3"], "[100]", 60e3, 0.1, 2, None, 0.0, "cpu")
    k = np.array([-1.0, 0.0, 1.0])
    prop = dp.SlabPropagator(eng, k, np.array([[0, 0], [1, 0]]), 1.0)
    a = prop.curves([(5, 0.0, 0.0), (5, 10.0, 0.0)])
    eng.set_absorption(0.1)
    b = prop.curves([(5, 0.0, 0.0), (5, 10.0, 0.0)])
    eng2 = ms.Engine(cr.MATERIALS["SrTiO3"], "[100]", 60e3, 0.1, 2, None, 0.1, "cpu")
    ref = dp.SlabPropagator(eng2, k, np.array([[0, 0], [1, 0]]), 1.0).curves([(5, 0.0, 0.0), (5, 10.0, 0.0)])
    assert not np.allclose(a, b)
    assert np.allclose(b, ref, rtol=1e-5)                  # the cached prefix of kappa = 0 is not reused
