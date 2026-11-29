import numpy as np
import pytest

from fit4dstem import monotonic as mo, constraints as cs


def test_monotonicity_scores():
    x = np.linspace(0, 150, 151)
    c = np.stack([x / 150 + 0.1, np.sin(x / 10) + 2])
    M, S, sc = mo.monotonicity(c)
    assert M[0] == pytest.approx(1.0) and M[1] < 0.2
    L, S, sc, n = mo.monotonic_interval(c, x, 80.0, L0=30)
    assert L[0] == pytest.approx(150) and sc[0] == pytest.approx(1.0)
    assert L[1] < 35 and n[1] >= 4


def test_score_lookup_and_weights():
    k = np.linspace(-5, 5, 11)
    arr = np.zeros((2, 11, 11))
    arr[1] = 1.0
    m = mo.MonotonicityMaps(k, (1.0, -2.0), np.array([3, 7]), np.ones((2, 2)), arr, arr * 0.5)
    s = m.score("thickness", np.array([3, 7, 7, 9]), np.array([1.0, 1.0, 20.0, 1.0]), np.array([-2.0, -2.0, -2.0, -2.0]))
    assert np.allclose(s, [0, 1, 0, 0])

    class G:
        gi = np.array([7, 7]); kx = np.array([0.0, 0.0]); ky = np.array([0.0, 0.0])

    class R:
        geo = G()
    w = mo.pixel_weights(m, R(), (-1.0, 2.0), ("thickness",), alpha=9.0)   # pixel - tilt = (1, -2): the centre
    assert np.allclose(w, 10.0)


def test_layer_model_purity():
    lm = cs.LayerModel(6.67, 0.29, 0.0, 0.3)
    s = np.linspace(0, 6.67, 200, endpoint=False)
    f = lm(s)
    assert f.max() > 0.95 and f.min() < 0.05
    assert abs(f.mean() - 0.29) < 0.03
    fit = cs.fit_layer_model(s, f + 0.02 * np.random.default_rng(0).normal(size=s.size), 6.67)
    assert abs(fit.duty - 0.29) < 0.05


def test_bloch_rocking_symmetry():
    pytest.importorskip("abtem")
    from fit4dstem import crystal as cr
    I = mo.bloch_rocking(cr.MATERIALS["SrTiO3"], "[100]", 60e3, [(0.0, 0.0), (3.0, 0.0), (-3.0, 0.0)],
                         [(0, 0), (1, 0), (-1, 0)], [10.0, 20.0], g_max=1.5, sg_max=0.1)
    assert I.shape == (3, 2, 3)
    assert np.allclose(I[0, :, 1], I[0, :, 2], rtol=1e-3)         # symmetric at the zone axis
    assert np.allclose(I[1, :, 1], I[2, :, 2], rtol=1e-3)         # mirror: (+k, g) <-> (-k, -g)


def test_bin_groups():
    from fit4dstem import layers as ly
    g = ly.bin_groups((10, 12), (2, 6, 0, 12), (1, 4))
    assert g.count == 4 * 3 and (g.index[2, :4] == 0).all() and g.index[2, 4] == 1 and (g.index[:2] == -1).all()
    assert np.allclose(g.cx[:3], [1.5, 5.5, 9.5])
