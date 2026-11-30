import numpy as np

from fit4dstem import crystal as cr, multislice as ms, transfer as tr


def _engine():
    return ms.Engine(cr.MATERIALS["SrTiO3"], "[100]", 60e3, 0.15, 2, None, 0.03, "cpu")


def test_full_basis_is_exact():
    """With the whole band limit as basis the product of layer matrices equals the multislice of the stack."""
    eng = _engine()
    dirs = np.array([[0.0, 0.0], [2.0, -1.0], [-3.0, 1.5]])
    hk = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [-1, 0]])
    b = tr.benchmark(eng, dirs, hk, 3, [(10.0, 0.0), (-5.0, 8.0), (0.0, 0.0)], g_max_inv_A=100.0)
    assert b["rel_rms_error"] < 1e-4, b


def test_truncated_basis_and_interpolation():
    eng = _engine()
    dirs = np.array([[0.5, 0.0], [-1.0, 2.0]])
    hk = np.array([[0, 0], [1, 0], [0, 1]])
    lt = tr.LayerTransfer(eng, dirs, hk, 2, g_max_inv_A=0.8)
    assert lt.n_beams < 40 and lt.basis[lt.i0] == 0
    ug, wg = np.array([-10.0, 0.0, 10.0, 20.0]), np.array([-10.0, 0.0, 10.0])
    lt.precompute(ug, wg)
    assert np.allclose(lt.interpolated(10.0, 0.0), lt.matrix(10.0, 0.0), atol=1e-6)   # grid point: exact
    S = lt.interpolated(5.0, 0.0)
    E = lt.matrix(5.0, 0.0)
    assert np.linalg.norm(S - E) / np.linalg.norm(E) < 0.05
    I = lt.stack_intensities([(5.0, 0.0), (0.0, 0.0)])
    assert I.shape == (3, 2) and np.all(I >= 0) and np.all(I.sum(0) < 1.0)
