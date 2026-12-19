"""Background between the discs: smoothness of the radial model, penalty for negative counts, calibration storage."""
import os
import sys

import numpy as np
from scipy import ndimage

from fit4dstem import calibration as calm

sys.path.insert(0, os.path.dirname(__file__))


def _frame(seed=0, n=120):
    """Discs on a square lattice over a smooth diffuse background, Poisson noise; disc interiors partly dark."""
    rng = np.random.default_rng(seed)
    Y, X = np.mgrid[0:n, 0:n]
    c = np.array([n / 2, n / 2])
    R = np.hypot(Y - c[0], X - c[1])
    bg = 400 * np.exp(-R / 45) + 30 * np.cos(2 * np.arctan2(Y - c[0], X - c[1])) * np.exp(-R / 40) + 20
    G = np.array([[18.0, 0], [0, 18.0]])
    mask = calm.disc_mask((n, n), c, G, 6.0, 1.5)
    inner = calm.disc_mask((n, n), c, G, 6.0, 0.0)
    elastic = np.where(inner, 300 * (1 + np.sin(X / 2.0) * np.cos(Y / 2.3)) / 2, 0.0)   # 0 ... 300, dark parts
    lam = bg + elastic
    return rng.poisson(lam).astype(float), mask, inner, c, bg


def _sharp(B):
    L = ndimage.laplace(ndimage.gaussian_filter(B, 0.5))
    return float(np.percentile(np.abs(L), 99.5) / B.mean())


def test_radial_background_is_smooth_and_follows_sigma():
    f, mask, inner, c, bg = _frame()
    B6 = calm.background_radial(f, mask, c, sigma=6)
    B16 = calm.background_radial(f, mask, c, sigma=16)
    assert _sharp(B16) < _sharp(B6) < 0.05                 # smooth, smoother for a larger sigma
    assert B16.max() < 2.0 * bg.max()                      # no spikes where no free pixel constrains it
    assert np.abs(B16 - bg)[~mask].mean() / bg.mean() < 0.15


def test_negative_count_penalty_lowers_the_background_inside_the_discs():
    f, mask, inner, c, bg = _frame(1)
    for meth in ("smooth", "radial"):
        B0 = calm.background(f, mask, meth, 8.0, c, neg_penalty=0.0)
        B1 = calm.background(f, mask, meth, 8.0, c, neg_penalty=10.0, neg_tolerance=1.0)
        n0 = np.mean(((B0 - f) > np.sqrt(np.maximum(B0, 1)))[inner])
        n1 = np.mean(((B1 - f) > np.sqrt(np.maximum(B1, 1)))[inner])
        assert n1 < n0 and B1.sum() <= B0.sum()
        assert np.allclose(calm.background(f, mask, meth, 8.0, c, neg_penalty=0.0), B0)
    nf, nc = calm.negative_fraction(f, B0, inner)
    assert 0 <= nf <= 1 and 0 <= nc <= 1


def test_calibration_save_load_roundtrip(tmp_path):
    cal = calm.Calibration(det_shape=(64, 64), radius_px=5.0, bg_method="radial", bg_sigma=9.0, bg_neg_penalty=3.0,
                           bg_neg_tolerance=1.5, mrad_per_px=0.3)
    cal.coarse_positions = [(0, 0), (3, 4)]
    cal.coarse_centres = np.ones((2, 2))
    cal.coarse_G = np.ones((2, 2, 2))
    cal.centre_map = np.random.default_rng(0).random((5, 6, 2))
    cal.G_map = np.ones((5, 6, 2, 2))
    cal.counts_map = np.arange(30.0).reshape(5, 6)
    cal.centre_map_source = "full pass"
    p = cal.save(str(tmp_path / "x.f4dcal.npz"))
    c2 = calm.Calibration.load(p)
    assert c2.bg_method == "radial" and c2.bg_sigma == 9.0 and c2.bg_neg_penalty == 3.0 and c2.bg_neg_tolerance == 1.5
    assert np.array_equal(c2.centre_map, cal.centre_map) and np.array_equal(c2.counts_map, cal.counts_map)
    assert c2.coarse_positions == [(0, 0), (3, 4)] and c2.centre_map_source == "full pass"
    assert c2.quality_map is None and c2.det_shape == (64, 64)


def test_dashboard_stores_and_loads_calibration_in_nomad(tmp_path):
    from nomad_mock import TOKEN, MockNomad
    from fit4dstem.app import App
    m = MockNomad()
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    a.job.run = a.job_hpc.run = lambda fn, done=None, err=None, block=False: fn()
    a.project.url, a.project.token = m.url, TOKEN
    a.project.refresh()
    a.project.w_sel.value = "U1"
    cal = calm.Calibration(det_shape=(64, 64), radius_px=5.0, bg_sigma=7.0)
    cal.centre_map = np.zeros((4, 4, 2))
    a.cal = cal
    a.w_bg_neg.value, a.w_bg_tol.value, a.w_bg_method.value = 4.0, 2.0, "radial"
    a.w_cal_name.value = "test_cal"
    a._save_cal()
    stored = [k for k in m.uploads["U1"] if k.endswith("test_cal.f4dcal.npz")]
    assert stored, list(m.uploads["U1"])
    nomad_opts = [v for _l, v in a.w_cal_list.options if v[0] == "nomad"]
    assert nomad_opts
    a.cal = None
    a.w_bg_neg.value, a.w_bg_method.value = 0.0, "smooth"
    a.w_cal_list.value = nomad_opts[0]
    a._load_cal()
    assert a.cal is not None and a.cal.bg_method == "radial" and a.cal.bg_neg_penalty == 4.0
    assert a.w_bg_neg.value == 4.0 and a.w_bg_tol.value == 2.0 and a.w_bg_method.value == "radial"
