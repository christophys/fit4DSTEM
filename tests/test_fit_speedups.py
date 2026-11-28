# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Windowed rocking-curve interpolation, analytic derivatives (Catmull-Rom), thickness range, single-value axes."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fit4dstem import multislice as ms  # noqa: E402


def lib(nu=5, nw=4, seed=0):
    rng = np.random.default_rng(seed)
    k = np.linspace(-6, 6, 25)
    data = rng.random((nu, nw, 12, 7, 25, 25)).astype(np.float16) + 0.1
    return ms.Library(data, np.linspace(-40, 40, nu), np.linspace(-30, 30, nw), np.arange(1, 13),
                      np.zeros((7, 2), int), np.arange(7.0), k, {"cell_A": [4, 4, 4]})


def test_window_and_derivatives():
    L = lib()
    win = (4, 19, 7, 22)
    full = L.curves(5.3, 7.0, -4.0)
    assert np.allclose(L.curves(5.3, 7.0, -4.0, win), full[:, 4:19, 7:22])
    C, Dn, Du, Dw = L.curves_derivs(5.3, 7.0, -4.0, win)
    assert np.allclose(C, full[:, 4:19, 7:22])
    for D, d in ((Dn, (1e-3, 0, 0)), (Du, (0, 1e-2, 0)), (Dw, (0, 0, 1e-2))):
        h = max(d)
        fd = (L.curves(5.3 + d[0], 7.0 + d[1], -4.0 + d[2], win) - L.curves(5.3 - d[0], 7.0 - d[1], -4.0 - d[2], win)) \
            / (2 * h)
        assert np.abs(D - fd).max() < 2e-3 * np.abs(fd).max() + 1e-4
    # sampling a window equals sampling the full grid
    gi = np.array([0, 3, 6])
    kx, ky = np.array([-2.0, 0.3, 1.7]), np.array([0.5, -1.2, 2.2])
    assert np.allclose(L.sample(C, gi, kx, ky, win), L.sample(full, gi, kx, ky))


def test_single_value_axes():
    L = lib(nu=1, nw=1)
    c = L.curves(4.0, 0.0, 0.0)
    assert np.isfinite(c).all()
    C, Dn, Du, Dw = L.curves_derivs(4.0, 0.0, 0.0)
    assert np.isfinite(C).all() and not Du.any() and not Dw.any()


def test_thickness_range():
    from fit4dstem import fitting as fm

    class M:
        names = ["a"]

        def limits(self):
            return dict(t=(0.4, 50.0), u=(-40, 40), w=(-40, 40), tilt=3.0)
    f = fm.PatternFitter(M(), fm.FitOptions(t_range=(30, 70)))
    assert f.lim["t"] == (30.0, 50.0)
