# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Lattice finding for nearly touching discs with a weak centred sublattice (perovskite <100>: strong (011)-type,
weak odd discs), no false sublattice in a plain lattice, cross-validated background width, zone hint."""
import os
import sys

import numpy as np
from scipy.special import erfc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fit4dstem import calibration as calm  # noqa: E402


def patterns(n=12, centred=True, weak=0.3, shape=(160, 160), r=5.8, seed=0):
    rng = np.random.default_rng(seed)
    a = 19.0
    G = np.array([[a, 1.0], [-1.0, a]]).T          # strong lattice (columns)
    v = (G[:, 0] + G[:, 1]) / 2
    Y, X = np.mgrid[0:shape[0], 0:shape[1]]
    out, cs = [], []
    amp = {}
    for i in range(n):
        c = np.array([80.0, 81.0]) + rng.normal(0, 0.3, 2)
        img = 3.0 + 2.0 * np.exp(-((Y - c[0]) ** 2 + (X - c[1]) ** 2) / (2 * 50 ** 2))
        for h in range(-5, 6):
            for k in range(-5, 6):
                for sub, base in ((0, 1.0), (1, weak)):
                    if sub and not centred:
                        continue
                    p = c + G @ (h, k) + sub * v
                    key = (h, k, sub)
                    amp.setdefault(key, base * rng.uniform(0.5, 1.5) * 60 * np.exp(-np.hypot(*(p - c)) / 40))
                    d = np.hypot(Y - p[0], X - p[1])
                    img += amp[key] * 0.5 * erfc((d - r) / (np.sqrt(2) * 0.6))
        out.append(rng.poisson(img).astype(np.float32))
        cs.append(c)
    return np.array(out), G


def test_centred_lattice_is_found():
    fr, G = patterns(centred=True)
    cal = calm.initial_calibration(fr)
    L = sorted(np.linalg.norm(cal.G0, axis=0))
    assert abs(L[0] - 19.03 / np.sqrt(2)) < 0.4 and abs(L[1] - 19.03 / np.sqrt(2)) < 0.4, L
    m = cal.measure(fr[3])
    assert m["n"] > 100


def test_no_false_sublattice():
    fr, G = patterns(centred=False)
    cal = calm.initial_calibration(fr)
    L = sorted(np.linalg.norm(cal.G0, axis=0))
    assert abs(L[0] - 19.03) < 0.5 and abs(L[1] - 19.03) < 0.5, (L, cal.sublattice_report)


def test_background_sigma_not_minimal():
    fr, G = patterns(centred=True)
    cal = calm.initial_calibration(fr)
    ms = [cal.measure(f) for f in fr[:6]]
    masks = [cal.disc_mask(m["c"], m["G"]) for m in ms]
    s, scores = calm.choose_background_sigma(list(fr[:6]), masks)
    assert s >= 4, scores          # the smooth background is not made to copy the disc edges


def test_zone_hint_from_convergence_angle(tmp_path):
    from fit4dstem.app import App
    fr, G = patterns(centred=True)
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path))
    a.cal = calm.initial_calibration(fr)
    a.w_E.value, a.w_alpha.value = 60.0, 5.25        # (0 1 1)-type at 19 px, r 5.8 px -> about 0.9 mrad/px
    a.w_zone.value = "[110]"
    a._update_zone_candidates()
    assert "[100]" in a.zone_note
    a.w_zone.value = "[100]"                           # recomputes the candidates
    assert a.zone_note == ""
    c = a.zone_cands[0]
    assert c["consistent"] and 0.8 < c["mrad_per_px"] < 1.0
