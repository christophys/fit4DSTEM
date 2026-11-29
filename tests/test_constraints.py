# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Constraints between patterns: tilt field (cubic spline, jumps only at dislocations), thickness ramp from the local
minima of the line sums, dislocation candidates from the diffuse ratio."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fit4dstem import constraints as cs  # noqa: E402


def test_tilt_field_smooth_and_jump():
    rng = np.random.default_rng(0)
    shape = (120, 150)
    y = rng.uniform(0, 119, 600)
    x = rng.uniform(0, 149, 600)
    smooth = np.stack([1.5 + 0.02 * x - 1e-4 * (y - 60) ** 2, -3.0 + 0.01 * y], 1)
    tf = cs.TiltField(shape, 6).fit(y, x, smooth + rng.normal(0, 0.05, smooth.shape))
    assert np.abs(tf(y, x) - smooth).max() < 0.1
    # a dislocation line at x = 75 separates two regions with a tilt step of 2 mrad
    disl = np.zeros(shape, bool)
    disl[:, 74:77] = True
    step = smooth + np.where(x[:, None] > 75, 2.0, 0.0)
    out = rng.random(600) < 0.05                             # a few outliers (Huber)
    data = step + rng.normal(0, 0.05, step.shape) + out[:, None] * 3.0
    tf = cs.TiltField(shape, 6).fit(y, x, data, dislocations=disl)
    assert len(tf.coef) == 2
    far = np.abs(x - 75) > 4
    assert np.median(np.abs(tf(y[far], x[far]) - step[far])) < 0.05
    assert np.isnan(tf(60, 75)).all()                        # no constraint on the dislocation


def test_ramp_from_competing_minima():
    rng = np.random.default_rng(1)
    s = np.repeat(np.arange(-100, 101, 6.0), 4)
    p = np.tile(np.array([-90.0, -30, 30, 90]), len(s) // 4)
    step_nm = 0.3
    true = 40.0 + 0.4 * (s * step_nm) + 0.02 * p * step_nm       # thinnest at small s (surface)
    tg = np.arange(20.0, 100.01, 5.0)
    C = np.zeros((len(s), len(tg)))
    for i, t in enumerate(true):
        C[i] = 1.0 + 0.08 * np.minimum((tg - t) ** 2 / 25, 1)    # minimum at the true thickness
        fake = t + rng.choice([-18.0, 22.0])                       # a competing, slightly deeper minimum
        C[i] = np.minimum(C[i], 0.99 + 0.08 * np.minimum((tg - fake) ** 2 / 25, 1)) if rng.random() < 0.3 else C[i]
    r = cs.fit_ramp(s, p, tg, C, +1, step_nm)
    assert abs(r.b - 0.4) < 0.05 and abs(r.a - 40.0) < 3.0 and abs(r.c - 0.02) < 0.03
    assert np.median(np.abs(r(s, p) - true)) < 2.0


def test_dislocation_candidates():
    rng = np.random.default_rng(2)
    shape = (100, 100)
    Y, X = np.mgrid[0:100, 0:100]
    layers = 0.05 * np.sin(2 * np.pi * Y / 22.0)                   # strong layer contrast (parallel to x)
    blob = 0.08 * np.exp(-((Y - 60) ** 2 + (X - 40) ** 2) / (2 * 2.5 ** 2))
    d = 0.2 + 0.001 * Y + layers + blob + rng.normal(0, 0.004, shape)
    m = cs.find_dislocations(d, size=31, z=4.0, layer_angle_deg=0.0)
    assert m[60, 40] and m.mean() < 0.05
