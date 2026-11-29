# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Layer lines: orientation of rotated layers, grouping into lines / segments, summed patterns, feature size."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fit4dstem import io as fio  # noqa: E402
from fit4dstem import layers as ly  # noqa: E402


def stripes(shape, angle, period, noise=0.2, seed=0):
    sy, sx = shape
    Y, X = np.mgrid[0:sy, 0:sx].astype(float)
    a = np.radians(angle)
    s = -X * np.sin(a) + Y * np.cos(a)
    return np.sin(2 * np.pi * s / period) + noise * np.random.default_rng(seed).normal(size=shape) + 0.003 * X


def test_orientation():
    for ang in (0.0, 1.0, -12.0, 25.0):
        a, p, c = ly.layer_orientation(stripes((180, 220), ang, 21.0))
        assert abs(a - ang) < 0.3 and abs(p - 21.0) < 1.5, (ang, a, p)


def test_groups_and_sums(tmp_path):
    sy, sx, k = 30, 40, 12
    ang = 3.0
    lab = np.floor(ly._coords((sy, sx), ang)[0] - ly._coords((sy, sx), ang)[0].min()).astype(int)
    data = np.zeros((sy, sx, k, k), np.float32)
    data += lab[:, :, None, None]                    # every pattern carries its line number
    np.save(tmp_path / "d.npy", data)
    ds = fio.open_dataset(str(tmp_path / "d.npy"))
    g = ly.line_groups((sy, sx), ang, 1.0, segments=2, min_patterns=1)
    assert g.index.min() >= 0 and g.n.sum() == sy * sx
    assert set(np.unique(g.seg)) == {0, 1}
    la = ly.average_patterns(ds, g)
    for i in range(g.count):
        pos = g.positions(i)
        assert np.allclose(la.sums[i], data[pos[:, 0], pos[:, 1]].sum(0))
        assert len(np.unique(lab[pos[:, 0], pos[:, 1]])) == 1          # one line = one layer position


def test_feature_size():
    from fit4dstem import fitting as fm
    rng = np.random.default_rng(1)
    n = 40
    Y, X = np.mgrid[0:n, 0:n]
    idx = np.arange(n * n).reshape(n, n)
    i = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    j = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    pairs = (i, j, idx.ravel(), np.zeros(n * n, int))
    smooth = 200 + 100 * np.sin(X / 6.0).ravel()
    fine = 200 + 100 * np.sin(X / 1.5).ravel()
    assert fm.feature_size(smooth, pairs) > 3 * fm.feature_size(fine, pairs)
    # unbiased for Poisson counts
    y = rng.poisson(smooth).astype(float)
    assert abs(fm.feature_size(y, pairs, counts=True) / fm.feature_size(smooth, pairs) - 1) < 0.1
    assert fm.feature_size(y, pairs) < 0.8 * fm.feature_size(smooth, pairs)          # the noise would bias it
