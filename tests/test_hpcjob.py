import json

import numpy as np

from fit4dstem import hpcjob as hj, supercell as sc


def _model():
    pm = np.full((40, 60, 6), np.nan)
    pm[5:35, 5:55] = [50.0, 1.0, -2.0, 10.0, 3.0, 0.0]
    m = sc.SampleModel.from_maps((40, 60), 0.3, 0.4, 1.0, (5, 35, 5, 55), pm, n_layers=3, margin_cells=2)
    m.strain = np.zeros(m.shape + (3,))
    m.x_sr = np.zeros(m.shape)
    return m


def test_column_of_inverts_scan_position():
    m = _model()
    J, I = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    Y, X = m.scan_position(J, I)
    jj, ii = hj.column_of(m, Y, X)
    assert np.array_equal(jj, J) and np.array_equal(ii, I)


def test_segments_and_plan():
    m = _model()
    region = (5, 35, 5, 55)
    lines = hj.lines_in(m, region)
    n = max(len(v) for v in lines.values())
    s0 = hj.segments(lines, 0)
    assert len(s0) == len(lines) and all(len(c) == len(lines[j]) for j, c in s0)
    s2 = hj.segments(lines, 2)
    assert sum(len(c) for _j, c in s2) == sum(len(v) for v in lines.values())
    cfg = dict(region=region, schedule=dict(finest_epochs=3))
    P = hj.plan(cfg, m)
    assert P[0]["kind"] == "lines" and P[-1]["kind"] == "finest" and sum(p["kind"] == "finest" for p in P) == 3
    coarse = [p for p in P if p["kind"] != "finest"]
    assert len(coarse) == int(np.ceil(np.log2(n)))           # halve until one column per segment
    pos = hj.positions_of_columns(m, region)
    assert sum(len(v) for v in pos.values()) == 30 * 50


def test_records_replay_and_resume(tmp_path):
    m = _model()
    cfg = dict(_dir=str(tmp_path))
    (tmp_path / "updates").mkdir()
    r1 = dict(key="3:4-9", kind="segments", j=3, cols=[4, 5, 6, 7, 8, 9], uw=[[1, 2], [3, 4], [5, 6]],
              tilt=[0.5, -0.5], strain=[0.0, -0.03, 0.0], t_nm=70.0)
    with open(tmp_path / "updates" / "e2_p0_t0_1.jsonl", "w") as f:
        f.write(json.dumps(r1) + "\n" + '{"key": "broken')        # a line cut off by a kill is ignored
    recs = hj._records(cfg, 2, 0)
    assert list(recs) == ["3:4-9"]
    hj._apply(m, recs["3:4-9"])
    assert np.allclose(m.uw[3, 6], [[1, 2], [3, 4], [5, 6]]) and m.t_nm[3, 9] == 70.0
