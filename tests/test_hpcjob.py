import json
import os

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


def test_status_for_the_slurm_mail(tmp_path):
    from fit4dstem import hpc
    m = _model()
    hpc.save_model(str(tmp_path / "model_e0.npz"), m)
    cfg = dict(_dir=str(tmp_path), model="model_e0.npz", region=[5, 35, 5, 55], schedule=dict(finest_epochs=2),
               slurm=dict(job_name="f4d_x"),
               nomad=dict(api="https://oasis.example/nomad-oasis/api/v1", upload_id="UP", folder="hpc_jobs/f4d_x"))
    P = hj.plan(cfg, m)
    n = len(P)
    hist = [dict(epoch=1, label=P[0]["label"], chi2_total=4000.0, chi2_median=3600.0, chi2_per_pattern=12.0,
                 seconds=1800, segments=30, change=dict(uw_pm=20, tilt_mrad=1, thickness_nm=1, strain_percent=1),
                 time="t"),
            dict(epoch=2, label=P[1]["label"], chi2_total=2000.0, chi2_median=1800.0, chi2_per_pattern=11.4,
                 seconds=3600, segments=60, change=dict(uw_pm=10, tilt_mrad=.5, thickness_nm=.5, strain_percent=.3),
                 time="t")]
    (tmp_path / "history.json").write_text(json.dumps(hist))
    txt = "\n".join(hj.status_lines(cfg, 2))
    assert f"epoch 2 of {n}" in txt and "chi2 per pattern 11.400 (previous epoch 12.000, -5.0 %)" in txt
    assert "next: epoch 3" in txt and "remaining" in txt
    assert "https://oasis.example/nomad-oasis/gui/user/uploads/upload/id/UP/files/hpc_jobs/f4d_x/results" in txt
    name = hj.job_name_for(cfg, 2)
    assert name == f"f4d_x_e02of{n:02d}_{P[1]['label']}_chi11.40"
    assert hj.job_name_for(cfg, 3, failed=True).endswith("_STOPPED")
    assert "FAILED" in "\n".join(hj.status_lines(cfg, 3, failed=True))
    fmt = dict(job_name="f4d_x", partition="p", nodes=1, tasks_per_node=1, gpus_per_node=1, gres_type="",
               cpus_per_task=1, mem_per_cpu="1G", time="1:00:00", account_line="", email="a@b", tasks_per_gpu=1,
               ntasks=1, env_setup="true", epochs_per_job=0, signal_seconds=900, min_start_seconds=1200,
               max_continuations=30, epochs_per_job_text="x")
    import subprocess
    script = hj.EPOCH_SLURM.format(**fmt)
    assert "scontrol update JobId=$SLURM_JOB_ID" in script and "trap on_error ERR" in script
    assert subprocess.run(["bash", "-n"], input=script.encode()).returncode == 0
    assert subprocess.run(["bash", "-n"], input=hj.SUBMIT_SH.format(**fmt).encode()).returncode == 0


def test_direct_plan_and_start_values():
    m = _model()
    region = (5, 35, 5, 55)
    cfg = dict(region=region, schedule=dict(mode="direct", start_level=2, finest_epochs=3,
                                            start_smooth_cells=1.0, start_tilt_degree=1),
               simulator=dict(materials=["BaTiO3", "SrTiO3"]))
    P = hj.plan(cfg, m)
    assert [p["kind"] for p in P] == ["lines", "finest", "finest", "finest"]
    lines = hj.lines_in(m, region)
    segs = hj.segments(lines, 2)
    assert P[0]["n_segments"] == len(segs) and max(len(c) for _j, c in hj.segments(lines, 99)) == 1
    # segment records: thickness 60 + 0.5 j, tilt = gradient (0.02 j, -0.03 i) + 1 outlier
    recs = {}
    for k, (j, cols) in enumerate(segs):
        ic = 0.5 * (cols[0] + cols[-1])
        tilt = [0.02 * j + 1.0, -0.03 * ic]
        if k == 3:
            tilt = [9.0, 9.0]
        recs[f"{j}:{cols[0]}"] = dict(kind="lines", j=j, cols=list(cols), t_nm=60 + 0.5 * j, tilt=tilt,
                                      uw=[[5, 5]] * 3, strain=[0, 0, 0])
    m.uw[:] = 7.0
    hj.start_values(cfg, m, recs, log=lambda s: None)
    J, I = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    assert np.allclose(m.tilt[..., 0], 0.02 * J + 1.0, atol=0.05) and np.allclose(m.tilt[..., 1], -0.03 * I,
                                                                                   atol=0.05)
    jj = slice(8, 20)
    assert np.allclose(m.t_nm[jj, 10], 60 + 0.5 * np.arange(8, 20), atol=0.3)
    assert np.all(m.uw == 0)


def test_experiment_nearest_frame():
    import types
    from fit4dstem import supercell as sc
    frames = {}

    class DS:
        scan_shape = (10, 10)

        def frame(self, y, x):
            frames[(y, x)] = frames.get((y, x), 0) + 1
            return np.full((4, 4), 10.0 * y + x)
    cal = types.SimpleNamespace(centre_map=np.zeros((10, 10, 2)), G_map=np.tile(np.eye(2), (10, 10, 1, 1)))
    got = []
    import fit4dstem.fitting as fm
    orig = fm.reduce_frame
    fm.reduce_frame = lambda f, c, G, model: got.append(float(f[0, 0])) or f
    try:
        ex = sc.ExperimentInterpolator(DS(), cal, None, mode="nearest")
        ex.reduced(3.4, 6.6)
        assert got[-1] == 37.0 and ex.offset(3.4, 6.6) == (-0.3999999999999999, 0.40000000000000036) or \
            np.allclose(ex.offset(3.4, 6.6), (-0.4, 0.4))
        ei = sc.ExperimentInterpolator(DS(), cal, None)
        ei.reduced(3.5, 6.0)
        assert np.isclose(got[-1], 0.5 * 36 + 0.5 * 46) and ei.offset(3.5, 6.0) == (0.0, 0.0)
    finally:
        fm.reduce_frame = orig


def test_spline_plan_state_and_merge(tmp_path):
    from fit4dstem import hpc, splinefit as sf
    m = _model()
    region = (5, 35, 5, 55)
    sch = dict(mode="spline", start_level=2, spline_epochs=2, finest_epochs=2, spline_spacings=[[3, 4], [2, 2]],
               tilt_length_nm=7.0)
    cfg = dict(region=region, schedule=sch, simulator=dict(materials=["BaTiO3", "SrTiO3"]), options={},
               model="model.npz")
    cfg["_dir"] = str(tmp_path)
    P = hj.plan(cfg, m)
    assert [p["kind"] for p in P] == ["lines", "spline", "spline", "finest", "finest"]
    assert P[1]["label"] == "B1_spline3x4" and P[2]["label"] == "B2_spline2x2"
    nfin = P[-1]["n_segments"]
    assert P[1]["n_segments"] == round(nfin / 4) and P[2]["n_segments"] == round(nfin * 0.75)
    # first spline epoch: control points fitted to the start model (zero displacements, gradient tilt)
    m.uw[:] = 0.0
    J, I = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    m.tilt = np.stack([0.02 * J + 1.0, -0.03 * I], -1)
    sp = hj.spline_model(cfg, m, 2, 0)
    assert np.allclose(sp.tilt(), m.tilt, atol=1e-6) and np.allclose(sp.uw(), 0)
    # a tile record moves the displacement field; merge writes the spline state and the evaluated model
    os.makedirs(tmp_path / "models", exist_ok=True)
    os.makedirs(tmp_path / "updates", exist_ok=True)
    hpc.save_model(hpc.model_path(cfg, 1), m)
    t = next(iter(sp.tiles([(j, i) for j in range(m.shape[0]) for i in range(m.shape[1])]).values()))
    Ci = np.array(t["C_idx"])
    rec = dict(key="tile0:0", kind="spline", j=0, cols=[0], C_idx=Ci.tolist(),
               C=np.full((len(Ci), sp.C.shape[2], 2), 5.0).tolist(), T_idx=[], T=[], chi2=1.0, chi2_start=2.0)
    with open(tmp_path / "updates" / "e2_p0_t0_local.jsonl", "w") as f:
        f.write(json.dumps(rec) + "\n")
    hj.merge(cfg, 2, 0, log=lambda s: None)
    hj.merge(cfg, 2, 1, log=lambda s: None)
    m2 = hpc.load_model(hpc.model_path(cfg, 2))
    assert np.abs(m2.uw).max() > 1.0 and np.allclose(m2.tilt, m.tilt, atol=1e-6)
    assert os.path.exists(tmp_path / "models" / "spline_e2.npz")
    sp2 = hj.spline_model(cfg, m2, 2, 1)
    assert np.allclose(sp2.uw(), m2.uw)
    # epoch 3 has a different spacing: refitted to the model of epoch 2
    sp3 = hj.spline_model(cfg, m2, 3, 0)
    assert sp3.C.shape != sp2.C.shape and isinstance(sp3, sf.SplineModel)
    assert np.sqrt(np.mean((sp3.uw() - m2.uw) ** 2)) < 0.2 * np.sqrt(np.mean(m2.uw ** 2))
