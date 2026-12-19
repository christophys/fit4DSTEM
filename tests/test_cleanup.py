"""Space on the cluster: data set, results and inputs are deleted only once every result is confirmed in NOMAD."""
import json
import os

import numpy as np
from nomad_mock import TOKEN, MockNomad

from fit4dstem import nomad_hpc as nh


def finished_job(base, nomad, name="j", chunk_mb=.0625, n=2):
    """Job folder as after the last epoch: reports pushed, data set linked from the shared folder."""
    d, up = base / name, nomad.uploads["U1"]
    res = f"hpc_jobs/{name}/results"
    c = dict(dataset="data/scan.nxs", model="model_e0.npz", n_epochs=n, schedule={}, slurm=dict(job_name=name),
             nomad=dict(api=nomad.url, upload_id="U1", folder="hpc_jobs/" + name, results=res, chunk_mb=chunk_mb))
    raw = base / "_data" / "U1" / "raw" / "scan.nxs"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        raw.write_bytes(b"r" * 5000)
    up["raw/scan.nxs"] = raw.read_bytes()
    rng = np.random.default_rng(0)
    api = nh.Api(nomad.url, TOKEN, retries=1)
    for e in range(1, n + 1):
        ep = d / "epochs" / f"e{e:02d}_F{e}_columns"
        ep.mkdir(parents=True)
        (ep / "model.npz").write_bytes(rng.bytes(200000))                         # sent in parts
        (ep / "summary.json").write_text(json.dumps(dict(epoch=e)))
        (ep / ".pushed").touch()
        nh.push(api, "U1", [(str(ep / f), f) for f in ("model.npz", "summary.json")], f"{res}/epochs/{ep.name}",
                chunk_mb)
    for sub in ("models", "updates", "data", "logs", "code"):
        (d / sub).mkdir()
    (d / "models" / "model_e2.npz").write_bytes(b"m" * 999)
    (d / "updates" / "e2_p0_t0.jsonl").write_text("{}\n")
    (d / "history.json").write_text("[]")
    nh.push(api, "U1", [(str(d / "history.json"), "history.json")], res, chunk_mb)
    for f, b in (("model_e0.npz", b"0" * 300), ("geometry_BaTiO3.h5", b"g" * 400), ("calibration.pkl", b"c" * 50)):
        (d / f).write_bytes(b)
    (d / "run_epoch.slurm").write_text("#!/bin/bash\n")
    (d / "logs" / "f4d.out").write_text("log")
    (d / "code" / "x.py").write_text("")
    os.symlink(raw, d / "data" / "scan.nxs")
    (d / "data" / "own.h5").write_text("own")
    (d / ".nomad_token").write_text(TOKEN)
    (d / "config.json").write_text(json.dumps(c))
    return d, raw, c


def tree(d):
    return sorted(str(p) for p in d.rglob("*"))


def test_data_on_the_cluster_are_deleted_only_when_confirmed(tmp_path, monkeypatch):
    monkeypatch.setattr(nh, "_queued", lambda c, own=None: [])
    nomad, out = MockNomad(), []
    d, raw, c = finished_job(tmp_path / "fit4dstem_jobs", nomad)
    up, before = nomad.uploads["U1"], tree(tmp_path)
    s2 = d / "epochs" / "e02_F2_columns" / "summary.json"
    # an epoch is not finished
    s2.rename(s2.with_suffix(".x"))
    assert nh.clean(str(d), out.append) is None and "1 of 2 epochs" in out[-1]
    s2.with_suffix(".x").rename(s2)
    # a job of the reconstruction is still queued
    monkeypatch.setattr(nh, "_queued", lambda c, own=None: ["4711"])
    assert nh.clean(str(d), out.append) is None and "4711" in out[-1]
    monkeypatch.setattr(nh, "_queued", lambda c, own=None: [])
    # NOMAD refuses the token
    (d / ".nomad_token").write_text("wrong")
    assert nh.clean(str(d), out.append) is None and "could not be checked" in out[-1], out
    (d / ".nomad_token").write_text(TOKEN)

    class Broken(nh.Api):                     # NOMAD holds something else of the same size, sending again fails too
        def read(self, upload_id, path, offset=None, length=None):
            b = super().read(upload_id, path, offset, length)
            return b"x" + b[1:] if path.endswith("part0001") else b
    assert nh.clean(str(d), out.append, Broken(nomad.url, TOKEN, retries=1)) is None and "differs" in out[-1]
    assert tree(tmp_path) == before
    # a damaged and a missing result are sent again, then everything is deleted
    p = [k for k in up if k.endswith("part0001")][0]
    good, up[p] = up[p], bytes(255 - x for x in up[p])
    del up["hpc_jobs/j/results/history.json"]
    assert nh.clean(str(d), out.append) > 400000, out
    assert up[p] == good and "hpc_jobs/j/results/history.json" in up
    assert sorted(p.name for p in d.iterdir()) == [".nomad_token", "cleaned.json", "code", "config.json", "data",
                                                   "logs", "run_epoch.slurm"]
    assert [p.name for p in (d / "data").iterdir()] == ["own.h5"]                 # not from here: stays
    assert not raw.exists() and up["raw/scan.nxs"] and nh.finished(str(d))
    assert nh.clean(str(d), out.append) == 0 and "deleted before" in out[-1]
    c["schedule"] = dict(finest_epochs=7)                                         # other settings: a new job
    (d / "config.json").write_text(json.dumps(c))
    assert not nh.finished(str(d))


def test_data_set_of_another_job_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(nh, "_queued", lambda c, own=None: [])
    nomad, out, base = MockNomad(), [], tmp_path / "fit4dstem_jobs"
    d, raw, c = finished_job(base, nomad)
    e, _, _ = finished_job(base, nomad, "k")                                      # k still running on the same data
    assert nh.clean(str(d), out.append) and raw.exists() and any("the job k" in o for o in out)
    nomad.uploads["U1"]["raw/scan.nxs"] = b"other"                                # no longer the same in NOMAD
    assert nh.clean(str(e), out.append) and raw.exists() and any("same size" in o for o in out)


def test_queue_check_ignores_the_own_job(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "squeue").write_text("#!/bin/bash\necho '77 j_e03_F2_columns'\necho '78 other_e01_x'\n")
    (b / "squeue").chmod(0o755)
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    c = dict(slurm=dict(job_name="j"))
    assert nh._queued(c, "77") == [] and nh._queued(c, "5") == ["77"]
