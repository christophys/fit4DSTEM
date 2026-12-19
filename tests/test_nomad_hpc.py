"""GPU jobs via NOMAD: chunked transfers, start command, results pushed per epoch, smoothness along the beam."""
import base64
import json
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from nomad_mock import TOKEN, MockNomad  # noqa: E402

from fit4dstem import hpcjob as hj  # noqa: E402
from fit4dstem import nomad_hpc as nh  # noqa: E402
from fit4dstem import ptycho as pt  # noqa: E402
from fit4dstem import supercell as sc  # noqa: E402


def _mock(limit_mb=0.25):
    m = MockNomad()
    m.limit = int(limit_mb * (1 << 20)) + 4096                 # requests larger than the chunk (+ zip overhead) fail
    m.extra[("GET", "auth/app_token")] = lambda q, b: (200, {"app_token": "app-" + q["expires_in"]})
    return m


def test_push_in_chunks_and_fetch_back(tmp_path):
    m = _mock()
    api = nh.Api(m.url, TOKEN, retries=0)
    src = tmp_path / "src"
    (src / "code" / "pkg").mkdir(parents=True)
    rng = np.random.default_rng(0)
    big = rng.bytes(700_000)                                      # > chunk: raw parts + manifest
    (src / "big.npz").write_bytes(big)
    for k in range(12):                                           # many small files: several zips
        (src / "code" / "pkg" / f"m{k}.py").write_bytes(rng.bytes(60_000))
    (src / "config.json").write_text('{"a": 1}')
    items = [(str(p), str(p.relative_to(src)).replace(os.sep, "/")) for p in src.rglob("*") if p.is_file()]
    n = nh.push(api, "U1", items, "hpc_jobs/J1", chunk_mb=0.25)
    assert n >= 5 and m.max_body <= m.limit
    files = m.uploads["U1"]
    assert "hpc_jobs/J1/big.npz.parts.json" in files and "hpc_jobs/J1/big.npz" not in files
    assert files["hpc_jobs/J1/code/pkg/m3.py"] == (src / "code" / "pkg" / "m3.py").read_bytes()
    dest = tmp_path / "dest"
    got = nh.fetch_folder(api, "U1", "hpc_jobs/J1", str(dest), chunk_mb=0.25)
    assert (dest / "big.npz").read_bytes() == big                 # joined, checksum verified
    assert not list(dest.glob("big.npz.part0*")) and len(got) > 14
    n0 = len(m.requests)
    nh.fetch_folder(api, "U1", "hpc_jobs/J1", str(dest), chunk_mb=0.25)     # again: only the small files
    again = [r[1] for r in m.requests[n0:] if r[1].startswith("uploads/U1/raw/")]  # (settings, scripts, code)
    assert again and not [r for r in again if "big.npz" in r]
    assert (dest / "code" / "pkg" / "m11.py").read_bytes() == (src / "code" / "pkg" / "m11.py").read_bytes()


def test_download_is_chunked_and_resumes(tmp_path):
    m = _mock()
    data = np.random.default_rng(1).bytes(1_100_000)
    m.uploads["U1"]["data/scan.nxs"] = data
    api = nh.Api(m.url, TOKEN, retries=0)
    dest = tmp_path / "scan.nxs"
    (tmp_path / "scan.nxs.partial").write_bytes(data[:300_000])  # an interrupted earlier download
    n0 = len(m.requests)
    nh.download(api, "U1", "data/scan.nxs", str(dest), chunk_mb=0.25)
    assert dest.read_bytes() == data
    reads = [r for r in m.requests[n0:] if r[0] == "GET" and r[1].startswith("uploads/U1/raw/")]
    assert len(reads) == 4 and int(reads[0][2]["offset"]) == 300_000   # continues, 4 chunks of <= 0.25 MB
    n1 = len(m.requests)
    nh.download(api, "U1", "data/scan.nxs", str(dest), chunk_mb=0.25)  # complete: only the size is checked
    assert all(not r[1].startswith("uploads/U1/raw/") for r in m.requests[n1:])
    with pytest.raises(nh.TransferError):
        nh.download(nh.Api(m.url, "wrong", retries=0), "U1", "data/scan.nxs", str(tmp_path / "x"))


def test_app_token_and_start_command():
    m = _mock()
    tok, days = nh.Api(m.url, TOKEN, retries=0).app_token(30)
    assert tok == "app-%d" % (30 * 86400) and days == 30
    s = nh.bootstrap_script("J1", m.url, "U1", "hpc_jobs/J1", "U1", "data/scan.nxs", "TOK", modules="python/3.12")
    assert "module load python/3.12" in s and "'TOK'" in s and "rm -f -- \"$0\"" in s
    assert subprocess.run(["bash", "-n"], input=s.encode()).returncode == 0
    cmd = nh.start_command(s, "hpc", "J1")
    assert cmd.startswith("echo ") and ' | ssh hpc "umask 077;' in cmd and "TOK" not in cmd
    assert base64.b64decode(cmd.split()[1]).decode() == s
    with pytest.raises(ValueError):
        nh.bootstrap_script("J'1", m.url, "U1", "f", "U1", "d", "TOK")


def test_start_script_fetches_job_and_data_and_submits(tmp_path):
    """The start script, run as on the cluster (venv, pip and module replaced by stand-ins)."""
    m = _mock()
    job = tmp_path / "job"
    job.mkdir()
    (job / "config.json").write_text("{}")
    (job / "submit.sh").write_text("#!/bin/bash\necho SUBMITTED > submitted.txt\n")
    data = np.random.default_rng(2).bytes(600_000)
    m.uploads["U1"]["raw_data/scan.nxs"] = data
    api = nh.Api(m.url, TOKEN, retries=0)
    import shutil
    shutil.copy(nh.__file__, job / "nomad_hpc.py")
    nh.push(api, "U1", [(str(p), p.name) for p in job.iterdir()], "hpc_jobs/J1", chunk_mb=0.25)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text(f'#!/bin/bash\nif [ "$1" = -m ] && [ "$2" = pip ]; then echo pip-stub; '
                                         f'exit 0; fi\nexec {sys.executable} "$@"\n')
    (venv / "bin" / "python").chmod(0o755)
    (venv / "bin" / "activate").write_text(f'export PATH="{venv / "bin"}:$PATH"\n')
    base = tmp_path / "jobs"
    s = nh.bootstrap_script("J1", m.url, "U1", "hpc_jobs/J1", "U1", "raw_data/scan.nxs", TOKEN, venv=str(venv),
                            base=str(base), chunk_mb=0.25)
    script = tmp_path / "start.sh"
    script.write_text(s)
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    jd = base / "J1"
    assert (jd / "submitted.txt").read_text().strip() == "SUBMITTED"
    assert (jd / "data" / "scan.nxs").read_bytes() == data                     # symlink to the shared data folder
    assert oct((jd / ".nomad_token").stat().st_mode)[-3:] == "600"
    assert not script.exists()                                                  # the script removes itself
    (jd / "submitted.txt").unlink()                                             # finished and cleaned: started again,
    (jd / "cleaned.json").write_text(json.dumps(dict(settings=nh._settings({}))))   # nothing is computed again
    script.write_text(s)
    r = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and "is finished" in r.stdout and not (jd / "submitted.txt").exists(), r.stdout + r.stderr


def test_push_results_per_epoch(tmp_path):
    m = _mock()
    d = tmp_path / "epochs" / "e01_L0_lines"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"epoch": 1}))
    (d / "thickness_nm.npy").write_bytes(np.zeros(1000).tobytes())
    (tmp_path / "history.json").write_text("[]")
    (tmp_path / ".nomad_token").write_text(TOKEN)
    cfg = dict(_dir=str(tmp_path), nomad=dict(api=m.url, upload_id="U1", folder="hpc_jobs/J1", chunk_mb=0.25))
    assert hj.push_results(cfg, log=lambda s: None) == ["e01_L0_lines"]
    f = m.uploads["U1"]
    assert "hpc_jobs/J1/results/epochs/e01_L0_lines/thickness_nm.npy" in f and "hpc_jobs/J1/results/history.json" in f
    assert hj.push_results(cfg, log=lambda s: None) == []                   # pushed only once


def test_stage_in_nomad(tmp_path):
    m = _mock()
    job = tmp_path / "f4d_scan"
    (job / "code").mkdir(parents=True)
    hj.copy_code(str(job / "code"))
    (job / "config.json").write_text("{}")
    (job / "f4d_scan.tar.gz").write_bytes(b"x")                              # not sent
    r = hj.stage_in_nomad(str(job), m.url, TOKEN, "U1", "hpc_jobs/f4d_scan", "U1", "raw/scan.nxs", chunk_mb=0.25,
                          log=lambda s: None)
    f = m.uploads["U1"]
    assert "hpc_jobs/f4d_scan/code/fit4dstem/hpcjob.py" in f and "hpc_jobs/f4d_scan/nomad_hpc.py" in f
    assert not any(k.endswith(".tar.gz") for k in f) and m.max_body <= m.limit
    script = base64.b64decode(r["command"].split()[1]).decode()
    assert "app-%d" % (30 * 86400) in script and r["token_days"] == 30
    assert all("app-" not in k for k in f) and all(b"app-" not in v for v in f.values())   # token not in NOMAD


def test_depth_smoothness_gradient_and_pull():
    rng = np.random.default_rng(3)
    uw = rng.normal(0, 20, (3, 3, 4, 2))
    f, g = pt.depth_smoothness(uw, 10.0, 2.0)
    num = np.zeros_like(uw)
    for idx in np.ndindex(uw.shape):
        d = np.zeros_like(uw)
        d[idx] = 1e-4
        num[idx] = (pt.depth_smoothness(uw + d, 10.0, 2.0)[0] - pt.depth_smoothness(uw - d, 10.0, 2.0)[0]) / 2e-4
    assert np.allclose(g, num, atol=1e-6)
    assert np.isclose(f, 2.0 * np.sum(np.diff(uw, axis=-2) ** 2) / 100.0)
    same = np.repeat(uw[..., :1, :], 4, axis=-2)
    assert pt.depth_smoothness(same, 10.0)[0] == 0                         # equal layers: no penalty
    assert pt.depth_smoothness(uw, 0.0)[0] == 0 and pt.depth_smoothness(uw[..., :1, :], 10.0)[0] == 0
    # gradient descent on the penalty alone pulls the layers together and keeps their mean
    x = uw[0, 0].copy()
    for _ in range(200):
        x -= 5.0 * pt.depth_smoothness(x, 10.0)[1]
    assert np.allclose(x.mean(0), uw[0, 0].mean(0)) and np.ptp(x, axis=0).max() < 1e-3
    r = sc.depth_smoothness_residuals(uw[0, 0], 10.0, 3.0)
    assert np.isclose(np.sum(r ** 2), 9 * pt.depth_smoothness(uw[0, 0], 10.0)[0])
    assert pt.PtychoOptions().sigma_depth_pm > 0 and sc.RefineOptions().sigma_depth_pm > 0


def test_dashboard_prepares_package_in_nomad(tmp_path, monkeypatch):
    """Tab 5: calibrated synthetic data 'opened from NOMAD' -> package stored in the (mock) project in chunks ->
    start command; the stored config carries the SLURM settings, the schedule and the NOMAD target."""
    from fit4dstem import calibration as calm
    from fit4dstem import crystal as cr
    from fit4dstem import io as fio
    from fit4dstem import multislice as ms
    from fit4dstem import synthetic as syn
    from fit4dstem.app import App
    libs = {}
    for name in ("BaTiO3", "SrTiO3"):
        p = str(tmp_path / f"lib_{name}.h5")
        ms.build_library(cr.MATERIALS[name], "[100]", 60e3, radius_mrad=5.0, step_mrad=0.7, g_max_inv_A=0.6,
                         max_thickness_nm=14, u_pm=(-20, 0, 20), w_pm=(-20, 0, 20), sampling=0.12, path=p, log=None)
        libs[name] = ms.Library.load(p)
    S = syn.make_dataset(libs, scan_shape=(6, 8), det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0, dose=4e5,
                         truth=syn.truth_fields((6, 8), t_range_nm=(9.0, 12.0), amp_pm=12.0))
    ds = fio.Dataset4D(S["data"], {}, "scan.nxs")
    pos = fio.coarse_positions((6, 8), 3)
    cal = calm.initial_calibration(np.array([S["data"][p] for p in pos]))
    calm.coarse_calibration(np.array([S["data"][p] for p in pos]), pos, cal, distortion_order=1)
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry = best["B"]
    cal.mrad_per_px = cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    calm.full_pass(ds, cal)
    m = _mock(limit_mb=1.0)
    m.uploads["U1"]["raw/scan.nxs"] = b"x" * 1000
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    def run(fn, done=None, err=None, block=False):                         # synchronous for the test
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            err(e)
    a.job.run = a.job_hpc.run = run
    import builtins

    from fit4dstem import hpcjob

    def windows_open(file, mode="r", *x, **k):            # as on Windows: text files get CR LF unless newline is set
        if "b" not in mode and "r" not in mode and k.get("newline") is None and len(x) < 4:
            k["newline"] = "\r\n"
        return builtins.open(file, mode, *x, **k)
    monkeypatch.setattr(hpcjob, "open", windows_open, raising=False)
    a.ds, a.cal, a.libs = ds, cal, libs
    a.w_bg_method.value = cal.bg_method
    a.nomad_ctx = {"url": m.url, "upload_id": "U1", "path": "raw/scan.nxs"}
    a.w_nm_token.value = TOKEN
    a.w_g_t0.value, a.w_g_fine.value, a.w_g_sdepth.value = 11.0, 3, 6.0
    a.w_g_nodes.value, a.w_g_maxn.value, a.w_g_chunk.value, a.w_g_email.value = 2, 2, 1, "x@example.org"
    a.w_g_tlen.value, a.w_g_spl_hx.value, a.w_g_epj.value = 6.5, 5.0, 3
    a._g_check()
    assert "✅ data set in NOMAD" in a.w_g_check.value and "constant thickness" in a.w_g_check.value
    a._g_prepare()
    assert "package stored" in a.w_g_status.value, a.w_g_status.value
    f = m.uploads["U1"]
    cfg = json.loads(f["hpc_jobs/f4d_scan/config.json"])
    assert cfg["nomad"]["upload_id"] == "U1" and cfg["nomad"]["folder"] == "hpc_jobs/f4d_scan"
    assert cfg["options"]["sigma_depth_pm"] == 6.0 and cfg["schedule"]["finest_epochs"] == 3
    assert cfg["schedule"]["mode"] == "spline" and cfg["schedule"]["tilt_length_nm"] == 6.5
    assert cfg["schedule"]["spline_spacing_cells"] == [3.0, 5.0] and not cfg["schedule"]["final_refine_tilt"]
    assert cfg["slurm"]["nodes"] == 2 and "PYTHONPATH" in cfg["slurm"]["env_setup"]
    assert cfg["dataset"] == "data/scan.nxs"
    assert "#SBATCH --gres=gpu:a10080gb:2" in f["hpc_jobs/f4d_scan/run_epoch.slurm"].decode()
    for n in ("run_epoch.slurm", "submit.sh", "config.json"):                  # Unix line ends, also from Windows
        assert b"\r" not in f["hpc_jobs/f4d_scan/" + n], n
    assert cfg["slurm"]["epochs_per_job"] == 3 and "EPJ=3" in f["hpc_jobs/f4d_scan/run_epoch.slurm"].decode()
    assert "--signal=B:USR1@900" in f["hpc_jobs/f4d_scan/run_epoch.slurm"].decode()
    assert "hpc_jobs/f4d_scan/total_counts.npy" in f and "hpc_jobs/f4d_scan/code/fit4dstem/ptycho.py" in f
    assert m.max_body <= m.limit
    script = base64.b64decode(a.w_g_cmd.value.split()[1]).decode()
    assert "DATA_PATH='raw/scan.nxs'" in script and "module load python/3.12.3 cuda/12.9.0" in script
    a.w_g_nodes.value = 3                                                      # more than the partition allows
    a._g_prepare()
    assert "at most 2" in a.w_g_status.value
