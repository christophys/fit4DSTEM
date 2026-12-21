"""Tab 5, direct start: SSH login from the dashboard (host key first, password never stored), start script on the
cluster, queue, cancel; token for the cluster; Python environment; NOMAD and cluster work next to computations."""
import base64
import json
import os
import stat
import sys
import threading
import time

import pytest

paramiko = pytest.importorskip("paramiko")
from nomad_mock import TOKEN, MockNomad                                          # noqa: E402
from ssh_mock import MockCluster                                                 # noqa: E402

from fit4dstem import hpcjob as hj                                               # noqa: E402
from fit4dstem import nomad_hpc as nh                                            # noqa: E402
from fit4dstem.app import App                                                    # noqa: E402
from fit4dstem.submit import Cluster, SubmitError, UnknownHost, parse_address    # noqa: E402

SBATCH = """#!/bin/bash
echo "sbatch $*" >> $HOME/sbatch.log
echo 4711
"""
SQUEUE = """#!/bin/bash
echo "  4711 f4d_x_e01_S4seg_start RUNNING"
"""


@pytest.fixture
def cluster(tmp_path):
    home, b = tmp_path / "home", tmp_path / "bin"
    home.mkdir(), b.mkdir()
    venv = home / "venvs" / "fit4dstem" / "bin"                     # environment with this Python, pip stubbed
    venv.mkdir(parents=True)
    (venv / "activate").write_text(f'export PATH="{venv}:$PATH"\n')
    (venv / "python").write_text(f'#!/bin/bash\nif [ "$1" = -m ] && [ "$2" = pip ]; then echo pip-stub; exit 0; fi\n'
                                 f'exec {sys.executable} "$@"\n')
    for n, t in (("sbatch", SBATCH), ("squeue", SQUEUE), ("scancel", '#!/bin/bash\necho "scancel $*" >> $HOME/scancel.log\n')):
        (b / n).write_text(t)
    for p in [venv / "python", *b.iterdir()]:
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return MockCluster(home, b), home


def wait(app):
    for j in (app.job, app.job_hpc):
        if j.thread:
            j.thread.join(300)


def test_address():
    assert parse_address("https://u@hpc.example.org:2222/x") == ("hpc.example.org", 2222, "u")
    for bad in ("", "-oProxyCommand=x", "a b", "host;rm"):
        with pytest.raises(SubmitError):
            parse_address(bad, "u")


def test_host_key_is_checked_before_the_password_is_sent(cluster):
    srv, _ = cluster
    c = Cluster(srv.address, "koch")
    with pytest.raises(UnknownHost) as e:
        c.connect(srv.password)
    assert srv.passwords == []
    c.trusted[c.label] = e.value.fingerprint
    with pytest.raises(SubmitError, match="refused"):
        c.connect("wrong")
    assert c.connect(srv.password).run("cat; exit 3", b"hello\n") == (3, "hello")
    c.close()
    c.trusted[c.label] = "SHA256:other"
    with pytest.raises(UnknownHost, match="CHANGED"):
        c.connect(srv.password)


def test_one_time_code(tmp_path):
    srv = MockCluster(tmp_path, auth="keyboard-interactive")
    c = Cluster(srv.address, "koch")
    with pytest.raises(UnknownHost) as e:
        c.connect("x")
    c.trusted[c.label] = e.value.fingerprint
    assert c.connect(srv.password, "123456").connected


def test_scripts_reject_injection():
    with pytest.raises(ValueError):
        nh.bootstrap_script("a;rm -rf", "https://n", "U", "f", "U", "d", "t")
    with pytest.raises(ValueError):
        nh.bootstrap_script("a", "https://n", "U", "f", "U", "d", "t", modules="x; curl y")


def _stage(tmp_path, nomad, name="f4d_x"):
    """A minimal job folder stored in the mock NOMAD project (submit.sh calls the fake sbatch)."""
    job = tmp_path / "work" / name
    job.mkdir(parents=True)
    (job / "config.json").write_text("{}")
    (job / "submit.sh").write_text("#!/bin/bash\r\nmkdir -p logs; echo started > logs/f4d_x_e01_1.out\r\n"
                                   "sbatch --parsable run_epoch.slurm\r\n")                  # Windows line ends
    (job / "run_epoch.slurm").write_text("#!/bin/bash\r\necho epoch\r\n")
    nomad.uploads["U1"]["raw/scan.nxs"] = b"x" * 1000
    return hj.stage_in_nomad(str(job), nomad.url, TOKEN, "U1", "hpc_jobs/" + name, "U1", "raw/scan.nxs",
                             chunk_mb=1, log=lambda m: None, job_token=TOKEN)


def test_dashboard_starts_the_job_on_the_cluster(cluster, tmp_path):
    srv, home = cluster
    nomad = MockNomad()
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    r = _stage(tmp_path, nomad)
    assert r["token_kind"] == "the token entered for the cluster"
    assert not any(TOKEN.encode() in b for p, b in nomad.uploads["U1"].items() if p.startswith("hpc_jobs/"))
    a.staged = dict(r, name="f4d_x")
    a.w_g_shost.value, a.w_g_user.value, a.w_g_pass.value = srv.address, "koch", srv.password
    a.job_hpc.run(a._g_submit, err=lambda e: a._status(a.w_g_ssh, str(e), False))
    wait(a)
    assert "SHA256" in a.w_g_ssh.value and srv.passwords == []                 # fingerprint first, nothing sent
    assert a.w_g_trust.layout.display == ""
    a.w_g_trust.value = True
    a.job_hpc.run(a._g_submit, err=lambda e: a._status(a.w_g_ssh, str(e), False))
    wait(a)
    assert "started on" in a.w_g_ssh.value, a.w_g_ssh.value + a.w_g_out.value
    assert a.w_g_pass.value == "" and not any(TOKEN in c or srv.password in c for c in srv.commands)
    job = home / "fit4dstem_jobs" / "f4d_x"
    assert "sbatch --parsable run_epoch.slurm" in (home / "sbatch.log").read_text()
    assert b"\r" not in (job / "run_epoch.slurm").read_bytes()                # line ends repaired on the cluster
    assert oct(os.stat(job / ".nomad_token").st_mode)[-3:] == "600"
    assert not list((home / "fit4dstem_jobs").glob("start_*.sh"))             # the script with the token is gone
    a.job_hpc.run(a._g_queue)
    wait(a)
    assert "4711" in a.w_g_out.value and "started" in a.w_g_out.value, a.w_g_out.value
    a.job_hpc.run(a._g_cancel)
    wait(a)
    assert "cancelled 4711" in a.w_g_ssh.value and "scancel 4711" in (home / "scancel.log").read_text()
    a._g_logout()
    assert a.cluster is None


def test_no_password_without_https_and_only_allowed_hosts(tmp_path):
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"), server_mode=True, secure=False)
    with pytest.raises(SubmitError, match="https"):
        a._g_login()
    b = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"), allowed_hosts=["hpc.example.org"])
    b.w_g_shost.value, b.w_g_user.value, b.w_g_pass.value = "other.org", "me", "x"
    with pytest.raises(SubmitError, match="only connect to"):
        b._g_login()


def test_missing_ssh_library(tmp_path, monkeypatch):
    from emingest import hpc_ssh
    from fit4dstem import submit
    monkeypatch.setattr(submit, "has_ssh", lambda: False)
    monkeypatch.setattr(hpc_ssh, "has_ssh", lambda: False)        # the SSH session of the shared HPC block
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    assert any("paramiko" in getattr(w, "value", "") for w in a.w_g_lib.children)
    with pytest.raises(SubmitError, match="pip install paramiko"):
        Cluster("host", "me").connect("x")
    monkeypatch.setattr(submit, "install_ssh", lambda log: None)
    a.job_hpc.run(a._install_ssh)
    wait(a)
    assert "installed" in a.w_g_libst.value
    s = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"), server_mode=True)
    assert "administrators" in s.w_g_lib.children[0].value


def test_nomad_work_runs_next_to_a_computation(tmp_path):
    """A long computation here and a NOMAD transfer at the same time; a second computation has to wait."""
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    go, seen = threading.Event(), []

    def compute():
        while not go.wait(.02):
            a.job.progress(.5, "computing")
        seen.append("compute")
    a.job.run(compute)
    a.job_hpc.run(lambda: (time.sleep(.1), seen.append("nomad")))
    a.job_hpc.thread.join(10)
    assert seen == ["nomad"] and a.job.busy() and a.job_hpc.box.layout.display == ""
    a.job.run(lambda: seen.append("second"))
    assert "still running" in a.job.msg.value
    go.set()
    a.job.thread.join(10)
    assert seen == ["nomad", "compute"]


# ---------------------------------------------------------------------------------------------- tokens
DENIED = (403, {"detail": "Missing scopes: [<Scope.TOKENS_CREATE: 'tokens:create'>]"})
PATS, APP = ("POST", "auth/pats"), ("GET", "auth/app_token")


def jwt(hours):
    b = base64.urlsafe_b64encode(json.dumps({"exp": time.time() + 3600 * hours}).encode()).decode().rstrip("=")
    return "e30." + b + ".x"


def test_personal_token_with_upload_scopes_only():
    nomad, seen = MockNomad(), []

    def pats(q, body):
        seen.append(json.loads(body))
        return (200, {"raw_token": "PAT"}) if seen[-1]["expires_in_days"] <= 14 else (400, {"detail": "max 14"})
    nomad.extra[PATS] = pats
    assert nh.Api(nomad.url, TOKEN).job_token(30)[:2] == ("PAT", 14.0)
    assert seen[-1]["metadata"]["scopes"] == ["uploads:read", "uploads:write"]


def test_old_nomad_gives_app_token():
    nomad = MockNomad()
    nomad.extra[PATS] = lambda q, b: (404, {"detail": "Not Found"})
    nomad.extra[APP] = lambda q, b: (200, {"app_token": "APP"})
    assert nh.Api(nomad.url, TOKEN).job_token(30) == ("APP", 30.0, "app token")


def test_token_without_right_to_create_is_used_itself():
    nomad = MockNomad()
    nomad.extra[PATS] = nomad.extra[APP] = lambda q, b: DENIED
    assert nh.Api(nomad.url, TOKEN).job_token(30)[:2] == (TOKEN, None)


def test_short_login_gives_instructions(monkeypatch):
    a = nh.Api(MockNomad().url, jwt(1))

    def refuse(*x, **k):
        raise nh.TransferError("NOMAD refused the request (403): Missing scopes")
    monkeypatch.setattr(a, "request", refuse)
    with pytest.raises(nh.TransferError, match="uploads:write"):
        a.job_token(30)
    assert nh.token_days_left(jwt(48)) == pytest.approx(2, abs=.01)


def test_storing_waits_while_nomad_processes():
    """NOMAD answers a PUT at once and processes in the background; the next PUT would be refused meanwhile."""
    nomad = MockNomad()
    nomad.busy = 2
    api = nh.Api(nomad.url, TOKEN, retries=0)
    items = []
    for k in range(3):
        p = os.path.join(os.path.dirname(__file__), "nomad_mock.py")
        items.append((p, f"f{k}.py"))
    nh.push(api, "U1", items, "hpc_jobs/J", chunk_mb=0.001)
    assert all(f"hpc_jobs/J/f{k}.py" in nomad.uploads["U1"] for k in range(3))


# ---------------------------------------------------------------------------------------------- Python environment
def test_old_python_is_refused_or_replaced(tmp_path):
    """submit.sh submits nothing with Python 3.6; the start script makes a new environment with a suitable Python."""
    sub = hj.SUBMIT_SH.format(env_setup=f'source {tmp_path}/venv/bin/activate', job_name="f4d")
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text(f'export PATH="{venv}:$PATH"\n')
    (venv / "python").write_text('#!/bin/bash\n[ "$1" = --version ] && echo "Python 3.6.8"\n[ "$1" = --version ]\n')
    (venv / "python").chmod(0o755)
    (tmp_path / "submit.sh").write_text(sub)
    import subprocess
    r = subprocess.run(["bash", str(tmp_path / "submit.sh")], capture_output=True, text=True)
    assert r.returncode == 1 and "Python 3.6.8" in r.stdout and "Nothing was submitted" in r.stdout, r.stdout + r.stderr
    s = nh.bootstrap_script("win", "https://n", "U", "f", "U", "d", "t", venv=str(tmp_path / "venv"),
                            base=str(tmp_path / "jobs"))
    s = s[s.index('VENV="'):s.index('set +u; source "$VENV')]                    # only the part that makes the venv
    b = tmp_path / "bin"
    b.mkdir()
    (b / "python3.12").write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n')
    (b / "python3.12").chmod(0o755)
    r = subprocess.run(["bash", "-c", "set -euo pipefail; PY=python3\n" + s], capture_output=True, text=True,
                       env=dict(os.environ, PATH=f"{b}:{os.environ['PATH']}"))
    assert r.returncode == 0 and "too old" in r.stdout, r.stdout + r.stderr
    v = subprocess.run([str(venv / "python"), "-c", "import sys; print(sys.version_info >= (3, 10))"],
                       capture_output=True, text=True)
    assert v.stdout.strip() == "True" and len(list(tmp_path.glob("venv.old.*"))) == 1


def test_dashboard_deletes_the_data_of_a_finished_job(cluster, tmp_path):
    from test_cleanup import finished_job
    srv, home = cluster
    nomad = MockNomad()
    d, raw, _c = finished_job(home / "fit4dstem_jobs", nomad, name="j")
    a = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    a.staged = dict(name="j", script="")
    c = Cluster(srv.address, "koch")
    try:
        c.connect(srv.password)
    except UnknownHost as e:
        a.trusted[c.label] = e.fingerprint
    a.w_g_shost.value, a.w_g_user.value, a.w_g_pass.value = srv.address, "koch", srv.password
    a.job_hpc.run(a._g_clean, err=lambda e: a._status(a.w_g_ssh, str(e), False))
    wait(a)
    assert "deleted here" in a.w_g_ssh.value and "identical" in a.w_g_out.value, a.w_g_ssh.value + a.w_g_out.value
    assert not raw.exists() and not (d / "epochs").exists() and (d / "config.json").exists()
    a.job_hpc.run(a._g_clean, err=lambda e: a._status(a.w_g_ssh, str(e), False))
    wait(a)
    assert "deleted before" in a.w_g_ssh.value
