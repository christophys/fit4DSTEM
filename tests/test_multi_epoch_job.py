"""run_epoch.slurm: several epochs per job, continuation before the time limit (SLURM commands mocked)."""
import os
import shutil
import signal
import subprocess
import sys
import time

import pytest

from fit4dstem import hpcjob as hj

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or sys.platform.startswith("win"), reason="needs bash")

MOCK_PY = """#!/bin/bash
# python -m fit4dstem.hpcjob <cmd> config.json [--epoch E]
if [ "$1" = "-m" ] && [ "$2" = "fit4dstem.hpcjob" ]; then
  case "$3" in
    next) n=$(ls epochs/*/summary.json 2>/dev/null | wc -l)
          if [ $n -ge $N_EPOCHS ]; then echo "$((N_EPOCHS + 1)) $N_EPOCHS"; else echo "1 $N_EPOCHS"; fi;;
    label) echo "L";;
    jobend) echo $(( $(date +%s) + JOB_LEFT ));;
    *) echo "py $3 ${@:4}" >> calls.log;;
  esac
  exit 0
fi
exec "$REAL_PY" "$@"
"""
MOCK_SRUN = """#!/bin/bash
echo "srun $*" >> calls.log
args="$*"
if [[ "$args" == *" phase "* ]]; then sleep ${PHASE_SLEEP:-0}; fi
if [[ "$args" == *" phase "* ]] && [ -n "${FAIL_EPOCH:-}" ] && [[ "$args" == *"--epoch $FAIL_EPOCH "* ]]; then exit 3; fi
if [[ "$args" == *" report "* ]]; then
  e=$(echo "$args" | sed -E 's/.*--epoch ([0-9]+).*/\\1/'); d=epochs/$(printf e%02d $e)_L; mkdir -p $d; echo {} > $d/summary.json
fi
exit 0
"""
MOCK_SBATCH = """#!/bin/bash
echo "sbatch $*" >> calls.log
env | grep -c '^SLURM_' >> sbatch_env.log
echo 4242
"""


def _job(tmp_path, epochs_per_job=0, min_start=1200, signal_s=900):
    fmt = dict(job_name="f4d", partition="p", nodes=1, tasks_per_node=1, gpus_per_node=1, gres_type="",
               cpus_per_task=1, mem_per_cpu="1G", time="1:00:00", account_line="", email="", tasks_per_gpu=1,
               ntasks=1, env_setup="", epochs_per_job=epochs_per_job, signal_seconds=signal_s,
               min_start_seconds=min_start, max_continuations=30, epochs_per_job_text="x")
    (tmp_path / "run_epoch.slurm").write_text(hj.EPOCH_SLURM.format(**fmt))
    b = tmp_path / "bin"
    b.mkdir()
    for name, txt in (("python", MOCK_PY), ("srun", MOCK_SRUN), ("sbatch", MOCK_SBATCH),
                      ("scontrol", "#!/bin/bash\nexit 0\n")):
        (b / name).write_text(txt)
        (b / name).chmod(0o755)
    env = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", REAL_PY=sys.executable, SLURM_SUBMIT_DIR=str(tmp_path),
               SLURM_JOB_ID="77", SLURM_CPUS_PER_TASK="1", SLURM_NTASKS="1", EPOCH="1", N_EPOCHS="5",
               JOB_LEFT="100000", PHASE_SLEEP="0")
    return env


def _run(tmp_path, env, **kw):
    p = subprocess.run(["bash", "run_epoch.slurm"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
                       **kw)
    calls = (tmp_path / "calls.log").read_text() if (tmp_path / "calls.log").exists() else ""
    return p, calls


def test_all_epochs_in_one_job(tmp_path):
    env = _job(tmp_path)
    p, calls = _run(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert calls.count(" report ") == 5 and "sbatch" not in calls
    assert "5 epoch(s)" in p.stdout
    assert "py clean config.json --auto" in calls                 # all done: free the space (if chosen)


def test_finished_job_does_nothing(tmp_path):
    from fit4dstem import nomad_hpc as nh
    env = _job(tmp_path)
    shutil.copy(nh.__file__, tmp_path / "nomad_hpc.py")
    c = dict(schedule=dict(finest_epochs=3), slurm=dict(job_name="f4d"))
    (tmp_path / "config.json").write_text(__import__("json").dumps(c))
    (tmp_path / "cleaned.json").write_text(__import__("json").dumps(dict(settings=nh._settings(c))))
    p, calls = _run(tmp_path, env)
    assert p.returncode == 0 and "is finished" in p.stdout and "srun" not in calls, p.stdout + p.stderr


def test_continuation_when_time_runs_short(tmp_path):
    env = _job(tmp_path)
    env["JOB_LEFT"] = "600"                      # less than min_start after the first epoch
    p, calls = _run(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert calls.count(" report ") == 1          # the first epoch always runs
    assert " clean " not in calls                # not finished: nothing is deleted
    sb = [c for c in calls.splitlines() if c.startswith("sbatch")]
    assert len(sb) == 1 and "EPOCH=2,LAST=5,CONT=1" in sb[0] and "afterany:77" in sb[0]
    assert (tmp_path / "sbatch_env.log").read_text().strip() == "0"     # no SLURM_* variables leak into sbatch


def test_epochs_per_job_and_skip_done(tmp_path):
    env = _job(tmp_path, epochs_per_job=2)
    os.makedirs(tmp_path / "epochs" / "e02_L")
    (tmp_path / "epochs" / "e02_L" / "summary.json").write_text("{}")
    p, calls = _run(tmp_path, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "report config.json --epoch 2" not in calls
    assert calls.count(" report ") == 2          # epochs 1 and 3
    assert "EPOCH=4,LAST=5" in calls


def test_usr1_submits_continuation_and_keeps_working(tmp_path):
    env = _job(tmp_path)
    env["PHASE_SLEEP"] = "3"
    env["N_EPOCHS"] = "1"
    proc = subprocess.Popen(["bash", "run_epoch.slurm"], cwd=tmp_path, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    time.sleep(1.5)
    proc.send_signal(signal.SIGUSR1)
    out, _ = proc.communicate(timeout=60)
    calls = (tmp_path / "calls.log").read_text()
    assert proc.returncode == 0, out
    sb = [c for c in calls.splitlines() if c.startswith("sbatch")]
    assert len(sb) == 1 and "EPOCH=1,LAST=1" in sb[0], calls     # continuation of the interrupted epoch
    assert calls.count(" report ") == 1          # the running step was not aborted


def test_failure_stops_without_continuation(tmp_path):
    env = _job(tmp_path)
    env["FAIL_EPOCH"] = "2"
    p, calls = _run(tmp_path, env)
    assert p.returncode != 0
    assert calls.count(" report ") == 1 and "sbatch" not in calls
    assert "mailinfo" in calls and "--failed" in calls


def test_job_end_time(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", "2000000000")
    assert hj.job_end_time({}) == 2000000000
    monkeypatch.delenv("SLURM_JOB_END_TIME")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert hj.job_end_time({"slurm": {"time": "1-02:00:00"}}, now=0) == 93600
    assert hj._seconds("45:10") == 2710 and hj._seconds("90") == 5400 and hj._seconds("UNLIMITED") is None
