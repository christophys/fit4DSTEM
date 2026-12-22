"""Dashboard update without restarting NOMAD (solara_proxy): a second Solara server with the code of the overlay,
open sessions stay on the old one until they close."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fit4dstem_nomad.dashboards import solara_proxy as sp

NEEDS = ("solara", "uvicorn", "websockets", "httpx")


@pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in NEEDS), reason="needs " + ", ".join(NEEDS))
def test_update_keeps_open_sessions(tmp_path):
    # in a process of its own (see solara_update_scenario.py)
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("solara_update_scenario.py")), sp.__name__,
                        str(tmp_path)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout[-4000:] + r.stderr[-4000:]


def test_overlay_must_not_be_world_writable(tmp_path, monkeypatch):
    d = tmp_path / "o"
    d.mkdir()
    f = tmp_path / "current"
    f.write_text(str(d))
    monkeypatch.setenv("NOMAD_DASHBOARDS_OVERLAY", str(f))
    os.chmod(d, 0o755)
    os.chmod(f, 0o644)
    assert sp.read_overlay()[0] == str(d)
    os.chmod(f, 0o666)
    assert sp.read_overlay() == (None, 0)
    os.chmod(f, 0o644)
    os.chmod(d, 0o777)
    assert sp.read_overlay() == (None, 0)
    assert sp.solara_env("p:Page", {"PYTHONPATH": "/x"}, overlay="/o")["PYTHONPATH"] == os.pathsep.join(["/o", "/x"])
    assert sys.executable
