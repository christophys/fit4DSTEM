# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Dashboard session: no sign-in line above the title; uploaded files go into a NOMAD project (new or existing)
that also receives the results."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nomad_mock import TOKEN, MockNomad  # noqa: E402


@pytest.fixture
def mock(monkeypatch):
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    m = MockNomad()
    yield m
    m.server.shutdown()


def test_dashboard_project_for_uploads(mock, tmp_path, monkeypatch):
    pytest.importorskip("solara")
    pytest.importorskip("ipyvuetify")
    from emingest.datasource import NEW, THIS
    from fit4dstem_nomad.dashboards.page import make_app
    monkeypatch.setenv("FIT4DSTEM_NOMAD_API", mock.url)
    a = make_app({"Authorization": "Bearer " + TOKEN}, {}, "/nomad-oasis/dashboards/fit4dstem",
                 work_dir=str(tmp_path / "w"))
    assert a.ui.children[0].value == ""                       # no "Signed in to NOMAD as ..." line
    p = a.source
    assert p.box in a.tabs.children[0].children and p.w_inst.value == THIS and p.signed_in
    assert "Drop 4D-STEM data here" in p.w_drop.template
    assert p.w_proj.value == "U1" and NEW in [v for _l, v in p.w_proj.options]
    assert a.w_nm_upload.value == "U1" and a.w_nm_custom.value == mock.url
    f = tmp_path / "w" / "uploads" / "scan.h5"                  # where the panel puts transferred files
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"\x89HDF not really")
    p.w_proj.value = NEW
    p.w_proj_name.value = "STO 4D-STEM"
    stored = p.add_files([str(f)])
    uid = stored[str(f)]["upload_id"]
    assert uid != "U1" and mock.names[uid] == "STO 4D-STEM" and "4dstem_data/scan.h5" in mock.uploads[uid]
    assert a.w_nm_upload.value == uid                          # results go into the same project (tab 4)
    assert a._stored[str(f)]["path"] == "4dstem_data/scan.h5" and a.w_files.value == ("file", str(f))
    p.w_proj.value = "U1"
    assert a.w_nm_upload.value == "U1"
