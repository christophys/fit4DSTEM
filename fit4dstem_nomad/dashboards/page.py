# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Solara page of the NOMAD dashboard: the fit4dstem app plus the user's NOMAD session.

The NOMAD login of the user (``Authorization`` cookie of the NOMAD GUI) is passed to the NOMAD import (tab 1) and
upload (tab 4): "this NOMAD" is preselected and no API token is needed.  The app runs in server mode: every session
has its own working folder (removed at the end of the session) and cannot browse other folders of the server.
"""
import os
import shutil
import tempfile
import time

import ipywidgets as W
import solara

from emingest.datasource import api_candidates as _api_candidates
from emingest.datasource import _h, nomad_token, public_api_url
from fit4dstem.app import App


def api_candidates(headers, root_path):
    """API URLs of this NOMAD (``FIT4DSTEM_NOMAD_API``, the app inside the server, the URL of the browser, the
    configuration): see :func:`emingest.datasource.api_candidates`."""
    return _api_candidates(headers, root_path, env_prefix="FIT4DSTEM")


def connect(app, token, candidates, banner, public_url=None):
    """Tab 1 (data source panel): "this NOMAD" with the login of the NOMAD GUI."""
    ok = app.source.use_this_nomad(token, candidates, public_url)
    if not token:
        banner.value = "<small>Not signed in to NOMAD: open the dashboard from the NOMAD GUI, or enter an API " \
                       "token in tab 1.</small>"
    elif not ok:
        banner.value = f"<small style='color:#b26a00'>NOMAD API not reachable from the app: " \
                       f"{app.source.w_conn.value}</small>"
    else:
        banner.value = ""                 # signed in: nothing to show above the title
    return ok and bool(token)


STALE_HOURS = float(os.environ.get("DASHBOARD_SESSION_MAX_AGE_H", "24"))


def _work_base():
    """Folder for the session folders: DASHBOARD_WORK_DIR, else NOMAD's tmp folder (.volumes/fs/tmp, on the data
    disk) -- not /tmp of the container, which lies on the (small) system disk with the Docker images --, else
    the system's temporary folder."""
    cands = [os.environ.get("DASHBOARD_WORK_DIR")]
    try:
        from nomad.config import config
        cands.append(os.path.join(config.fs.tmp, "dashboards"))
    except Exception:  # noqa: BLE001, S110
        pass
    for c in [x for x in cands if x]:
        try:
            os.makedirs(c, exist_ok=True)
            if os.access(c, os.W_OK):
                return os.path.abspath(c)
        except OSError:
            continue
    return tempfile.gettempdir()


def _newest(path):
    t = os.path.getmtime(path)
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                t = max(t, os.path.getmtime(os.path.join(root, f)))
            except OSError:
                pass
    return t


def remove_stale_sessions(base, prefix, max_age_h=None):
    """Remove session folders left behind (browser closed without ending the session, server restarted) that
    were not used for ``max_age_h`` hours.  Returns the removed paths."""
    max_age = 3600 * (STALE_HOURS if max_age_h is None else max_age_h)
    out = []
    try:
        names = os.listdir(base)
    except OSError:
        return out
    now = time.time()
    for n in names:
        p = os.path.join(base, n)
        if n.startswith(prefix) and os.path.isdir(p):
            try:
                if now - _newest(p) > max_age:
                    shutil.rmtree(p, ignore_errors=True)
                    out.append(p)
            except OSError:
                pass
    return out


def session_dir(prefix):
    """New folder for the files of one dashboard session (removed when the session ends; stale ones of earlier
    sessions are removed here)."""
    base = _work_base()
    remove_stale_sessions(base, prefix)
    return tempfile.mkdtemp(prefix=prefix, dir=base)

def is_secure(headers):
    """True if the browser uses https (or the app runs on this computer): only then may a password for the cluster
    be entered (tab 5, direct start)."""
    if _h(headers, "x-forwarded-proto").split(",")[0].strip() == "https":
        return True
    host = (_h(headers, "x-forwarded-host") or _h(headers, "host")).split(",")[0].strip().rsplit(":", 1)[0]
    return host in ("localhost", "127.0.0.1", "[::1]")


def make_app(cookies=None, headers=None, root_path=None, work_dir=None):
    data = os.environ.get("FIT4DSTEM_DATA") or work_dir
    split = lambda k: [v.strip() for v in os.environ.get(k, "").split(",") if v.strip()]  # noqa: E731
    app = App(data_dir=data, work_dir=work_dir, server_mode=True, secure=is_secure(headers),
              allowed_hosts=split("FIT4DSTEM_SSH_ALLOWED"),
              trusted_hosts=dict(v.split("=", 1) for v in split("FIT4DSTEM_SSH_HOSTKEYS") if "=" in v),
              cookies=cookies)
    banner = W.HTML()
    connect(app, nomad_token(cookies), api_candidates(headers, root_path), banner, public_api_url(headers, root_path))
    app.ui.children = (banner,) + tuple(app.ui.children)
    app._browse(app.data_dir)
    app._lib_refresh()
    return app


@solara.component
def Layout(children=[]):  # noqa: B006
    solara.Column(children=children, style={"padding": "4px 8px", "background": "transparent"})


@solara.component
def Page():
    cookies = solara.lab.cookies.value
    headers = solara.lab.headers.value
    from solara.server import settings

    def build():
        wd = session_dir("fit4dstem_")
        return make_app(cookies, headers, settings.main.root_path, work_dir=wd), wd

    app, wd = solara.use_memo(build, [])

    def cleanup():
        return lambda: shutil.rmtree(wd, ignore_errors=True)
    solara.use_effect(cleanup, [])
    solara.Title("fit4dstem")
    solara.display(app.ui)
