# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""The fit4dstem app: four tabs (load, calibrate, fit, export) as an ipywidgets GUI.

Runs in Jupyter, Voila (``voila notebooks/fit4dstem_app.ipynb``), Solara (``solara run webapp/solara_app.py``) and as
a NOMAD dashboard (``fit4dstem_nomad``).  Long computations run in a background thread with progress, remaining time
and a stop button.  Figures are rendered to PNG (identical everywhere).
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
import shutil
import threading
import time
import traceback

import ipywidgets as W
import numpy as np

from . import __version__
from . import calibration as calm
from . import crystal as cr
from . import depth as dp
from . import eln
from . import fitting as fm
from . import io as fio
from . import layers as ly
from . import monotonic as mo
from . import transfer as tf
from . import supercell as scm
from . import ptycho as ptm
from . import constraints as cs
from . import multislice as ms
from . import nxem
from . import plots
from . import reference as ref
from . import strain as st
from .nomad import NOMAD_URLS, NomadClient, NomadError, default_results_folder

_S = {"description_width": "150px"}
# layouts are widgets too: one new instance per use (a shared module-level instance belongs to no
# session in a multi-user server such as Solara and shows "widget model not found")


def _L():
    return W.Layout(width="420px")


def _LS():
    return W.Layout(width="260px")


def _html_ok(msg, ok=True):
    col = "green" if ok else "#b00020"
    return f"<span style='color:{col}'>{msg}</span>"


class Job:
    """Runs a function in a background thread with a progress bar, remaining time and a stop button.  One Job runs
    one thing at a time; the dashboard has two (computations here, and NOMAD / cluster transfers), which can run at
    the same time."""

    def __init__(self, name="", hidden=False):
        self.bar = W.FloatProgress(min=0, max=1, layout=W.Layout(width="420px"))
        self.msg = W.HTML()
        self.stop_btn = W.Button(description="stop", icon="stop", button_style="danger", disabled=True,
                                 layout=W.Layout(width="90px"))
        self.stop_btn.on_click(lambda _: self._stop())
        self._stop_flag = False
        self.thread = None
        self.box = W.HBox(([W.HTML(f"<b>{name}</b>", layout=W.Layout(width="150px"))] if name else [])
                          + [self.bar, self.stop_btn, self.msg])
        self.box.layout.display = "none" if hidden else ""
        self.t0 = 0

    def _stop(self):
        self._stop_flag = True
        self.msg.value = "stopping ..."

    def stopped(self):
        return self._stop_flag

    def progress(self, f, text=""):
        self.bar.value = float(np.clip(f, 0, 1))
        el = time.time() - self.t0
        self.msg.value = f"<small>{text} ({el:.0f} s)</small>"

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def run(self, fn, done=None, err=None, block=False):
        self.box.layout.display = ""
        if self.busy():
            self.msg.value = _html_ok("still running: wait, or press stop", False)
            return
        self._stop_flag = False
        self.stop_btn.disabled = False
        self.bar.value = 0
        self.t0 = time.time()

        def target():
            try:
                out = fn()
                if done:
                    done(out)
                self.msg.value = f"<small>done ({time.time() - self.t0:.0f} s)</small>"
                self.bar.value = 1
            except InterruptedError:
                self.msg.value = _html_ok("stopped", False)
            except Exception as ex:  # noqa: BLE001
                self.msg.value = _html_ok(f"error: {ex}", False)
                if err:
                    err(ex)
                traceback.print_exc()
            finally:
                self.stop_btn.disabled = True
        if block:
            target()
        else:
            self.thread = threading.Thread(target=target, daemon=True)
            self.thread.start()


class App:
    """The GUI.  ``data_dir``: folder shown in the file browser (and searched for libraries); ``work_dir``: where
    results are written; ``server_mode``: no access to other folders of the server (NOMAD dashboard)."""

    def __init__(self, data_dir=None, work_dir=None, server_mode=False, secure=True, allowed_hosts=None,
                 trusted_hosts=None):
        self.data_dir = os.path.abspath(data_dir or os.getcwd())
        self.work_dir = os.path.abspath(work_dir or os.path.join(os.getcwd(), "fit4dstem_results"))
        os.makedirs(self.work_dir, exist_ok=True)
        self.server_mode = server_mode
        # direct start on the cluster (tab 5): only through https, only to these hosts (empty: any), host keys
        self.secure, self.allowed_hosts, self.trusted = secure, list(allowed_hosts or []), dict(trusted_hosts or {})
        self.cluster = self.staged = None
        env = self._env_lib_dirs()
        self.lib_dir = env[0] if env else (self.work_dir if server_mode else self.data_dir)
        self.session_libs = {}           # name -> Library built / uploaded / loaded in this session
        self.ds = None
        self.ds_ref = None
        self.cal = None
        self.libs = {}
        self.model = None
        self.result = None
        self.result_fitter = None          # fitter (model, options) that produced self.result
        self.mapfitter = None
        self.vimg = None                   # virtual image (total counts) of the specimen data
        self.line_avg = None               # layers.LineAverages
        self.line_result = None            # layers.LineResult
        self.line_fitter = None
        self.line_reds = {}
        self.coarse_frames = None
        self.coarse_meas = None
        self.zone_cands = []
        self.zone_note = ""
        self.ref_centres = None
        self.descan = None
        self.deflection = None
        self.strain = None
        self.depth_results = []
        self.generated_files = []
        self.nomad_ctx = {}
        # two things can run at the same time: computations on the data here, and NOMAD / cluster transfers
        self.job = Job("computation here")
        self.job_hpc = Job("NOMAD, cluster", hidden=True)
        self.log_box = W.Textarea(layout=W.Layout(width="98%", height="110px"))
        self._build()
        self._lib_dir_note()

    # ================================================================== helpers
    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + str(msg)
        self.log_box.value = (line + "\n" + self.log_box.value)[:20000]

    def _status(self, w, msg, ok=True):
        w.value = _html_ok(msg, ok)

    def _img(self, width="480px"):
        return W.Image(format="png", layout=W.Layout(width=width))

    # ================================================================== layout
    def _build(self):
        self.tabs = W.Tab(children=[self._tab_load(), self._tab_calibrate(), self._tab_fit(), self._tab_export(),
                                    self._tab_gpu()])
        for i, t in enumerate(("1 Load", "2 Calibrate", "3 Fit maps", "4 Export", "5 GPU cluster")):
            self.tabs.set_title(i, t)
        head = W.HTML(f"<h3 style='margin:4px 0'>fit4dstem {__version__} – 4D-STEM CBED maps of ferroelectric "
                      f"superlattices</h3><small>thickness · tilt · Ti displacement · strain · field · NXem/NOMAD"
                      f"</small>")
        self.ui = W.VBox([head, self.tabs, self.job.box, self.job_hpc.box, W.HTML("<b>log</b>"), self.log_box])

    # ================================================================== tab 1
    def _tab_load(self):
        self.w_dir = W.Text(value=self.data_dir, description="folder", style=_S, layout=W.Layout(width="560px"),
                            disabled=self.server_mode)
        self.w_files = W.Select(options=[], rows=8, layout=W.Layout(width="560px"))
        self.w_up = W.Button(description="up", icon="level-up", layout=W.Layout(width="70px"),
                             disabled=self.server_mode)
        self.w_refresh = W.Button(description="list", icon="refresh", layout=W.Layout(width="80px"))
        self.w_up.on_click(lambda _: self._browse(os.path.dirname(self.w_dir.value)))
        self.w_refresh.on_click(lambda _: self._browse(self.w_dir.value))
        self.w_files.observe(self._file_select, names="value")
        self.w_dsp = W.Dropdown(options=[("(auto)", "")], description="4D dataset", style=_S, layout=_L())
        self.w_bin = W.BoundedIntText(value=1, min=1, max=16, description="detector binning", style=_S, layout=_LS())
        self.w_open = W.Button(description="open as specimen data", icon="folder-open", button_style="primary",
                               layout=W.Layout(width="220px"))
        self.w_open_ref = W.Button(description="open as vacuum reference", icon="folder-open",
                                   layout=W.Layout(width="220px"))
        self.w_open.on_click(lambda _: self._open_local(False))
        self.w_open_ref.on_click(lambda _: self._open_local(True))
        self.w_info = W.HTML()
        self.w_info_ref = W.HTML()
        # metadata (from the file, editable)
        self.w_E = W.FloatText(value=60.0, description="high tension (kV)", style=_S, layout=_LS())
        self.w_alpha = W.FloatText(value=4.0, description="conv. semi-angle (mrad)", style=_S, layout=_LS())
        self.w_step = W.FloatText(value=0.2, description="scan step (nm)", style=_S, layout=_LS())
        self.w_gain = W.FloatText(value=1.0, description="counts per electron", style=_S, layout=_LS())
        self.w_zone = W.Dropdown(options=list(cr.ZONES), value="[110]", description="zone axis", style=_S,
                                 layout=_LS())
        self.w_zone.observe(lambda ch: self.cal is not None and self._update_zone_candidates(), names="value")
        mats = []
        self.w_mat = {}
        for name, m in cr.MATERIALS.items():
            a = W.FloatText(value=m.a, description=f"{name} a (Å)", style=_S, layout=_LS())
            c = W.FloatText(value=m.c, description=f"{name} c (Å)", style=_S, layout=_LS())
            self.w_mat[name] = (a, c)
            mats.append(W.HBox([a, c]))
        # preview
        self.w_prev_n = W.BoundedIntText(value=6, min=1, max=64, description="preview: n x n frames", style=_S,
                                         layout=_LS())
        self.w_prev = W.Button(description="preview", icon="eye")
        self.w_prev.on_click(lambda _: self._preview())
        self.w_prev_img = self._img("420px")
        self.w_vimg = self._img("420px")
        # NOMAD
        nomad = self._nomad_box()
        upload = self._upload_box()
        return W.VBox([
            W.HTML("<b>Local files</b> (HDF5, NeXus/NXem, Nion Swift .h5/.ndata, .npy, other formats via "
                   "RosettaSciIO). Data are read lazily: only the frames needed are loaded."),
            W.HBox([self.w_dir, self.w_up, self.w_refresh]), self.w_files, upload,
            W.HBox([self.w_dsp, self.w_bin]), W.HBox([self.w_open, self.w_open_ref]), self.w_info, self.w_info_ref,
            nomad,
            W.HTML("<b>Acquisition parameters</b> (read from the file where available; please check)"),
            W.HBox([self.w_E, self.w_alpha]), W.HBox([self.w_step, self.w_gain]), self.w_zone, *mats,
            W.HBox([self.w_prev_n, self.w_prev]), W.HBox([self.w_prev_img, self.w_vimg]),
        ])

    def _upload_box(self):
        """Upload from the user's computer (server mode: Solara / NOMAD dashboard): chunked transfer with progress
        into the session folder; the file then appears in the list above (open it as specimen or reference)."""
        from .nomad_project import ProjectPicker, upload_button
        self.w_upload_progress = W.HTML()
        self.w_upload = None
        self._stored = {}
        self.project = ProjectPicker(folder="4dstem_data", on_change=self._project_changed)
        if not self.server_mode:
            return W.VBox([])
        self.w_upload = upload_button(accept=",".join(fio.EXTENSIONS), label="Upload 4D-STEM data file(s)")
        if self.w_upload is None:                          # ipyvuetify not available
            return W.VBox([])
        self.w_upload.observe(lambda ch: ch["new"] and threading.Thread(
            target=self._stream_job, args=(list(ch["new"]),), daemon=True).start(), names="file_info")
        return W.VBox([self.project.box,
                       W.HBox([W.HTML("<b>From your computer:</b>", layout=W.Layout(width="150px")),
                               W.Box([self.w_upload], layout=W.Layout(width="400px"))]),
                       W.HTML("<small>transferred in chunks (no size limit); for data sets of many GB, loading "
                              "lazily from a NOMAD upload (below) is faster</small>"), self.w_upload_progress])

    def _project_changed(self, upload_id):
        """The chosen NOMAD project is also where the results go (tab 4)."""
        if upload_id:
            self.w_nm_upload.value = upload_id
        if hasattr(self, "w_lib"):
            self._lib_refresh()

    def _store_in_project(self, paths):
        """Put the uploaded files into the chosen NOMAD project (a new one is created if chosen).
        Returns (result of ProjectPicker.store or None, error message)."""
        if not self.project.connected or not paths:
            return None, ""
        t0 = time.time()

        def prog(sent, size):
            self.w_upload_progress.value = (
                f"<span style='color:#1565c0'>storing in the NOMAD project: {100 * sent / max(size, 1):.0f} % "
                f"({sent / 1e6:.1f} of {size / 1e6:.1f} MB, {sent / max(time.time() - t0, 1e-3) / 1e6:.1f} "
                f"MB/s)</span>")
        try:
            r = self.project.store(paths, progress=prog, tmp_dir=self.work_dir,
                                   default_name=os.path.splitext(os.path.basename(paths[0]))[0])
        except Exception as e:  # noqa: BLE001
            return None, str(e)
        if r:
            self._project_changed(r["upload_id"])
            for p, up in zip(paths, r["paths"]):
                self._stored[os.path.abspath(p)] = {"url": r["url"], "upload_id": r["upload_id"], "path": up}
        return r, ""

    def _stream_job(self, info, chunk=8 << 20):
        files = self.w_upload.get_files(timeout=300)
        total = sum(int(f["size"]) for f in info) or 1
        done, t0 = 0, time.time()
        dest = os.path.join(self.work_dir, "uploads")
        os.makedirs(dest, exist_ok=True)
        paths = []
        try:
            for k, f in enumerate(files):
                name = os.path.basename(f["name"]) or f"upload_{k}"
                size, got = int(f["size"]), 0
                path = os.path.join(dest, name)
                with open(path, "wb") as fo:
                    while got < size:
                        b = f["file_obj"].read(min(chunk, size - got))
                        if not b:
                            break
                        fo.write(b)
                        got += len(b)
                        done += len(b)
                        rate = done / max(time.time() - t0, 1e-3) / 1e6
                        self.w_upload_progress.value = (
                            f"<span style='color:#1565c0'>⬆ uploading <b>{html.escape(name)}</b>"
                            f"{f' ({k + 1} of {len(files)})' if len(files) > 1 else ''}: {100 * got / max(size, 1):.0f} % "
                            f"({got / 1e6:.1f} of {size / 1e6:.1f} MB, {rate:.1f} MB/s)</span>"
                            f"<progress value='{done}' max='{total}' style='width:300px;margin-left:8px'></progress>")
                if got != size:
                    raise IOError(f"transfer of {name} incomplete ({got} of {size} bytes)")
                paths.append(path)
        except Exception as e:  # noqa: BLE001
            self.w_upload_progress.value = f"<span style='color:crimson'>upload failed: {html.escape(repr(e))}</span>"
            return
        stored, err = self._store_in_project(paths)
        self._browse(dest)
        if paths:
            self.w_files.value = ("file", paths[-1])
        where = ""
        if err:
            where = f"<br><span style='color:crimson'>not stored in NOMAD: {html.escape(err)}</span>"
        elif stored:
            where = (f"<br><span style='color:green'>stored in NOMAD project <a href='{stored['gui_url']}' "
                     f"target='_blank' rel='noopener'>{html.escape(stored['upload_id'])}</a>/"
                     f"{html.escape(stored['folder'])}; the results go there too (tab 4)</span>")
        self.w_upload_progress.value = (
            f"<span style='color:green'>✔ uploaded {html.escape(', '.join(os.path.basename(p) for p in paths))} "
            f"({total / 1e6:.1f} MB in {time.time() - t0:.0f} s) — selected above: press <i>open as specimen data</i> "
            f"or <i>open as vacuum reference</i></span>" + where)
        self.log("uploaded " + ", ".join(paths))

    def _browse(self, path):
        if self.server_mode and not os.path.abspath(path).startswith(self.data_dir) and \
                not os.path.abspath(path).startswith(self.work_dir):
            path = self.data_dir
        self.w_dir.value = path
        try:
            items = sorted(os.listdir(path))
        except OSError as e:
            self.log(str(e))
            return
        opts = [(f"📁 {n}", ("dir", os.path.join(path, n))) for n in items if os.path.isdir(os.path.join(path, n))]
        for n in items:
            p = os.path.join(path, n)
            if os.path.isfile(p) and n.lower().endswith(fio.EXTENSIONS):
                opts.append((f"📄 {n}  ({os.path.getsize(p) / 1e9:.2f} GB)", ("file", p)))
        self._browsing = True
        self.w_files.options = opts
        self.w_files.value = None
        self._browsing = False

    def _file_select(self, ch):
        v = ch["new"]
        if not v or getattr(self, "_browsing", False):
            return
        if v[0] == "dir":
            self._browse(v[1])
            return
        p = v[1]
        opts = [("(auto)", "")]
        if p.lower().endswith((".h5", ".hdf5", ".nxs", ".nx", ".emd", ".hdf")):
            try:
                opts += [(f"{a}  {tuple(s)}", a) for a, s in fio.list_4d_datasets(p)]
            except Exception as e:  # noqa: BLE001
                self.log(f"cannot list {p}: {e}")
        self.w_dsp.options = opts

    def _apply_meta(self, ds):
        m = ds.meta
        if m.get("energy_eV"):
            self.w_E.value = round(m["energy_eV"] / 1e3, 3)
        if m.get("convergence_mrad"):
            self.w_alpha.value = round(m["convergence_mrad"], 3)
        if m.get("scan_step_nm"):
            self.w_step.value = float(m["scan_step_nm"][0])

    def _open_local(self, is_ref):
        v = self.w_files.value
        if not v or v[0] != "file":
            self.log("select a file first")
            return
        try:
            ds = fio.open_dataset(v[1], self.w_dsp.value or None, det_bin=self.w_bin.value)
        except Exception as e:  # noqa: BLE001
            self.log(f"cannot open {v[1]}: {e}")
            return
        if not is_ref:
            # the file may also be in a NOMAD project (uploaded in this session); else it is a local file only
            self.nomad_ctx = dict(getattr(self, "_stored", {}).get(os.path.abspath(v[1])) or {})
        self._set_dataset(ds, is_ref)

    def _set_dataset(self, ds, is_ref):
        if is_ref:
            if self.ds_ref is not None:
                self.ds_ref.close()
            self.ds_ref = ds
            self.w_info_ref.value = "<b>reference:</b> " + ds.describe()
            self.log("vacuum reference: " + ds.describe())
        else:
            if self.ds is not None:
                self.ds.close()
            self.ds = ds
            self._apply_meta(ds)
            self.w_info.value = "<b>specimen:</b> " + ds.describe()
            self.log("specimen data: " + ds.describe())
            self.cal = None
            self.result = None

    def _preview(self):
        if self.ds is None:
            self.log("open a data set first")
            return
        ds = self.ds

        def work():
            pos = fio.coarse_positions(ds.scan_shape, self.w_prev_n.value)
            fr = ds.frames(pos)
            mean = fr.mean(0)
            self.w_prev_img.value = plots.pattern(mean, title=f"mean of {len(pos)} frames")
            # coarse virtual image: total counts
            sy, sx = ds.scan_shape
            vi = np.full((sy, sx), np.nan)
            for (iy, ix), f in zip(pos, fr):
                vi[iy, ix] = f.sum()
            ys = sorted({p[0] for p in pos})
            xs = sorted({p[1] for p in pos})
            small = np.array([[vi[y, x] for x in xs] for y in ys])
            self.w_vimg.value = plots.maps([("total counts (coarse sample)", small, "gray", None)], ncols=1)
            return pos
        self.job.run(work)

    # ------------------------------------------------------------------ NOMAD (tab 1 and 4)
    def _nomad_box(self):
        lay = W.Layout(width="440px")
        self.w_nm_url = W.Dropdown(options=[("nomad-lab.eu (production)", "production"),
                                            ("nomad-lab.eu (test)", "test"), ("Oasis: API URL →", "custom")],
                                   value="production", description="NOMAD", style=_S, layout=lay)
        self.w_nm_custom = W.Text(placeholder="https://your-oasis/nomad-oasis/api/v1", description="API URL",
                                  style=_S, layout=lay)
        self.w_nm_token = W.Password(placeholder="kept for this session only", description="API token", style=_S,
                                     layout=lay)
        self.w_nm_upload = W.Text(placeholder="upload ID", description="upload ID", style=_S, layout=lay)
        self.w_nm_my = W.Button(description="my uploads", icon="list")
        self.w_nm_uploads = W.Dropdown(options=[], layout=W.Layout(width="330px"))
        self.w_nm_uploads.observe(lambda ch: ch["new"] and setattr(self.w_nm_upload, "value", ch["new"]),
                                  names="value")
        self.w_nm_my.on_click(lambda _: self._nm_list_uploads())
        self.w_nm_path = W.Text(description="folder", style=_S, layout=lay)
        self.w_nm_browse = W.Button(description="list files", icon="folder-open")
        self.w_nm_up = W.Button(description="up", icon="level-up", layout=W.Layout(width="70px"))
        self.w_nm_list = W.Select(options=[], rows=7, layout=W.Layout(width="640px"))
        self.w_nm_browse.on_click(lambda _: self._nm_browse())
        self.w_nm_up.on_click(lambda _: (setattr(self.w_nm_path, "value", "/".join(
            self.w_nm_path.value.strip("/").split("/")[:-1])), self._nm_browse()))
        self.w_nm_list.observe(self._nm_select, names="value")
        self.w_nm_lazy = W.Button(description="open lazily (specimen)", icon="cloud", button_style="primary",
                                  layout=W.Layout(width="210px"),
                                  tooltip="read only the frames needed with HTTP range requests (HDF5/NeXus/Nion .h5)")
        self.w_nm_lazy_ref = W.Button(description="open lazily (reference)", icon="cloud",
                                      layout=W.Layout(width="210px"))
        self.w_nm_dl = W.Button(description="download file", icon="download", layout=W.Layout(width="150px"),
                                tooltip="download (e.g. libraries, small files) into the work folder")
        self.w_nm_lazy.on_click(lambda _: self._nm_open(False))
        self.w_nm_lazy_ref.on_click(lambda _: self._nm_open(True))
        self.w_nm_dl.on_click(lambda _: self._nm_download())
        self.w_nm_status = W.HTML()
        box = W.VBox([W.HTML("Data on NOMAD (production, test server or another Oasis): an <b>API token</b> (NOMAD "
                             "user menu → API tokens, read/write uploads) and the <b>upload ID</b>. Large files are "
                             "read lazily with HTTP range requests (only the frames needed are transferred)."),
                      W.HBox([self.w_nm_url, self.w_nm_custom]), W.HBox([self.w_nm_token, self.w_nm_upload]),
                      W.HBox([self.w_nm_my, self.w_nm_uploads]), W.HBox([self.w_nm_path, self.w_nm_up,
                                                                         self.w_nm_browse]),
                      self.w_nm_list, W.HBox([self.w_nm_lazy, self.w_nm_lazy_ref, self.w_nm_dl]), self.w_nm_status])
        acc = W.Accordion(children=[box])
        acc.set_title(0, "load from NOMAD (Oasis)")
        acc.selected_index = None
        return acc

    def _nm_client(self):
        url = self.w_nm_custom.value.strip() if self.w_nm_url.value == "custom" else self.w_nm_url.value
        return NomadClient(url, self.w_nm_token.value, opener=getattr(self, "_nm_opener", None))

    def _nm_list_uploads(self):
        try:
            ups = self._nm_client().uploads()
        except NomadError as e:
            self._status(self.w_nm_status, str(e), False)
            return
        self.w_nm_uploads.options = [(f"{n or '(no name)'} · {u}" + (" · published" if p else ""), u)
                                     for u, n, p in ups]
        self._status(self.w_nm_status, f"{len(ups)} upload(s)")

    def _nm_browse(self):
        uid = self.w_nm_upload.value.strip()
        if not uid:
            self._status(self.w_nm_status, "enter an upload ID", False)
            return
        try:
            items = self._nm_client().listdir(uid, self.w_nm_path.value.strip("/"))
        except NomadError as e:
            self._status(self.w_nm_status, str(e), False)
            return
        base = self.w_nm_path.value.strip("/")
        opts = []
        for name, is_file, size in sorted(items, key=lambda t: (t[1], t[0].lower())):
            p = f"{base}/{name}" if base else name
            if not is_file:
                opts.append((f"📁 {name}", ("dir", p)))
            else:
                opts.append((f"📄 {name}   ({(size or 0) / 1e9:.2f} GB)", ("file", p)))
        self._nm_browsing = True
        self.w_nm_list.options = opts
        self.w_nm_list.value = None
        self._nm_browsing = False
        self._status(self.w_nm_status, f"{len(opts)} item(s) in /{base}")

    def _nm_select(self, ch):
        v = ch["new"]
        if v and v[0] == "dir" and not getattr(self, "_nm_browsing", False):
            self.w_nm_path.value = v[1]
            self._nm_browse()

    def _nm_open(self, is_ref):
        v = self.w_nm_list.value
        uid = self.w_nm_upload.value.strip()
        if not v or v[0] != "file":
            self._status(self.w_nm_status, "select a file", False)
            return

        def work():
            cl = self._nm_client()
            ds = fio.open_remote(cl, uid, v[1], det_bin=self.w_bin.value)
            self.nomad_ctx = {"url": cl.url, "upload_id": uid, "path": v[1]}
            self._set_dataset(ds, is_ref)
            self._status(self.w_nm_status, f"opened lazily from NOMAD upload {uid}: {v[1]}")
        self.job.run(work, err=lambda e: self._status(self.w_nm_status, str(e), False))

    def _nm_download(self):
        v = self.w_nm_list.value
        uid = self.w_nm_upload.value.strip()
        if not v or v[0] != "file":
            self._status(self.w_nm_status, "select a file", False)
            return

        def work():
            local = self._nm_client().download(uid, v[1], os.path.join(self.work_dir, "nomad_downloads"))
            self._status(self.w_nm_status, f"downloaded to {local}")
            self.log(f"downloaded {v[1]} -> {local}")
            self._lib_refresh()
        self.job_hpc.run(work, err=lambda e: self._status(self.w_nm_status, str(e), False))

    # ================================================================== tab 2
    def _tab_calibrate(self):
        self.w_coarse_n = W.BoundedIntText(value=12, min=2, max=64, description="coarse sample n x n", style=_S,
                                           layout=_LS())
        self.w_r = W.FloatText(value=0.0, description="disc radius (px, 0 = auto)", style=_S, layout=_LS())
        self.w_find = W.Button(description="1 read coarse sample + find lattice", icon="search",
                               button_style="primary", layout=W.Layout(width="300px"))
        self.w_find.on_click(lambda _: self._find_lattice())
        self.w_dist_order = W.Dropdown(options=[("none", 0), ("2", 2), ("3", 3), ("4", 4), ("5", 5)], value=3,
                                       description="distortion order", style=_S, layout=_LS())
        self.w_gmax = W.FloatText(value=0.0, description="discs used up to (mrad, 0 = all)", style=_S, layout=_LS())
        self.w_dist = W.Button(description="2 fit distortions", icon="th", layout=W.Layout(width="300px"))
        self.w_dist.on_click(lambda _: self._fit_distortion())
        self.w_zone_c = W.Dropdown(options=[], description="crystal axes", style=_S, layout=W.Layout(width="620px"))
        self.w_zone_c.observe(lambda ch: self._zone_changed(), names="value")
        self.w_bg_method = W.Dropdown(options=[("smooth (normalized convolution)", "smooth"),
                                               ("radial spline x harmonics", "radial"), ("none", "none")],
                                      value="smooth", description="background", style=_S, layout=_L())
        self.w_bg_sigma = W.FloatText(value=6.0, description="smoothing sigma (px)", style=_S, layout=_LS())
        self.w_bg_margin = W.FloatText(value=1.5, description="mask margin (px)", style=_S, layout=_LS())
        self.w_bg_neg = W.BoundedFloatText(value=0.0, min=0.0, max=1e4, step=0.5,
                                           description="penalty for negative counts", style=_S, layout=_LS(),
                                           tooltip="weight of the pixels (also inside the discs) where data - "
                                                   "background < 0, relative to the free pixels between the discs "
                                                   "(0 = off; 1-10 typical)")
        self.w_bg_tol = W.BoundedFloatText(value=1.0, min=0.0, max=10.0, step=0.5,
                                           description="... beyond (noise σ)", style=_S, layout=_LS(),
                                           tooltip="only deficits larger than this many Poisson sigmas count")
        self.w_bg_auto = W.Button(description="3 choose sigma (cross-validation)", icon="magic",
                                  layout=W.Layout(width="300px"))
        self.w_bg_auto.on_click(lambda _: self._bg_auto())
        self.w_bg_show = W.BoundedIntText(value=0, min=0, max=10000, description="show coarse pattern #",
                                          style=_S, layout=_LS())
        self.w_bg_prev = W.Button(description="show background", icon="eye")
        self.w_bg_prev.on_click(lambda _: self._bg_preview())
        self.w_maps_coarse = W.Button(description="4 interpolated beam maps (coarse)", icon="map",
                                      layout=W.Layout(width="300px"))
        self.w_maps_coarse.on_click(lambda _: self._coarse_maps())
        self.w_full = W.Button(description="5 full pass (all patterns)", icon="play", button_style="warning",
                               layout=W.Layout(width="300px"))
        self.w_full.on_click(lambda _: self._full_pass())
        # vacuum reference
        self.w_ref_use_ap = W.Checkbox(value=True, description="disc radius and edge from the reference",
                                       indent=False)
        self.w_ref_off = W.Text(value="auto", description="ref. frame offset (y, x px)", style=_S, layout=_LS())
        self.w_ref_mode = W.Dropdown(options=[("polynomial (degree 1)", ("poly", 1)), ("polynomial (2)", ("poly", 2)),
                                              ("polynomial (3)", ("poly", 3)), ("interpolate", ("interp", 0)),
                                              ("same grid", ("same", 0))],
                                     value=("poly", 2), description="descan model", style=_S, layout=_L())
        self.w_ref_all = W.Checkbox(value=False, description="all reference positions (else coarse)", indent=False)
        self.w_ref_btn = W.Button(description="6 vacuum reference -> descan + deflection", icon="crosshairs",
                                  layout=W.Layout(width="320px"))
        self.w_ref_btn.on_click(lambda _: self._reference())
        self.w_cal_save = W.Button(description="save calibration (here + NOMAD project)", icon="save",
                                   layout=W.Layout(width="300px"),
                                   tooltip="complete calibration incl. the beam / lattice maps as <name>.f4dcal.npz; "
                                           "also stored in the NOMAD project chosen in tab 1")
        self.w_cal_save.on_click(lambda _: self._save_cal())
        self.w_cal_name = W.Text(value="", placeholder="name (default: data set)", description="name",
                                 style={"description_width": "45px"}, layout=W.Layout(width="300px"))
        self.w_cal_list = W.Dropdown(options=[], description="stored", style={"description_width": "55px"},
                                     layout=W.Layout(width="560px"))
        self.w_cal_find = W.Button(description="list (NOMAD + here)", icon="refresh", layout=W.Layout(width="180px"))
        self.w_cal_find.on_click(lambda _: self._list_cal())
        self.w_cal_load = W.Button(description="load calibration", icon="upload", layout=W.Layout(width="160px"))
        self.w_cal_load.on_click(lambda _: self._load_cal())
        self.w_cal_info = W.HTML()
        self.w_cal_img1 = self._img("420px")
        self.w_cal_img2 = self._img("420px")
        self.w_cal_maps = self._img("900px")
        return W.VBox([
            W.HTML("Calibration from a <b>coarse sample</b> of patterns that covers the whole scan; the maps of the "
                   "beam position and lattice are interpolated from it and refined by the full pass."),
            W.HBox([self.w_coarse_n, self.w_r]), self.w_find,
            W.HBox([self.w_dist_order, self.w_gmax]), self.w_dist, self.w_zone_c,
            W.HBox([self.w_bg_method]), W.HBox([self.w_bg_sigma, self.w_bg_margin]),
            W.HBox([self.w_bg_neg, self.w_bg_tol]),
            W.HBox([self.w_bg_auto, self.w_bg_show, self.w_bg_prev]),
            W.HBox([self.w_maps_coarse, self.w_full]),
            W.HTML("<b>Vacuum reference</b> (descan; frames may be smaller, same pixel size)"),
            W.HBox([self.w_ref_use_ap, self.w_ref_all]), W.HBox([self.w_ref_off, self.w_ref_mode]), self.w_ref_btn,
            W.HBox([self.w_cal_save, self.w_cal_name]), W.HBox([self.w_cal_find, self.w_cal_list, self.w_cal_load]),
            self.w_cal_info, W.HBox([self.w_cal_img1, self.w_cal_img2]),
            self.w_cal_maps])

    def _need(self, what):
        if what == "ds" and self.ds is None:
            self.log("open a data set in tab 1 first")
            return False
        if what == "cal" and (self.cal is None or self.coarse_frames is None):
            self.log("find the lattice first (tab 2, step 1)")
            return False
        return True

    def _find_lattice(self):
        if not self._need("ds"):
            return
        ds = self.ds

        def work():
            pos = fio.coarse_positions(ds.scan_shape, self.w_coarse_n.value)
            self.job.progress(0.05, f"reading {len(pos)} frames")
            fr = ds.frames(pos)
            self.coarse_frames, self.coarse_pos = fr, pos
            self.job.progress(0.5, "lattice")
            cal = calm.initial_calibration(fr, r_guess=self.w_r.value or None, log=self.log)
            cal.coarse_positions = pos
            self.cal = cal
            self._vacuum_radius()
            self.w_bg_show.max = len(pos) - 1
            m = cal.measure(fr[len(fr) // 2])
            pts = cal.distortion.forward(m["c"] + m["hk"] @ m["G"].T) if m["n"] else None
            self.w_cal_img1.value = plots.pattern(fr[len(fr) // 2], points=pts, radius=cal.radius_px,
                                                  lattice=(m["c"], m["G"]), title="discs and lattice")
            self._update_zone_candidates()
            self._show_cal_info()
            self.log("lattice: " + cal.summary())
        self.job.run(work)

    def _materials(self):
        out = {}
        for name, (a, c) in self.w_mat.items():
            m0 = cr.MATERIALS[name]
            out[name] = cr.Material(name, m0.A, float(a.value), float(c.value), m0.r_eq, m0.r_ap)
        return out

    def _vacuum_radius(self):
        """Disc radius (px, half maximum of the edge) of the vacuum reference, if one is open (for the angular scale
        alpha / R); cached per reference data set."""
        dr = self.ds_ref
        if dr is None or self.cal is None:
            return None
        key = id(dr)
        if getattr(self, "_vac_r", (None, None))[0] != key:
            try:
                f = np.asarray(dr.frame(dr.scan_shape[0] // 2, dr.scan_shape[1] // 2), np.float32)
                r0 = self.cal.radius_px or 6.0
                c0 = ref.centre_of_disc(f, r0, 1.0)
                R, w, _, _ = calm.edge_profile(f, [c0], r0)
                if f.shape != tuple(self.cal.det_shape) and self.ds is not None:
                    R *= 1.0                      # same pixel size (frames may be cropped)
                self._vac_r = (key, float(R) if 0.5 * r0 < R < 2.0 * r0 else None)
            except Exception as e:  # noqa: BLE001
                self.log(f"disc radius of the vacuum reference not measured: {e}")
                self._vac_r = (key, None)
        return self._vac_r[1]

    def _expected_mrad_per_px(self):
        """(mrad/px expected from the convergence semi-angle and the disc radius, relative tolerance, source)."""
        alpha = float(self.w_alpha.value or 0)
        if alpha <= 0 or self.cal is None:
            return None, None, ""
        Rv = self._vacuum_radius()
        if Rv:
            return alpha / Rv, 0.12, f"alpha {alpha:g} mrad / vacuum disc radius {Rv:.2f} px"
        return alpha / self.cal.radius_px, 0.25, f"alpha {alpha:g} mrad / disc radius {self.cal.radius_px:.2f} px"

    def _zone_scan(self, zone):
        """Candidates (crystal axes for the detector lattice) for one zone, ranked by lattice misfit and by agreement
        with the angular scale expected from alpha / disc radius."""
        cal = self.cal
        mat = self._materials()["BaTiO3"]
        hk, g = cr.reflections(mat, zone, 0.8)
        g = g[np.hypot(*g.T) > 0]
        cands = calm.zone_candidates(cal.G0, g, tol=0.07)        # projector / detector anisotropy of a few %
        lam = cr.wavelength_A(self.w_E.value * 1e3)
        mpp0, tol, _ = self._expected_mrad_per_px()
        for c in cands:
            c["mrad_per_px"] = lam * 1e3 / c["px_per_invA"]
            c["scale_dev"] = float(np.log(c["mrad_per_px"] / mpp0)) if mpp0 else 0.0
            c["consistent"] = (abs(c["scale_dev"]) <= np.log(1 + tol)) if mpp0 else True
            c["rank"] = c["score"] + (2.0 * abs(c["scale_dev"]) if mpp0 else 0.0)
        cands.sort(key=lambda c: (not c["consistent"], c["rank"]))
        return cands

    def _update_zone_candidates(self):
        cal = self.cal
        if cal is None:
            return
        zone = self.w_zone.value
        cands = self._zone_scan(zone)
        self.zone_cands = cands[:16]
        mpp0, tol, src = self._expected_mrad_per_px()
        opts = []
        for i, c in enumerate(self.zone_cands):
            M = c["M"]
            gy = M @ np.array([0, 1.0])
            ang = np.degrees(np.arctan2(-gy[0], gy[1]))
            flag = "" if c["consistent"] else f"  ✗ scale {100 * (np.exp(c['scale_dev']) - 1):+.0f} %"
            opts.append((f"#{i}: {c['mrad_per_px']:.4f} mrad/px (alpha = {c['mrad_per_px'] * cal.radius_px:.2f} "
                         f"mrad), growth [001] at {ang:.0f}° {'(mirrored)' if np.linalg.det(M) < 0 else ''}, "
                         f"misfit {c['score']:.3f}{flag}", i))
        self.w_zone_c.options = opts
        # the other zone axes: does one of them explain the pattern better?
        note = ""
        if mpp0:
            best_here = next((c for c in cands if c["consistent"] and c["score"] < 0.1), None)
            others = []
            for z in cr.ZONES:
                if z == zone:
                    continue
                cz = next((c for c in self._zone_scan(z) if c["consistent"] and c["score"] < 0.1), None)
                if cz is not None:
                    others.append((z, cz))
            if best_here is None and others:
                z, cz = min(others, key=lambda t: t[1]["rank"])
                note = (f"the disc lattice does not fit zone {zone} at the expected scale ({mpp0:.3f} mrad/px from "
                        f"{src}), but zone <b>{z}</b> does ({cz['mrad_per_px']:.3f} mrad/px, misfit "
                        f"{cz['score']:.3f}): set the zone axis in tab 1 to {z} (and use libraries for {z})")
            elif best_here is None:
                note = (f"no assignment of zone {zone} matches the expected scale {mpp0:.3f} mrad/px ({src}); check "
                        f"the convergence angle and the zone axis")
        self.zone_note = note
        if note:
            self.log("zone axis: " + re.sub("<[^>]+>", "", note))
        if opts:
            self.w_zone_c.value = 0
            self._zone_changed()

    def _zone_changed(self):
        if self.cal is None or not self.zone_cands or self.w_zone_c.value is None:
            return
        c = self.zone_cands[self.w_zone_c.value]
        lam = cr.wavelength_A(self.w_E.value * 1e3)
        self.cal.B_cry = c["B"]
        self.cal.mrad_per_px = lam * 1e3 / c["px_per_invA"]
        self.cal.zone_assignment = dict(zone=self.w_zone.value, B=np.asarray(c["B"]).tolist(),
                                        mrad_per_px=self.cal.mrad_per_px)
        if self.coarse_frames is not None:
            M = c["M"]
            L = 0.8 * np.linalg.norm(self.cal.G0[:, 0])
            ax = dict(origin=self.cal.centre0, x=M @ np.array([1.0, 0]) / np.linalg.norm(M @ np.array([1.0, 0])) * L,
                      y=M @ np.array([0, 1.0]) / np.linalg.norm(M @ np.array([0, 1.0])) * L)
            self.w_cal_img2.value = plots.pattern(self.coarse_frames[len(self.coarse_frames) // 2], axes=ax,
                                                  title="crystal axes (choose the orientation above)")
        self._show_cal_info()

    def _show_cal_info(self):
        if self.cal is None:
            return
        self.w_cal_info.value = "<small>" + self.cal.summary() + "</small>" + (
            f"<br><span style='color:#b00020'>⚠ {self.zone_note}</span>" if self.zone_note else "")

    def _fit_distortion(self):
        if not self._need("cal"):
            return

        def work():
            cal = self.cal
            if self.w_gmax.value and cal.mrad_per_px:
                cal.g_max_px = self.w_gmax.value / cal.mrad_per_px
            self.coarse_meas = calm.coarse_calibration(self.coarse_frames, self.coarse_pos, cal,
                                                       distortion_order=self.w_dist_order.value, log=self.log)
            self.w_cal_img2.value = plots.distortion_field(cal.distortion, cal.det_shape)
            self._update_zone_candidates()
            self._show_cal_info()
        self.job.run(work)

    def _bg_settings(self, cal):
        cal.bg_method, cal.bg_sigma, cal.bg_margin = self.w_bg_method.value, self.w_bg_sigma.value, \
            self.w_bg_margin.value
        cal.bg_neg_penalty = float(self.w_bg_neg.value or 0.0)
        cal.bg_neg_tolerance = float(self.w_bg_tol.value or 0.0)

    def _bg_masks(self):
        cal = self.cal
        meas = self.coarse_meas or [cal.measure(f) for f in self.coarse_frames]
        self.coarse_meas = meas
        cal.bg_margin = self.w_bg_margin.value
        masks, dists = [], []
        for m in meas:
            masks.append(cal.disc_mask(m["c"], m["G"]))
            dists.append(calm.distance_outside_discs(cal.det_shape, m["c"], m["G"], cal.radius_px, cal.ensure_U()))
        return meas, masks, dists

    def _bg_auto(self):
        if not self._need("cal"):
            return

        def work():
            meas, masks, dists = self._bg_masks()
            k = np.linspace(0, len(masks) - 1, min(12, len(masks))).astype(int)
            s, scores = calm.choose_background_sigma([self.coarse_frames[i] for i in k], [masks[i] for i in k],
                                                     dist_maps=[dists[i] for i in k])
            self.w_bg_sigma.value = s
            self.cal.bg_sigma = s
            self.log(f"background sigma {s} px (cross-validation: " +
                     ", ".join(f"{a}: {b:.0f}" for a, b in scores) + ")")
            self._bg_preview()
        self.job.run(work)

    def _bg_preview(self):
        if not self._need("cal"):
            return
        cal = self.cal
        self._bg_settings(cal)
        i = min(self.w_bg_show.value, len(self.coarse_frames) - 1)
        f = self.coarse_frames[i]
        m = (self.coarse_meas[i] if self.coarse_meas else cal.measure(f))
        B = cal.background(f, m["c"], m["G"])
        mask = cal.disc_mask(m["c"], m["G"], margin=0.0)
        nf, nc = calm.negative_fraction(f, B, mask)
        sig = float(np.mean(((B - f) > max(cal.bg_neg_tolerance, 0) * np.sqrt(np.maximum(B, 1)))[mask]))
        self.w_cal_img1.value = plots.pattern(B, title=f"background of coarse pattern #{i} "
                                                         f"({B.sum() / max(f.sum(), 1):.1%} of the counts)")
        d = f - B
        self.w_cal_img2.value = plots.pattern(np.clip(d, 0, None), title=(
            f"pattern - background: negative in {nf:.0%} of the disc pixels ({sig:.0%} by more than "
            f"{cal.bg_neg_tolerance:g} σ), {nc:.1%} of the disc counts"))
        self.log(f"background ({cal.bg_method}, σ {cal.bg_sigma:g} px, negative-count penalty "
                 f"{cal.bg_neg_penalty:g}): {B.sum() / max(f.sum(), 1):.1%} of the counts; data - background < 0 in "
                 f"{nf:.0%} of the disc pixels ({sig:.0%} beyond {cal.bg_neg_tolerance:g} σ)")

    def _coarse_maps(self):
        if not self._need("cal"):
            return
        cal = self.cal
        if not len(cal.coarse_centres):
            cal.coarse_positions = self.coarse_pos
            meas = [cal.measure(f) for f in self.coarse_frames]
            cal.coarse_centres = np.array([m["c"] for m in meas])
            cal.coarse_G = np.array([m["G"] for m in meas])
        calm.apply_interpolated(cal, self.ds.scan_shape)
        self._show_beam_maps("interpolated from the coarse sample")

    def _show_beam_maps(self, src):
        cal = self.cal
        c = cal.centre_map
        items = [("beam y (px)", c[..., 0] - np.nanmean(c[..., 0]), "RdBu_r", None),
                 ("beam x (px)", c[..., 1] - np.nanmean(c[..., 1]), "RdBu_r", None)]
        if cal.quality_map is not None:
            items.append(("lattice fit rms (px)", cal.quality_map, "viridis", None))
        if cal.bg_fraction_map is not None:
            items.append(("background fraction", cal.bg_fraction_map, "viridis", None))
        if self.deflection is not None:
            items += [("deflection x (mrad)", self.deflection[..., 0], "RdBu_r", None),
                      ("deflection growth (mrad)", self.deflection[..., 1], "RdBu_r", None)]
        step = self.w_step.value
        self.w_cal_maps.value = plots.maps(items, step_nm=(step, step), ncols=3, suptitle=f"beam position: {src}")

    def _full_pass(self):
        if not self._need("cal"):
            return
        cal = self.cal
        self._bg_settings(cal)
        if not len(cal.coarse_centres):
            cal.coarse_positions = self.coarse_pos
            meas = [cal.measure(f) for f in self.coarse_frames]
            cal.coarse_centres = np.array([m["c"] for m in meas])
            cal.coarse_G = np.array([m["G"] for m in meas])

        def work():
            calm.full_pass(self.ds, cal, progress=self.job.progress, stop=self.job.stopped, log=self.log)
            if self.descan is not None:
                self._update_deflection()
            self._show_beam_maps("full pass")
            self._show_cal_info()
        self.job.run(work)

    def _reference(self):
        if self.ds_ref is None:
            self.log("open a vacuum reference scan in tab 1")
            return
        if not self._need("cal"):
            return
        cal = self.cal

        def work():
            dr = self.ds_ref
            off = None
            if self.w_ref_off.value.strip() not in ("", "auto"):
                off = tuple(float(v) for v in self.w_ref_off.value.replace("(", "").replace(")", "").split(","))
            if self.w_ref_use_ap.value:
                f = dr.frame(dr.scan_shape[0] // 2, dr.scan_shape[1] // 2)
                c0 = ref.centre_of_disc(f, cal.radius_px, cal.edge_px)
                R, w, _, _ = calm.edge_profile(f, [c0], cal.radius_px)
                if 0.7 * cal.radius_px < R < 1.3 * cal.radius_px:
                    cal.radius_px, cal.edge_px = R, max(0.3, w)
                    cal.U = None
                    self.log(f"disc radius {R:.2f} px, edge {w:.2f} px from the vacuum reference")
            pos = None if self.w_ref_all.value else fio.coarse_positions(dr.scan_shape, self.w_coarse_n.value)
            self.ref_centres = ref.measure_reference(dr, cal.radius_px, cal.edge_px, offset=off,
                                                     distortion=cal.distortion, positions=pos,
                                                     full_shape=self.ds.det_shape, progress=self.job.progress,
                                                     stop=self.job.stopped)
            mode, deg = self.w_ref_mode.value
            self.descan = ref.descan_map(self.ref_centres, self.ds.scan_shape, mode=mode, degree=deg)
            if cal.centre_map is None:
                calm.apply_interpolated(cal, self.ds.scan_shape)
            self._update_deflection()
            self._show_beam_maps(cal.centre_map_source)
            self._show_cal_info()
        self.job.run(work)

    def _update_deflection(self):
        cal = self.cal
        centre = cal.centre_map
        G = cal.G_map
        if self.result is not None and self.result.bin == 1 and self.result.centre is not None and \
                np.isfinite(self.result.centre).any() and self.result.shape == tuple(self.ds.scan_shape):
            centre = np.where(np.isfinite(self.result.centre), self.result.centre, centre)
        M = st.mapping_maps(G, cal.B_cry)
        Mm = np.nanmean(M.reshape(-1, 2, 2), 0)
        self.deflection = ref.deflection_maps(centre, self.descan, Mm, self.w_E.value * 1e3)

    CAL_EXT = ".f4dcal.npz"

    def _cal_name(self):
        n = self.w_cal_name.value.strip()
        if not n:
            src = (self.nomad_ctx or {}).get("path") or getattr(self.ds, "name", "") or "calibration"
            n = os.path.splitext(os.path.basename(str(src)))[0] + "_calibration"
        return "".join(c if c.isalnum() or c in "-_." else "_" for c in n)

    def _save_cal(self):
        if self.cal is None:
            self.log("nothing to save: calibrate first")
            return
        self._bg_settings(self.cal)
        name = self._cal_name()

        os.makedirs(os.path.join(self.work_dir, "calibrations"), exist_ok=True)
        p = os.path.join(self.work_dir, "calibrations", name + self.CAL_EXT)
        try:
            self.cal.save(p)
            pj = os.path.join(self.work_dir, "calibration.json")
            with open(pj, "w") as f:
                json.dump(self.cal.to_dict(), f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist")
                          else str(o))
        except Exception as e:                                       # noqa: BLE001
            self.log(f"calibration not saved: {e}")
            return
        self.generated_files.append(p)

        def work():                                     # NOMAD: in the background, next to computations here
            msg = f"calibration saved: {p}"
            try:
                r = self.project.store([p], default_name=name) if self.project.connected else None
            except Exception as e:                                   # noqa: BLE001
                r = None
                msg += f"; not stored in NOMAD ({e})"
            if r:
                msg += f"; stored in NOMAD project {r['upload_id']} ({r['folder'] or 'top folder'})"
            elif self.project.connected and "not stored" not in msg:
                msg += " (choose a NOMAD project in tab 1 to store it there too)"
            self.log(msg)
            self._list_cal()
        self.job_hpc.run(work)

    def _nomad_api(self):
        from . import nomad_hpc as nh
        if self.project.connected and self.project.token:
            return nh.Api(self.project.url, self.project.token, retries=1)
        tok = self.w_nm_token.value.strip() if hasattr(self, "w_nm_token") else ""
        if self.nomad_ctx.get("url") and tok:
            return nh.Api(self.nomad_ctx["url"], tok, retries=1)
        return None

    def _list_cal(self):
        """Calibrations stored here and in the NOMAD projects (selected project, project of the data set)."""
        opts = []
        d = os.path.join(self.work_dir, "calibrations")
        for f in sorted(glob.glob(os.path.join(d, "*" + self.CAL_EXT))):
            opts.append((f"here: {os.path.basename(f)}", ("local", f)))
        api = self._nomad_api()
        uploads = []
        if self.project.connected and self.project.selected():
            uploads.append(self.project.selected())
        if self.nomad_ctx.get("upload_id"):
            uploads.append(self.nomad_ctx["upload_id"])
        for up in dict.fromkeys(uploads):
            if api is None:
                break
            try:
                for rel, size in api.walk(up, ""):
                    if rel.endswith(self.CAL_EXT):
                        opts.append((f"NOMAD {up}: {rel} ({size / 1e6:.1f} MB)", ("nomad", up, rel)))
            except Exception as e:                                   # noqa: BLE001
                self.log(f"NOMAD upload {up}: calibrations not listed ({e})")
        self.w_cal_list.options = opts
        if opts:
            self.w_cal_list.value = opts[-1][1]
        else:
            self.log("no stored calibrations found (here or in the NOMAD project)")

    def _load_cal(self):
        v = self.w_cal_list.value
        if not v:
            self._list_cal()
            v = self.w_cal_list.value
            if not v:
                return

        def work():
            if v[0] == "nomad":
                from . import nomad_hpc as nh
                p = os.path.join(self.work_dir, "calibrations", "nomad_" + v[1], *v[2].split("/"))
                nh.download(self._nomad_api(), v[1], v[2], p, chunk_mb=16)
            else:
                p = v[1]
            cal = calm.Calibration.load(p)
            if self.ds is not None and tuple(cal.det_shape) != tuple(self.ds.det_shape):
                raise ValueError(f"the calibration is for {tuple(cal.det_shape)} px patterns, the data set has "
                                 f"{tuple(self.ds.det_shape)}")
            if self.ds is not None and cal.centre_map is not None and \
                    tuple(cal.centre_map.shape[:2]) != tuple(self.ds.scan_shape):
                self.log("note: the maps of the calibration are for another scan size; run the full pass again")
                cal.centre_map = cal.G_map = cal.quality_map = cal.bg_fraction_map = cal.counts_map = None
                cal.centre_map_source = "none"
            self.cal = cal
            self.w_bg_method.value = cal.bg_method if cal.bg_method in ("smooth", "radial", "none") else "smooth"
            self.w_bg_sigma.value, self.w_bg_margin.value = cal.bg_sigma, cal.bg_margin
            self.w_bg_neg.value, self.w_bg_tol.value = cal.bg_neg_penalty, cal.bg_neg_tolerance
            if self.ds is not None and cal.coarse_positions:
                pos = [tuple(int(a) for a in q) for q in cal.coarse_positions]
                self.coarse_frames, self.coarse_pos = self.ds.frames(pos), pos
                self.coarse_meas = None
                self.w_bg_show.max = len(pos) - 1
            self._update_zone_candidates()
            self._show_cal_info()
            if cal.centre_map is not None:
                self._show_beam_maps(f"loaded ({cal.centre_map_source})")
            self.log(f"calibration loaded from {p}: " + cal.summary())
        self.job.run(work)

    # ================================================================== tab 3
    def _tab_fit(self):
        self.w_lib_dir = W.Text(value=self.lib_dir, description="library folder", style=_S,
                                layout=W.Layout(width="560px"), continuous_update=False,
                                tooltip="folder with libraries (*lib*.h5); also where new libraries are stored "
                                        "when 'library folder' is ticked below")
        self.w_lib_dir.observe(lambda ch: self._lib_dir_changed(), names="value")
        self.w_lib_dir_info = W.HTML()
        self.w_lib_refresh = W.Button(description="list", icon="refresh", layout=W.Layout(width="80px"))
        self.w_lib_refresh.on_click(lambda _: self._lib_refresh())
        # where new / uploaded libraries are stored
        self.w_st_dir = W.Checkbox(value=not self.server_mode or bool(self._env_lib_dirs()),
                                   description="library folder", indent=False, layout=W.Layout(width="140px"))
        self.w_st_nomad = W.Checkbox(value=self.server_mode, description="NOMAD project, folder", indent=False,
                                     layout=W.Layout(width="180px"))
        self.w_st_nomad_folder = W.Text(value="libraries", layout=W.Layout(width="150px"))
        self.w_st_dl = W.Checkbox(value=False, description="download to my computer", indent=False,
                                  layout=W.Layout(width="200px"))
        self.w_st_sel = W.Dropdown(options=[], description="library", style=_S, layout=W.Layout(width="560px"))
        self.w_st_go = W.Button(description="store", icon="save", layout=W.Layout(width="100px"),
                                tooltip="store / download the chosen library (of this session) as ticked above")
        self.w_st_go.on_click(lambda _: self._lib_store_selected())
        self.w_st_status = W.HTML()
        self.downloader = None
        try:
            from .nomad_project import download_widget
            self.downloader = download_widget()
        except Exception:  # noqa: BLE001
            self.downloader = None
        if self.downloader is None:
            self.w_st_dl.disabled = True
            self.w_st_dl.description = "download (needs ipyvuetify)"
        self.w_lib_up = None
        if self.server_mode:
            from .nomad_project import upload_button
            self.w_lib_up = upload_button(accept=".h5,.hdf5", label="Upload library file(s)")
            if self.w_lib_up is not None:
                self.w_lib_up.observe(lambda ch: ch["new"] and threading.Thread(
                    target=self._lib_upload_job, args=(list(ch["new"]),), daemon=True).start(), names="file_info")
        self.w_lib = {n: W.Dropdown(options=[("(none)", "")], description=f"{n} library", style=_S,
                                    layout=W.Layout(width="560px")) for n in ("BaTiO3", "SrTiO3")}
        self.w_lib_load = W.Button(description="load libraries", icon="upload", button_style="primary")
        self.w_lib_load.on_click(lambda _: self._lib_load())
        self.w_lib_info = W.HTML()
        # library builder
        self.w_b_mat = W.Dropdown(options=list(cr.MATERIALS), description="material", style=_S, layout=_LS())
        self.w_b_tilt = W.FloatText(value=4.0, description="max. tilt (mrad)", style=_S, layout=_LS())
        self.w_b_step = W.FloatText(value=0.5, description="direction step (mrad)", style=_S, layout=_LS())
        self.w_b_gmax = W.FloatText(value=1.2, description="g max (1/Å)", style=_S, layout=_LS())
        self.w_b_tmax = W.FloatText(value=50.0, description="max. thickness (nm)", style=_S, layout=_LS())
        self.w_b_tmin = W.FloatText(value=0.0, description="min. thickness (nm)", style=_S, layout=_LS())
        self.w_b_kc = W.Text(value="0, 0", description="tilt centre x, y (mrad)", style=_S, layout=_LS(),
                             tooltip="crystal tilt around which the library is computed (e.g. from the line fits); "
                                     "max. tilt is counted from here")
        self.w_b_uw = W.Text(value="-40, -25, -12, 0, 12, 25, 40", description="u, w grid (pm)", style=_S,
                             layout=_L())
        self.w_b_samp = W.FloatText(value=0.08, description="sampling (Å)", style=_S, layout=_LS())
        self.w_b_abs = W.FloatText(value=0.03, description="absorption (V'/V)", style=_S, layout=_LS())
        self.w_b_dev = W.Dropdown(options=["cpu", "gpu"], value="cpu", description="device", style=_S, layout=_LS())
        self.w_b_est = W.Button(description="estimate time", icon="clock-o")
        self.w_b_est.on_click(lambda _: self._lib_estimate())
        self.w_b_go = W.Button(description="build library", icon="cogs", button_style="warning")
        self.w_b_go.on_click(lambda _: self._lib_build())
        self.w_b_survey = W.Button(description="survey crystal tilt (quick)", icon="compass",
                                   layout=W.Layout(width="230px"),
                                   tooltip="builds a small library (one structure, wide tilt range, ~2 min) and fits a "
                                           "few coarse patterns: tells how large the max. tilt must be")
        self.w_b_survey.on_click(lambda _: self._tilt_survey())
        builder = W.VBox([W.HTML("Rocking-curve library by plane-wave multislice (analytic Peng potentials with "
                                 "Debye–Waller factors; independent of the probe, focus and position). The "
                                 "direction radius is the convergence semi-angle + max. tilt + 1 mrad."),
                          W.HBox([self.w_b_mat, self.w_b_tilt]), W.HBox([self.w_b_step, self.w_b_gmax]),
                          W.HBox([self.w_b_tmax, self.w_b_tmin]), W.HBox([self.w_b_kc, self.w_b_samp]),
                          self.w_b_uw, W.HBox([self.w_b_abs, self.w_b_dev]),
                          W.HBox([self.w_b_survey, self.w_b_est, self.w_b_go])])
        acc_b = W.Accordion(children=[builder])
        acc_b.set_title(0, "build a library")
        acc_b.selected_index = None
        # fit options
        self.w_mix = W.Checkbox(value=True, description="fit SrTiO3 fraction (two libraries)", indent=False)
        self.w_refl = W.Checkbox(value=True, description="model-based lattice refinement (strain, field)",
                                 indent=False)
        self.w_sbin = W.BoundedIntText(value=1, min=1, max=16, description="scan binning", style=_S, layout=_LS())
        self.w_roi = W.Text(value="", description="ROI y0,y1,x0,x1", placeholder="(whole map)", style=_S,
                            layout=_LS())
        self.w_seeds = W.BoundedIntText(value=5, min=1, max=30, description="seeds per axis", style=_S, layout=_LS())
        self.w_passes = W.BoundedIntText(value=2, min=0, max=6, description="refinement passes", style=_S,
                                         layout=_LS())
        self.w_threads = W.BoundedIntText(value=1, min=1, max=64, description="threads", style=_S, layout=_LS())
        self.w_tstep = W.FloatText(value=2.0, description="seed thickness step (nm)", style=_S, layout=_LS())
        self.w_fsw = W.FloatText(value=10.0, description="feature-size weight", style=_S, layout=_LS(),
                                 tooltip="disc feature size (thin crystals: slowly varying discs, thick: fine detail) "
                                         "as an additional figure of merit: cost x (1 + weight ln²(L_model/L_data)); "
                                         "0 = off")
        self.w_gradw = W.BoundedFloatText(value=0.0, min=0.0, max=1.0, step=0.1, description="gradient weight λ",
                                          style=_S, layout=_LS(),
                                          tooltip="differential QCBED (Nakashima et al. 2011): (1-λ) chi2 of the "
                                                  "intensities + λ chi2 of their lateral gradients dI/dθ inside the "
                                                  "discs; the gradients are insensitive to smooth inelastic / TDS "
                                                  "background. 0 = intensities only")
        self.w_trange = W.Text(value="", description="thickness range (nm)", placeholder="min, max (e.g. from EELS)",
                               style=_S, layout=_LS(),
                               tooltip="restricts the fitted crystal thickness; empty: range of the libraries")
        self.w_test_y = W.BoundedIntText(value=0, min=0, max=100000, description="test pattern y", style=_S,
                                         layout=_LS())
        self.w_test_x = W.BoundedIntText(value=0, min=0, max=100000, description="x", style=_S, layout=_LS())
        self.w_test = W.Button(description="test fit", icon="flask")
        self.w_test.on_click(lambda _: self._test_fit())
        self.w_ap = W.Button(description="refine disc radius + edge (model)", icon="circle-o",
                             layout=W.Layout(width="260px"),
                             tooltip="fit a few coarse patterns, then optimize the disc radius and edge width "
                                     "(when no vacuum reference is available)")
        self.w_ap.on_click(lambda _: self._refine_aperture())
        self.w_dm = W.Button(description="refine distortion (model)", icon="th", layout=W.Layout(width="220px"),
                             tooltip="disc positions from the fitted model of the coarse patterns (unbiased by the "
                                     "intensity inside the discs) -> polynomial distortion")
        self.w_dm.on_click(lambda _: self._refine_distortion())
        self.w_fit = W.Button(description="fit map", icon="play", button_style="warning")
        self.w_fit.on_click(lambda _: self._fit_map())
        self.w_fit_info = W.HTML()
        self.w_fit_img = self._img("900px")
        # layers: average patterns along the layer lines
        self.w_ly_angle = W.FloatText(value=0.0, description="layer angle (°)", style=_S, layout=_LS(),
                                      tooltip="angle of the layer lines to the scan x axis (towards y)")
        self.w_ly_find = W.Button(description="find layer angle", icon="compass", layout=W.Layout(width="180px"))
        self.w_ly_find.on_click(lambda _: self._ly_find())
        self.w_ly_width = W.FloatText(value=2.0, description="line width (scan px)", style=_S, layout=_LS())
        self.w_ly_seg = W.BoundedIntText(value=6, min=1, max=64, description="segments per line", style=_S,
                                         layout=_LS(), tooltip="cut every line into parts along the layers "
                                                               "(e.g. when the tilt changes along the line)")
        self.w_ly_avg = W.Button(description="1 average patterns per line", icon="bars",
                                 layout=W.Layout(width="260px"))
        self.w_ly_avg.on_click(lambda _: self._ly_average())
        self.w_ly_fit = W.Button(description="2 fit thickness + tilt per line", icon="line-chart",
                                 layout=W.Layout(width="260px"),
                                 tooltip="Ti displacement fixed at 0 (libraries with one structure are enough)")
        self.w_ly_fit.on_click(lambda _: self._ly_fit())
        # constraints between patterns
        self.w_dl_go = W.Button(description="diffuse map / dislocations", icon="bolt", layout=W.Layout(width="240px"),
                                tooltip="ratio of the counts between the discs to the counts inside them; local "
                                        "outliers (after removing the profile along the layers) = dislocations")
        self.w_dl_go.on_click(lambda _: self._dislocations())
        self.w_dl_z = W.FloatText(value=4.0, description="threshold (robust σ)", style=_S, layout=_LS())
        self.w_dl_win = W.BoundedIntText(value=31, min=5, max=201, description="window (scan px)", style=_S,
                                         layout=_LS())
        self.w_cs_ramp = W.Checkbox(value=True, description="thickness: linear ramp, thinnest at the surface",
                                    indent=False, layout=W.Layout(width="330px"))
        self.w_cs_surface = W.Dropdown(options=[("surface: auto (more counts = thinner)", 0),
                                                ("surface: small s (top of the stack)", 1),
                                                ("surface: large s (bottom)", -1)], value=0, layout=_LS())
        self.w_cs_inc = W.FloatText(value=10.0, description="min. thickness increase (%)", style=_S, layout=_LS(),
                                    tooltip="from the surface to the far side of the field (e.g. 40 % for EELS "
                                            "t/lambda 0.8 -> 1.1); selects among ramp families of similar quality")
        self.w_cs_tilt = W.Checkbox(value=True, description="tilt: cubic spline field, jumps only at dislocations",
                                    indent=False, layout=W.Layout(width="360px"))
        self.w_cs_knots = W.BoundedIntText(value=6, min=4, max=16, description="control points per axis", style=_S,
                                           layout=_LS())
        self.w_cs_w = W.FloatText(value=0.2, description="constraint weight", style=_S, layout=_LS(),
                                  tooltip="cost x (1 + weight sum((p - p_ref)/sigma)^2)")
        self.w_cs_st = W.FloatText(value=4.0, description="σ thickness (nm)", style=_S, layout=_LS())
        self.w_cs_sa = W.FloatText(value=0.5, description="σ tilt (mrad)", style=_S, layout=_LS())
        self.ramp = None
        self.tilt_field = None
        self.disloc = None
        self.w_ly_smooth = W.Checkbox(value=False, description="smooth thickness + tilt across neighbouring lines",
                                      indent=False, layout=W.Layout(width="360px"),
                                      tooltip="re-fit every line with a penalty towards the running median of its "
                                              "neighbours (15 lines; 5 nm, 1 mrad): removes isolated jumps between "
                                              "nearly equivalent minima")
        self.w_ly_lib = W.Button(description="3 library around the line results", icon="cogs",
                                 layout=W.Layout(width="260px"),
                                 tooltip="sets tilt centre, max. tilt and thickness range of the library builder")
        self.w_ly_lib.on_click(lambda _: self._ly_library())
        self.w_ly_all = W.Button(description="4 fit all patterns of the lines (with u, w)", icon="play",
                                 button_style="warning", layout=W.Layout(width="320px"),
                                 tooltip="every pattern (no binning) of the ROI, starting from the fit of its line")
        self.w_ly_all.on_click(lambda _: self._ly_fit_all())
        # monotonic pixels first: Bloch-wave analysis, binned fits
        self.w_mo_tmax = W.FloatText(value=150.0, description="Bloch: max. thickness (nm)", style=_S, layout=_LS())
        self.w_mo_n = W.BoundedIntText(value=35, min=5, max=200, description="strongest discs", style=_S,
                                       layout=_LS())
        self.w_mo_go = W.Button(description="5 monotonicity analysis (abTEM Bloch waves)", icon="sort-amount-asc",
                                layout=W.Layout(width="340px"),
                                tooltip="which pixels (g, excitation error) determine thickness and tilt without "
                                        "nearby local minima; BaTiO3, around the line results")
        self.w_mo_go.on_click(lambda _: self._mono_analyse())
        self.w_mo_bins = W.Text(value="4, 1", description="bins (horizontal, vertical)", style=_S, layout=_LS())
        self.w_mo_purity = W.Checkbox(value=True, description="pure SrTiO3 / BaTiO3 layers (mixtures only at the "
                                                              "interfaces)", indent=False,
                                      layout=W.Layout(width="420px"))
        self.w_mo_sf = W.FloatText(value=0.15, description="σ f", style=_S, layout=W.Layout(width="200px"))
        self.w_mo_dissolve = W.Checkbox(value=True, description="dissolve the bins at the end", indent=False)
        self.w_mo_run = W.Button(description="6 binned fit, monotonic pixels first", icon="play",
                                 button_style="warning", layout=W.Layout(width="320px"),
                                 tooltip="bins -> thickness + tilt (weights annealed to equal) -> Ti displacement "
                                         "monotonicity -> u, w of the bins -> every single pattern")
        self.w_mo_run.on_click(lambda _: self._mono_binned())
        self.mono_maps = None
        self.mono_bins = None
        self.layer_period_px = None
        # 3D sample model: supercell probe propagation, column by column
        self.w_sc_n = W.BoundedIntText(value=9, min=3, max=21, step=2, description="supercell (columns)", style=_S,
                                       layout=_LS())
        self.w_sc_layers = W.BoundedIntText(value=4, min=1, max=8, description="layers", style=_S,
                                            layout=W.Layout(width="200px"))
        self.w_sc_sig = W.FloatText(value=1.5, description="σ tilt (cells)", style=_S, layout=W.Layout(width="220px"))
        self.w_sc_it = W.BoundedIntText(value=3, min=1, max=20, description="iterations", style=_S,
                                        layout=W.Layout(width="200px"))
        self.w_sc_nocentral = W.Checkbox(value=False, description="leave the central disc out of chi2",
                                         indent=False, layout=W.Layout(width="260px"))
        self.w_sc_go = W.Button(description="7 refine 3D model (supercells)", icon="cubes", button_style="warning",
                                layout=W.Layout(width="300px"),
                                tooltip="unit-cell columns with N layer displacements, initialised from the current "
                                        "pattern fits; probe through n x n columns around each column of the region "
                                        "(roughly 2 min per column on one CPU core)")
        self.w_sc_go.on_click(lambda _: self._supercell_refine())
        self.sample_model = None
        self.sample_results = None
        self.w_pt_go = W.Button(description="8 parametrized ptychography (gradients)", icon="crosshairs",
                                button_style="warning", layout=W.Layout(width="320px"),
                                tooltip="refines the 3D model of step 7 (or a new one) with gradients from back-"
                                        "propagated waves: layer displacements of the 3 x 3 columns around each "
                                        "probe position, tilt (tilted propagator = phase ramp in / out), thickness "
                                        "in single cells, local strain")
        self.w_pt_go.on_click(lambda _: self._ptycho_refine())
        self.w_pt_it = W.BoundedIntText(value=5, min=1, max=50, description="iterations", style=_S,
                                        layout=W.Layout(width="200px"))
        self.w_pt_strain = W.Checkbox(value=True, description="local strain", indent=False,
                                      layout=W.Layout(width="130px"))
        self.w_pt_exp = W.Dropdown(options=[("interpolated pattern (4 nearest frames)", "interpolate"),
                                            ("pattern closest to the column", "nearest")], value="interpolate",
                                   description="experiment", style=_S, layout=W.Layout(width="420px"),
                                   tooltip="pattern matched at a column: bilinear interpolation of the 4 nearest "
                                           "frames (less noise, slightly blurred), or the measured frame closest to "
                                           "the column (the simulated probe is placed at its position)")
        self.w_pt_tstart = W.Dropdown(options=[("current tilt only", "none"),
                                               ("+ mirror image (tilt x and u reversed)", "mirror_x"),
                                               ("+ tilt x ± offset", "offsets"),
                                               ("+ mirror and tilt x ± offset", "mirror_x+offsets")],
                                      value="mirror_x", description="tilt starts", style=_S,
                                      layout=W.Layout(width="420px"),
                                      tooltip="extra start values of the tilt per column: screened by the misfit, "
                                              "the best refined (tilt x and the Ti displacement along x can "
                                              "compensate each other)")
        self.w_pt_toff = W.FloatText(value=6.0, description="offset (mrad)", style=_S, layout=W.Layout(width="200px"),
                                     tooltip="tilt x ± this offset are tried (Image-21: minima at ≈ −6, 0, +6 mrad)")
        self.w_pt_ttop = W.BoundedIntText(value=2, min=1, max=6, description="refine best", style=_S,
                                          layout=W.Layout(width="200px"),
                                          tooltip="how many of the screened tilt starts are refined (the best result "
                                                  "is kept); the screening alone picks the right one in ~2 of 3 "
                                                  "cases")
        self.w_depth_sigma = W.FloatText(value=10.0, description="layer smoothness σ (pm)", style=_S,
                                         layout=W.Layout(width="260px"),
                                         tooltip="Ti displacements of neighbouring depth layers are pulled towards "
                                                 "equal values (penalty (Δu² + Δw²)/σ² per pair of layers, same "
                                                 "weight as the other priors); 0 = off")
        self.w_ly_info = W.HTML()
        self.w_ly_img = self._img("900px")
        # visual comparison of data and fitted model
        self.w_cmp_src = W.Dropdown(options=[("pattern of the map", "map"), ("line sum", "line")], value="map",
                                    description="compare", style=_S, layout=_LS())
        self.w_cmp_a = W.BoundedIntText(value=0, min=0, max=100000, description="map y / line", style=_S,
                                        layout=_LS())
        self.w_cmp_b = W.BoundedIntText(value=0, min=0, max=100000, description="map x", style=_S, layout=_LS())
        self.w_cmp_full = W.Checkbox(value=False, description="whole pattern", indent=False)
        self.w_cmp_go = W.Button(description="show", icon="eye", layout=W.Layout(width="100px"))
        self.w_cmp_go.on_click(lambda _: self._compare())
        self.w_cmp_dn = W.BoundedIntText(value=4, min=1, max=8, description="depth layers", style=_S,
                                         layout=W.Layout(width="200px"))
        self.w_cmp_abs = W.Checkbox(value=True, description="fit absorption V'/V", indent=False,
                                    layout=W.Layout(width="170px"))
        self.w_cmp_tilt = W.Checkbox(value=True, description="refine tilt (±0.5 mrad)", indent=False,
                                     layout=W.Layout(width="190px"))
        self.w_cmp_meth = W.Dropdown(options=[("exact multislice of the stack", "exact"),
                                              ("precomputed layer transfer matrices", "transfer")],
                                     value="exact", description="method", style=_S, layout=W.Layout(width="420px"),
                                     tooltip="transfer matrices: one matrix per layer displacement on a (u, w) grid "
                                             "(multislice with every basis beam as input), stacks are matrix "
                                             "products; the beam basis is truncated between the layers (see "
                                             "fit4dstem.transfer for accuracy and cost)")
        self.w_cmp_tgrid = W.Text(value="30, 10", description="grid ±range, step (pm)", style=_S, layout=_LS())
        self.w_cmp_tgmax = W.FloatText(value=1.6, description="interface beams |g| ≤ (1/Å)", style=_S, layout=_LS())
        self.w_cmp_depth = W.Button(description="fit Ti displacement per depth layer", icon="align-justify",
                                    layout=W.Layout(width="300px"),
                                    tooltip="this pattern only (a few minutes): thickness and tilt of its fit, "
                                            "one (u, w) per depth layer, multislice computed for its directions")
        self.w_cmp_depth.on_click(lambda _: self._compare_depth())
        for w in (self.w_cmp_src, self.w_cmp_a, self.w_cmp_b, self.w_cmp_full):
            w.observe(lambda ch: self._compare(quiet=True), names="value")
        self.w_cmp_info = W.HTML()
        self.w_cmp_img = self._img("900px")
        # display
        self.w_sm = W.FloatSlider(value=0.0, min=0, max=5, step=0.25, description="smoothing sigma (px)",
                                  style=_S, layout=W.Layout(width="420px"), continuous_update=False)
        self.w_sm_mode = W.Dropdown(options=[("layer-aware (separately in BaTiO3 / SrTiO3)", "layers"),
                                             ("Gaussian", "gauss")], value="layers", description="smoothing",
                                    style=_S, layout=_L())
        self.w_sm_w = W.Checkbox(value=True, description="weight by 1/sigma^2", indent=False)
        self.w_show = W.Dropdown(options=[("structure (t, tilt, u, w, f)", "structure"),
                                          ("polarization + arrows", "polar"), ("strain", "strain"),
                                          ("field", "field"), ("uncertainties / quality", "quality")],
                                 value="structure", description="show", style=_S, layout=_L())
        self.w_arrows = W.BoundedIntText(value=2, min=1, max=20, description="arrow every n px", style=_S,
                                         layout=_LS())
        for w in (self.w_sm, self.w_sm_mode, self.w_sm_w, self.w_show, self.w_arrows):
            w.observe(lambda ch: self._show_maps(), names="value")
        self.w_maps = self._img("1000px")
        # depth
        self.w_d_n = W.BoundedIntText(value=2, min=2, max=4, description="slabs along the beam", style=_S,
                                      layout=_LS())
        self.w_d_free = W.Checkbox(value=False, description="free boundary (2 slabs)", indent=False)
        self.w_d_reg = W.FloatText(value=0.02, description="regularization", style=_S, layout=_LS())
        self.w_d_roi = W.Text(value="", description="region y0,y1,x0,x1", placeholder="binned-map pixels",
                              style=_S, layout=_LS())
        self.w_d_block = W.BoundedIntText(value=0, min=0, max=64, description="or: blocks of n x n (map)",
                                          style=_S, layout=_LS())
        self.w_d_go = W.Button(description="depth fit", icon="align-justify", button_style="warning")
        self.w_d_go.on_click(lambda _: self._depth())
        self.w_d_img = self._img("700px")
        self.w_d_info = W.HTML()
        depth_box = W.VBox([W.HTML("The Ti displacement may change along the beam (e.g. vortex tubes inclined to "
                                   "the beam in a [100] lamella, or different polarization near the surfaces). "
                                   "The crystal is split into slabs, each with its own displacement; all "
                                   "patterns of the region are fitted jointly with plane-wave multislice (slow: "
                                   "minutes per region; GPU recommended). Correlations show what is determined."),
                            W.HBox([self.w_d_n, self.w_d_free, self.w_d_reg]),
                            W.HBox([self.w_d_roi, self.w_d_block]), self.w_d_go, self.w_d_info, self.w_d_img])
        layers_box = W.VBox([
            W.HTML("In a superlattice cross-section, the patterns along a line parallel to the layers share the "
                   "same position in the layer stack. Their sum is fitted first (thickness, tilt, SrTiO3 fraction; "
                   "Ti displacement fixed at 0), then a library around these results is built and every pattern "
                   "is fitted starting from its line."),
            W.HBox([self.w_ly_angle, self.w_ly_find]), W.HBox([self.w_ly_width, self.w_ly_seg]),
            W.HTML("<b>Constraints</b> (prefer the local minima consistent with a thickness ramp and a smooth tilt "
                   "field; the Ti displacement is fitted only for single patterns, step 4)"),
            W.HBox([self.w_dl_go, self.w_dl_z, self.w_dl_win]),
            W.HBox([self.w_cs_ramp, self.w_cs_surface, self.w_cs_inc]),
            W.HBox([self.w_cs_tilt, self.w_cs_knots]), W.HBox([self.w_cs_w, self.w_cs_st, self.w_cs_sa]),
            W.HBox([self.w_ly_avg, self.w_ly_fit, self.w_ly_smooth]), W.HBox([self.w_ly_lib, self.w_ly_all]),
            W.HTML("<b>Monotonic pixels first</b> (pixels whose intensity changes monotonically with thickness / "
                   "tilt / Ti displacement get higher weights, annealed to equal weights as chi2 improves; "
                   "fits start on binned scan positions)"),
            W.HBox([self.w_mo_tmax, self.w_mo_n, self.w_mo_go]),
            W.HBox([self.w_mo_bins, self.w_mo_purity, self.w_mo_sf]), W.HBox([self.w_mo_dissolve, self.w_mo_run]),
            W.HTML("<b>3D sample model</b> (columns of unit cells with N layer displacements; probe through a "
                   "supercell around each column; experiment interpolated between the 4 nearest probe positions)"),
            W.HBox([self.w_sc_n, self.w_sc_layers, self.w_sc_sig, self.w_sc_it]),
            W.HBox([self.w_sc_nocentral, self.w_sc_go]),
            W.HBox([self.w_pt_it, self.w_pt_strain, self.w_pt_go]),
            W.HBox([self.w_pt_exp, self.w_pt_tstart, self.w_pt_toff, self.w_pt_ttop]),
            W.HBox([self.w_depth_sigma, W.HTML("<small>applies to all multi-layer fits (steps 7, 8, depth "
                                               "fits); GPU runs of the whole field of view: tab 5</small>")]),
            self.w_ly_info,
            self.w_ly_img])
        acc_l = W.Accordion(children=[layers_box])
        acc_l.set_title(0, "layers: average patterns per line, fit per line")
        acc_l.selected_index = None
        cmp_box = W.VBox([W.HBox([self.w_cmp_src, self.w_cmp_a, self.w_cmp_b, self.w_cmp_full, self.w_cmp_go]),
                          W.HBox([self.w_cmp_dn, self.w_cmp_abs, self.w_cmp_tilt, self.w_cmp_depth]),
                          W.HBox([self.w_cmp_meth, self.w_cmp_tgrid, self.w_cmp_tgmax]),
                          self.w_cmp_info, self.w_cmp_img])
        acc_c = W.Accordion(children=[cmp_box])
        acc_c.set_title(0, "compare data and fitted model (any pattern of the map, any line sum)")
        acc_c.selected_index = None
        acc_d = W.Accordion(children=[depth_box])
        acc_d.set_title(0, "depth-resolved Ti displacement (slab model)")
        acc_d.selected_index = None
        store_box = W.VBox([
            W.HTML("<small>Libraries take long to compute: store them where they are kept. A library built or "
                   "uploaded in this session is kept in memory until the session ends, also if storing "
                   "fails.</small>"),
            W.HBox([W.HTML("store in:", layout=W.Layout(width="70px")), self.w_st_dir, self.w_st_nomad,
                    self.w_st_nomad_folder, self.w_st_dl]),
            W.HBox([self.w_st_sel, self.w_st_go]),
            *([W.HBox([W.HTML("<b>From your computer:</b>", layout=W.Layout(width="150px")),
                       W.Box([self.w_lib_up], layout=W.Layout(width="400px"))])] if self.w_lib_up else []),
            self.w_st_status, *([self.downloader] if self.downloader is not None else [])])
        return W.VBox([
            W.HBox([self.w_lib_dir, self.w_lib_refresh]), self.w_lib_dir_info, self.w_lib["BaTiO3"],
            self.w_lib["SrTiO3"], W.HBox([self.w_lib_load]), self.w_lib_info, store_box, acc_b,
            W.HTML("<b>Fit</b> (thickness, tilt, Ti displacement u (in-plane) and w (growth), SrTiO3 fraction)"),
            W.HBox([self.w_mix, self.w_refl]), W.HBox([self.w_sbin, self.w_roi]),
            W.HBox([self.w_seeds, self.w_passes]), W.HBox([self.w_threads, self.w_tstep]), W.HBox([self.w_trange, self.w_fsw]), self.w_gradw,
            W.HTML("<small>Recommended order: test fit → refine disc radius/edge (if no vacuum reference) → "
                   "refine distortion → full pass (tab 2) → fit map.</small>"),
            W.HBox([self.w_test_y, self.w_test_x, self.w_test]), W.HBox([self.w_ap, self.w_dm, self.w_fit]),
            self.w_fit_info,
            self.w_fit_img, acc_l,
            W.HTML("<b>Maps</b>"), W.HBox([self.w_show, self.w_arrows]), W.HBox([self.w_sm, self.w_sm_mode,
                                                                                self.w_sm_w]),
            self.w_maps, acc_c, acc_d])

    # ------------------------------------------------------------------ libraries: where
    @staticmethod
    def _env_lib_dirs():
        """Library folders set by the administrator / user (``FIT4DSTEM_LIBRARIES``, several separated by
        ``os.pathsep``), e.g. a persistent folder shared by all users of a server."""
        return [os.path.abspath(d) for d in os.environ.get("FIT4DSTEM_LIBRARIES", "").split(os.pathsep)
                if d.strip()]

    def _lib_roots(self):
        """Server mode: folders below which the library folder may be chosen."""
        return [self.work_dir, self.data_dir] + self._env_lib_dirs()

    @staticmethod
    def _below(path, root):
        path, root = os.path.realpath(path), os.path.realpath(root)
        return path == root or path.startswith(root.rstrip(os.sep) + os.sep)

    def _lib_dir_changed(self):
        if getattr(self, "_lib_dir_guard", False):
            return
        d = os.path.abspath(os.path.expanduser(self.w_lib_dir.value.strip() or "."))
        if self.server_mode and not any(self._below(d, r) for r in self._lib_roots()):
            self.w_lib_dir_info.value = _html_ok(
                "on this server, the library folder must be below " + ", ".join(
                    f"<code>{html.escape(r)}</code>" for r in dict.fromkeys(self._lib_roots())) +
                " — to keep libraries, store them in the NOMAD project or download them", False)
            self._set_lib_dir_text(self.lib_dir)
            return
        self.lib_dir = d
        self._set_lib_dir_text(d)
        self._lib_dir_note()
        self._lib_refresh()

    def _set_lib_dir_text(self, d):
        self._lib_dir_guard = True
        try:
            self.w_lib_dir.value = d
        finally:
            self._lib_dir_guard = False

    def _lib_dir_note(self):
        d = self.lib_dir
        free = ""
        try:
            free = f"{__import__('shutil').disk_usage(d if os.path.isdir(d) else os.path.dirname(d)).free / 1e9:.1f}" \
                   f" GB free"
        except OSError:
            pass
        tmp = self.server_mode and self._below(d, self.work_dir)
        msg = (f"<small style='color:#b26a00'>temporary folder of this session (deleted when the session ends; "
               f"{free}): store libraries in the NOMAD project or download them</small>" if tmp else
               f"<small>{free}</small>")
        self.w_lib_dir_info.value = msg

    def _nomad_target(self, default_name="fit4dstem libraries"):
        """(url, token, upload_id) where libraries go in NOMAD: the project of tab 1 (dashboard), else the
        NOMAD settings of tab 1 (API token, upload ID)."""
        if self.project.connected:
            uid = self.project.ensure(default_name)
            if uid:
                return self.project.url, self.project.token, uid
        cl = self._nm_client()
        uid = self.w_nm_upload.value.strip()
        if not (cl.token and uid):
            raise ValueError("no NOMAD project: choose one in tab 1 (or enter an API token and upload ID there)")
        return cl.url, cl.token, uid

    def _nomad_reader(self):
        """(client, upload_id) of the NOMAD project to list libraries from, or (None, None)."""
        if self.project.connected and self.project.selected():
            return NomadClient(self.project.url, self.project.token), self.project.selected()
        uid = self.w_nm_upload.value.strip() if hasattr(self, "w_nm_upload") else ""
        if uid and self.w_nm_token.value:
            return self._nm_client(), uid
        return None, None

    # ------------------------------------------------------------------ libraries: list / load
    def _lib_refresh(self):
        dirs = [self.lib_dir, self.work_dir, os.path.join(self.work_dir, "nomad_downloads"), self.data_dir]
        files = []
        for d in dict.fromkeys(dirs):
            if os.path.isdir(d):
                for root, _, fs in os.walk(d):
                    for f in fs:
                        if f.endswith(".h5") and "lib" in f.lower():
                            files.append(os.path.join(root, f))
        files = sorted(set(files))
        opts = [(f"(this session) {n}", "session:" + n) for n in self.session_libs]
        opts += [(os.path.relpath(f, self.work_dir) if f.startswith(self.work_dir) else f, f) for f in files]
        cl, uid = self._nomad_reader()
        if cl is not None:
            try:
                for path in self._nomad_libs(cl, uid):
                    opts.append((f"(NOMAD {uid}) {path}", f"nomad:{uid}:{path}"))
            except Exception as e:  # noqa: BLE001
                self.log(f"libraries in NOMAD project {uid} not listed: {e}")
        for n, w in self.w_lib.items():
            cur = w.value
            w.options = [("(none)", "")] + opts
            vals = [v for _l, v in opts]
            if cur in vals:
                w.value = cur
                continue
            for lab, v in opts:
                if n.lower() in lab.lower():
                    w.value = v
                    break
        self.w_st_sel.options = [(n, n) for n in self.session_libs]
        if self.session_libs and self.w_st_sel.value is None:
            self.w_st_sel.value = list(self.session_libs)[-1]

    @staticmethod
    def _nomad_libs(cl, uid, max_depth=3, max_dirs=200):
        """Paths of library files (*lib*.h5) in the upload (breadth first, a few levels)."""
        out, todo, seen = [], [("", 0)], 0
        while todo and seen < max_dirs:
            path, depth = todo.pop(0)
            seen += 1
            for name, is_file, _size in cl.listdir(uid, path):
                p = f"{path}/{name}" if path else name
                if is_file:
                    if name.lower().endswith((".h5", ".hdf5")) and "lib" in name.lower():
                        out.append(p)
                elif depth + 1 < max_depth:
                    todo.append((p, depth + 1))
        return out

    def _lib_open(self, ref):
        """Library for a value of the library lists: path, ``session:<name>`` or ``nomad:<upload>:<path>``
        (read directly from NOMAD into memory, nothing written to disk)."""
        if ref.startswith("session:"):
            return self.session_libs[ref[8:]]
        if ref.startswith("nomad:"):
            _, uid, path = ref.split(":", 2)
            cl, _u = self._nomad_reader()
            if cl is None:
                raise ValueError("not connected to NOMAD")
            from .nomad import RemoteFile
            lib = ms.Library.load(RemoteFile(cl, uid, path, block_size=16 << 20, max_blocks=8))
            self.session_libs.setdefault(os.path.basename(path), lib)
            return lib
        return ms.Library.load(ref)

    @staticmethod
    def _lib_label(ref):
        return os.path.basename(ref.split(":", 2)[-1] if ref.startswith("nomad:") else ref.split(":", 1)[-1]
                                if ref.startswith("session:") else ref)

    def _lib_load(self):
        def work():
            libs = {}
            for n, w in self.w_lib.items():
                if w.value:
                    libs[n] = self._lib_open(w.value)
                    self.log(f"library {n}: {w.value} ({libs[n].data.nbytes / 1e6:.0f} MB, thickness "
                             f"{libs[n].thickness_nm[0]:.1f}-{libs[n].thickness_nm[-1]:.1f} nm, u {libs[n].u[0]}.."
                             f"{libs[n].u[-1]} pm, directions up to {libs[n].k[-1]:.1f} mrad)")
            if not libs:
                raise ValueError("choose at least one library")
            self.libs = libs
            z = {lb.meta.get("zone") for lb in libs.values()}
            E = {round(lb.meta.get("energy_eV", 0)) for lb in libs.values()}
            self.w_lib_info.value = (f"<small>{', '.join(libs)} loaded: zone {', '.join(z)}, "
                                     f"{', '.join(str(e / 1e3) for e in E)} kV</small>")
            if self.w_zone.value not in z:
                self.log(f"note: the libraries are for zone {z}, tab 1 says {self.w_zone.value}")
            self._lib_refresh()
        self.job.run(work)

    # ------------------------------------------------------------------ libraries: store
    def _lib_store(self, name, lib, targets=None, progress=None, stop=None, job=None):
        """Store a library as ticked (library folder, NOMAD project, download).  Returns a list of messages;
        raises if every chosen target failed.  job: the Job whose progress bar is used."""
        job = job or self.job
        targets = targets or {"dir": self.w_st_dir.value, "nomad": self.w_st_nomad.value, "dl": self.w_st_dl.value}
        if not any(targets.values()):
            return ["not stored (nothing ticked): kept in this session only"]
        done, errors, data = [], [], None

        def payload():
            nonlocal data
            if data is None:
                job.progress(0, f"serializing {name}")
                data = lib.to_bytes()
            return data
        if targets.get("dir"):
            try:
                import shutil
                os.makedirs(self.lib_dir, exist_ok=True)
                need = lib.file_size_estimate
                free = shutil.disk_usage(self.lib_dir).free
                if free < need:
                    raise OSError(f"not enough space in {self.lib_dir}: {free / 1e9:.2f} GB free, up to "
                                  f"{need / 1e9:.2f} GB needed")
                path = os.path.join(self.lib_dir, name)
                lib.save(path)
                done.append(f"stored in the library folder: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
            except Exception as e:  # noqa: BLE001
                errors.append(f"not stored in the library folder: {e}")
        if targets.get("nomad"):
            try:
                from .nomad_project import gui_url, put_bytes
                url, token, uid = self._nomad_target()
                t0 = time.time()

                def prog(sent, size):
                    job.progress(sent / max(size, 1), f"to NOMAD: {sent / 1e6:.0f} of {size / 1e6:.0f} MB "
                                                           f"({sent / max(time.time() - t0, 1e-3) / 1e6:.1f} MB/s)")
                p = put_bytes(url, token, payload(), uid, self.w_st_nomad_folder.value.strip(), name, progress=prog)
                done.append(f"stored in NOMAD project <a href='{gui_url(url, uid)}' target='_blank' rel='noopener'>{uid}</a>"
                            f": {html.escape(p)}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"not stored in NOMAD: {e}")
        if targets.get("dl"):
            try:
                if self.downloader is None:
                    raise RuntimeError("download needs ipyvuetify")
                n = self.downloader.send(payload(), name, stop=stop, progress=lambda s, t: job.progress(
                    s / max(t, 1), f"to your computer: {s / 1e6:.0f} of {t / 1e6:.0f} MB"))
                done.append(f"downloaded to your computer: {name} ({n / 1e6:.0f} MB; see the browser's downloads)")
            except InterruptedError:
                raise
            except Exception as e:  # noqa: BLE001
                errors.append(f"download failed: {e}")
        msg = "<br>".join([_html_ok(d) for d in done] + [_html_ok(html.escape(e), False) for e in errors])
        self.w_st_status.value = msg
        for d in done:
            self.log(f"library {name}: " + re.sub("<[^>]+>", "", d))
        for e in errors:
            self.log(f"library {name}: {e}")
        if errors and not done:
            raise RuntimeError("the library was not stored (it is kept in this session): " + "; ".join(errors))
        self._lib_refresh()
        return done

    def _lib_store_selected(self):
        name = self.w_st_sel.value
        if not name:
            self._status(self.w_st_status, "no library in this session (build, upload or load one)", False)
            return
        self.job_hpc.run(lambda: self._lib_store(name, self.session_libs[name], stop=self.job_hpc.stopped,
                                                 job=self.job_hpc))

    def _lib_upload_job(self, info, chunk=8 << 20):
        """Libraries from the user's computer: read into memory, kept in the session and stored as ticked (library
        folder / NOMAD project; not downloaded again)."""
        import io as _io
        try:
            files = self.w_lib_up.get_files(timeout=300)
            for f in files:
                name = os.path.basename(f["name"]) or "library.h5"
                size, buf, t0 = int(f["size"]), _io.BytesIO(), time.time()
                while buf.tell() < size:
                    b = f["file_obj"].read(min(chunk, size - buf.tell()))
                    if not b:
                        break
                    buf.write(b)
                    self.w_st_status.value = (f"<span style='color:#1565c0'>⬆ {html.escape(name)}: "
                                              f"{100 * buf.tell() / max(size, 1):.0f} % ({buf.tell() / 1e6:.0f} of "
                                              f"{size / 1e6:.0f} MB, {buf.tell() / max(time.time() - t0, 1e-3) / 1e6:.1f}"
                                              f" MB/s)</span>")
                if buf.tell() != size:
                    raise IOError(f"transfer of {name} incomplete ({buf.tell()} of {size} bytes)")
                buf.seek(0)
                lib = ms.Library.load(buf)
                del buf
                self.session_libs[name] = lib
                self.log(f"library uploaded: {name} ({lib.material}, {lib.meta.get('zone')}, "
                         f"{lib.meta.get('energy_eV', 0) / 1e3:.0f} kV)")
                self._lib_refresh()
                self.w_st_sel.value = name
                for n, w in self.w_lib.items():
                    if n.lower() in name.lower():
                        w.value = "session:" + name
                if self.w_st_dir.value or self.w_st_nomad.value:
                    self._lib_store(name, lib, {"dir": self.w_st_dir.value, "nomad": self.w_st_nomad.value})
                else:
                    self.w_st_status.value = _html_ok(f"{html.escape(name)} uploaded (kept in this session)")
        except Exception as e:  # noqa: BLE001
            self.w_st_status.value = _html_ok(f"library upload failed: {html.escape(str(e))}", False)

    def _lib_params(self):
        uw = [float(v) for v in self.w_b_uw.value.replace(";", ",").split(",") if v.strip()]
        radius = self.w_alpha.value + self.w_b_tilt.value + 1.0
        tc = [float(v) for v in self.w_b_kc.value.replace(";", ",").split(",") if v.strip()] or [0.0, 0.0]
        kc = ms.library_centre_for_tilt(tc[:2])           # crystal tilt centre -> centre of the directions
        return dict(material=self._materials()[self.w_b_mat.value], zone=self.w_zone.value,
                    energy_eV=self.w_E.value * 1e3, radius_mrad=radius, step_mrad=self.w_b_step.value,
                    g_max_inv_A=self.w_b_gmax.value, max_thickness_nm=self.w_b_tmax.value, u_pm=tuple(uw),
                    w_pm=tuple(uw), sampling=self.w_b_samp.value, absorption=self.w_b_abs.value,
                    device=self.w_b_dev.value, k_centre_mrad=(kc[0], kc[1]),
                    min_thickness_nm=max(0.0, self.w_b_tmin.value))

    def _lib_estimate(self):
        p = self._lib_params()
        eng = ms.Engine(p["material"], p["zone"], p["energy_eV"], p["sampling"], device=p["device"])
        ax, mask = ms.direction_grid(p["radius_mrad"], p["step_mrad"])
        KX, KY = np.meshgrid(ax, ax, indexing="ij")
        dirs = np.stack([KX[mask], KY[mask]], 1)
        hk, _ = cr.reflections(p["material"], p["zone"], p["g_max_inv_A"])
        t0 = time.time()
        eng.run([(2, 0, 0)], dirs, hk)
        dt = (time.time() - t0) / 2
        n = int(np.ceil(p["max_thickness_nm"] * 10 / eng.Lz))
        tot = dt * n * len(p["u_pm"]) * len(p["w_pm"])
        size = len(p["u_pm"]) ** 2 * n * len(hk) * len(ax) ** 2 * 2 / 1e9
        free = ""
        if self.w_st_dir.value:
            try:
                import shutil
                free = f"; {shutil.disk_usage(self.lib_dir).free / 1e9:.1f} GB free in the library folder"
            except OSError:
                pass
        self.log(f"library estimate: {len(dirs)} directions, {len(hk)} reflections, {n} cells, "
                 f"{len(p['u_pm']) ** 2} structures: about {tot / 60:.0f} min, {size:.2f} GB (memory and file)"
                 f"{free}")

    def _tilt_survey(self, max_tilt=10.0, n_patterns=16):
        """Crystal tilt of a few coarse patterns from a quick library (one structure, wide direction range): a bent
        lamella can be tilted by several mrad, beyond the range of a library built for small tilts, and the fits then
        end in wrong minima.  Sets the max. tilt of the library builder."""
        if not self._need("cal"):
            return
        if not self.cal.mrad_per_px:
            self.log("assign the crystal axes first (tab 2)")
            return

        def work():
            p = self._lib_params()
            radius = self.w_alpha.value + max_tilt + 1.0
            self.log(f"tilt survey: library {p['material'].name} {p['zone']} up to {radius:.1f} mrad (one structure)")
            lib = ms.build_library(p["material"], p["zone"], p["energy_eV"], radius_mrad=radius, step_mrad=0.75,
                                   g_max_inv_A=min(p["g_max_inv_A"], 1.0), max_thickness_nm=p["max_thickness_nm"],
                                   u_pm=(0.0,), w_pm=(0.0,), sampling=p["sampling"], absorption=p["absorption"],
                                   device=p["device"], progress=lambda f: self.job.progress(0.6 * f, "survey library"),
                                   stop=self.job.stopped, log=None)
            model = fm.DetectorModel({p["material"].name: lib}, self.cal)
            opt = fm.FitOptions(refine_lattice=False, gain=self.w_gain.value, seed_uw=(0.0,))
            fit = fm.PatternFitter(model, opt)
            # patterns of the specimen: not vacuum (most counts) and not the scan border
            counts = np.array([float(f.sum()) for f in self.coarse_frames])
            pos = np.array(self.coarse_pos, float)
            sy, sx = self.ds.scan_shape
            ok = (counts < 1.15 * np.median(counts)) & (pos[:, 0] > 0.05 * sy) & (pos[:, 0] < 0.95 * sy) & \
                 (pos[:, 1] > 0.05 * sx) & (pos[:, 1] < 0.95 * sx)
            cand = np.nonzero(ok)[0] if ok.sum() >= 4 else np.arange(len(counts))
            k = cand[np.linspace(0, len(cand) - 1, min(n_patterns, len(cand))).astype(int)]
            tilts, costs = [], []
            for j, i in enumerate(k):
                f = self.coarse_frames[i]
                m = self.cal.measure(f)
                red = fm.reduce_frame(f, m["c"], m["G"], model, self.w_gain.value)
                q, cost, _ = fit.fit(red, global_search=True, n_local=2)
                if q[0] > 2.0:                       # crystal (not vacuum / amorphous)
                    tilts.append(q[1:3])
                    costs.append(cost / max(len(red.y) - len(q), 1))
                self.job.progress(0.6 + 0.4 * (j + 1) / len(k), f"survey fit {j + 1}/{len(k)}")
            if not tilts:
                raise ValueError("no crystalline patterns in the coarse sample")
            tilts = np.array(tilts)
            mag = np.hypot(*tilts.T)
            t90 = float(np.percentile(mag, 90))
            need = min(max_tilt, np.ceil((t90 + 1.0) * 2) / 2)
            self.w_b_tilt.value = need
            self.log(f"tilt survey ({len(tilts)} patterns): median tilt ({np.median(tilts[:, 0]):.1f}, "
                     f"{np.median(tilts[:, 1]):.1f}) mrad, 90 % of |tilt| below {t90:.1f} mrad (reduced chi2 "
                     f"{np.median(costs):.1f}) -> max. tilt set to {need:.1f} mrad (library radius "
                     f"{self.w_alpha.value + need + 1:.1f} mrad)" +
                     (" — at the survey limit, the tilt may be larger" if t90 > max_tilt - 0.5 else ""))
        self.job.run(work)

    def _check_tilt_limit(self, tilts):
        """Warn when fitted tilts reach the range of the libraries (the fits are then unreliable)."""
        if self.model is None or tilts is None:
            return
        lim = self.model.limits()["tilt"]
        t = np.asarray(tilts, float).reshape(-1, 2)
        t = t[np.isfinite(t).all(1)]
        if not len(t):
            return
        at = np.mean(np.max(np.abs(t), 1) > lim - 0.3)
        if at > 0.02:
            self.log(f"⚠ {100 * at:.0f} % of the fitted tilts are at the limit of the libraries (±{lim:.1f} mrad): "
                     f"the crystal is tilted more than the libraries cover — run 'survey crystal tilt' and build "
                     f"libraries with a larger max. tilt")

    def _lib_build(self):
        p = self._lib_params()
        name = (f"lib_{p['material'].name}_{p['zone'].strip('[]')}_{p['energy_eV'] / 1e3:.0f}kV_"
                f"{p['radius_mrad']:.1f}mrad")
        if any(p["k_centre_mrad"]):
            name += f"_tilt{-p['k_centre_mrad'][0]:+.1f}{-p['k_centre_mrad'][1]:+.1f}"
        if p["min_thickness_nm"] > 0 or p["max_thickness_nm"] != 50:
            name += f"_{p['min_thickness_nm']:.0f}-{p['max_thickness_nm']:.0f}nm"
        if len(p["u_pm"]) == 1 and len(p["w_pm"]) == 1:
            name += "_tt"
        name += ".h5"
        if not (self.w_st_dir.value or self.w_st_nomad.value or self.w_st_dl.value):
            self.log("note: no place to store the library is ticked: it is kept in this session only")

        def work():
            lib = ms.build_library(path=None, progress=self.job.progress, stop=self.job.stopped, log=self.log, **p)
            self.session_libs[name] = lib            # kept even if storing fails
            self._lib_refresh()
            self.w_st_sel.value = name
            mat = p["material"].name
            if mat in self.w_lib:
                self.w_lib[mat].value = "session:" + name
            self.log(f"library built: {name} ({lib.data.nbytes / 1e6:.0f} MB in memory)")
            self._lib_store(name, lib, stop=self.job.stopped)
        self.job.run(work)

    def _options(self):
        tr = None
        txt = self.w_trange.value.replace(";", ",").strip()
        if txt:
            v = [float(x) for x in txt.split(",") if x.strip()]
            if len(v) != 2:
                raise ValueError("thickness range: two numbers 'min, max' (nm)")
            tr = (v[0], v[1])
        return fm.FitOptions(mixture=self.w_mix.value and len(self.libs) > 1, gain=self.w_gain.value,
                             refine_lattice=self.w_refl.value, t_grid_step_nm=self.w_tstep.value, t_range=tr,
                             feature_weight=max(0.0, float(self.w_fsw.value or 0)),
                             gradient_weight=float(self.w_gradw.value or 0.0))

    def _make_model(self):
        if not self.libs:
            raise ValueError("load the libraries first")
        if self.cal is None or not self.cal.mrad_per_px:
            raise ValueError("calibrate first (tab 2)")
        self._bg_settings(self.cal)
        if self.cal.centre_map is None:
            calm.apply_interpolated(self.cal, self.ds.scan_shape)
        libs = {k: v for k, v in self.libs.items() if self.w_mix.value or k == "BaTiO3" or len(self.libs) == 1}
        self.model = fm.DetectorModel(libs, self.cal)
        return self.model

    def _roi(self, text, shape):
        t = text.strip()
        if not t:
            return None
        v = [int(float(a)) for a in t.split(",")]
        return (max(0, v[0]), min(shape[0], v[1]), max(0, v[2]), min(shape[1], v[3]))

    def _test_fit(self):
        if not self._need("ds"):
            return

        def work():
            model = self._make_model()
            iy, ix = self.w_test_y.value, self.w_test_x.value
            f = self.ds.frame(iy, ix)
            c, G = self.cal.centre_map[iy, ix], self.cal.G_map[iy, ix]
            if not (np.all(np.isfinite(c)) and np.all(np.isfinite(G))):
                raise ValueError(f"no valid lattice calibration at pattern ({iy}, {ix}) (centre / G map is nan) -- "
                                 "choose another test pattern or redo the calibration (tab 2)")
            fit = fm.PatternFitter(model, self._options())
            red = fm.reduce_frame(f, c, G, model, self.w_gain.value)
            p, cost, s = fit.fit(red, global_search=True, n_local=3)
            if fit.opt.refine_lattice:
                c, G, _ = fit.refine_lattice(red, p, c, G)
                p, cost, s = fit.local_fit(red, p)
            M, sc, b = fit.predict(red, p)
            img = np.zeros(f.size)
            img[red.geo.pix] = M
            dat = np.zeros(f.size)
            dat[red.geo.pix] = red.y
            names = fm.PARAMS[:fit.nparam]
            txt = ", ".join(f"{n} = {v:.3f} ± {e:.3f}" for n, v, e in zip(names, p, s if s is not None else
                                                                           [np.nan] * len(p)))
            self.w_fit_info.value = (f"<small>pattern ({iy}, {ix}): {txt}; reduced chi2 "
                                     f"{cost / max(len(red.y) - len(p), 1):.2f}</small>")
            self.w_fit_img.value = plots.compare(dat.reshape(f.shape), img.reshape(f.shape),
                                                 title=f"pattern ({iy}, {ix}), disc pixels")
            self.log("test fit: " + txt)
            self._check_tilt_limit(p[1:3])
        self.job.run(work)

    def _refine_aperture(self):
        if not self._need("cal"):
            return

        def work():
            model = self._make_model()
            opt = self._options()
            opt.refine_lattice = False
            k = np.linspace(0, len(self.coarse_frames) - 1, min(4, len(self.coarse_frames))).astype(int)
            frames, lats, pars = [], [], []
            for j, i in enumerate(k):
                f = self.coarse_frames[i]
                m = self.cal.measure(f)
                fit = fm.PatternFitter(model, opt)
                red = fm.reduce_frame(f, m["c"], m["G"], model, self.w_gain.value)
                p, _, _ = fit.fit(red, global_search=True, n_local=2)
                frames.append(f)
                lats.append((m["c"], m["G"]))
                pars.append(p)
                self.job.progress((j + 1) / (len(k) + 2), f"fit of coarse pattern {j + 1}/{len(k)}")
            libs = dict(model.libs)
            r, e, rc, ec = calm.refine_aperture(self.cal, lambda: fm.DetectorModel(libs, self.cal), frames, lats,
                                                pars, lambda mdl: fm.PatternFitter(mdl, opt))
            self.model = None
            self.log(f"disc radius {r:.2f} px, edge width {e:.2f} px (model); cost per pixel vs radius: " +
                     ", ".join(f"{a:.2f}: {b:.3f}" for a, b in rc))
            self._show_cal_info()
        self.job.run(work)

    def _refine_distortion(self):
        if not self._need("cal"):
            return

        def work():
            model = self._make_model()
            opt = self._options()
            opt.refine_lattice = False
            k = np.linspace(0, len(self.coarse_frames) - 1, min(9, len(self.coarse_frames))).astype(int)
            frames, lats, pars = [], [], []
            for j, i in enumerate(k):
                f = self.coarse_frames[i]
                m = self.cal.measure(f)
                fit = fm.PatternFitter(model, opt)
                red = fm.reduce_frame(f, m["c"], m["G"], model, self.w_gain.value)
                p, _, _ = fit.fit(red, global_search=True, n_local=2)
                frames.append(f)
                lats.append((m["c"], m["G"]))
                pars.append(p)
                self.job.progress((j + 1) / (len(k) + 3), f"fit of coarse pattern {j + 1}/{len(k)}")
            libs = dict(model.libs)
            order = self.w_dist_order.value or 3
            fm.refine_distortion(lambda: fm.PatternFitter(fm.DetectorModel(libs, self.cal), opt), self.cal, frames,
                                 lats, pars, order=order, n_iter=2, log=self.log)
            # coarse maps with the new distortion (the full pass of tab 2 should be repeated)
            meas = [self.cal.measure(f) for f in self.coarse_frames]
            self.coarse_meas = meas
            self.cal.coarse_centres = np.array([m["c"] for m in meas])
            self.cal.coarse_G = np.array([m["G"] for m in meas])
            calm.apply_interpolated(self.cal, self.ds.scan_shape)
            self.model = None
            self.w_cal_img2.value = plots.distortion_field(self.cal.distortion, self.cal.det_shape)
            self.w_cal_info.value = "<small>" + self.cal.summary() + " — repeat the full pass (tab 2)</small>"
        self.job.run(work)

    def _fit_map(self):
        if not self._need("ds"):
            return

        def work():
            model = self._make_model()
            roi = self._roi(self.w_roi.value, self.ds.scan_shape)
            mf = fm.MapFitter(self.ds, self.cal, model, self._options(), scan_bin=self.w_sbin.value, roi=roi,
                              progress=self.job.progress, log=self.log, stop=self.job.stopped,
                              n_threads=self.w_threads.value)
            self.mapfitter = mf
            self.result_fitter = mf.fitter
            mf.load()
            seeds = fm.seed_grid(mf.shape, self.w_seeds.value)
            self.result = mf.run(seeds, refine_passes=self.w_passes.value)
            self.result.info.update(roi=roi, scan_bin=self.w_sbin.value)
            P = self.result.params
            self._check_tilt_limit(P[..., 1:3])
            if self.descan is not None:
                self._update_deflection()
            self._compute_strain()
            self._show_maps()
        self.job.run(work)

    # ------------------------------------------------------------------ derived maps
    def _smoothed(self, a, k=None):
        R = self.result
        s = self.w_sm.value
        if s <= 0:
            return a
        seg = fm.segment_layers(R.params[..., 5]) if (self.w_sm_mode.value == "layers" and
                                                         R.params.shape[-1] > 5) else None
        wts = None
        if self.w_sm_w.value and k is not None:
            sg = R.sigma[..., k]
            wts = 1 / np.where(np.isfinite(sg) & (sg > 0), sg, np.inf) ** 2
        return fm.smooth_map(a, s, weights=wts, segments=seg)

    def _compute_strain(self):
        R = self.result
        if R is None:
            return
        lat = R.lattice if R.lattice is not None and np.isfinite(R.lattice).any() else None
        if lat is None:
            return
        seg = fm.segment_layers(R.params[..., 5]) if R.params.shape[-1] > 5 else None
        try:
            self.strain = st.strain_maps(lat, self.cal.B_cry, ref_mask=None if seg is None else seg == 0)
        except ValueError as e:
            self.log(f"strain: {e}")

    def _step_nm(self):
        b = self.result.bin if self.result is not None else 1
        return (self.w_step.value * b, self.w_step.value * b)

    def current_maps(self):
        """All maps (smoothed as displayed): {name: (array, units, long name, method)}."""
        R = self.result
        if R is None:
            return {}
        out = {}
        labels = {"thickness_nm": ("thickness", "nm"), "tilt_x_mrad": ("tilt_x", "mrad"),
                  "tilt_y_mrad": ("tilt_y", "mrad"), "u_pm": ("Ti_displacement_u", "pm"),
                  "w_pm": ("Ti_displacement_w", "pm"), "f_STO": ("SrTiO3_fraction", "")}
        sm = self.w_sm.value
        meth = "CBED fit (fit4dstem)" + (f", smoothed sigma {sm} px ({self.w_sm_mode.value})" if sm > 0 else "")
        for k, n in enumerate(R.names):
            lab, u = labels[n]
            out[lab] = (self._smoothed(R.params[..., k], k), u, lab.replace("_", " "), meth)
            out[lab + "_sigma"] = (R.sigma[..., k], u, lab.replace("_", " ") + " uncertainty", "Cramer-Rao (fit)")
        out["reduced_chi2"] = (R.reduced_chi2(), "", "reduced chi2 (Anscombe)", "fit quality")
        mat = self._materials()["BaTiO3"]
        P = cr.polarization(mat, self.w_zone.value, out["Ti_displacement_u"][0], out["Ti_displacement_w"][0])
        out["polarization_x"] = (P[..., 0], "uC/cm^2", "polarization estimate in-plane", "Born effective charges")
        out["polarization_y"] = (P[..., 1], "uC/cm^2", "polarization estimate growth", "Born effective charges")
        if self.strain is not None:
            for key, lab in (("exx", "strain_xx"), ("eyy", "strain_yy"), ("exy", "strain_xy"),
                             ("rotation_rad", "lattice_rotation")):
                out[lab] = (self._smoothed(self.strain[key]), "rad" if "rot" in key else "", lab.replace("_", " "),
                            "disc lattice, relative to mean BaTiO3")
        if self.deflection is not None and self.deflection.shape[:2] == R.shape:
            d = self.deflection
            t = out["thickness"][0]
            integ, E = ref.field_maps(d, t, self.w_E.value * 1e3)
            out["deflection_x"] = (self._smoothed(d[..., 0]), "mrad", "beam deflection in-plane", "beam - vacuum ref.")
            out["deflection_y"] = (self._smoothed(d[..., 1]), "mrad", "beam deflection growth", "beam - vacuum ref.")
            out["field_x"] = (self._smoothed(E[..., 0]), "MV/cm", "projected field / thickness, in-plane",
                              "deflection")
            out["field_y"] = (self._smoothed(E[..., 1]), "MV/cm", "projected field / thickness, growth",
                              "deflection")
        return out

    def _show_maps(self):
        if self.result is None:
            return
        try:
            m = self.current_maps()
        except Exception as e:  # noqa: BLE001
            self.log(f"maps: {e}")
            return
        mode = self.w_show.value
        quiv = dict(u=m["Ti_displacement_u"][0], w=m["Ti_displacement_w"][0], step=self.w_arrows.value)
        if mode == "structure":
            keys = [("thickness", "viridis"), ("tilt_x", "RdBu_r"), ("tilt_y", "RdBu_r"),
                    ("Ti_displacement_u", "RdBu_r"), ("Ti_displacement_w", "RdBu_r"), ("SrTiO3_fraction", "gray")]
        elif mode == "polar":
            amp = np.hypot(m["Ti_displacement_u"][0], m["Ti_displacement_w"][0])
            m["|Ti displacement|"] = (amp, "pm", "", "")
            keys = [("|Ti displacement|", "magma"), ("polarization_x", "RdBu_r"), ("polarization_y", "RdBu_r")]
            quiv["on"] = "|Ti displacement| (pm)"
        elif mode == "strain":
            keys = [("strain_xx", "RdBu_r"), ("strain_yy", "RdBu_r"), ("strain_xy", "RdBu_r"),
                    ("lattice_rotation", "RdBu_r")]
        elif mode == "field":
            keys = [("deflection_x", "RdBu_r"), ("deflection_y", "RdBu_r"), ("field_x", "RdBu_r"),
                    ("field_y", "RdBu_r")]
        else:
            keys = [("thickness_sigma", "viridis"), ("Ti_displacement_u_sigma", "viridis"),
                    ("Ti_displacement_w_sigma", "viridis"), ("reduced_chi2", "viridis")]
        items = []
        for k, cmap in keys:
            if k in m:
                a, u = m[k][0], m[k][1]
                items.append((f"{k} ({u})" if u else k, a, cmap, None))
        if not items:
            self.w_maps.value = b""
            return
        self.w_maps.value = plots.maps(items, step_nm=self._step_nm(), ncols=3,
                                       quiver=quiv if mode == "polar" else None)

    # ------------------------------------------------------------------ depth
    # ------------------------------------------------------------------ layers
    def _virtual(self):
        """Total counts of every pattern (from the full pass of tab 2, else read once)."""
        cal = self.cal
        if cal is not None and cal.counts_map is not None and cal.counts_map.shape == tuple(self.ds.scan_shape):
            return cal.counts_map
        if self.vimg is None or self.vimg.shape != tuple(self.ds.scan_shape):
            self.vimg = ly.virtual_image(self.ds, progress=self.job.progress, stop=self.job.stopped)
        return self.vimg

    def _ly_find(self):
        if not self._need("ds"):
            return

        def work():
            img = self._virtual()
            roi = self._roi(self.w_roi.value, self.ds.scan_shape)
            sub = img if roi is None else img[roi[0]:roi[1], roi[2]:roi[3]]
            ang, per, con = ly.layer_orientation(sub)
            self.layer_period_px = float(per)
            self.w_ly_angle.value = round(ang, 3)
            self.log(f"layers: lines at {ang:.2f}° to the scan x axis, period {per:.1f} scan px "
                     f"({per * self.w_step.value:.2f} nm), profile contrast {con:.2f}")
            g = ly.line_groups(img.shape, ang, self.w_ly_width.value, 1, roi)
            prof = np.array([img[g.index == k].mean() for k in range(g.count)])
            self.w_ly_img.value = plots.profile(g.s * self.w_step.value, [prof], ["total counts"],
                                                xlabel="position across the layers (nm)", ylabel="counts",
                                                title=f"virtual image along the layer lines ({ang:.2f}°)")
        self.job.run(work)

    def _ly_average(self):
        if not self._need("cal"):
            return

        def work():
            if self.cal.centre_map is None:
                calm.apply_interpolated(self.cal, self.ds.scan_shape)
            roi = self._roi(self.w_roi.value, self.ds.scan_shape)
            g = ly.line_groups(self.ds.scan_shape, self.w_ly_angle.value, self.w_ly_width.value,
                               self.w_ly_seg.value, roi)
            self.line_avg = ly.average_patterns(self.ds, g, self.cal, progress=self.job.progress,
                                                stop=self.job.stopped)
            self.line_result, self.line_reds = None, {}
            la = self.line_avg
            self.w_ly_info.value = (f"<small>{g.count} line sums ({int(g.n.min())}-{int(g.n.max())} patterns each; "
                                    f"beam position spread up to {np.nanmax(la.spread_px):.2f} px"
                                    f"{', aligned' if la.info['aligned'] else ''})</small>")
            self.w_cmp_src.value = "line"
            self.log(f"averaged the patterns of {g.count} lines at {g.angle_deg:.2f}°")
        self.job.run(work)

    def _ly_fit(self):
        if self.line_avg is None:
            self.log("average the patterns per line first")
            return

        def work():
            model = self._make_model()
            opt = self._options()
            opt.fixed_uw = (float(np.clip(0.0, model.limits()["u"][0], model.limits()["u"][1])),
                            float(np.clip(0.0, model.limits()["w"][0], model.limits()["w"][1])))
            opt.refine_lattice = False
            fit = fm.PatternFitter(model, opt)
            self.line_fitter = fit
            res, reds = ly.fit_lines(self.line_avg, fit, progress=self.job.progress, stop=self.job.stopped,
                                     log=self.log)
            if self.w_ly_smooth.value:
                res = ly.smooth_lines(self.line_avg, fit, res, reds, progress=self.job.progress,
                                      stop=self.job.stopped, log=self.log)
            self.line_result, self.line_reds = res, reds
            if self.w_cs_ramp.value or self.w_cs_tilt.value:
                res = self._constrain_lines(fit, res, reds)
                self.line_result = res
            self._ly_show()
            self._check_tilt_limit(res.params[:, 1:3])
        self.job.run(work)

    def _constrain_lines(self, fit, res, reds):
        """Thickness ramp (consistent with the local minima of every 3rd line) and tilt field (cubic spline,
        separate regions between dislocations); the lines are re-fitted with penalties towards them."""
        g = self.line_avg.groups
        step = self.w_step.value
        nb = cs.group_neighbours(g)
        ref = np.full_like(res.params, np.nan)
        sig = np.full(res.params.shape[1], np.inf)
        if self.w_cs_ramp.value:
            side = self.w_cs_surface.value
            if side == 0:
                img = self._virtual()
                cnt = np.array([img[g.index == i].mean() for i in range(g.count)])
                side = cs.surface_side(g, cnt)
            L = fit.lim["t"]
            tg = np.arange(max(L[0], 5.0), L[1] + 1e-9, 5.0)
            sub = np.nonzero(g.line % 3 == 0)[0]
            idx, C, _ = cs.thickness_profiles(reds, fit, res, tg, subset=sub, progress=self.job.progress,
                                              stop=self.job.stopped, log=self.log)
            self.ramp = cs.fit_ramp(g.s[idx], g.p[idx], tg, C, side, step,
                                    min_increase=max(0.0, self.w_cs_inc.value / 100.0))
            r = self.ramp
            self.w_ly_img.value = plots.ramp_landscape(r)
            self.log(f"thickness ramp: t = {r.a:.1f} nm + {r.b:.3f} x depth + {r.c:.3f} x along the layers "
                     f"(surface at {'small' if side > 0 else 'large'} s; mean excess cost {r.score:.3f})")
            ref[:, 0] = r(g.s, g.p)
            sig[0] = self.w_cs_st.value
            res = cs.refit_with_priors(reds, fit, res, ref, sig, weight=self.w_cs_w.value, neighbours=nb,
                                       progress=self.job.progress, stop=self.job.stopped, log=self.log)
        if self.w_cs_tilt.value:
            disl = self.disloc if self.disloc is not None and self.disloc.shape == tuple(self.ds.scan_shape) \
                else np.zeros(self.ds.scan_shape, bool)
            for it in range(2):
                cy = np.round(g.cy).astype(int)
                cx = np.round(g.cx).astype(int)
                ok = np.isfinite(res.params).all(1) & ~disl[cy, cx]
                self.tilt_field = cs.TiltField(self.ds.scan_shape, self.w_cs_knots.value).fit(
                    g.cy[ok], g.cx[ok], res.params[ok, 1:3], weights=np.sqrt(g.n[ok]), dislocations=disl)
                ref[:, 1:3] = self.tilt_field(g.cy, g.cx)
                sig[1:3] = self.w_cs_sa.value
                self.log(f"tilt field ({self.w_cs_knots.value} x {self.w_cs_knots.value}, {len(self.tilt_field.coef)} "
                         f"region(s)): rms deviation of the lines "
                         f"{np.mean(list(self.tilt_field.rms.values()) or [np.nan]):.2f} mrad")
                res = cs.refit_with_priors(reds, fit, res, ref, sig, weight=self.w_cs_w.value, neighbours=nb,
                                           progress=self.job.progress, stop=self.job.stopped, log=self.log)
        res.info["reference"] = ref
        return res

    def _dislocations(self):
        if not self._need("cal"):
            return

        def work():
            if self.cal.centre_map is None:
                calm.apply_interpolated(self.cal, self.ds.scan_shape)
            if getattr(self, "diffuse", None) is None or self.diffuse.shape != tuple(self.ds.scan_shape):
                self.diffuse = cs.diffuse_map(self.ds, self.cal, progress=self.job.progress, stop=self.job.stopped)
            img = self._virtual()
            vac = img > 0.85 * np.percentile(img, 99)
            self.disloc = cs.find_dislocations(self.diffuse, size=self.w_dl_win.value, z=self.w_dl_z.value,
                                               exclude=vac, layer_angle_deg=self.w_ly_angle.value)
            R = cs.remove_layer_profile(self.diffuse, self.w_ly_angle.value, vac)
            self.w_ly_img.value = plots.dislocation_map(self.diffuse, R, self.disloc, img)
            self.log(f"dislocation candidates: {100 * self.disloc.mean():.1f} % of the patterns (threshold "
                     f"{self.w_dl_z.value} σ, window {self.w_dl_win.value} px)")
        self.job.run(work)

    def _ly_show(self):
        la, res = self.line_avg, self.line_result
        if la is None or res is None:
            return
        g = la.groups
        self.w_ly_img.value = plots.line_profiles(
            g.s * self.w_step.value, res.params, res.names, chi2=res.chi2,
            feature=(res.feature_data, res.feature_model), seg=g.seg, reference=res.info.get("reference"),
            title=f"line sums at {g.angle_deg:.2f}° (Ti displacement fixed; dashed: thickness ramp / tilt field)")
        P = res.params
        ok = np.isfinite(P).all(1)
        self.w_ly_info.value = (f"<small>{ok.sum()} lines: thickness {np.nanmin(P[:, 0]):.1f}-{np.nanmax(P[:, 0]):.1f}"
                                f" nm, tilt x {np.nanmin(P[:, 1]):.1f}..{np.nanmax(P[:, 1]):.1f}, tilt y "
                                f"{np.nanmin(P[:, 2]):.1f}..{np.nanmax(P[:, 2]):.1f} mrad, median reduced chi2 "
                                f"{np.nanmedian(res.chi2):.1f}</small>")

    def _ly_library(self):
        if self.line_result is None:
            self.log("fit the line sums first")
            return
        q = ly.local_library_parameters(self.line_result, self.w_alpha.value)
        if self.ramp is not None:                        # thickness range of the ramp over the scan (+- 2 sigma)
            from .layers import _coords
            sc, pc = _coords(self.ds.scan_shape, self.line_avg.groups.angle_deg)
            tt = self.ramp(sc, pc)
            q["min_thickness_nm"] = round(max(0.0, float(np.nanmin(tt)) - 2 * self.w_cs_st.value), 1)
            q["max_thickness_nm"] = round(float(np.nanmax(tt)) + 2 * self.w_cs_st.value, 1)
        self.w_b_kc.value = f"{q['k_centre_mrad'][0]:.2f}, {q['k_centre_mrad'][1]:.2f}"
        self.w_b_tilt.value = q["max_tilt_mrad"]
        self.w_b_tmin.value = q["min_thickness_nm"]
        self.w_b_tmax.value = q["max_thickness_nm"]
        self.log(f"library builder set from the line fits: tilt centre {q['k_centre_mrad']} mrad, max. tilt "
                 f"{q['max_tilt_mrad']} mrad around it (radius {q['radius_mrad']} mrad), thickness "
                 f"{q['min_thickness_nm']}-{q['max_thickness_nm']} nm; choose the u, w grid and build both "
                 f"materials, then load them and run step 4")

    def _ly_fit_all(self):
        if self.line_result is None or self.line_avg is None:
            self.log("fit the line sums first (steps 1, 2)")
            return

        def work():
            model = self._make_model()
            opt = self._options()
            fit = fm.PatternFitter(model, opt)
            L = model.limits()
            prior0 = ly.line_prior(self.line_avg.groups, self.line_result)

            def prior(iy, ix):
                out = []
                for p in prior0(iy, ix):
                    p = np.array(p, float)
                    p[1] = np.clip(p[1], L["tilt_centre"][0] - L["tilt"], L["tilt_centre"][0] + L["tilt"])
                    p[2] = np.clip(p[2], L["tilt_centre"][1] - L["tilt"], L["tilt_centre"][1] + L["tilt"])
                    p[0] = np.clip(p[0], L["t"][0], L["t"][1])
                    for u, w in ((0.0, 0.0), (15.0, 15.0), (-15.0, -15.0)):
                        q = p.copy()
                        q[3], q[4] = np.clip(u, *L["u"]), np.clip(w, *L["w"])
                        out.append(q)
                return out
            roi = self._roi(self.w_roi.value, self.ds.scan_shape)
            reference = None
            if self.ramp is not None or self.tilt_field is not None:
                from .layers import _coords
                sc, pc = _coords(self.ds.scan_shape, self.line_avg.groups.angle_deg)
                npar = fit.nparam

                def reference(iy, ix):
                    ref = np.full(npar, np.nan)
                    sig = np.full(npar, np.inf)
                    if self.ramp is not None:
                        ref[0], sig[0] = self.ramp(sc[iy, ix], pc[iy, ix]), self.w_cs_st.value
                    if self.tilt_field is not None:
                        tt = self.tilt_field(iy, ix)[0]
                        if np.isfinite(tt).all():
                            ref[1:3], sig[1:3] = tt, self.w_cs_sa.value
                    return ref, sig
            self.result = ly.fit_patterns_streaming(self.ds, self.cal, fit, prior, roi=roi,
                                                    n_threads=self.w_threads.value, progress=self.job.progress,
                                                    stop=self.job.stopped, log=self.log, reference=reference,
                                                    prior_weight=self.w_cs_w.value)
            if getattr(fit.model, "n_outside", 0):
                self.log(f"⚠ {fit.model.n_outside} patterns needed directions outside the libraries (clamped): "
                         f"build libraries around the right tilt centre with a larger max. tilt")
            self.result_fitter = fit
            self.mapfitter = None
            self._check_tilt_limit(self.result.params[..., 1:3])
            if self.descan is not None:
                self._update_deflection()
            self._compute_strain()
            self._show_maps()
        self.job.run(work)

    # ------------------------------------------------------------------ monotonic pixels first
    def _mono_context(self):
        if self.line_result is None or self.line_avg is None:
            raise ValueError("fit the line sums first (steps 1, 2)")
        roi = self._roi(self.w_roi.value, self.ds.scan_shape)
        g = self.line_avg.groups
        sel = np.isfinite(self.line_result.params).all(1)
        if roi is not None:
            y0, y1, x0, x1 = roi
            ids = np.unique(g.index[y0:y1, x0:x1])
            inside = np.zeros(len(sel), bool)
            inside[ids[ids >= 0]] = True
            sel &= inside
        if not sel.any():
            raise ValueError("no fitted line sums inside the region")
        return roi, sel

    def _mono_analyse(self):
        def work():
            roi, sel = self._mono_context()
            model = self._make_model()
            P = self.line_result.params[sel]
            la = self.line_avg
            tot = la.sums[sel].sum(0)
            red = fm.reduce_frame(tot, la.centre[sel].mean(0), la.lattice[sel].mean(0), model)
            gi = mo.strongest_discs(red, model, self.w_mo_n.value)
            tc = np.nanmedian(P[:, 1:3], 0)
            spread = float(np.nanmax(np.hypot(*(P[:, 1:3] - tc).T)))
            alpha = self.cal.radius_px * self.cal.mrad_per_px
            radius = alpha + 1.0 + spread + 3.0
            t_fit = float(np.nanmedian(P[:, 0]))
            self.log(f"monotonicity: {len(gi)} discs, crystal tilt {tc[0]:.2f}, {tc[1]:.2f} mrad, directions within "
                     f"{radius:.1f} mrad, thickness 0-{self.w_mo_tmax.value:.0f} nm (score around {t_fit:.0f} nm)")
            self.mono_maps = mo.analyse(cr.MATERIALS["BaTiO3"], "[100]", self.w_E.value * 1e3, model, gi, tc, radius,
                                        t_range=(0.0, self.w_mo_tmax.value), t_fit=t_fit, step_mrad=0.6,
                                        keep_curves=True, progress=self.job.progress, stop=self.job.stopped,
                                        log=self.log)
            m = self.mono_maps
            k = m.k_axis
            KX, KY = np.meshgrid(k, k, indexing="ij")
            disc = KX ** 2 + KY ** 2 <= alpha ** 2
            rows = sorted(((tuple(int(v) for v in model.hk[i]), np.nanmean(m.thickness[n][disc]),
                            np.nanmean(m.tilt[n][disc])) for n, i in enumerate(gi)), key=lambda r: -r[1])
            self.w_ly_info.value = ("<b>Most monotonic discs</b> (score 0-1 over the disc; thickness / tilt): " +
                                    ", ".join(f"({a},{b}) {x:.2f}/{y:.2f}" for (a, b), x, y in rows[:10]))
        self.job.run(work)

    def _mono_binned(self):
        def work():
            if self.mono_maps is None:
                raise ValueError("run the monotonicity analysis first (step 5)")
            roi, sel = self._mono_context()
            v = [int(float(a)) for a in self.w_mo_bins.value.replace(";", ",").split(",")]
            bx, by = (v + [1])[:2]
            groups = ly.bin_groups(self.ds.scan_shape, roi, (by, bx))
            model = self._make_model()
            fit = fm.PatternFitter(model, self._options())
            npar = fit.nparam
            prior0 = ly.line_prior(self.line_avg.groups, self.line_result)
            from .layers import _coords
            sc, pc = _coords(self.ds.scan_shape, self.line_avg.groups.angle_deg)
            step = self.w_step.value
            lm = None
            if self.w_mo_purity.value and npar == 6:
                g = self.line_avg.groups
                ok = np.isfinite(self.line_result.params[:, 5])
                lines = np.unique(g.line[ok])
                s_l = np.array([g.s[ok & (g.line == q)].mean() for q in lines]) * step
                f_l = np.array([np.nanmedian(self.line_result.params[ok & (g.line == q), 5]) for q in lines])
                if self.layer_period_px:
                    period = self.layer_period_px * step
                else:
                    period = self._layer_period_nm(s_l, f_l)
                    self.log(f"layer period from the SrTiO3 fraction: {period:.2f} nm (use 'find layer angle' "
                             f"for the period from the image)")
                m0 = cs.fit_layer_model(s_l, f_l, period)
                lm = cs.LayerModel(m0.period_nm, m0.duty, m0.phase_nm, m0.blur_nm, 0.0, 1.0)
                self.log(f"layer model: period {m0.period_nm:.2f} nm, SrTiO3 share {m0.duty:.2f}, interface blur "
                         f"{m0.blur_nm:.2f} nm (reference for f: pure layers)")

            def start_of(y, x):
                iy, ix = int(round(y)), int(round(x))
                st_ = prior0(iy, ix)
                if st_:
                    return st_[0]
                ref, _ = reference_of(y, x)
                return np.nan_to_num(ref, nan=0.0)

            def reference_of(y, x):
                iy, ix = int(round(y)), int(round(x))
                ref = np.full(npar, np.nan)
                sig = np.full(npar, np.inf)
                if self.ramp is not None:
                    ref[0], sig[0] = self.ramp(sc[iy, ix], pc[iy, ix]), self.w_cs_st.value
                if self.tilt_field is not None:
                    tt = self.tilt_field(iy, ix)[0]
                    if np.isfinite(tt).all():
                        ref[1:3], sig[1:3] = tt, self.w_cs_sa.value
                if lm is not None:
                    ref[5], sig[5] = float(lm(sc[iy, ix] * step)), self.w_mo_sf.value
                return ref, sig
            bins, R = mo.binned_pipeline(self.ds, self.cal, fit, groups, self.mono_maps, start_of, reference_of,
                                         material=cr.MATERIALS["BaTiO3"], energy_eV=self.w_E.value * 1e3,
                                         dissolve=self.w_mo_dissolve.value, prior_weight=self.w_cs_w.value,
                                         progress=self.job.progress, stop=self.job.stopped, log=self.log)
            self.mono_bins = bins
            if R is not None:
                self.result = R
                self.result_fitter = fit
                self.mapfitter = None
                self._compute_strain()
                self._show_maps()
        self.job.run(work)

    def _supercell_refine(self):
        def work():
            R = self.result
            if R is None or R.params.shape[-1] < 6:
                raise ValueError("fit the patterns first (with the SrTiO3 fraction), e.g. step 6")
            roi = self._roi(self.w_roi.value, self.ds.scan_shape) or (0, *self.ds.scan_shape[:1], 0,
                                                                      self.ds.scan_shape[1])
            sy, sx = self.ds.scan_shape
            Pm = np.full((sy, sx, 6), np.nan)
            ry0, _, rx0, _ = R.info.get("roi") or (0, 0, 0, 0)
            Ry, Rx = R.params.shape[:2]
            Pm[ry0:ry0 + Ry, rx0:rx0 + Rx] = R.params[..., :6]
            angle = self.line_avg.groups.angle_deg if self.line_avg is not None else 0.0
            model = self._make_model()
            names = model.names
            bto = "BaTiO3" if "BaTiO3" in names else names[0]
            meta = model.libs[bto].meta
            sm = scm.SampleModel.from_maps((sy, sx), self.w_step.value, cr.MATERIALS[bto].a / 10, angle, roi, Pm,
                                           n_layers=self.w_sc_layers.value)
            sim = scm.SupercellSimulator((cr.MATERIALS[bto], cr.MATERIALS.get("SrTiO3", cr.MATERIALS[bto])),
                                         meta["zone"], meta["energy_eV"], 0.0835, meta.get("slices_per_cell"),
                                         meta.get("debye_waller_B"), meta.get("absorption", 0.0),
                                         n_sc=self.w_sc_n.value, alpha_mrad=self.cal.radius_px * self.cal.mrad_per_px)
            cells = sorted(sm.cells_in(roi))
            self.log(f"3D model: {sm.shape[0]} x {sm.shape[1]} columns, {len(cells)} to refine, supercell "
                     f"{sim.NX} x {sim.NY} px")
            opt = scm.RefineOptions(iterations=self.w_sc_it.value, exclude_central=self.w_sc_nocentral.value,
                                    gradient_weight=float(self.w_gradw.value or 0.0),
                                    sigma_tilt_cells=self.w_sc_sig.value,
                                    sigma_depth_pm=max(0.0, float(self.w_depth_sigma.value or 0.0)))
            exp = scm.ExperimentInterpolator(self.ds, self.cal, model)
            self.sample_model = sm
            self.sample_results = scm.refine_region(sim, sm, cells, exp, model, opt, log=self.log,
                                                    progress=self.job.progress, stop=self.job.stopped)
            c0 = np.median([r["chi2_start"] for r in self.sample_results])
            c1 = np.median([r["chi2"] for r in self.sample_results])
            self.w_ly_info.value = (f"<b>3D model</b>: {len(cells)} columns refined, median reduced chi2 {c0:.2f} -> "
                                    f"{c1:.2f} (self.sample_model, self.sample_results)")
        self.job.run(work)

    def _tilt_start_options(self):
        d = float(self.w_pt_toff.value or 0.0)
        return dict(tilt_starts=self.w_pt_tstart.value, tilt_offsets=((d, 0.0), (-d, 0.0)) if d else (),
                    tilt_refine_top=int(self.w_pt_ttop.value))

    def _ptycho_refine(self):
        def work():
            if self.sample_model is None:
                raise ValueError("build / refine the 3D model first (step 7)")
            sm = self.sample_model
            model = self._make_model()
            names = model.names
            bto = "BaTiO3" if "BaTiO3" in names else names[0]
            meta = model.libs[bto].meta
            sim = ptm.PtychoSupercell((cr.MATERIALS[bto], cr.MATERIALS.get("SrTiO3", cr.MATERIALS[bto])),
                                      meta["zone"], meta["energy_eV"], n_sc=self.w_sc_n.value, px_per_cell=(48, 50),
                                      slices_per_cell=meta.get("slices_per_cell") or 6,
                                      B=meta.get("debye_waller_B"), absorption=meta.get("absorption", 0.0),
                                      alpha_mrad=self.cal.radius_px * self.cal.mrad_per_px)
            opt = ptm.PtychoOptions(iterations=self.w_pt_it.value, exclude_central=self.w_sc_nocentral.value,
                                    sigma_tilt_cells=self.w_sc_sig.value, refine_strain=self.w_pt_strain.value,
                                    sigma_depth_pm=max(0.0, float(self.w_depth_sigma.value or 0.0)),
                                    **self._tilt_start_options())
            exp = scm.ExperimentInterpolator(self.ds, self.cal, model, mode=self.w_pt_exp.value)
            ref = ptm.PtychoRefiner(sim, sm, exp, model, opt)
            roi = self._roi(self.w_roi.value, self.ds.scan_shape) or sm.info.get("roi")
            cells = sorted(sm.cells_in(roi))
            self.log(f"parametrized ptychography: {len(cells)} columns")
            self.sample_results = ptm.refine_region(ref, cells, log=self.log, progress=self.job.progress,
                                                    stop=self.job.stopped)
            c0 = np.median([r["chi2_start"] for r in self.sample_results])
            c1 = np.median([r["chi2"] for r in self.sample_results])
            self.w_ly_info.value = (f"<b>parametrized ptychography</b>: {len(cells)} columns, median reduced chi2 "
                                    f"{c0:.2f} -> {c1:.2f}")
        self.job.run(work)

    @staticmethod
    def _layer_period_nm(s_nm, f):
        """Period of the SrTiO3 fraction across the layers (strongest Fourier component)."""
        o = np.argsort(s_nm)
        s_nm, f = s_nm[o], np.nan_to_num(f[o] - np.nanmean(f))
        ds_ = np.median(np.diff(s_nm))
        F = np.abs(np.fft.rfft(f, 8 * len(f)))
        q = np.fft.rfftfreq(8 * len(f), ds_)
        F[q < 1.0 / (0.5 * (s_nm[-1] - s_nm[0]))] = 0
        F[q > 1.0 / (2.5 * ds_)] = 0
        F *= np.sqrt(np.maximum(q, 0))                  # whiten: slow thickness-related trends dominate otherwise
        return float(1.0 / q[np.argmax(F)])

    # ------------------------------------------------------------------ data vs model
    def _compare(self, quiet=False):
        try:
            if self.w_cmp_src.value == "line":
                la, res, fit = self.line_avg, self.line_result, self.line_fitter
                if la is None or res is None or fit is None:
                    raise ValueError("fit the line sums first")
                g = int(np.clip(self.w_cmp_a.value, 0, la.groups.count - 1))
                red = self.line_reds.get(g)
                if red is None:
                    red = fm.reduce_frame(la.sums[g], la.centre[g], la.lattice[g], fit.model, fit.opt.gain)
                    self.line_reds[g] = red
                frame_shape = la.sums[g].shape
                p = res.params[g]
                where = (f"line {g} ({la.groups.s[g] * self.w_step.value:.2f} nm across the layers, segment "
                         f"{la.groups.seg[g] + 1}, {la.groups.n[g]} patterns)")
            else:
                red, p, fit, (iy, ix, ys, xs, b) = self._cmp_pattern()
                frame_shape = tuple(self.ds.det_shape)
                where = f"map pixel ({iy}, {ix}) = scan ({ys}, {xs})" + (f", {b}x{b} binned" if b > 1 else "")
            M, sc, bg = fit.predict(red, p)
            chi, Ld, Lm = fit.chi2(red, p)
            dat = np.zeros(int(np.prod(frame_shape)))
            mod = np.zeros_like(dat)
            dat[red.geo.pix] = red.y
            mod[red.geo.pix] = M
            dat, mod = dat.reshape(frame_shape), mod.reshape(frame_shape)
            names = fm.PARAMS[:len(p)]
            txt = ", ".join(f"{n} {v:.2f}" for n, v in zip(names, p))
            title = f"{where}: reduced chi2 {chi:.1f}, feature size data {Ld:.2f} / model {Lm:.2f} px"
            if self.w_cmp_full.value:
                self.w_cmp_img.value = plots.compare(dat, mod, title=title)
            else:
                self.w_cmp_img.value = plots.compare_detail(dat, mod, red.c if red.c is not None else
                                                            self.cal.centre0, title=title)
            self.w_cmp_info.value = f"<small>{html.escape(txt)}; background {100 * (bg * red.B).sum() / max(red.y.sum(), 1):.0f} % of the disc counts</small>"
        except Exception as e:  # noqa: BLE001
            if not quiet:
                self.w_cmp_info.value = _html_ok(html.escape(str(e)), False)

    def _cmp_pattern(self):
        """(reduced pattern, parameters, fitter, description) of the map pattern chosen in the viewer."""
        R, fit = self.result, self.result_fitter
        if R is None or fit is None:
            raise ValueError("fit a map first")
        iy = int(np.clip(self.w_cmp_a.value, 0, R.shape[0] - 1))
        ix = int(np.clip(self.w_cmp_b.value, 0, R.shape[1] - 1))
        p = R.params[iy, ix]
        if not np.isfinite(p).all():
            raise ValueError(f"pattern ({iy}, {ix}) of the map is not fitted")
        b = R.bin
        y0, _, x0, _ = R.info.get("roi") or (0, 0, 0, 0)
        ys, xs = y0 + iy * b, x0 + ix * b
        frame = np.asarray(self.ds.rows(ys, ys + b, xs, xs + b), np.float32).sum((0, 1))
        if R.centre is not None and np.isfinite(R.centre[iy, ix]).all():
            c, G = R.centre[iy, ix], R.lattice[iy, ix]
        else:
            c = np.nanmean(self.cal.centre_map[ys:ys + b, xs:xs + b].reshape(-1, 2), 0)
            G = np.nanmean(self.cal.G_map[ys:ys + b, xs:xs + b].reshape(-1, 2, 2), 0)
        red = fm.reduce_frame(frame, c, G, fit.model, fit.opt.gain)
        return red, p, fit, (iy, ix, ys, xs, b)

    def _compare_depth(self):
        if self.w_cmp_src.value != "map":
            self.w_cmp_info.value = _html_ok("the Ti displacement is fitted for single patterns only: choose a "
                                             "pattern of the map", False)
            return

        def work():
            red, p, fit, (iy, ix, ys, xs, b) = self._cmp_pattern()
            if self.w_cmp_meth.value == "transfer":
                return self._compare_depth_transfer(red, p, fit, ys, xs)
            r = dp.fit_depth_pattern(red, fit.model, p, n_slabs=self.w_cmp_dn.value, log=self.log,
                                     sigma_depth_pm=max(0.0, float(self.w_depth_sigma.value or 0.0)) or None,
                                     progress=self.job.progress, stop=self.job.stopped,
                                     gradient_weight=float(self.w_gradw.value or 0.0),
                                     fit_absorption=self.w_cmp_abs.value, fit_tilt=self.w_cmp_tilt.value)
            r.info.update(region=(ys, xs, b))
            self.depth_results.append(r)
            rows = "".join(f"<tr><td>{i + 1}</td><td>{a:.1f} ± {sa:.1f}</td><td>{w_:.1f} ± {sw:.1f}</td></tr>"
                           for i, ((a, w_), (sa, sw)) in enumerate(zip(r.params, r.sigma)))
            i = r.info
            self.w_cmp_info.value = (
                f"<small>depth layers of scan ({ys}, {xs}), {i['material']}, {i['thickness_nm']:.1f} nm "
                f"(layer 1 = beam entrance), λ = {i['gradient_weight']:.2f}: one displacement "
                f"({i['single'][0]:.1f}, {i['single'][1]:.1f}) pm, κ {i['absorption_single']:.3f}: chi2(I) "
                f"{i['chi2_I_single']:.2f}, chi2(dI) {i['chi2_grad_single']:.2f}; {r.n_slabs} layers, κ "
                f"{i['absorption']:.3f}: chi2(I) {i['chi2_I']:.2f}, chi2(dI) {i['chi2_grad']:.2f}; significance "
                f"{r.significance():.0f} σ</small>"
                f"<table><tr><th>layer</th><th>u (pm)</th><th>w (pm)</th></tr>{rows}</table>")
            shape = tuple(self.ds.det_shape)
            imgs = []
            for v in (red.y, i["M_single"], i["M"]):
                a = np.zeros(int(np.prod(shape)))
                a[red.geo.pix] = v
                imgs.append(a.reshape(shape))
            self.w_cmp_img.value = plots.compare_layers(*imgs, red.c if red.c is not None else self.cal.centre0,
                                                        labels=("experiment", "one displacement",
                                                                f"{r.n_slabs} depth layers"))
        self.job.run(work)

    def _compare_depth_transfer(self, red, p, fit, ys, xs):
        """Layer-resolved Ti displacement with precomputed layer transfer matrices (equally thick layers)."""
        model = fit.model
        f = p[5] if len(p) > 5 else None
        names = model.names
        material = names[1] if (f is not None and f > 0.5 and len(names) > 1) else names[0]
        lib = model.libs[material]
        meta = lib.meta
        eng = ms.Engine(cr.Material(**meta["material"]), meta["zone"], meta["energy_eV"], meta.get("sampling", 0.08),
                        meta.get("slices_per_cell"), meta.get("debye_waller_B"), meta.get("absorption", 0.0), "cpu")
        N = int(self.w_cmp_dn.value)
        n_layer = max(1, int(round(p[0] * 10 / eng.Lz / N)))
        step = float(lib.k[1] - lib.k[0])
        k, mask, dirs = tf.window_for(red, model, (p[1], p[2]), step, 0.5 if self.w_cmp_tilt.value else 0.0)
        rng, st = [float(v) for v in self.w_cmp_tgrid.value.replace(";", ",").split(",")[:2]]
        ug = np.arange(p[3] - rng, p[3] + rng + 1e-6, st)
        wg = np.arange(p[4] - rng, p[4] + rng + 1e-6, st)
        lt = tf.LayerTransfer(eng, dirs, model.hk, n_layer, self.w_cmp_tgmax.value)
        self.log(f"layer transfer matrices: {len(ug)} x {len(wg)} displacements, {lt.n_beams} beams, {len(dirs)} "
                 f"directions, {n_layer} cells per layer ({n_layer * eng.Lz / 10:.2f} nm), "
                 f"{len(ug) * len(wg) * lt.nbytes_per_matrix() / 1e9:.1f} GB")
        lt.precompute(ug, wg, progress=self.job.progress, stop=self.job.stopped, log=self.log)
        out = tf.fit_layers_transfer(red, model, p, lt, k, mask, N, gradient_weight=float(self.w_gradw.value or 0),
                                     sigma_depth_pm=max(0.0, float(self.w_depth_sigma.value or 0.0)) or None,
                                     fit_tilt=self.w_cmp_tilt.value, log=self.log)
        rows = "".join(f"<tr><td>{i + 1}</td><td>{a:.1f} ± {sa:.1f}</td><td>{w_:.1f} ± {sw:.1f}</td></tr>"
                       for i, ((a, w_), (sa, sw)) in enumerate(zip(out["params"], out["sigma"])))
        self.w_cmp_info.value = (
            f"<small>transfer-matrix layers of scan ({ys}, {xs}), {material}, {N} x {n_layer * eng.Lz / 10:.2f} nm: "
            f"one displacement ({out['single'][0]:.1f}, {out['single'][1]:.1f}) pm: chi2(I) "
            f"{out['chi2_I_single']:.2f}, chi2(dI) {out['chi2_grad_single']:.2f}; {N} layers: chi2(I) "
            f"{out['chi2_I']:.2f}, chi2(dI) {out['chi2_grad']:.2f}</small>"
            f"<table><tr><th>layer</th><th>u (pm)</th><th>w (pm)</th></tr>{rows}</table>")
        shape = tuple(self.ds.det_shape)
        imgs = []
        for v in (red.y, out["M_single"], out["M"]):
            a = np.zeros(int(np.prod(shape)))
            a[red.geo.pix] = v
            imgs.append(a.reshape(shape))
        self.w_cmp_img.value = plots.compare_layers(*imgs, red.c if red.c is not None else self.cal.centre0,
                                                    labels=("experiment", "one displacement", f"{N} layers"))

    def _depth(self):
        if self.mapfitter is None or self.result is None:
            self.log("fit a map first")
            return
        mf, R = self.mapfitter, self.result

        def regions():
            if self.w_d_block.value:
                b = self.w_d_block.value
                Y, X = R.shape
                return [(y, min(Y, y + b), x, min(X, x + b)) for y in range(0, Y, b) for x in range(0, X, b)]
            roi = self._roi(self.w_d_roi.value, R.shape)
            if roi is None:
                raise ValueError("give a region (y0,y1,x0,x1 of the fitted map) or a block size")
            return [roi]

        def work():
            regs = regions()
            out = []
            for k, (y0, y1, x0, x1) in enumerate(regs):
                pats, tilts, ts, mats = [], [], [], []
                for iy in range(y0, y1):
                    for ix in range(x0, x1):
                        if (iy, ix) in mf.reduced and R.done[iy, ix]:
                            pats.append(mf.reduced[(iy, ix)])
                            tilts.append((R.params[iy, ix, 1], R.params[iy, ix, 2]))
                            ts.append(R.params[iy, ix, 0])
                            mats.append(R.params[iy, ix, 5] if R.params.shape[-1] > 5 else 0)
                if not pats:
                    continue
                mat = "SrTiO3" if np.median(mats) > 0.5 and "SrTiO3" in self.model.libs else "BaTiO3"
                u0 = float(np.nanmedian(R.params[y0:y1, x0:x1, 3]))
                w0 = float(np.nanmedian(R.params[y0:y1, x0:x1, 4]))
                self.job.progress(k / len(regs), f"depth fit region {k + 1}/{len(regs)}")
                res = dp.fit_depth(pats, self.model, mat, self.w_d_n.value, float(np.median(ts)), tilts,
                                   start=(u0, w0), regularization=self.w_d_reg.value, free_boundary=self.w_d_free.value,
                                   sigma_depth_pm=max(0.0, float(self.w_depth_sigma.value or 0.0)) or None,
                                   device=self.w_b_dev.value, log=self.log, stop=self.job.stopped)
                res.info.update(region=(y0, y1, x0, x1), material=mat)
                out.append(res)
            self.depth_results = out
            if len(out) == 1:
                r = out[0]
                z = np.arange(r.n_slabs) + 0.5
                self.w_d_img.value = plots.profile(z, [r.params[:, 0], r.params[:, 1]], ["u (in-plane)",
                                                                                        "w (growth)"],
                                                   xlabel="slab (0 = beam entrance)", ylabel="Ti displacement (pm)",
                                                   title=f"region {r.info['region']}, t = "
                                                         f"{r.info['thickness_nm']:.1f} nm",
                                                   errors=[r.sigma[:, 0], r.sigma[:, 1]])
                cc = np.round(r.corr, 2)
                self.w_d_info.value = (f"<small>cost {r.cost:.1f} vs one slab {r.cost_single:.1f} "
                                       f"(improvement ~{r.significance():.1f} sigma); polarization (uC/cm²): "
                                       f"{np.round(r.polarization, 1).tolist()}; correlations: {cc.tolist()}"
                                       f"</small>")
            else:
                Y, X = R.shape
                maps_ = []
                for s in range(self.w_d_n.value):
                    for comp, lab in ((0, "u"), (1, "w")):
                        a = np.full((Y, X), np.nan)
                        for r in out:
                            y0, y1, x0, x1 = r.info["region"]
                            a[y0:y1, x0:x1] = r.params[s, comp]
                        maps_.append((f"slab {s} {lab} (pm)", a, "RdBu_r", None))
                self.w_d_img.value = plots.maps(maps_, step_nm=self._step_nm(), ncols=2)
        self.job.run(work)

    # ================================================================== tab 4
    def _tab_export(self):
        self.w_meta = {}
        rows = []
        for sec, fields in nxem.METADATA_FIELDS.items():
            rows.append(W.HTML(f"<b>{sec}</b>"))
            for k, (lab, default, req, help_) in fields.items():
                if isinstance(default, bool):
                    w = W.Checkbox(value=default, description=lab + (" *" if req else ""), indent=False)
                else:
                    w = W.Text(value=str(default), description=lab + (" *" if req else ""), placeholder=help_,
                               style=_S, layout=W.Layout(width="520px"))
                self.w_meta[(sec, k)] = w
                rows.append(w)
        meta_acc = W.Accordion(children=[W.VBox(rows)])
        meta_acc.set_title(0, "metadata (NXem; * = required)")
        meta_acc.selected_index = None
        self.w_out_name = W.Text(value="fit4dstem_results", description="file name", style=_S, layout=_L())
        self.w_nx = W.Button(description="write NXem + validate", icon="save", button_style="primary",
                             layout=W.Layout(width="220px"))
        self.w_nx.on_click(lambda _: self._write_nxem())
        self.w_nx_status = W.HTML()
        self.w_eln_schema = W.Dropdown(options=[("fit4dstem plugin (based on nomad-measurements MappingMeasurement)",
                                                 "plugin"), ("core NOMAD ELNMeasurement", "core")],
                                       value="plugin", description="ELN schema", style=_S, layout=W.Layout(
                                           width="620px"))
        self.w_eln = W.Button(description="write ELN + workflow", icon="book", layout=W.Layout(width="220px"))
        self.w_eln.on_click(lambda _: self._write_eln())
        self.w_eln_status = W.HTML()
        self.w_wf = W.HTML()
        self.w_nm_folder = W.Text(value=default_results_folder(), description="NOMAD subfolder", style=_S, layout=_L())
        self.w_nm_newname = W.Text(description="new upload name", style=_S, layout=_L())
        self.w_nm_push = W.Button(description="upload results to NOMAD", icon="cloud-upload", button_style="warning",
                                  layout=W.Layout(width="230px"))
        self.w_nm_push.on_click(lambda _: self._nm_push())
        self.w_nm_status4 = W.HTML()
        self.w_files_html = W.HTML()
        return W.VBox([meta_acc, W.HBox([self.w_out_name, self.w_nx]), self.w_nx_status,
                       W.HBox([self.w_eln_schema, self.w_eln]), self.w_eln_status,
                       W.HTML("<b>Workflow preview</b> (as NOMAD will show it after the upload)"), self.w_wf,
                       W.HTML("<b>NOMAD upload</b> (settings of tab 1: URL, token, upload ID)"),
                       W.HBox([self.w_nm_folder, self.w_nm_newname]), self.w_nm_push, self.w_nm_status4,
                       self.w_files_html])

    def metadata(self):
        m = nxem.default_metadata()
        for (sec, k), w in self.w_meta.items():
            m[sec][k] = w.value
        return m

    def _results_name(self):
        return os.path.join(self.work_dir, self.w_out_name.value.strip() or "fit4dstem_results")

    def _write_nxem(self):
        if self.result is None:
            self._status(self.w_nx_status, "nothing to export yet (fit a map in tab 3)", False)
            return

        def work():
            path = self._results_name() + ".nxs"
            maps = self.current_maps()
            inputs = []
            for d, lab in ((self.ds, "4D-STEM data set (specimen)"), (self.ds_ref, "vacuum reference scan")):
                if d is not None:
                    inf = dict(file=d.meta.get("source_file", d.name), description=lab)
                    inputs.append(inf)
            extra = {}
            if self.depth_results:
                extra["depth_results"] = [dict(region=r.info.get("region"), material=r.info.get("material"),
                                               n_slabs=r.n_slabs, u_w_pm=r.params.tolist(),
                                               sigma_pm=r.sigma.tolist(), polarization_uC_cm2=r.polarization.tolist(),
                                               cost=r.cost, cost_single=r.cost_single) for r in self.depth_results]
            if self.libs:
                from .pipeline import library_meta
                extra["libraries"] = {k: library_meta(v) for k, v in self.libs.items()}
            mean = self.coarse_frames.mean(0) if self.coarse_frames is not None else None
            nxem.write_results(path, maps, self._step_nm(), metadata=self.metadata(), energy_eV=self.w_E.value * 1e3,
                               convergence_mrad=self.w_alpha.value, calibration=self.cal.to_dict(),
                               options=self._options().__dict__, inputs=inputs, mean_pattern=mean,
                               mrad_per_px=self.cal.mrad_per_px, extra=extra)
            ok, problems, _ = nxem.validate(path)
            self.generated_files.append(path)
            self.nxs_path = path
            msg = f"written {path} ({os.path.getsize(path) / 1e6:.1f} MB); pynxtools: " + \
                ("valid" if ok else ("not installed" if ok is None else "problems: " + "; ".join(problems[:5])))
            self._status(self.w_nx_status, msg, bool(ok))
            self.log(msg)
            self._files_html()
        self.job.run(work)

    def _write_eln(self):
        def work():
            base = self._results_name()
            name = os.path.basename(base)
            res = getattr(self, "nxs_path", None)
            libs = [self._lib_label(w.value) for w in self.w_lib.values() if w.value]
            settings = dict(energy_eV=self.w_E.value * 1e3, convergence_mrad=self.w_alpha.value,
                            scan_step_nm=self.w_step.value,
                            scan_shape=list(self.ds.scan_shape) if self.ds else None,
                            det_shape=list(self.ds.det_shape) if self.ds else None,
                            mrad_per_px=self.cal.mrad_per_px if self.cal else None, zone=self.w_zone.value)
            summary = None
            if self.result is not None:
                R = self.result
                summary = (f"thickness {np.nanmedian(R.params[..., 0]):.1f} nm (median), |Ti displacement| "
                           f"{np.nanmedian(np.hypot(R.params[..., 3], R.params[..., 4])):.1f} pm (median), "
                           f"{int(R.done.sum())} patterns fitted")
            files = eln.write_eln(self.work_dir, name, data_file=os.path.basename(
                self.ds.meta.get("source_file", "data.h5")) if self.ds else "data.h5",
                reference_file=os.path.basename(self.ds_ref.meta.get("source_file", "")) if self.ds_ref else None,
                results_file=os.path.basename(res) if res else None, library_files=libs, settings=settings,
                metadata=self.metadata(), calibration=self.cal.summary() if self.cal else None,
                options=self._options().__dict__, results_summary=summary, schema=self.w_eln_schema.value)
            for p in files.values():
                self.generated_files.append(p)
            self.w_wf.value = open(files["svg"]).read()
            self._status(self.w_eln_status, "written: " + ", ".join(os.path.basename(p) for p in files.values()))
            self._files_html()
        self.job.run(work)

    def _files_html(self):
        fs = [f for f in dict.fromkeys(self.generated_files) if os.path.isfile(f)]
        self.w_files_html.value = "<small>files of this session: " + (", ".join(
            f"<code>{os.path.basename(f)}</code> ({os.path.getsize(f) / 1e6:.1f} MB)" for f in fs) or "none") + \
            "</small>"

    def _nm_push(self):
        files = [f for f in dict.fromkeys(self.generated_files) if os.path.isfile(f)]
        if not files:
            self._status(self.w_nm_status4, "no files written yet", False)
            return

        def work():
            r = self._nm_client().upload(files, upload_id=self.w_nm_upload.value.strip(),
                                         folder=self.w_nm_folder.value.strip(), upload_name=self.w_nm_newname.value)
            link = f" · <a href='{r['gui_url']}' target='_blank'>open in NOMAD</a>" if r.get("gui_url") else ""
            self.w_nm_status4.value = _html_ok(f"{r['files']} file(s) uploaded to {r['upload_id']}/{r['folder']}") \
                + link
        self.job_hpc.run(work, err=lambda e: self._status(self.w_nm_status4, str(e), False))


    # ================================================================== tab 5: GPU cluster (via NOMAD)
    def _tab_gpu(self):
        """Prepare the coarse-to-fine reconstruction of the whole field of view for a SLURM GPU cluster: the job is
        stored in the NOMAD project; one command on the user's computer starts it on the cluster."""
        def it(v, lo, hi, d, w="260px", step=1, tip=""):
            return W.BoundedIntText(value=v, min=lo, max=hi, step=step, description=d, style=_S,
                                    layout=W.Layout(width=w), tooltip=tip)

        def fl(v, d, w="260px", tip=""):
            return W.FloatText(value=v, description=d, style=_S, layout=W.Layout(width=w), tooltip=tip)

        def tx(v, d, w="260px", ph="", tip=""):
            return W.Text(value=v, description=d, placeholder=ph, style=_S, layout=W.Layout(width=w), tooltip=tip)
        # 1 prerequisites
        self.w_g_check = W.HTML()
        b_chk = W.Button(description="check", icon="refresh", layout=W.Layout(width="100px"))
        b_chk.on_click(lambda _: self._g_check())
        b_lat = W.Button(description="find lattice", icon="th", layout=W.Layout(width="160px"))
        b_lat.on_click(lambda _: self._find_lattice())
        b_bg = W.Button(description="background (automatic σ)", icon="magic", layout=W.Layout(width="210px"))
        b_bg.on_click(lambda _: self._bg_auto())
        b_full = W.Button(description="full pass (beam positions, counts)", icon="play",
                          layout=W.Layout(width="260px"))
        b_full.on_click(lambda _: self._full_pass())
        # 2 sample model
        self.w_g_region = tx("", "region y0,y1,x0,x1", "420px", "whole field of view (scan pixels)")
        self.w_g_init = W.Dropdown(options=[("automatic (best available)", "auto"), ("3D model of step 7", "model"),
                                            ("map fits (tab 3)", "maps"),
                                            ("thickness ramp + tilt field (line fits)", "lines"),
                                            ("constant thickness, tilt 0", "const")], value="auto",
                                   description="start values", style=_S, layout=W.Layout(width="420px"))
        self.w_g_t0 = fl(80.0, "constant thickness (nm)")
        self.w_g_layers = it(3, 1, 8, "depth layers")
        self.w_g_nsc = it(9, 3, 21, "supercell (columns)", step=2)
        self.w_g_margin = it(5, 1, 20, "margin (columns)")
        # 3 schedule
        self.w_g_fine = it(10, 1, 200, "epochs, finest grid")
        self.w_g_mode = W.Dropdown(options=[("spline: start values, coarse cubic-spline field, then every column",
                                             "spline"),
                                            ("direct: start values from line segments, then every column", "direct"),
                                            ("coarse to fine: lines, halves, quarters, ... then columns",
                                             "coarse_to_fine")], value="spline", description="schedule",
                                   style=_S, layout=W.Layout(width="560px"))
        # spline stage (mode "spline"): Ti displacements and tilt as cubic B-splines on coarse control grids
        self.w_g_spl_ep = it(4, 0, 50, "spline epochs")
        self.w_g_spl_hy = fl(3.0, "control spacing ⊥ layers (cells)",
                             tip="Ti control points along the growth direction; 3 cells resolves a 12-cell "
                                 "BaTiO3 layer (vortex ≈ 3.5 nm, Hevelke et al. 2026)")
        self.w_g_spl_hx = fl(4.0, "control spacing ∥ layers (cells)",
                             tip="along the layers; 4 cells = 1.6 nm, ≈ 4 control points per vortex period "
                                 "(6.5–7 nm)")
        self.w_g_spl_dk = it(0, 0, 16, "control values along the beam", tip="0: one per depth layer")
        self.w_g_spl_it = it(6, 1, 50, "iterations per tile")
        self.w_g_spl_st = fl(3.0, "patterns per control point",
                             tip="random patterns per visit, new draw every epoch; density = this × the control-"
                                 "point density, at most one per unit cell")
        self.w_g_tlen = fl(7.0, "tilt length (nm)", tip="tilt variations on shorter length scales are penalized "
                                                         "(default: the vortex period of Hevelke et al., ≈ 7 nm)")
        self.w_g_tsig = fl(0.2, "σ short-scale tilt (mrad)", tip="tolerance of the high-pass part of the tilt; "
                                                                  "smaller = stiffer")
        self.w_g_ftilt = W.Checkbox(value=False, description="refine the tilt per column in the final epochs",
                                    indent=False, layout=W.Layout(width="360px"))
        self.w_g_startseg = W.Dropdown(options=[("1 (whole lines)", 0), ("2", 1), ("4", 2), ("8", 3), ("16", 4)],
                                       value=2, description="start: segments per line", style=_S,
                                       layout=W.Layout(width="300px"))
        self.w_g_tdeg = W.Dropdown(options=[("gradient (plane)", 1), ("quadratic", 2), ("constant", 0)], value=1,
                                   description="start tilt", style=_S, layout=W.Layout(width="300px"))
        self.w_g_tsmooth = fl(3.0, "start thickness smoothing (cells)")
        self.w_g_tsteps = it(3, 1, 20, "thickness steps per visit (cells)")
        self.w_g_seg = it(1, 1, 64, "finest segment (columns)")
        self.w_g_itc = it(4, 1, 50, "iterations, segments")
        self.w_g_itf = it(4, 1, 50, "iterations, columns")
        self.w_g_classify = W.Dropdown(options=[("from the Z contrast (total counts)", "z_contrast"),
                                                ("keep the start values", "none")], value="z_contrast",
                                       description="SrTiO3 / BaTiO3", style=_S, layout=W.Layout(width="420px"))
        self.w_g_mtest = W.Checkbox(value=True, description="also fit every line as BaTiO3 and SrTiO3 (check)",
                                    indent=False, layout=W.Layout(width="360px"))
        self.w_g_period = fl(6.67, "layer period (nm)", tip="0: from the data")
        self.w_g_mix = fl(1.0, "Ba/Sr intermixing (cells)")
        self.w_g_conf = it(5, 1, 16, "A-site configurations")
        # 4 priors
        self.w_g_sigt = fl(1.5, "σ tilt spreading (cells)")
        self.w_g_tprior = fl(0.5, "σ tilt prior (mrad)")
        self.w_g_sdepth = fl(10.0, "layer smoothness σ (pm)", tip="Ti displacements of neighbouring depth layers "
                                                                  "pulled towards equal values; 0 = off")
        self.w_g_strain = W.Checkbox(value=True, description="refine local strain", indent=False,
                                     layout=W.Layout(width="170px"))
        self.w_g_central = W.Checkbox(value=False, description="leave the central disc out", indent=False,
                                      layout=W.Layout(width="200px"))
        # 5 SLURM
        self.w_g_part = tx("gpu_a100", "partition")
        self.w_g_gres = tx("a10080gb", "GPU type (--gres)", tip="gpu:<type>:<n>; empty: gpu:<n>")
        self.w_g_nodes = it(2, 1, 64, "nodes")
        self.w_g_maxn = it(2, 0, 64, "max nodes per job", tip="0: no limit")
        self.w_g_gpn = it(2, 1, 16, "GPUs per node")
        self.w_g_tpg = it(4, 1, 16, "tasks per GPU")
        self.w_g_time = tx("3-00:00:00", "time limit per job", tip="SLURM --time (days-hh:mm:ss); a job runs epoch "
                                                                    "after epoch and submits its continuation 15 min "
                                                                    "before the limit")
        self.w_g_epj = it(0, 0, 100, "epochs per job", tip="0: as many as fit into the time limit; 1: one job per "
                                                           "epoch (chain)")
        self.w_g_cpus = it(2, 1, 64, "CPUs per task")
        self.w_g_mem = tx("4G", "memory per CPU")
        self.w_g_account = tx("", "account", ph="(none)")
        self.w_g_modules = tx("python/3.12.3 cuda/12.9.0", "modules", "420px", tip="module load ... (empty: none)")
        self.w_g_venv = tx("~/venvs/fit4dstem", "Python environment")
        self.w_g_email = tx("", "e-mail (SLURM)", "420px", "SLURM sends one when an epoch ends or fails")
        self.w_g_name = tx("", "job name", ph="from the data set")
        self.w_g_spv = fl(8.9, "s per column (one GPU)", tip="for the time estimate (A100: 8.9 s)")
        self.w_g_info = W.HTML()
        for w in (self.w_g_nodes, self.w_g_gpn, self.w_g_tpg, self.w_g_spv, self.w_g_fine, self.w_g_maxn,
                  self.w_g_time, self.w_pt_tstart, self.w_pt_ttop, self.w_g_mode, self.w_g_spl_ep, self.w_g_spl_st,
                  self.w_g_ftilt):
            w.observe(lambda ch: self._g_estimate(), names="value")
        # 6 NOMAD
        self.w_g_target = W.Dropdown(options=[("project of the data set", "data"), ("project chosen in tab 1",
                                                                                     "project")],
                                     value="data", description="NOMAD project", style=_S,
                                     layout=W.Layout(width="420px"))
        self.w_g_folder = tx("hpc_jobs", "folder in the project")
        self.w_g_days = it(30, 1, 365, "token valid (days)", tip="the cluster fetches and pushes with this token")
        self.w_g_chunk = it(32, 1, 1024, "chunk size (MB)", tip="NOMAD limits the size of one request")
        self.w_g_host = tx("hpc", "ssh host (your computer)")
        self.w_g_clean = W.Checkbox(value=True, description="free the space on the cluster afterwards", indent=False,
                                    layout=W.Layout(width="360px"))
        self.w_g_jtok = W.Password(description="token for the cluster", placeholder="automatic", style=_S,
                                   layout=W.Layout(width="420px"))
        # direct start: SSH login from the dashboard
        self.w_g_lib = W.VBox(self._ssh_library())
        self.w_g_shost = tx(os.environ.get("FIT4DSTEM_SSH_HOST", ""), "login node of the cluster", "420px",
                            "hpc.example.org")
        self.w_g_user = tx("", "user name")
        self.w_g_pass = W.Password(description="password", style=_S, layout=W.Layout(width="260px"))
        self.w_g_code = W.Password(description="one-time code", placeholder="only if asked for", style=_S,
                                   layout=W.Layout(width="260px"))
        self.w_g_trust = W.Checkbox(value=False, description="the fingerprint is correct", indent=False,
                                    layout=W.Layout(display="none"))
        self.w_g_ssh = W.HTML()
        self.w_g_out = W.Textarea(layout=W.Layout(width="98%", height="170px"), disabled=True)

        def hbtn(text, fn, icon, style="", width="200px"):
            b = W.Button(description=text, icon=icon, button_style=style, layout=W.Layout(width=width))
            b.on_click(lambda _: self.job_hpc.run(fn, err=lambda e: self._status(self.w_g_ssh, str(e), False)))
            return b
        b_lo = W.Button(description="log out", icon="sign-out", layout=W.Layout(width="110px"))
        b_lo.on_click(lambda _: self._g_logout())
        g_row = W.HBox([hbtn("log in and start", self._g_submit, "paper-plane", "primary"),
                        hbtn("queue and log", self._g_queue, "refresh", width="150px"),
                        hbtn("cancel the job", self._g_cancel, "ban", width="150px"),
                        hbtn("delete data of the job", self._g_clean, "trash", width="200px"), b_lo])
        self.w_g_go = W.Button(description="prepare the package and store it in NOMAD", icon="cloud-upload",
                               button_style="primary", layout=W.Layout(width="360px"))
        self.w_g_go.on_click(lambda _: self._g_prepare())
        self.w_g_status = W.HTML()
        self.w_g_cmd = W.Textarea(layout=W.Layout(width="98%", height="96px"), placeholder="the start command "
                                  "appears here")
        self._g_estimate()

        def sec(t):
            return W.HTML(f"<b>{t}</b>")
        return W.VBox([
            W.HTML("The whole field of view is reconstructed on a GPU cluster (parametrized ptychography with "
                   "back-propagated gradients): start values from line fits (thickness, tilt gradient, perfect "
                   "crystal), then, with the schedule <i>spline</i>, Ti displacements and tilt on a coarse "
                   "cubic-spline grid, then epochs per unit-cell column. Prepare it here; the package goes into the "
                   "NOMAD project, the cluster fetches it and the data set from NOMAD (in chunks) and pushes the "
                   "maps of every epoch back to the same project."),
            sec("1 Calibration (tab 2) and start values (tab 3)"), W.HBox([b_chk, b_lat, b_bg, b_full]),
            self.w_g_check,
            sec("2 Sample model"), W.HBox([self.w_g_region, self.w_g_init]),
            W.HBox([self.w_g_t0, self.w_g_layers, self.w_g_nsc, self.w_g_margin]),
            sec("3 Epochs"), self.w_g_mode, W.HBox([self.w_g_startseg, self.w_g_tdeg, self.w_g_tsmooth]),
            W.HBox([self.w_g_fine, self.w_g_seg, self.w_g_itc, self.w_g_itf]),
            W.HBox([self.w_g_spl_ep, self.w_g_spl_hy, self.w_g_spl_hx, self.w_g_spl_dk]),
            W.HBox([self.w_g_spl_it, self.w_g_spl_st, self.w_g_tlen, self.w_g_tsig]), self.w_g_ftilt,
            W.HBox([self.w_pt_exp, self.w_pt_tstart, self.w_pt_toff, self.w_pt_ttop]), W.HBox([self.w_g_tsteps]),
            W.HBox([self.w_g_classify, self.w_g_mtest]), W.HBox([self.w_g_period, self.w_g_mix, self.w_g_conf]),
            sec("4 Priors"), W.HBox([self.w_g_sigt, self.w_g_tprior, self.w_g_sdepth]),
            W.HBox([self.w_g_strain, self.w_g_central]),
            sec("5 SLURM"), W.HBox([self.w_g_part, self.w_g_gres, self.w_g_time, self.w_g_epj]),
            W.HBox([self.w_g_nodes, self.w_g_maxn, self.w_g_gpn, self.w_g_tpg]),
            W.HBox([self.w_g_cpus, self.w_g_mem, self.w_g_account]), W.HBox([self.w_g_modules, self.w_g_venv]),
            W.HBox([self.w_g_email, self.w_g_name]), W.HBox([self.w_g_spv]), self.w_g_info,
            sec("6 NOMAD and start"), W.HBox([self.w_g_target, self.w_g_folder]),
            W.HBox([self.w_g_days, self.w_g_chunk, self.w_g_jtok]),
            W.HTML("<small><b>token for the cluster</b>: leave empty to have one made (a personal access token for "
                   "uploads only, or an app token). If your NOMAD does not allow that: NOMAD profile menu &gt; "
                   "Settings &gt; Tokens, new token with the scopes uploads:read and uploads:write, and paste it "
                   "here. It becomes part of the start script only, never of the stored job.</small>"),
            self.w_g_clean,
            W.HTML("<small><b>free the space on the cluster afterwards</b>: when all epochs are done, every result is "
                   "read back from NOMAD and compared byte by byte (missing or different files are sent again). Only "
                   "if all are identical, the data set, the results and the inputs of the job are deleted on the "
                   "cluster. Settings, scripts, code and logs stay, and so does a data set that another job there "
                   "still uses. <i>delete data of the job</i> (section 7) does the same for a job that is already "
                   "finished.</small>"),
            self.w_g_go, self.w_g_status,
            sec("7 Start on the cluster"),
            W.HTML("<small>Log in from here: the password (and one-time code) is used for this login only and is "
                   "not stored. The computer that runs this dashboard must reach the login node. The start script "
                   "runs detached on the login node, so closing the dashboard does not stop it.</small>"),
            self.w_g_lib, W.HBox([W.VBox([self.w_g_shost, self.w_g_user]), W.VBox([self.w_g_pass, self.w_g_code])]),
            self.w_g_trust, g_row, self.w_g_ssh, self.w_g_out,
            W.HTML("<small><b>Or start it from your computer</b> (ssh key, VPN): run this command in a terminal. It "
                   "contains an access token, so do not pass it on.</small>"),
            self.w_g_host, self.w_g_cmd])

    def _g_slurm(self):
        nodes, maxn = int(self.w_g_nodes.value), int(self.w_g_maxn.value)
        if maxn and nodes > maxn:
            raise ValueError(f"{nodes} nodes requested, at most {maxn} per job")
        env = (f"module load {self.w_g_modules.value.strip()}\n" if self.w_g_modules.value.strip() else "")
        venv = self.w_g_venv.value.strip() or "~/venvs/fit4dstem"
        return dict(nodes=nodes, max_nodes=maxn or None, gpus_per_node=int(self.w_g_gpn.value),
                    tasks_per_gpu=int(self.w_g_tpg.value), partition=self.w_g_part.value.strip(),
                    gres_type=self.w_g_gres.value.strip(), cpus_per_task=int(self.w_g_cpus.value),
                    mem_per_cpu=self.w_g_mem.value.strip(), time=self.w_g_time.value.strip(), epochs_per_job=int(self.w_g_epj.value),
                    account=self.w_g_account.value.strip(), env_setup=env + f"source {venv}/bin/activate",
                    job_name=self._g_job_name())

    def _g_job_name(self):
        n = self.w_g_name.value.strip()
        if not n:
            src = (self.nomad_ctx or {}).get("path") or getattr(self.ds, "name", "") or "scan"
            n = "f4d_" + os.path.splitext(os.path.basename(str(src)))[0]
        n = "".join(c if c.isalnum() or c in "-_" else "_" for c in n)
        return n[:40]

    @staticmethod
    def _g_hours(t):
        t = str(t).strip()
        d, _, hms = t.partition("-") if "-" in t else ("0", "", t)
        p = [float(v) for v in hms.split(":")] + [0, 0]
        return float(d) * 24 + p[0] + p[1] / 60 + p[2] / 3600

    def _g_estimate(self):
        try:
            gpus = int(self.w_g_nodes.value) * int(self.w_g_gpn.value)
            tasks = gpus * int(self.w_g_tpg.value)
            maxn = int(self.w_g_maxn.value)
            n_cols = None
            if self.ds is not None:
                sy, sx = self.ds.scan_shape
                a = (cr.MATERIALS["BaTiO3"].a / 10) / max(float(self.w_step.value or 0.3), 1e-3)
                n_cols = sy * sx / a ** 2
            msg = f"= <b>{gpus} GPU(s)</b>, {tasks} tasks per job"
            if maxn and int(self.w_g_nodes.value) > maxn:
                msg += f" — <span style='color:#b00020'>more nodes than allowed ({maxn})</span>"
            if n_cols:
                spv = float(self.w_g_spv.value or 0)
                spline = self.w_g_mode.value == "spline"
                spv0 = spv
                if self.w_pt_tstart.value != "none" and (not spline or self.w_g_ftilt.value):
                    spv *= int(self.w_pt_ttop.value)                # several tilt starts refined per visit
                hi = n_cols * spv / gpus / 3600                     # one task per GPU effectively
                lo = hi / max(1, int(self.w_g_tpg.value))           # if the tasks on a GPU overlap fully
                lim = self._g_hours(self.w_g_time.value)
                fine = int(self.w_g_fine.value)
                msg += (f"; ≈ {n_cols:,.0f} columns: one epoch on the finest grid {lo:.1f}–{hi:.1f} h, all "
                        f"{fine} finest epochs {fine * lo / 24:.1f}–{fine * hi / 24:.1f} days (+ "
                        + ("a short start epoch" if self.w_g_mode.value == "direct" else
                           "coarse epochs ≈ one finest epoch" if not spline else
                           f"a short start epoch and {int(self.w_g_spl_ep.value)} spline epochs ≈ "
                           f"{self._g_spline_days(n_cols, spv0, gpus):.1f} days")
                        + ")")
                if hi > lim:
                    msg += (f" — an epoch may need more than the time limit ({lim:.0f} h): the job submits its "
                            f"continuation, which carries on where it stopped")
                elif lim > 0 and int(self.w_g_epj.value) != 1:
                    msg += f"; ≈ {max(1, int(lim / max(hi, 1e-6)))}+ finest epochs per job"
            self.w_g_info.value = f"<small>{msg}</small>"
        except Exception:  # noqa: BLE001
            self.w_g_info.value = ""

    def _g_spline_days(self, n_cols, spv, gpus):
        """Spline epochs: random patterns (density × control-point density), each ≈ one column visit."""
        frac = min(1.0, float(self.w_g_spl_st.value or 0) / max(1.0, float(self.w_g_spl_hy.value) *
                                                                  float(self.w_g_spl_hx.value)))
        return int(self.w_g_spl_ep.value) * n_cols * frac * spv / gpus / 3600 / 24

    def _g_data_location(self):
        """(url, upload_id, path) of the data set in NOMAD, or None."""
        c = self.nomad_ctx or {}
        if c.get("upload_id") and c.get("path"):           # opened from NOMAD, or uploaded and stored in a project
            return c["url"], c["upload_id"], c["path"]
        return None

    def _g_check(self):
        rows = []

        def row(ok, text):
            rows.append(f"{'✅' if ok else '⬜'} {text}")
        cal = self.cal
        row(self.ds is not None, "data set opened (tab 1)" + (
            f": {self.ds.scan_shape[0]} × {self.ds.scan_shape[1]} patterns" if self.ds is not None else ""))
        loc = self._g_data_location() if self.ds is not None else None
        row(loc is not None, "data set in NOMAD" + (f" (upload {loc[1]}, {loc[2]})" if loc else
                                                    ": open it from NOMAD (tab 1) or upload it to a project"))
        row(cal is not None and bool(cal.mrad_per_px), "lattice, crystal axes and scale (tab 2)")
        row(cal is not None and cal.bg_method != "none", "background subtraction" + (
            f": {cal.bg_method}, σ {cal.bg_sigma:.1f} px" if cal is not None else ""))
        row(cal is not None and cal.centre_map is not None and cal.centre_map_source != "none",
            "full pass: beam position and lattice of every pattern, total counts")
        row(bool(self.libs), "libraries loaded (tab 3): " + (", ".join(self.libs) or "none"))
        src = self._g_start_source(dry=True)
        row(src != "const", f"start values: {dict(model='3D model of step 7', maps='map fits', lines='thickness ramp + tilt field', const='constant thickness (no fits yet)')[src]}")
        row(self.line_avg is not None, "layer angle" + (f": {self.line_avg.groups.angle_deg:.2f}°" if self.line_avg
                                                         is not None else f" (tab 3; now {self.w_ly_angle.value}°)"))
        self.w_g_check.value = "<small>" + "<br>".join(rows) + "</small>"
        self._g_estimate()

    def _g_start_source(self, dry=False):
        v = self.w_g_init.value
        if v != "auto":
            return v
        if self.sample_model is not None and self.sample_model.n_layers == self.w_g_layers.value:
            return "model"
        R = self.result
        if R is not None and R.params.shape[-1] >= 6 and np.isfinite(R.params[..., 0]).mean() > 0.5:
            return "maps"
        if self.ramp is not None and self.tilt_field is not None:
            return "lines"
        return "const"

    def _g_initial_model(self, region):
        sy, sx = self.ds.scan_shape
        N = int(self.w_g_layers.value)
        model = self._make_model()
        names = model.names
        bto = "BaTiO3" if "BaTiO3" in names else names[0]
        mats = (cr.MATERIALS[bto], cr.MATERIALS.get("SrTiO3", cr.MATERIALS[bto]))
        angle = self.line_avg.groups.angle_deg if self.line_avg is not None else float(self.w_ly_angle.value or 0)
        src = self._g_start_source()
        if src == "model":
            sm = self.sample_model
            if sm is None:
                raise ValueError("no 3D model (step 7)")
            if sm.n_layers != N:
                raise ValueError(f"the 3D model has {sm.n_layers} layers, {N} are chosen")
        else:
            Pm = np.full((sy, sx, 6), np.nan)
            if src == "maps":
                R = self.result
                ry0, _, rx0, _ = R.info.get("roi") or (0, 0, 0, 0)
                Ry, Rx = R.params.shape[:2]
                Pm[ry0:ry0 + Ry, rx0:rx0 + Rx] = R.params[..., :6]
            elif src == "lines":
                s_px, p_px = ly._coords((sy, sx), angle)
                Y, X = np.mgrid[0:sy, 0:sx]
                Pm[..., 0] = self.ramp(s_px, p_px)
                Pm[..., 1:3] = self.tilt_field(Y.ravel().astype(float), X.ravel().astype(float)).reshape(sy, sx, 2)
                Pm[..., 3:6] = 0.0
            else:
                Pm[..., 0] = float(self.w_g_t0.value)
                Pm[..., 1:6] = 0.0
            sm = scm.SampleModel.from_maps((sy, sx), self.w_step.value, mats[0].a / 10, angle, region, Pm,
                                           n_layers=N, margin_cells=int(self.w_g_margin.value))
        if self.w_g_classify.value == "z_contrast":
            sm.sto[:] = False                        # assigned from the Z contrast in the first epoch
        sm.strain = ptm.initial_strain(sm, mats)
        sm.x_sr = sm.sto.astype(float) if self.w_g_classify.value != "z_contrast" else np.zeros(sm.shape)
        return sm, model, bto, src

    def _g_prepare(self):
        def work():
            from . import hpcjob as hj
            if self.ds is None:
                raise ValueError("open the data set first (tab 1)")
            loc = self._g_data_location()
            if loc is None:
                raise ValueError("the data set must be in NOMAD: open it from a NOMAD upload (tab 1) or upload it "
                                 "to a project there")
            if self.cal is None or self.cal.centre_map is None or self.cal.centre_map_source == "none":
                raise ValueError("calibrate first: lattice, background and full pass (section 1 / tab 2)")
            data_url, data_upload, data_path = loc
            if self.w_g_target.value == "project" and self.project.connected and self.project.selected():
                url, token, upload = self.project.url, self.project.token, self.project.selected()
            else:
                url, upload = data_url, data_upload
                token = self.project.token if (self.project.connected and self.project.url.rstrip("/") ==
                                               str(data_url).rstrip("/")) else self.w_nm_token.value.strip()
            if not token:
                raise ValueError("no NOMAD login: use the dashboard in NOMAD or enter an API token in tab 1")
            sy, sx = self.ds.scan_shape
            region = self._roi(self.w_g_region.value, (sy, sx)) or (0, sy, 0, sx)
            self.job_hpc.progress(0.05, "initial 3D model")
            sm, model, bto, src = self._g_initial_model(region)
            meta = model.libs[bto].meta
            sim = dict(materials=[bto, "SrTiO3" if "SrTiO3" in model.names else bto], zone=meta["zone"],
                       energy_eV=meta["energy_eV"], n_sc=int(self.w_g_nsc.value), px_per_cell=[48, 50],
                       slices_per_cell=int(meta.get("slices_per_cell") or 6), B=meta.get("debye_waller_B"),
                       absorption=float(meta.get("absorption", 0.0)),
                       alpha_mrad=float(self.cal.radius_px * self.cal.mrad_per_px), backend="gpu")
            opt = ptm.PtychoOptions(iterations=int(self.w_g_itf.value), exclude_central=self.w_g_central.value,
                                    sigma_tilt_cells=float(self.w_g_sigt.value),
                                    sigma_tilt_prior=float(self.w_g_tprior.value),
                                    refine_strain=self.w_g_strain.value, configurations=int(self.w_g_conf.value),
                                    sigma_depth_pm=max(0.0, float(self.w_g_sdepth.value or 0.0)),
                                    thickness_steps=int(self.w_g_tsteps.value), **self._tilt_start_options())
            per = float(self.w_g_period.value or 0.0)
            sch = dict(finest_epochs=int(self.w_g_fine.value), finest_segment=int(self.w_g_seg.value),
                       iterations_coarse=int(self.w_g_itc.value), material_test=self.w_g_mtest.value,
                       classify=self.w_g_classify.value, intermix_cells=float(self.w_g_mix.value),
                       layer_period_nm=per if per > 0 else None, mode=self.w_g_mode.value,
                       start_level=int(self.w_g_startseg.value), start_tilt_degree=int(self.w_g_tdeg.value),
                       start_smooth_cells=float(self.w_g_tsmooth.value or 0.0), start_uw="zero",
                       spline_epochs=int(self.w_g_spl_ep.value),
                       spline_spacing_cells=[float(self.w_g_spl_hy.value), float(self.w_g_spl_hx.value)],
                       spline_depth_knots=int(self.w_g_spl_dk.value), spline_iterations=int(self.w_g_spl_it.value),
                       spline_density=float(self.w_g_spl_st.value), tilt_length_nm=float(self.w_g_tlen.value),
                       tilt_sigma_mrad=float(self.w_g_tsig.value), final_refine_tilt=bool(self.w_g_ftilt.value))
            sl = self._g_slurm()
            name = sl["job_name"]
            folder = "/".join(s for s in (self.w_g_folder.value.strip().strip("/"), name) if s)
            nomad = dict(api=url, upload_id=upload, folder=folder, results=folder + "/results",
                         chunk_mb=int(self.w_g_chunk.value), token_file=".nomad_token")
            job_dir = os.path.join(self.work_dir, "hpc_jobs", name)
            if os.path.isdir(job_dir):
                shutil.rmtree(job_dir)
            cnt = None
            if self.cal.counts_map is not None and self.cal.counts_map.shape == (sy, sx):
                cnt = self.cal.counts_map
            self.job_hpc.progress(0.15, "job folder")
            _tar, P = hj.export_job(job_dir, "data/" + os.path.basename(data_path), self.cal, dict(model.libs), sm,
                                    region, sim, opt, sch, sl, email=self.w_g_email.value.strip() or None,
                                    dataset_name=os.path.basename(data_path),
                                    seconds_per_visit=float(self.w_g_spv.value or 0) or None, nomad=nomad,
                                    total_counts_map=cnt, with_code=True, experiment=self.w_pt_exp.value,
                                    cleanup=self.w_g_clean.value)
            t0 = time.time()

            def prog(sent, total):
                self.job_hpc.progress(0.2 + 0.75 * sent / max(total, 1), f"storing in NOMAD: {sent / 1e6:.1f} of "
                                  f"{total / 1e6:.1f} MB ({sent / 1e6 / max(time.time() - t0, 1e-3):.1f} MB/s)")
            r = hj.stage_in_nomad(job_dir, url, token, upload, folder, data_upload, data_path,
                                  chunk_mb=int(self.w_g_chunk.value), host=self.w_g_host.value.strip() or "hpc",
                                  modules=self.w_g_modules.value.strip(), venv=self.w_g_venv.value.strip(),
                                  token_days=int(self.w_g_days.value), progress=prog, log=self.log,
                                  job_token=self.w_g_jtok.value)
            self.w_g_cmd.value = r["command"]
            self.staged = dict(r, name=name)
            from .nomad_project import gui_url
            link = gui_url(url, upload)
            n_fine = sum(p["kind"] == "finest" for p in P)
            self.w_g_status.value = _html_ok(
                f"package stored in NOMAD upload {upload}, folder <code>{html.escape(folder)}</code> ({r['files']} "
                f"files, {r['requests']} request(s) of ≤ {int(self.w_g_chunk.value)} MB); {len(P)} epochs "
                f"({len(P) - n_fine} coarse, {n_fine} on the finest grid), start values: {src}. "
                f"<b>Start it</b> with the button below (log in to the cluster from here), or run the command at "
                f"the bottom on your computer (PowerShell, cmd or a Linux/macOS terminal with ssh access to "
                f"<code>{html.escape(self.w_g_host.value)}</code>): it copies the job and the data set to the "
                f"cluster and submits the epochs; running it again resumes. Results of every epoch: "
                f"<code>{html.escape(folder)}/results</code>"
                + (f" · <a href='{link}' target='_blank' rel='noopener'>open the project</a>" if link else "")
                + f". The cluster uses {r['token_kind']}, valid "
                + ("until the date set in NOMAD" if r["token_days"] is None else f"for {r['token_days']:.0f} days")
                + "; the command contains it: do not share it.")
            self.log(f"GPU job {name}: stored in NOMAD {upload}/{folder}; start command shown in tab 5")
        self.job_hpc.run(work, err=lambda e: self._status(self.w_g_status, str(e), False))

    # ------------------------------------------------------------------ direct start on the cluster (SSH)
    def _ssh_library(self):
        """Nothing if the SSH library is there; else a note, and a button that installs it (own computer only)."""
        from .submit import has_ssh
        if has_ssh():
            return []
        t = ("<b style='color:#b00020'>The Python package 'paramiko' (SSH) is missing here</b>; it is needed for the "
             "direct login. ")
        if self.server_mode:
            return [W.HTML(t + "Please ask the administrators of this NOMAD installation to install it, or use the "
                               "command below.")]
        self.w_g_libst = W.HTML()
        b = W.Button(description="install paramiko", icon="download", button_style="warning",
                     layout=W.Layout(width="200px"))
        b.on_click(lambda _: self.job_hpc.run(self._install_ssh,
                                              err=lambda e: self._status(self.w_g_libst, str(e), False)))
        return [W.HTML(t + "Install it with this button, or use the command below."), b, self.w_g_libst]

    def _install_ssh(self):
        from .submit import install_ssh
        self.job_hpc.progress(.3, "installing paramiko")
        install_ssh(self.log)
        self._status(self.w_g_libst, "installed; you can log in now")
        self.w_g_lib.children = [self.w_g_libst]

    def _g_login(self):
        from .submit import Cluster, SubmitError, UnknownHost
        if self.cluster is not None and self.cluster.connected:
            return self.cluster
        if not self.secure:
            raise SubmitError("this page was not loaded through https: a password entered here could be read on the "
                              "way. Use the start command below.")
        c = Cluster(self.w_g_shost.value, self.w_g_user.value.strip(), self.trusted)
        if self.allowed_hosts and c.host not in self.allowed_hosts:
            raise SubmitError("this dashboard may only connect to: " + ", ".join(self.allowed_hosts))
        pending = getattr(self, "_pending_key", None)
        if self.w_g_trust.value and pending and pending[0] == c.label:
            self.trusted[c.label] = pending[1]
        if not self.w_g_pass.value:
            raise SubmitError("enter your password for the cluster")
        self.job_hpc.progress(0.05, f"connecting to {c.label}")
        try:
            c.connect(self.w_g_pass.value, self.w_g_code.value)
        except UnknownHost as e:
            self._pending_key = (e.host, e.fingerprint)
            self.w_g_trust.value, self.w_g_trust.layout.display = False, ""
            raise SubmitError(f"{e}. Compare the fingerprint with the one published by your computing centre, tick "
                              "the box below and press the button again. Your password has not been sent.") from None
        finally:
            self.w_g_code.value = ""
        self.w_g_pass.value = ""
        self.w_g_trust.layout.display = "none"
        self.cluster = c
        self.log(f"logged in to {c.label} as {c.user}")
        return c

    def _g_staged_name(self):
        if self.staged is None:
            raise ValueError("store the job in NOMAD first (section 6)")
        return self.staged["name"]

    def _g_submit(self):
        name = self._g_staged_name()
        c = self._g_login()
        lines = []

        def line(t):
            lines.append(t)
            self.w_g_out.value = "\n".join(lines[-200:])
            self.job_hpc.progress(min(.95, .1 + len(lines) / 60), t[:80])
        c.start(self.staged["script"], name, line, self.job_hpc.stopped)
        self._status(self.w_g_ssh, f"started on {c.host}: the results of every epoch go to the NOMAD project "
                                   f"(folder of the job, results/)")
        self.log(f"GPU job {name}: started on {c.host}")

    def _g_queue(self):
        name = self.staged["name"] if self.staged else self._g_job_name()
        self.w_g_out.value = self._g_login().status(name)
        self._status(self.w_g_ssh, "updated " + time.strftime("%H:%M:%S"))

    def _g_cancel(self):
        name = self.staged["name"] if self.staged else self._g_job_name()
        self._status(self.w_g_ssh, self._g_login().cancel(name) or "no jobs to cancel")

    def _g_clean(self):
        name = self.staged["name"] if self.staged else self._g_job_name()
        c = self._g_login()
        self.job_hpc.progress(.3, "comparing the results with those in NOMAD")
        self.w_g_out.value = out = c.clean(name)
        last = out.strip().splitlines()[-1] if out.strip() else "no answer"
        self._status(self.w_g_ssh, last, "nothing was deleted" not in last)

    def _g_logout(self):
        if self.cluster is not None:
            self.cluster.close()
        self.cluster, self.w_g_pass.value = None, ""
        self._status(self.w_g_ssh, "logged out")


def main(data_dir=None, work_dir=None):
    """Display the app in a notebook."""
    from IPython.display import display
    app = App(data_dir, work_dir)
    app._browse(app.data_dir)
    app._lib_refresh()
    display(app.ui)
    return app
