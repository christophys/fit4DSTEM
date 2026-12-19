# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Coarse-to-fine parametrized ptychographic refinement of a whole field of view on a GPU cluster (SLURM).

Schedule (one epoch = one sweep; a SLURM job runs epochs one after the other until its time limit comes near, then
submits its continuation, which carries on where it stopped):

* epoch 1, level 0: one pattern per line (a row of unit-cell columns parallel to the layers; the experimental
  pattern is the descan-aligned average of all probe positions of the line).  Every line is refined twice, as
  BaTiO3 and as SrTiO3 (thickness, tilt, strain, Ti displacement in N layers); the chi2 differences of all lines
  are fitted with a square-wave layer model (period, SrTiO3 share, phase), which decides which columns are SrTiO3,
  and the Ba/Sr intermixing profile (~1 unit cell) is applied;
* epochs 2, 3, ...: level L: every line split into 2^L segments of contiguous columns; each segment starts from the
  values of its parent segment and is refined independently (parameters tied over the segment's columns, gradients
  summed over them), against the average pattern of its probe positions;
* schedule modes "direct" / "spline" replace epochs 1, 2, ... by a single start epoch (line segments -> thickness,
  gradient tilt, perfect crystal); "spline" then runs spline_epochs epochs in which Ti displacements and tilt are
  cubic B-splines on coarse control grids (splinefit; tilt variations below tilt_length_nm penalized);
* finest epochs (finest_epochs of them): one pattern per unit-cell column (interpolated bilinearly from the 4
  nearest probe positions), the displacements of the 3 x 3 columns around each probe refined
  (ptycho.PtychoRefiner.refine).

Every epoch writes epochs/eNN_<label>/: maps of thickness, tilt, Ti displacement per layer, strain, SrTiO3
fraction and chi2 (.npy and .jpg), the convergence plot, summary.json and the model.  E-mails come from SLURM
(--mail-type=END,FAIL of every epoch job, whose name carries the epoch and its label); calling `mail` inside a job is
blocked on many clusters, so the job itself only sends mail with notify.method = "mail".

Command line:  python -m fit4dstem.hpcjob {plan, phase, merge, evaluate, report, benchmark, run-local} config.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import time

import numpy as np

from . import constraints as cs
from . import fitting as fm
from . import hpc
from . import ptycho as pt


# ---------------------------------------------------------------------------------------------- geometry
def column_of(sm, Y, X):
    """Nearest column (j, i) of scan positions (inverse of SampleModel.scan_position)."""
    sy, sx = sm.scan_shape
    a = np.radians(sm.angle_deg)
    dx, dy = np.asarray(X, float) - (sx - 1) / 2, np.asarray(Y, float) - (sy - 1) / 2
    p = dx * np.cos(a) + dy * np.sin(a)
    s = -dx * np.sin(a) + dy * np.cos(a)
    return np.rint((s - sm.s0) / sm.d).astype(int), np.rint((p - sm.p0) / sm.d).astype(int)


def lines_in(sm, region):
    """{j: sorted column indices i} of the columns whose centres lie in the scan region."""
    out = {}
    for (j, i) in sm.cells_in(tuple(region)):
        out.setdefault(j, []).append(i)
    return {j: sorted(v) for j, v in sorted(out.items())}


def positions_of_columns(sm, region):
    """{(j, i): [(y, x), ...]} probe positions of the region assigned to their nearest column."""
    y0, y1, x0, x1 = region
    Y, X = np.mgrid[y0:y1, x0:x1]
    J, I = column_of(sm, Y, X)
    out = {}
    for y, x, j, i in zip(Y.ravel(), X.ravel(), J.ravel(), I.ravel()):
        out.setdefault((int(j), int(i)), []).append((int(y), int(x)))
    return out


def segments(lines, level):
    """[(j, (i, ...)), ...]: every line split into 2^level contiguous segments (finest: one column each)."""
    out = []
    for j, cols in lines.items():
        k = min(len(cols), 2 ** level)
        for part in np.array_split(np.array(cols), k):
            if len(part):
                out.append((j, tuple(int(c) for c in part)))
    return out


def plan(cfg, sm):
    """Epoch list: dict(epoch, level, kind in {"lines", "segments", "spline", "finest"}, label, n_segments).

    schedule mode "direct" (default of new jobs): one start epoch of line fits (each line in 2**start_level
    segments) that only provides the start values -- thickness (smoothed segment values) and the tilt (a
    gradient fitted to the segments) for every column, SrTiO3 / BaTiO3 from the Z contrast, Ti displacements
    zero -- then all epochs on the finest grid.  Mode "spline": the same start epoch, then spline_epochs epochs
    that fit Ti displacements and tilt as cubic B-splines on a coarse grid of control points (splinefit), then
    the finest epochs (unit-cell Ti displacements and strain, tilt fixed unless final_refine_tilt).
    Mode "coarse_to_fine": lines, halves, quarters, ... then finest."""
    lines = lines_in(sm, cfg["region"])
    n_max = max(len(v) for v in lines.values())
    sch = cfg["schedule"]
    out = []
    e = 1
    level = 0
    nfin = sum(len(v) for v in lines.values())
    if sch.get("mode", "coarse_to_fine") in ("direct", "spline"):
        lev = int(sch.get("start_level", 2))
        out.append(dict(epoch=1, level=lev, kind="lines", label=f"S{2 ** lev}seg_start",
                        n_segments=len(segments(lines, lev))))
        e = 2
        if sch.get("mode") == "spline":
            st = max(1, int(sch.get("spline_stride", 2)))
            dens = float(sch.get("spline_density", 3.0))
            for k in range(int(sch.get("spline_epochs", 4))):
                hy, hx = spline_spacing(sch, k)
                if dens > 0:              # random patterns: dens per control point, at most one per cell
                    nsp = int(round(nfin * min(1.0, dens / (max(hy, 1.0) * max(hx, 1.0)))))
                else:
                    nsp = sum(1 for j, v in lines.items() for i in v if j % st == 0 and i % st == 0)
                out.append(dict(epoch=e, level=99, kind="spline", label=f"B{k + 1}_spline{hy:g}x{hx:g}",
                                n_segments=nsp, spline_index=k))
                e += 1
        for k in range(int(sch.get("finest_epochs", 10))):
            out.append(dict(epoch=e, level=99, kind="finest", label=f"F{k + 1}_columns", n_segments=nfin))
            e += 1
        return out
    while math.ceil(n_max / 2 ** level) > int(sch.get("finest_segment", 1)):
        kind = "lines" if level == 0 else "segments"
        out.append(dict(epoch=e, level=level, kind=kind, label=f"L{level}_" + (
            "lines" if level == 0 else f"{2 ** level}seg"), n_segments=len(segments(lines, level))))
        e += 1
        level += 1
    nfin = sum(len(v) for v in lines.values())
    for k in range(int(sch.get("finest_epochs", 10))):
        out.append(dict(epoch=e, level=level, kind="finest", label=f"F{k + 1}_columns", n_segments=nfin))
        e += 1
    return out


def spline_spacing(sch, k):
    """Control-point spacing (growth j, along the layers i) in unit cells of spline epoch k: from
    spline_spacings (list, one entry per epoch, last repeated) or spline_spacing_cells."""
    lst = sch.get("spline_spacings")
    if lst:
        v = lst[min(k, len(lst) - 1)]
    else:
        v = sch.get("spline_spacing_cells", (3.0, 4.0))
    v = (v, v) if np.isscalar(v) else v
    return float(v[0]), float(v[1])


def spline_options(cfg, k=0):
    from . import splinefit as sf
    sch = cfg["schedule"]
    return sf.SplineOptions(spacing_cells=spline_spacing(sch, k), depth_knots=int(sch.get("spline_depth_knots", 0)),
                            tilt_length_nm=float(sch.get("tilt_length_nm", 7.0)),
                            tilt_sigma_mrad=float(sch.get("tilt_sigma_mrad", 0.2)),
                            tilt_spacing_frac=float(sch.get("tilt_spacing_frac", 0.25)),
                            roughness_pm=float(sch.get("spline_roughness_pm", 0.0)),
                            iterations=int(sch.get("spline_iterations", 6)),
                            sample_stride=int(sch.get("spline_stride", 2)),
                            sample_density=float(sch.get("spline_density", 3.0)),
                            tile_knots=int(sch.get("spline_tile_knots", 2)),
                            refine_tilt=bool(sch.get("spline_refine_tilt", True)))


def _spline_path(cfg, epoch, phase=None):
    return hpc._p(cfg, f"models/spline_e{epoch}" + ("" if phase is None else f"_p{phase}") + ".npz")


def spline_model(cfg, sm, epoch, phase):
    """Spline state at the start of a phase: phase 1 continues phase 0; phase 0 continues the previous spline
    epoch if it has the same control grid, otherwise the control points are least-squares fitted to the current
    model (Ti displacements and tilt) -- e.g. after the start epoch (perfect crystal, gradient tilt) or when the
    spacing changes between epochs (multilevel)."""
    from . import splinefit as sf
    info = epoch_info(cfg, sm, epoch)
    a_nm = float(getattr(sm, "a_nm", 0.4) or 0.4)
    sp = sf.SplineModel(sm.shape, sm.n_layers, a_nm, spline_options(cfg, info.get("spline_index", 0)))
    src = _spline_path(cfg, epoch, 0) if phase == 1 else _spline_path(cfg, epoch - 1)
    if os.path.exists(src):
        with np.load(src) as d:
            if d["C"].shape == sp.C.shape and d["T"].shape == sp.T.shape:
                sp.C, sp.T = np.array(d["C"]), np.array(d["T"])
                return sp
    sp.fit(uw=np.asarray(sm.uw, float), tilt=np.asarray(sm.tilt, float))
    return sp


def epoch_info(cfg, sm, epoch):
    for p in plan(cfg, sm):
        if p["epoch"] == epoch:
            return p
    raise ValueError(f"epoch {epoch} is not in the plan")


# ---------------------------------------------------------------------------------------------- data
def segment_pattern(ds, cal, model, positions, cache=None):
    """Descan-aligned average of the patterns at ``positions`` (each frame shifted to the mean centre), reduced."""
    from scipy.ndimage import shift as nd_shift
    cs_ = np.array([cal.centre_map[y, x] for y, x in positions])
    Gs = np.array([cal.G_map[y, x] for y, x in positions])
    c = cs_.mean(0)
    acc = None
    for (y, x), ck in zip(positions, cs_):
        f = np.asarray(ds.frame(y, x), np.float64)
        d = c - ck
        if np.any(np.abs(d) > 1e-3):
            f = nd_shift(f, d, order=1, mode="constant")
        acc = f if acc is None else acc + f
    return fm.reduce_frame(acc, c, Gs.mean(0), model)


# ---------------------------------------------------------------------------------------------- refinement
def refine_segment(ref, j, cols, red, sto_override=None, iterations=4, tilt_bound=2.0, sigma_uw_pm=15.0,
                   refine_strain=True, write=True):
    """Refine one segment (columns ``cols`` of line j; tied parameters) against the pattern ``red``.

    sto_override: None, or True / False: evaluate the segment as SrTiO3 / BaTiO3 (pure, strain from the material
    lattice).  Returns dict(params..., chi2, chi2_start, npx); writes the result into the model if ``write``."""
    from scipy.optimize import minimize
    sim, sm, opt, model = ref.sim, ref.sm, ref.opt, ref.model
    n = sim.n_sc
    N = sm.n_layers
    i_c = cols[len(cols) // 2]
    jj, ii = sm.block(j, i_c, n)
    tied = (jj[:, None] == j) & np.isin(ii, list(cols))[None, :]
    saved = None
    if sto_override is not None:
        saved = (sm.sto[j, list(cols)].copy(), sm.x_sr[j, list(cols)].copy(), sm.strain[j, list(cols)].copy())
        sm.sto[j, list(cols)] = bool(sto_override)
        sm.x_sr[j, list(cols)] = 1.0 if sto_override else 0.0
        st = pt.initial_strain_value(sm, j, i_c, sim.materials)
        sm.strain[j, list(cols)] = st
    sel = np.ones(len(red.y), bool)
    if opt.exclude_central:
        i0 = int(np.nonzero((model.hk == 0).all(1))[0][0])
        sel = red.geo.gi != i0
    npx = int(sel.sum())
    wreg = npx / 100.0
    base_uw = sm.uw[np.ix_(jj, ii)].copy()
    base_st = sm.strain[np.ix_(jj, ii)].copy()
    uw0 = sm.uw[j, i_c].copy()
    tilt0 = sm.tilt[j, i_c].copy()
    st0 = sm.strain[j, i_c].copy()
    n_cells = max(N, int(round(sm.t_nm[j, i_c] * 10 / sim.Lz)))

    def blocks(uw, st):
        ub, sb = base_uw.copy(), base_st.copy()
        ub[tied] = uw
        sb[tied] = st
        return ub, sb

    def ev(tilt, uw, st, nc, grad=False):
        ub, sb = blocks(uw, st)
        return ref.evaluate(j, i_c, red, sel, tilt, ub, sb, nc, grad=grad)
    t0 = time.time()
    L0 = ev(tilt0, uw0, st0, n_cells)[0]
    best = (L0, n_cells)
    for dn in (-1, 1):
        Lt = ev(tilt0, uw0, st0, n_cells + dn)[0]
        if Lt < best[0]:
            best = (Lt, n_cells + dn)
    if best[1] != n_cells:
        Lt = ev(tilt0, uw0, st0, n_cells + 2 * (best[1] - n_cells))[0]
        if Lt < best[0]:
            best = (Lt, n_cells + 2 * (best[1] - n_cells))
    n_cells = best[1]
    s_t, s_u = 0.1, 5.0

    def unpack(x):
        return tilt0 + x[:2] * s_t, uw0 + x[2:].reshape(N, 2) * s_u

    def fun(x):
        tilt, uw = unpack(x)
        loss, _r, gt, gu = ev(tilt, uw, st0, n_cells, grad=True)
        gsum = gu[tied].sum(0)                               # tied parameters: gradients of all their columns
        reg_d, g_d = pt.depth_smoothness(uw, getattr(opt, "sigma_depth_pm", 0.0),
                                         wreg * getattr(opt, "reg_depth", 1.0))
        f = loss + wreg * np.sum(((uw - uw0) / sigma_uw_pm) ** 2) + wreg * np.sum(
            ((tilt - tilt0) / opt.sigma_tilt_prior) ** 2) + reg_d
        g_u = gsum + wreg * 2 * (uw - uw0) / sigma_uw_pm ** 2 + g_d
        g_t = gt + wreg * 2 * (tilt - tilt0) / opt.sigma_tilt_prior ** 2
        return f, np.r_[g_t * s_t, g_u.ravel() * s_u]
    bounds = [(-tilt_bound / s_t, tilt_bound / s_t)] * 2 + [((-opt.uw_bound - c) / s_u, (opt.uw_bound - c) / s_u)
                                                            for c in uw0.ravel()]
    res = minimize(fun, np.zeros(2 + 2 * N), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=iterations, maxfun=iterations + 3))
    tilt, uw = unpack(res.x)
    L1, r1, _g, _h = ev(tilt, uw, st0, n_cells)
    st = st0.copy()
    if refine_strain:
        J = []
        for c in range(3):
            s2 = st0.copy()
            s2[c] += 2e-3
            J.append((ev(tilt, uw, s2, n_cells)[1] - r1) / 2e-3)
        J = np.array(J).T
        s_ref = pt.initial_strain_value(sm, j, i_c, sim.materials)
        A = J.T @ J + np.eye(3) * (wreg / opt.sigma_strain ** 2)
        b = -(J.T @ r1) - (wreg / opt.sigma_strain ** 2) * (st0 - s_ref)
        step = np.clip(np.linalg.solve(A, b), -0.01, 0.01)
        L_s = ev(tilt, uw, st0 + step, n_cells)[0]
        if L_s < L1:
            st, L1 = st0 + step, L_s
    out = dict(j=j, cols=list(cols), t_nm=n_cells * sim.Lz / 10, tilt=tilt, uw=uw, strain=st, chi2=L1 / npx,
               chi2_start=L0 / npx, npx=npx, seconds=time.time() - t0)
    if saved is not None:
        sm.sto[j, list(cols)], sm.x_sr[j, list(cols)], sm.strain[j, list(cols)] = saved
    if write:
        for c in cols:
            sm.uw[j, c], sm.tilt[j, c], sm.strain[j, c], sm.t_nm[j, c] = uw, tilt, st, out["t_nm"]
        if sto_override is not None:
            sm.sto[j, list(cols)] = bool(sto_override)
            sm.x_sr[j, list(cols)] = 1.0 if sto_override else 0.0
    return out


def total_counts(cfg, ds, log=print):
    """Total counts of every pattern (cached as total_counts.npy in the job folder)."""
    path = hpc._p(cfg, "total_counts.npy")
    if os.path.exists(path):
        return np.load(path)
    sy, sx = ds.scan_shape
    out = np.zeros((sy, sx))
    t0 = time.time()
    for y in range(sy):
        out[y] = [float(np.asarray(f).sum()) for f in ds.frames([(y, x) for x in range(sx)])]
    np.save(path, out)
    log(f"total counts of {sy * sx} patterns in {time.time() - t0:.0f} s")
    return out


def classify_by_z_contrast(sm, region, tot, materials, intermix_cells=1.0, period_nm=6.67, chi_vote=None,
                           log=print):
    """SrTiO3 / BaTiO3 for every line from the Z contrast: the total counts on the detector are higher for SrTiO3
    (Sr, Z = 38, scatters fewer electrons beyond the detector than Ba, Z = 56).  The line profile of the total
    counts, with the slow thickness trend removed, is fitted by a square-wave layer model (period, SrTiO3 share,
    phase); all lines (also the margin) get the model's species, then the Ba/Sr intermixing profile.  chi_vote:
    optional {line: chi2(BaTiO3) - chi2(SrTiO3)} of the material test, reported as a check."""
    from scipy.ndimage import gaussian_filter1d
    lines = lines_in(sm, region)
    pos = positions_of_columns(sm, region)
    js = np.array(sorted(lines))
    prof = np.array([np.mean([tot[y, x] for c in lines[j] for (y, x) in pos.get((j, c), [])] or [np.nan])
                     for j in js])
    ok = np.isfinite(prof)
    js, prof = js[ok], prof[ok]
    s_nm = (sm.s0 + js * sm.d) * sm.step_nm
    per_lines = max(2.0, (period_nm or 6.67) / (sm.d * sm.step_nm))
    hp = prof - gaussian_filter1d(prof, 1.2 * per_lines, mode="nearest")
    z = (hp - hp.mean()) / max(hp.std(), 1e-12)
    f = 1.0 / (1.0 + np.exp(-z / 0.5))
    period = period_nm
    span = s_nm.max() - s_nm.min()
    if len(js) >= 16 and span > 4 * (period_nm or 6.67):
        o = np.argsort(s_nm)
        ds_ = np.median(np.diff(s_nm[o]))
        F = np.abs(np.fft.rfft(f[o] - f.mean(), 8 * len(f)))
        q = np.fft.rfftfreq(8 * len(f), ds_)
        F[(q < 2.0 / span) | (q > 1.0 / (2.5 * ds_))] = 0
        if F.max() > 0:
            pf = 1.0 / q[np.argmax(F)]
            if period_nm is None or abs(pf - period_nm) < 0.25 * period_nm:
                period = pf
    lm = cs.fit_layer_model(s_nm, f, period, duty=0.3)
    all_s = (sm.s0 + np.arange(sm.shape[0]) * sm.d) * sm.step_nm
    sto_line = lm(all_s) > 0.5 * (lm.lo + lm.hi)
    for j in range(sm.shape[0]):
        sm.sto[j, :] = sto_line[j]
        sm.strain[j, :] = pt.initial_strain_value(sm, j, 0, materials)[None]
    sm.x_sr = pt.intermixing_profile(sm, intermix_cells)
    msg = (f"layers from the Z contrast (total counts): period {lm.period_nm:.2f} nm, SrTiO3 share {lm.duty:.2f}, "
           f"interface blur {lm.blur_nm:.2f} nm; {int(sto_line.sum())} of {len(sto_line)} lines SrTiO3")
    if chi_vote:
        v = [(j, d) for j, d in chi_vote.items() if j in set(js.tolist())]
        if v:
            agree = np.mean([(d > 0) == sto_line[j] for j, d in v])
            msg += f"; the chi2 material test agrees for {agree * 100:.0f} % of the lines"
    log(msg)
    if lm.duty > 0.5:
        log("warning: the SrTiO3 share from the Z contrast is above 0.5 -- check layers.json and the maps")
    return sto_line, lm


def classify_lines(sm, chi_bto, chi_sto, materials, intermix_cells=1.0, log=print, period_nm=None):
    """SrTiO3 / BaTiO3 for every line from the chi2 of the two material hypotheses: a square-wave layer model
    (period, SrTiO3 share, phase; constraints.fit_layer_model) fitted to the line-wise preference (sigmoid of the
    chi2 difference) -- robust against single misclassified lines; columns of all lines (also the margin) get the
    model's species; Ba/Sr intermixing over ~intermix_cells.  Returns (sto per line j, layer model)."""
    js = np.array(sorted(chi_bto))
    d = np.array([chi_bto[j] - chi_sto[j] for j in js])            # > 0: SrTiO3 fits better
    scale = max(np.median(np.abs(d)), 1e-6)
    f = 1.0 / (1.0 + np.exp(-d / scale))
    s_nm = (sm.s0 + js * sm.d) * sm.step_nm
    # period: strongest Fourier component of the preference (needs several periods), else the given one
    period = None
    o = np.argsort(s_nm)
    span = s_nm.max() - s_nm.min()
    if len(js) >= 8 and period_nm and span > 3 * period_nm or (not period_nm and len(js) >= 8):
        ds_ = np.median(np.diff(s_nm[o]))
        F = np.abs(np.fft.rfft(f[o] - f.mean(), 8 * len(f)))
        q = np.fft.rfftfreq(8 * len(f), ds_)
        F[(q < 2.0 / max(span, 1e-9)) | (q > 1.0 / (2.5 * ds_))] = 0
        if F.max() > 0:
            period = 1.0 / q[np.argmax(F)]
    if period is None:
        period = period_nm
    lm = None
    if period and np.isfinite(period):
        try:
            lm = cs.fit_layer_model(s_nm, f, period, duty=float(np.clip(np.mean(f > 0.5), 0.1, 0.9)))
        except Exception as e:                                  # noqa: BLE001
            log(f"layer model fit failed ({e}); line-wise classification")
    if lm is None:                                              # line-wise: sign of the chi2 difference
        lm = cs.LayerModel(period or 1.0, float(np.mean(f > 0.5)), 0.0, 0.0, 0.0, 1.0)
        sto_line = np.zeros(sm.shape[0], bool)
        sto_line[js] = d > 0
        for j in range(sm.shape[0]):
            if j not in set(js.tolist()):
                sto_line[j] = sto_line[js[np.argmin(np.abs(js - j))]]
        for j in range(sm.shape[0]):
            sm.sto[j, :] = sto_line[j]
            sm.strain[j, :] = pt.initial_strain_value(sm, j, 0, materials)[None]
        sm.x_sr = pt.intermixing_profile(sm, intermix_cells)
        log(f"layers: line-wise classification, {int(sto_line.sum())} of {len(sto_line)} lines SrTiO3")
        return sto_line, lm
    thr = 0.5 * (lm.lo + lm.hi)
    all_s = (sm.s0 + np.arange(sm.shape[0]) * sm.d) * sm.step_nm
    sto_line = lm(all_s) > thr
    for j in range(sm.shape[0]):
        sm.sto[j, :] = sto_line[j]
        sm.strain[j, :] = pt.initial_strain_value(sm, j, 0, materials)[None]
    sm.x_sr = pt.intermixing_profile(sm, intermix_cells)
    agree = np.mean((d > 0) == sto_line[js])
    log(f"layers: period {lm.period_nm:.2f} nm, SrTiO3 share {lm.duty:.2f}, interface blur {lm.blur_nm:.2f} nm; "
        f"{int(sto_line.sum())} of {len(sto_line)} lines SrTiO3; line-wise chi2 preference agrees with the layer "
        f"model for {agree * 100:.0f} % of the lines")
    return sto_line, lm


# ---------------------------------------------------------------------------------------------- steps
def _paths(cfg, epoch):
    return hpc.model_path(cfg, epoch - 1) if epoch > 1 else hpc._p(cfg, cfg["model"])


def _setup(cfg, model_file, local=0):
    sm, ref = hpc.setup(cfg, model_file, local)
    if getattr(sm, "x_sr", None) is None:
        sm.x_sr = np.zeros(sm.shape)
    if getattr(sm, "strain", None) is None:
        sm.strain = pt.initial_strain(sm, ref.sim.materials)
    return sm, ref


def _tiles(cfg, segs):
    tc = int(cfg.get("tile_cells", 8))
    td = {}
    for (j, cols) in segs:
        td.setdefault((j // tc, cols[len(cols) // 2] // tc), []).append((j, cols))
    return td


def _mine(td, phase, task, ntasks):
    ts = sorted([k for k in td if (k[0] + k[1]) % 2 == phase], key=lambda k: -sum(len(c) for _j, c in td[k]))
    load = [0] * ntasks
    owner = {}
    for k in ts:
        t = int(np.argmin(load))
        owner[k] = t
        load[t] += len(td[k])
    return [k for k in sorted(owner) if owner[k] == task]


def _input(cfg, epoch, phase):
    return _paths(cfg, epoch) if phase == 0 else hpc._p(cfg, f"models/model_e{epoch}_p0.npz")


def _records(cfg, epoch, phase):
    """All results of a phase so far (any task, any attempt): {segment key: record}, in file order."""
    out = {}
    for f in sorted(glob.glob(hpc._p(cfg, f"updates/e{epoch}_p{phase}_*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:            # a line cut off by a kill
                        continue
                    out[r["key"]] = r
    return out


def _apply(sm, r, sigma_tilt_cells=1.5):
    """Apply a segment record to the model (replay)."""
    if r["kind"] == "spline":
        return
    if r["kind"] == "finest":
        j, i = r["j"], r["cols"][0]
        for (a, b), uw in zip(r["local"], r["local_uw"]):
            sm.uw[a, b] = np.array(uw)
        dt = np.array(r["dtilt"])
        J, I = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
        wgt = np.exp(-((J - j) ** 2 + (I - i) ** 2) / (2 * sigma_tilt_cells ** 2))
        sm.tilt += wgt[..., None] * dt[None, None]
        sm.strain[j, i] = np.array(r["strain"])
        sm.t_nm[j, i] = r["t_nm"]
    else:
        for c in r["cols"]:
            sm.uw[r["j"], c] = np.array(r["uw"])
            sm.tilt[r["j"], c] = np.array(r["tilt"])
            sm.strain[r["j"], c] = np.array(r["strain"])
            sm.t_nm[r["j"], c] = r["t_nm"]


def run_phase(cfg, epoch, phase, task, ntasks, local=0, log=print):
    """Refine this task's segments of one phase.  Every finished segment is appended at once to
    updates/e<E>_p<P>_t<task>_<job>.jsonl; a restarted phase (same or different number of tasks) replays all
    records of the phase and skips the segments already done."""
    sm, ref = _setup(cfg, _input(cfg, epoch, phase), local)
    info = epoch_info(cfg, sm, epoch)
    if info["kind"] == "spline":
        return run_spline_phase(cfg, sm, ref, info, epoch, phase, task, ntasks, log)
    if info["kind"] == "finest" and cfg["schedule"].get("mode") == "spline":
        ref.opt.refine_tilt = bool(cfg["schedule"].get("final_refine_tilt", False))
    lines = lines_in(sm, cfg["region"])
    segs = segments(lines, info["level"])
    td = _tiles(cfg, segs)
    mine = _mine(td, phase, task, ntasks)
    done = _records(cfg, epoch, phase)
    for r in done.values():
        _apply(sm, r, ref.opt.sigma_tilt_cells)
    pos = positions_of_columns(sm, cfg["region"]) if info["kind"] not in ("finest", "spline") else None
    sch = cfg["schedule"]
    os.makedirs(hpc._p(cfg, "updates"), exist_ok=True)
    rec_file = hpc._p(cfg, f"updates/e{epoch}_p{phase}_t{task}_{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl")
    n_new = 0
    t0 = time.time()
    with open(rec_file, "a") as out:
        for k in mine:
            for (j, cols) in (td[k] if epoch % 2 else list(reversed(td[k]))):
                key = f"{j}:{cols[0]}-{cols[-1]}"
                if key in done:
                    continue
                if info["kind"] == "finest":
                    i = cols[0]
                    tilt_before = sm.tilt[j, i].copy()
                    rr = ref.refine(j, i)
                    loc = _local_cols(sm, ref, j, i)
                    rec = dict(key=key, kind="finest", j=j, cols=[i], chi2=rr["chi2"], chi2_start=rr["chi2_start"],
                               local=[list(c) for c in loc], local_uw=[sm.uw[c].tolist() for c in loc],
                               dtilt=(sm.tilt[j, i] - tilt_before).tolist(), strain=sm.strain[j, i].tolist(),
                               t_nm=float(sm.t_nm[j, i]))
                else:
                    p = [q for c in cols for q in pos.get((j, c), [])]
                    if not p:
                        continue
                    red = segment_pattern(ref.exp.ds, ref.exp.cal, ref.model, p)
                    it = sch.get("iterations_coarse", 4)
                    if info["kind"] == "lines" and sch.get("material_test", True):
                        rb = refine_segment(ref, j, cols, red, sto_override=False, write=False, iterations=it)
                        rs = refine_segment(ref, j, cols, red, sto_override=True, write=False, iterations=it)
                        best = rs if rs["chi2"] < rb["chi2"] else rb
                        rec = dict(key=key, kind="lines", j=j, cols=list(cols), chi2=best["chi2"],
                                   chi2_start=min(rb["chi2_start"], rs["chi2_start"]), chi2_bto=rb["chi2"],
                                   chi2_sto=rs["chi2"], sto=bool(rs["chi2"] < rb["chi2"]),
                                   alt=dict(bto={k2: _js(v) for k2, v in rb.items()},
                                            sto={k2: _js(v) for k2, v in rs.items()}),
                                   **{k2: _js(best[k2]) for k2 in ("uw", "tilt", "strain", "t_nm")})
                    else:
                        rr = refine_segment(ref, j, cols, red, iterations=it, write=False)
                        rec = dict(key=key, kind="segments", j=j, cols=list(cols), chi2=rr["chi2"],
                                   chi2_start=rr["chi2_start"], **{k2: _js(rr[k2]) for k2 in
                                                                    ("uw", "tilt", "strain", "t_nm")})
                    _apply(sm, rec)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                os.fsync(out.fileno())
                n_new += 1
                log(f"[task {task}] epoch {epoch} ({info['label']}) phase {phase} line {j} columns "
                    f"{cols[0]}-{cols[-1]}: chi2 {rec['chi2_start']:.3f} -> {rec['chi2']:.3f} "
                    f"({(time.time() - t0) / n_new:.1f} s per segment)")
    log(f"[task {task}] epoch {epoch} phase {phase}: {n_new} segments refined, {len(done)} were done before")


def run_spline_phase(cfg, sm, ref, info, epoch, phase, task, ntasks, log=print):
    """One phase of a spline epoch: the tiles of control points of this phase's checkerboard colour, each fitted
    to the sampled columns it covers (splinefit.refine_tile); records as in run_phase (restartable)."""
    from . import splinefit as sf
    sp = spline_model(cfg, sm, epoch, phase)
    lines = lines_in(sm, cfg["region"])
    cells = [(j, i) for j, v in lines.items() for i in v]
    tiles = sp.tiles(cells)
    td = {k: [(None, t["cells"])] for k, t in tiles.items()}
    mine = _mine(td, phase, task, ntasks)
    done = _records(cfg, epoch, phase)
    for r in done.values():
        sf.apply(sp, r)
    os.makedirs(hpc._p(cfg, "updates"), exist_ok=True)
    rec_file = hpc._p(cfg, f"updates/e{epoch}_p{phase}_t{task}_{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl")
    n_new, t0 = 0, time.time()
    sch_seed = cfg["schedule"].get("spline_seed", 0)
    with open(rec_file, "a") as out:
        for k in mine:
            key = f"tile{k[0]}:{k[1]}"
            if key in done:
                continue
            sp.opt.seed = (epoch * 1000003 + k[0] * 7919 + k[1] * 104729 + int(sch_seed)) & 0x7FFFFFFF
            rr = sf.refine_tile(ref, sp, tiles[k])
            if rr is None:
                continue
            cs = tiles[k]["cells"]
            rec = dict(key=key, kind="spline", j=int(cs[0][0]), cols=[int(c[1]) for c in cs[:1]],
                       tile=list(k), **{a: _js(b) for a, b in rr.items()})
            out.write(json.dumps(rec) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_new += 1
            log(f"[task {task}] epoch {epoch} ({info['label']}) phase {phase} tile {k}: {rr['columns']} columns, "
                f"chi2 {rr['chi2_start']:.3f} -> {rr['chi2']:.3f} ({(time.time() - t0) / n_new:.1f} s per tile)")
    log(f"[task {task}] epoch {epoch} phase {phase}: {n_new} spline tiles refined, {len(done)} were done before")


def _local_cols(sm, ref, j, i):
    h = ref.opt.local // 2
    return [(j + a, i + b) for a in range(-h, h + 1) for b in range(-h, h + 1)
            if 0 <= j + a < sm.shape[0] and 0 <= i + b < sm.shape[1]]


def _js(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def start_values(cfg, sm, recs, log=print):
    """Start model of the direct mode from the segment fits of the start epoch: thickness = segment values
    interpolated to every column and smoothed (sigma start_smooth_cells), tilt = polynomial of degree
    start_tilt_degree in the column coordinates (1: a gradient), Ti displacements zero (perfect crystal), strain
    of each column's material."""
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from . import crystal as cr
    sch = cfg["schedule"]
    pts, tv, tl = [], [], []
    for r in recs.values():
        c = r["cols"]
        pts.append((r["j"], 0.5 * (c[0] + c[-1])))
        tv.append(r["t_nm"])
        tl.append(r["tilt"])
    pts, tv, tl = np.array(pts, float), np.array(tv, float), np.array(tl, float)
    J, I = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
    t = griddata(pts, tv, (J, I), method="linear")
    tn = griddata(pts, tv, (J, I), method="nearest")
    t = np.where(np.isfinite(t), t, tn)
    s_ = float(sch.get("start_smooth_cells", 3.0))
    sm.t_nm = gaussian_filter(t, s_, mode="nearest") if s_ > 0 else t
    deg = int(sch.get("start_tilt_degree", 1))
    def design(jj, ii):
        cols = [np.ones_like(jj, dtype=float)]
        for d in range(1, deg + 1):
            for a in range(d + 1):
                cols.append((jj / 100.0) ** a * (ii / 100.0) ** (d - a))
        return np.stack(cols, -1)
    A = design(pts[:, 0], pts[:, 1])
    w = np.ones(len(pts))
    for _ in range(3):                                   # robust: down-weight outliers (failed segment fits)
        coef = np.linalg.lstsq(A * w[:, None], tl * w[:, None], rcond=None)[0]
        res = np.hypot(*(tl - A @ coef).T)
        sc_ = 1.4826 * np.median(res) + 1e-3
        w = 1.0 / np.sqrt(1.0 + (res / (2.5 * sc_)) ** 2)
    sm.tilt = (design(J.astype(float), I.astype(float)) @ coef).reshape(sm.shape + (2,))
    if sch.get("start_uw", "zero") == "zero":
        sm.uw[:] = 0.0
    mats = tuple(cr.MATERIALS[m] for m in cfg["simulator"]["materials"])
    sm.strain = pt.initial_strain(sm, mats)
    log(f"start values: thickness {np.nanmin(sm.t_nm):.1f}-{np.nanmax(sm.t_nm):.1f} nm (smoothed {s_:g} cells), "
        f"tilt polynomial degree {deg} (rms deviation of the segments {np.sqrt(np.mean(res ** 2)):.2f} mrad), "
        f"Ti displacements {'zero' if sch.get('start_uw', 'zero') == 'zero' else 'from the segments'}")


def merge(cfg, epoch, phase, log=print):
    """Model after a phase = input model + all records of the phase (replayed); after phase 1 of the line epoch the
    SrTiO3 / BaTiO3 classification."""
    sm = hpc.load_model(_input(cfg, epoch, phase))
    if getattr(sm, "x_sr", None) is None:
        sm.x_sr = np.zeros(sm.shape)
    sig = cfg["options"].get("sigma_tilt_cells", 1.5)
    recs = _records(cfg, epoch, phase)
    for r in recs.values():
        _apply(sm, r, sig)
    info = epoch_info(cfg, sm, epoch)
    if info["kind"] == "spline":
        from . import splinefit as sf
        sp = spline_model(cfg, sm, epoch, phase)
        for r in recs.values():
            sf.apply(sp, r)
        os.makedirs(hpc._p(cfg, "models"), exist_ok=True)
        sp.save(_spline_path(cfg, epoch, phase))
        if phase == 1:
            sp.save(_spline_path(cfg, epoch))
        sf.to_model(sp, sm)
    if info["kind"] == "lines" and phase == 1 and cfg["schedule"].get("classify", "z_contrast") == "z_contrast":
        rows = list(_records(cfg, epoch, 0).values()) + list(recs.values())
        vote = {r["j"]: r["chi2_bto"] - r["chi2_sto"] for r in rows if "chi2_bto" in r}
        from . import crystal as cr
        from . import io as fio
        mats = tuple(cr.MATERIALS[m] for m in cfg["simulator"]["materials"])
        tot = total_counts(cfg, fio.open_dataset(hpc._p(cfg, cfg["dataset"])), log)
        sto_line, lm = classify_by_z_contrast(sm, cfg["region"], tot, mats,
                                              cfg["schedule"].get("intermix_cells", 1.0),
                                              cfg["schedule"].get("layer_period_nm", 6.67), vote, log)
        for r in rows:            # lines whose species differs from their better hypothesis: matching parameters
            if "alt" in r and bool(sto_line[r["j"]]) != r["sto"]:
                alt = r["alt"]["sto" if sto_line[r["j"]] else "bto"]
                _apply(sm, dict(kind="segments", j=r["j"], cols=r["cols"], uw=alt["uw"], tilt=alt["tilt"],
                                strain=alt["strain"], t_nm=alt["t_nm"]))
        with open(hpc._p(cfg, "layers.json"), "w") as fh:
            json.dump(dict(period_nm=lm.period_nm, duty=lm.duty, phase_nm=lm.phase_nm, blur_nm=lm.blur_nm,
                           lo=lm.lo, hi=lm.hi, sto_lines=[int(v) for v in np.nonzero(sto_line)[0]]), fh, indent=1)
    if info["kind"] == "lines" and phase == 1 and cfg["schedule"].get("mode", "coarse_to_fine") == "direct":
        start_values(cfg, sm, recs={**_records(cfg, epoch, 0), **recs}, log=log)
    os.makedirs(hpc._p(cfg, "models"), exist_ok=True)
    hpc.save_model(hpc.model_path(cfg, epoch, phase), sm)
    log(f"merged epoch {epoch} phase {phase}: {len(recs)} segments")


def run_evaluate(cfg, epoch, task, ntasks, local=0):
    sm, ref = _setup(cfg, hpc.model_path(cfg, epoch), local)
    info = epoch_info(cfg, sm, epoch)
    lines = lines_in(sm, cfg["region"])
    segs = segments(lines, info["level"])[task::ntasks]
    pos = positions_of_columns(sm, cfg["region"]) if info["kind"] not in ("finest", "spline") else None
    out = []
    for (j, cols) in segs:
        i_c = cols[len(cols) // 2]
        if info["kind"] in ("finest", "spline"):
            Y, X = sm.scan_position(j, i_c)
            red = ref.exp.reduced(Y, X)
        else:
            p = [q for c in cols for q in pos.get((j, c), [])]
            if not p:
                continue
            red = segment_pattern(ref.exp.ds, ref.exp.cal, ref.model, p)
        sel = np.ones(len(red.y), bool)
        if ref.opt.exclude_central:
            i0 = int(np.nonzero((ref.model.hk == 0).all(1))[0][0])
            sel = red.geo.gi != i0
        jj, ii = sm.block(j, i_c, ref.sim.n_sc)
        nc = max(sm.n_layers, int(round(sm.t_nm[j, i_c] * 10 / ref.sim.Lz)))
        per_col = info["kind"] in ("finest", "spline")
        loss = ref.evaluate(j, i_c, red, sel, sm.tilt[j, i_c], sm.uw[np.ix_(jj, ii)], sm.strain[np.ix_(jj, ii)], nc,
                            grad=False, offset=ref.probe_offset(j, i_c) if per_col else None)[0]
        out.append(dict(j=j, cols=list(cols), loss=float(loss), npx=int(sel.sum())))
    os.makedirs(hpc._p(cfg, "updates"), exist_ok=True)
    with open(hpc._p(cfg, f"updates/eval_e{epoch}_t{task}.json"), "w") as f:
        json.dump(out, f)


# ---------------------------------------------------------------------------------------------- reports
MAPS = [("thickness_nm", "thickness (nm)", "magma"), ("tilt_x_mrad", "tilt x (mrad)", "coolwarm"),
        ("tilt_y_mrad", "tilt y (mrad)", "coolwarm"), ("strain_xx_percent", "strain εxx along layers (%)", "RdBu_r"),
        ("strain_yy_percent", "strain εyy growth (%)", "RdBu_r"), ("strain_xy_percent", "strain εxy (%)", "RdBu_r"),
        ("SrTiO3_fraction", "Sr fraction of the A site", "viridis"), ("reduced_chi2", "reduced χ²", "gray")]


def report(cfg, epoch, log=print):
    """History entry, maps (.npy + .jpg), convergence plot and summary of an epoch; e-mail if configured."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sm = hpc.load_model(hpc.model_path(cfg, epoch))
    info = epoch_info(cfg, sm, epoch)
    rows = []
    for f in glob.glob(hpc._p(cfg, f"updates/eval_e{epoch}_t*.json")):
        with open(f) as fh:
            rows += json.load(fh)
    chi_map = np.full(sm.shape, np.nan)
    for r in rows:
        for c in r["cols"]:
            chi_map[r["j"], c] = r["loss"] / r["npx"]
    tot = sum(r["loss"] for r in rows) / max(sum(r["npx"] for r in rows), 1)
    med = float(np.nanmedian([r["loss"] / r["npx"] for r in rows])) if rows else float("nan")
    # the same normalization for all epochs: chi2 of a segment (its patterns summed) / number of its patterns
    pos = positions_of_columns(sm, cfg["region"]) if info["kind"] not in ("finest", "spline") else None
    n_pat = [1 if pos is None else max(1, sum(len(pos.get((r["j"], c), [])) for c in r["cols"])) for r in rows]
    per_pattern = float(sum(r["loss"] / r["npx"] for r in rows) / max(sum(n_pat), 1)) if rows else float("nan")
    t_start = float(os.environ.get("EPOCH_START", "0") or 0)
    seconds = time.time() - t_start if t_start > 0 else None
    visits = list(_records(cfg, epoch, 0).values()) + list(_records(cfg, epoch, 1).values())
    prev = hpc.model_path(cfg, epoch - 1) if epoch > 1 else hpc._p(cfg, cfg["model"])
    smp = hpc.load_model(prev)
    reg = np.zeros(sm.shape, bool)
    for j, cols in lines_in(sm, cfg["region"]).items():
        reg[j, cols] = True
    ch = dict(uw_pm=float(np.sqrt(np.mean((sm.uw[reg] - smp.uw[reg]) ** 2))),
              tilt_mrad=float(np.sqrt(np.mean((sm.tilt[reg] - smp.tilt[reg]) ** 2))),
              thickness_nm=float(np.sqrt(np.mean((sm.t_nm[reg] - smp.t_nm[reg]) ** 2))),
              strain_percent=float(100 * np.sqrt(np.mean((sm.strain[reg] - smp.strain[reg]) ** 2))))
    hp = hpc._p(cfg, "history.json")
    hist = json.load(open(hp)) if os.path.exists(hp) else []
    hist = [h for h in hist if h["epoch"] != epoch] + [dict(epoch=epoch, label=info["label"], kind=info["kind"],
                                                         segments=len(rows), chi2_total=tot, chi2_median=med,
                                                         chi2_per_pattern=per_pattern, seconds=seconds,
                                                         change=ch, time=time.strftime("%Y-%m-%d %H:%M:%S"))]
    hist.sort(key=lambda h: h["epoch"])
    json.dump(hist, open(hp, "w"), indent=1)
    d = hpc._p(cfg, f"epochs/e{epoch:02d}_{info['label']}")
    os.makedirs(d, exist_ok=True)
    js = np.nonzero(reg.any(1))[0]
    is_ = np.nonzero(reg.any(0))[0]
    sub = (slice(js.min(), js.max() + 1), slice(is_.min(), is_.max() + 1))
    m = reg[sub]
    arrays = dict(thickness_nm=sm.t_nm, tilt_x_mrad=sm.tilt[..., 0], tilt_y_mrad=sm.tilt[..., 1],
                  strain_xx_percent=100 * sm.strain[..., 0], strain_yy_percent=100 * sm.strain[..., 1],
                  strain_xy_percent=100 * sm.strain[..., 2], SrTiO3_fraction=sm.x_sr if sm.x_sr is not None
                  else sm.sto.astype(float), reduced_chi2=chi_map)
    for L in range(sm.n_layers):
        arrays[f"u_layer{L + 1}_pm"] = sm.uw[..., L, 0]
        arrays[f"w_layer{L + 1}_pm"] = sm.uw[..., L, 1]
    arrays["u_mean_pm"] = sm.uw[..., 0].mean(-1)
    arrays["w_mean_pm"] = sm.uw[..., 1].mean(-1)
    titles = {k: (t, cm) for k, t, cm in MAPS}
    for k, a in arrays.items():
        A = np.where(m, a[sub], np.nan)
        np.save(os.path.join(d, k + ".npy"), A.astype(np.float32))
        t, cm = titles.get(k, (k.replace("_", " "), "RdBu_r"))
        fig, ax = plt.subplots(figsize=(7, 6))
        kw = {}
        if cm in ("RdBu_r", "coolwarm") and np.isfinite(A).any():
            v = np.nanpercentile(np.abs(A - (0 if "strain" in k or "_pm" in k else np.nanmedian(A))), 98)
            c0 = 0 if ("strain" in k or "_pm" in k) else np.nanmedian(A)
            kw = dict(vmin=c0 - v, vmax=c0 + v)
        im = ax.imshow(A, cmap=cm, origin="upper", **kw)
        ax.set_title(f"{t} — epoch {epoch} ({info['label']})", fontsize=10)
        ax.set_xlabel("column along the layers (0.399 nm)")
        ax.set_ylabel("line across the layers (0.399 nm)")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        plt.savefig(os.path.join(d, k + ".jpg"), dpi=90)
        plt.close(fig)
    np.save(os.path.join(d, "column_positions_scan_px.npy"),
            np.stack(sm.scan_position(*np.mgrid[sub[0], sub[1]]), -1).astype(np.float32))
    # convergence
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ep = [h["epoch"] for h in hist]
    cpp = [h.get("chi2_per_pattern", np.nan) for h in hist]
    ax[0].plot(ep, cpp, "k-o", label="χ² per pattern (all epochs normalized alike)")
    for h, c in zip(hist, cpp):
        ax[0].annotate(h["label"], (h["epoch"], c), fontsize=6, rotation=60)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("χ² per pattern and detector pixel")
    ax[0].legend(fontsize=7)
    ax[0].set_title("χ² per epoch (coarse epochs: segment χ² / patterns in the segment)", fontsize=8)
    for key, lab in (("uw_pm", "Ti shift (pm)"), ("thickness_nm", "thickness (nm)"), ("tilt_mrad", "tilt (mrad)"),
                     ("strain_percent", "strain (%)")):
        ax[1].plot(ep, [h["change"][key] for h in hist], "-o", ms=3, label=lab)
    ax[1].set_title("rms parameter change per epoch", fontsize=9)
    ax[1].legend(fontsize=7)
    ax[1].set_xlabel("epoch")
    if visits:
        ax[2].scatter([v["chi2_start"] for v in visits], [v["chi2"] for v in visits], s=4)
        lim = [min(v["chi2"] for v in visits), max(v["chi2_start"] for v in visits)]
        ax[2].plot(lim, lim, "k:")
        ax[2].set_xlabel("χ² before the visit")
        ax[2].set_ylabel("χ² after the visit")
        ax[2].set_title(f"epoch {epoch}: {len(visits)} visits", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(d, "convergence.jpg"), dpi=90)
    plt.close(fig)
    shutil.copy(hpc.model_path(cfg, epoch), os.path.join(d, "model.npz"))
    summary = dict(epoch=epoch, label=info["label"], kind=info["kind"], level=info["level"], chi2_total=tot,
                   chi2_median=med, chi2_per_pattern=per_pattern, seconds=seconds, change=ch, segments=len(rows),
                   visits=len(visits), n_epochs=len(plan(cfg, sm)), results_url=results_url(cfg))
    if os.path.exists(hpc._p(cfg, "layers.json")):
        summary["layers"] = json.load(open(hpc._p(cfg, "layers.json")))
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    log(f"epoch {epoch} ({info['label']}): reduced chi2 {tot:.4f} (median {med:.4f}); report in {d}")
    notify(cfg, epoch, summary, os.path.join(d, "convergence.jpg"), log)
    if cfg.get("nomad"):
        try:
            push_results(cfg, log=log)
        except Exception as e:                                   # noqa: BLE001 -- the run goes on; push later
            log(f"results not pushed to NOMAD ({e}); they are pushed with the next epoch or by "
                f"'python -m fit4dstem.hpcjob push config.json'")
    return summary


def results_url(cfg, epoch_dir=""):
    """Link to the results folder of the job in the NOMAD GUI (None without NOMAD)."""
    nm = cfg.get("nomad") or {}
    if not nm.get("upload_id"):
        return None
    import urllib.parse
    res = nm.get("results") or (nm["folder"].rstrip("/") + "/results")
    path = res + ("/epochs/" + epoch_dir if epoch_dir else "")
    return (nm["api"].split("/api/v1")[0].rstrip("/") + f"/gui/user/uploads/upload/id/{nm['upload_id']}/files/"
            + urllib.parse.quote(path))


def _hours(sec):
    if sec is None:
        return "?"
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min"


def status_lines(cfg, epoch, failed=False):
    """Short status of the reconstruction (end of every job log: appears in the SLURM e-mail where the cluster
    includes the last lines of the output, e.g. Slurm-Mail with includeOutputLines)."""
    sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
    P = plan(cfg, sm)
    n = len(P)
    hp = hpc._p(cfg, "history.json")
    hist = json.load(open(hp)) if os.path.exists(hp) else []
    by = {h["epoch"]: h for h in hist}
    info = epoch_info(cfg, sm, min(max(epoch, 1), n))
    name = (cfg.get("slurm") or {}).get("job_name", "fit4dstem")
    out = ["", "=" * 72, f"fit4dstem {name}: " + (f"epoch {epoch} of {n} ({info['label']}) FAILED or was stopped"
                                                   if failed else f"epoch {epoch} of {n} ({info['label']}) done")]
    h = by.get(epoch)
    if h and not failed:
        c, c1 = h.get("chi2_per_pattern"), (by.get(1) or {}).get("chi2_per_pattern")
        cp = (by.get(epoch - 1) or {}).get("chi2_per_pattern")
        txt = f"chi2 per pattern {c:.3f}" if c is not None else f"chi2 {h['chi2_total']:.3f}"
        if cp is not None and c is not None:
            txt += f" (previous epoch {cp:.3f}, {100 * (c / cp - 1):+.1f} %"
            txt += f"; epoch 1 {c1:.3f})" if c1 is not None and epoch > 2 else ")"
        out.append(txt)
        chg = h.get("change") or {}
        out.append(f"rms change: Ti {chg.get('uw_pm', 0):.1f} pm, tilt {chg.get('tilt_mrad', 0):.2f} mrad, "
                   f"thickness {chg.get('thickness_nm', 0):.2f} nm, strain {chg.get('strain_percent', 0):.2f} %; "
                   f"{h.get('segments', 0)} segments in {_hours(h.get('seconds'))}")
    done = sorted(by)
    if failed:
        out.append(f"finished epochs: {done[-1] if done else 0} of {n}; ./submit.sh in the job folder continues "
                   f"where it stopped")
    if epoch < n and not failed:
        nxt = P[epoch]
        rate = {}                                     # seconds per segment, from the last epochs of each kind
        for e in done:
            hh = by[e]
            if hh.get("seconds") and hh.get("segments"):
                rate.setdefault(P[e - 1]["kind"], []).append(hh["seconds"] / hh["segments"])
        anyr = [v for k in ("segments", "finest", "spline", "lines") for v in rate.get(k, [])[-3:]]

        def est(p):
            r = rate.get(p["kind"]) or rate.get("segments") or anyr
            return float(np.mean(r[-3:])) * p["n_segments"] if r else None
        per = est(nxt)
        rest = sum(est(p) for p in P[epoch:]) if per else None
        out.append(f"next: epoch {epoch + 1} ({nxt['label']}, {nxt['n_segments']} segments), about {_hours(per)}; "
                   f"all remaining {n - epoch} epochs about {_hours(rest)}")
    elif not failed:
        out.append("all epochs done")
    url = results_url(cfg)
    if url:
        out.append(f"results in NOMAD: {url}")
        if h:
            out.append("this epoch: " + results_url(cfg, "e%02d_%s" % (epoch, info["label"])))
    out.append(f"job folder: {cfg['_dir']}")
    out.append("=" * 72)
    return out


def job_name_for(cfg, epoch, failed=False):
    """SLURM job name with the status (shown in the subject of the SLURM e-mail), e.g.
    f4d_img21_e07of18_L6_64seg_chi13.43; starts with the job name, so ./submit.sh still recognises it."""
    sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
    n = len(plan(cfg, sm))
    info = epoch_info(cfg, sm, epoch)
    hp = hpc._p(cfg, "history.json")
    h = {x["epoch"]: x for x in (json.load(open(hp)) if os.path.exists(hp) else [])}.get(epoch)
    base = f"{(cfg.get('slurm') or {}).get('job_name', 'f4d')}_e{epoch:02d}of{n:02d}_{info['label']}"
    if failed:
        return base + "_STOPPED"
    c = (h or {}).get("chi2_per_pattern")
    return base + (f"_chi{c:.2f}" if c is not None and np.isfinite(c) else "")


def push_results(cfg, log=print):
    """Push the reports of all epochs not pushed yet (and the history) to the NOMAD project of the job
    (``cfg['nomad']``: api, upload_id, folder; token in .nomad_token), in chunks.  Returns the epochs pushed."""
    from . import nomad_hpc as nh
    nm = cfg.get("nomad") or {}
    if not nm.get("upload_id"):
        return []
    tok_file = hpc._p(cfg, nm.get("token_file", ".nomad_token"))
    token = os.environ.get("NOMAD_TOKEN") or (open(tok_file).read().strip() if os.path.exists(tok_file) else "")
    if not token:
        raise RuntimeError("no NOMAD token (.nomad_token)")
    api = nh.Api(nm["api"], token, log=log)
    res = nm.get("results") or (nm["folder"].rstrip("/") + "/results")
    chunk = float(nm.get("chunk_mb", nh.DEFAULT_CHUNK_MB))
    done = []
    for d in sorted(glob.glob(hpc._p(cfg, "epochs/e*_*"))):
        if not os.path.exists(os.path.join(d, "summary.json")) or os.path.exists(os.path.join(d, ".pushed")):
            continue
        name = os.path.basename(d)
        items = [(f, os.path.basename(f)) for f in sorted(glob.glob(os.path.join(d, "*"))) if os.path.isfile(f)]
        nh.push(api, nm["upload_id"], items, f"{res}/epochs/{name}", chunk, log=log)
        open(os.path.join(d, ".pushed"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        done.append(name)
    top = [(hpc._p(cfg, f), f) for f in ("history.json", "layers.json") if os.path.exists(hpc._p(cfg, f))]
    if done and top:
        nh.push(api, nm["upload_id"], top, res, chunk, log=log)
    if done:
        log(f"pushed to NOMAD upload {nm['upload_id']}, {res}: {', '.join(done)}")
    return done


def notify(cfg, epoch, summary, attachment=None, log=print):
    """E-mail with the epoch summary via the cluster's mail command (mail / mailx / sendmail); best effort."""
    nt = cfg.get("notify") or {}
    addr = nt.get("email")
    if not addr or nt.get("method", "slurm") != "mail":     # default: SLURM's END/FAIL mail of the epoch job
        return False
    subj = (f"fit4dstem {os.path.basename(cfg['_dir'])}: epoch {epoch} ({summary['label']}) done, "
            f"chi2 {summary['chi2_total']:.3f}")
    body = json.dumps(summary, indent=1) + f"\n\nresults: {cfg['_dir']}/epochs\n"
    for cmd in (["mail", "-s", subj, "-a", attachment, addr] if attachment else None, ["mail", "-s", subj, addr],
                ["mailx", "-s", subj, addr]):
        if cmd is None or shutil.which(cmd[0]) is None:
            continue
        try:
            subprocess.run(cmd, input=body.encode(), check=True, timeout=60)
            log(f"e-mail sent to {addr}")
            return True
        except Exception as e:                                   # noqa: BLE001 -- try the next way
            log(f"e-mail via {cmd[0]} failed: {e}")
    if shutil.which("sendmail"):
        try:
            msg = f"To: {addr}\nSubject: {subj}\n\n{body}"
            subprocess.run(["sendmail", addr], input=msg.encode(), check=True, timeout=60)
            log(f"e-mail sent to {addr} (sendmail)")
            return True
        except Exception as e:                                   # noqa: BLE001
            log(f"e-mail via sendmail failed: {e}")
    log("no mail command available on this node: no e-mail sent")
    return False


def _seconds(txt):
    """SLURM duration ([days-]hh:mm:ss, mm:ss, minutes) in seconds; None if not parseable / UNLIMITED."""
    txt = (txt or "").strip()
    if not txt or txt.upper() in ("UNLIMITED", "INVALID", "NOT_SET"):
        return None
    d = 0
    if "-" in txt:
        dd, txt = txt.split("-", 1)
        d = int(dd)
    parts = [int(float(v)) for v in txt.split(":")]
    if len(parts) == 1:
        sec = parts[0] * 60
    elif len(parts) == 2:
        sec = parts[0] * 60 + parts[1]
    else:
        sec = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return d * 86400 + sec


def clean(cfg, log=print):
    """Push what is missing, then delete data, results and inputs here once NOMAD has every result
    (nomad_hpc.clean)."""
    from . import nomad_hpc as nh
    try:
        push_results(cfg, log)
    except Exception as e:                                       # noqa: BLE001
        log(f"results not pushed now ({e}); they are compared and sent one by one")
    sm = hpc.load_model(hpc._p(cfg, cfg["model"])) if os.path.exists(hpc._p(cfg, cfg["model"])) else None
    n = len(plan(cfg, sm)) if sm is not None else cfg.get("n_epochs")
    try:
        return nh.clean(cfg["_dir"], log, n_epochs=n)
    except (OSError, ValueError, KeyError) as e:
        log(f"data here not deleted completely: {e}")


def job_end_time(cfg, now=None):
    """End of the running job's time limit (unix seconds): SLURM_JOB_END_TIME (SLURM >= 23), else the time left
    from squeue, else the configured limit from now."""
    now = time.time() if now is None else now
    v = os.environ.get("SLURM_JOB_END_TIME", "")
    if v.isdigit() and int(v) > 0:
        return int(v)
    jid = os.environ.get("SLURM_JOB_ID")
    if jid:
        try:
            left = _seconds(subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L"], capture_output=True, text=True,
                                           timeout=30).stdout)
            if left is not None:
                return int(now + left)
        except Exception:
            pass
    lim = _seconds(str(cfg.get("slurm", {}).get("time", ""))) or 3 * 86400
    return int(now + lim)


# ---------------------------------------------------------------------------------------------- export
EPOCH_SLURM = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={tasks_per_node}
#SBATCH --gres=gpu:{gres_type}{gpus_per_node}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --mem-per-cpu={mem_per_cpu}
#SBATCH --time={time}
#SBATCH --signal=B:USR1@{signal_seconds}
{account_line}#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user={email}
#SBATCH --output=logs/%x_%j.out
# Epochs EPOCH .. LAST of the refinement in one job (EPOCH, LAST from the environment, set by submit.sh), one after
# the other while the time limit allows ({epochs_per_job_text}).  {signal_seconds} s before the time limit SLURM
# sends USR1: the job submits its continuation (starts after this job has ended, continues the interrupted epoch where
# it stopped -- every refined segment is on disk) and keeps working until it is stopped.  A new epoch is not started
# with less than {min_start_seconds} s left.
# {nodes} node(s) x {gpus_per_node} GPU(s) x {tasks_per_gpu} task(s) per GPU = {ntasks} tasks.
set -eEuo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs models updates epochs
set +u
{env_setup}
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
E=${{EPOCH:?set EPOCH}}
read NEXT N <<< "$(python -m fit4dstem.hpcjob next config.json)"
LAST=${{LAST:-$N}}
CONT=${{CONT:-0}}
JOB_END=$(python -m fit4dstem.hpcjob jobend config.json)
EPJ={epochs_per_job}
CONTINUED=""
if [ -f nomad_hpc.py ] && python nomad_hpc.py finished; then
  echo "this reconstruction is finished: its results are in NOMAD, its data here were deleted (cleaned.json)"; exit 0
fi
echo "job $SLURM_JOB_ID: epochs $E..$LAST on $(hostname), $SLURM_NTASKS tasks, $(date), ends $(date -d @$JOB_END)"

# continuation job for epoch $1 (after this job, whatever its end state); at most {max_continuations} in a row
continue_job() {{
  [ -n "$CONTINUED" ] && return 0
  CONTINUED=1
  local n=$((CONT + 1))
  if [ $n -gt {max_continuations} ]; then
    echo "{max_continuations} continuation jobs in a row: none submitted (./submit.sh resumes)"; return 0
  fi
  local name={job_name}_e$(printf %02d $1)_$(python -m fit4dstem.hpcjob label config.json --epoch $1)
  local jid
  jid=$(env $(env | grep -o '^SLURM_[A-Z_]*' | sed 's/^/-u /') sbatch --parsable \
        --dependency=afterany:$SLURM_JOB_ID --export=ALL,EPOCH=$1,LAST=$LAST,CONT=$n --job-name=$name \
        run_epoch.slurm) && echo "epoch $1 continues in job $jid ($name)" || echo "continuation not submitted"
}}
on_usr1() {{ echo "time limit in {signal_seconds} s ($(date))"; continue_job $E || true; }}
trap on_usr1 USR1
# run a step in the background so that USR1 is handled at once (bash defers traps while a foreground command runs)
run() {{
  "$@" &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do wait $pid 2>/dev/null || true; done
  wait $pid
}}
on_error() {{
  python -m fit4dstem.hpcjob mailinfo config.json --epoch $E --failed || true
  scontrol update JobId=$SLURM_JOB_ID JobName="$(python -m fit4dstem.hpcjob jobname config.json --epoch $E --failed)" \
    2>/dev/null || true
}}
trap on_error ERR
if [ {tasks_per_gpu} -gt 1 ]; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
  srun --ntasks-per-node=1 --overlap bash -c 'mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY; nvidia-cuda-mps-control -d' || true
fi
DONE_HERE=0
while [ $E -le $LAST ]; do
  if [ -n "$(ls epochs/$(printf e%02d $E)_*/summary.json 2>/dev/null)" ]; then E=$((E + 1)); continue; fi
  LEFT=$((JOB_END - $(date +%s)))
  if [ $DONE_HERE -gt 0 ] && {{ [ $LEFT -lt {min_start_seconds} ] || {{ [ $EPJ -gt 0 ] && [ $DONE_HERE -ge $EPJ ]; }}; }}; then
    continue_job $E
    break
  fi
  export EPOCH_START=$(date +%s)
  echo "=== epoch $E ($(python -m fit4dstem.hpcjob label config.json --epoch $E)), $((LEFT / 60)) min left, $(date)"
  for PH in 0 1; do
    run srun python -m fit4dstem.hpcjob phase config.json --epoch $E --phase $PH
    run srun -n 1 -N 1 --overlap python -m fit4dstem.hpcjob merge config.json --epoch $E --phase $PH
  done
  run srun python -m fit4dstem.hpcjob evaluate config.json --epoch $E
  run srun -n 1 -N 1 --overlap python -m fit4dstem.hpcjob report config.json --epoch $E
  python -m fit4dstem.hpcjob status config.json || true
  scontrol update JobId=$SLURM_JOB_ID JobName="$(python -m fit4dstem.hpcjob jobname config.json --epoch $E)" \
    2>/dev/null || true
  python -m fit4dstem.hpcjob mailinfo config.json --epoch $E || true
  DONE_HERE=$((DONE_HERE + 1))
  E=$((E + 1))
done
trap - ERR
echo "job $SLURM_JOB_ID done: $DONE_HERE epoch(s), $(date)"
if [ -z "$CONTINUED" ] && [ "$(python -m fit4dstem.hpcjob next config.json | cut -d' ' -f1)" -gt "$N" ]; then
  # all epochs done: free the space here once every result is confirmed in NOMAD (if chosen in the dashboard)
  python -m fit4dstem.hpcjob clean config.json --auto || echo "data here not deleted (see above)"
fi
"""

SUBMIT_SH = """#!/bin/bash
# Submits a job for the remaining epochs; it runs as many as fit into its time limit and submits a continuation.
# Resumes automatically: epochs with a report (epochs/eNN_*/summary.json) are skipped, an interrupted epoch is
# continued where it stopped.  Usage:  ./submit.sh            (all remaining epochs)
#                                      ./submit.sh 5 8        (epochs 5..8 only)
#                                      ./submit.sh --force   (even if epochs of this job are still queued)
set -euo pipefail
cd "$(dirname "$0")"
set +u
{env_setup}
set -u
if ! python -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "$(python --version 2>&1) is too old: fit4dstem needs Python 3.10 or newer. Nothing was submitted."
  exit 1
fi
python -m fit4dstem.hpcjob push config.json || echo "(results not pushed to NOMAD now)"
if [ -f nomad_hpc.py ] && python nomad_hpc.py finished; then
  echo "this reconstruction is finished: its results are in NOMAD, its data here were deleted"
  echo "(delete cleaned.json and run the start command again to repeat it)"; exit 0
fi
rm -f cleaned.json
if [ "${{1:-}}" = "--force" ]; then shift; elif squeue -h -u "$USER" -o %j 2>/dev/null | grep -q "^{job_name}_e"; then
  echo "epochs of {job_name} are still queued or running (squeue -u $USER): nothing submitted (./submit.sh --force)"
  exit 0
fi
read NEXT N <<< "$(python -m fit4dstem.hpcjob next config.json)"
FIRST=${{1:-$NEXT}}; LAST=${{2:-$N}}
if [ "$FIRST" -gt "$LAST" ]; then echo "all $N epochs are done (python -m fit4dstem.hpcjob status config.json)"; exit 0; fi
# one job runs the epochs one after the other and submits its own continuation when the time limit comes near
NAME={job_name}_e$(printf %02d $FIRST)_$(python -m fit4dstem.hpcjob label config.json --epoch $FIRST)
JID=$(sbatch --parsable --export=ALL,EPOCH=$FIRST,LAST=$LAST,CONT=0 --job-name=$NAME run_epoch.slurm)
echo "epochs $FIRST..$LAST: job $JID ($NAME); continuation jobs follow automatically"
"""

JOB_README = """# fit4dstem: coarse-to-fine parametrized ptychographic refinement of {dataset_name}

Region: scan pixels {region} ({n_cols} unit-cell columns in {n_lines} lines along the layers), {layers} depth
layers, supercell {n_sc} x {n_sc} columns.  Plan ({n_epochs} epochs; `python -m fit4dstem.hpcjob plan config.json`):

{plan}

Setup (once): put the data set at `{dataset}` (relative to this folder), create the Python environment
(`env_setup` in config.json / the two scripts), e.g.

    module load python/3.12.3 cuda/12.9.0      (Python >= 3.10 and CUDA 12; module names of the HU cluster)
    python -m venv ~/venvs/fit4dstem && source ~/venvs/fit4dstem/bin/activate
    pip install fit4dstem-*.whl cupy-cuda12x   (or "git+https://github.com/christophys/fit4DSTEM@{branch}")

Speed check on one GPU (seconds per probe position):  python -m fit4dstem.hpc benchmark config.json
Start / resume:      ./submit.sh                (skips finished epochs, continues an interrupted one)
Jobs: one job runs epoch after epoch until its time limit comes near (USR1 15 min before), then submits its own
continuation (afterany dependency), which continues the interrupted epoch where it stopped -- the time limit
(slurm.time) is used fully and there is one queue wait per job, not per epoch.  slurm.epochs_per_job > 0 limits
the epochs per job (1 = the old one-job-per-epoch chain).  Stop: scancel the running job and its continuation.
Progress:            python -m fit4dstem.hpcjob status config.json ;  squeue -u $USER ;  logs/
Results per epoch:   epochs/eNN_<label>/  (maps *.npy + *.jpg, convergence.jpg, summary.json, model.npz)
Fetch them:          rsync -av hpc:<this folder>/epochs/ ./epochs/
E-mails: SLURM sends one to {email} when a job ends or fails (--mail-type=END,FAIL); the job name in the subject
says the last finished epoch, e.g. {job_name}_e05_L4_16seg.  The job log shows the chi2 of all epochs so far after
every epoch.
"""


def export_job(job_dir, dataset, cal, libraries, sm, region, simulator, options, schedule, slurm, email=None,
               branch="main", dataset_name=None, seconds_per_visit=None, nomad=None, total_counts_map=None,
               with_code=False, experiment="interpolate", cleanup=True):
    """Job folder (+ .tar.gz) for the reconstruction on a SLURM GPU cluster.

    experiment: pattern matched at a column in the finest epochs: "interpolate" (bilinear from the 4 nearest
    frames) or "nearest" (the measured frame closest to the column; the simulated probe sits at its position).

    nomad: dict(api, upload_id, folder[, results, chunk_mb]) -- every epoch is pushed to that NOMAD project;
    total_counts_map: total counts of every pattern (saves reading all frames for the SrTiO3 / BaTiO3 assignment);
    with_code: the fit4dstem package is copied into code/ (put on PYTHONPATH by the scripts), so the cluster runs
    exactly this version; cleanup: when all epochs are done, every result is read back from NOMAD and compared, and
    only then the data set, results and inputs are deleted on the cluster (:func:`nomad_hpc.clean`)."""
    import pickle
    import tarfile
    from dataclasses import asdict
    os.makedirs(job_dir, exist_ok=True)
    sl = dict(nodes=3, gpus_per_node=2, tasks_per_gpu=4, partition="gpu_a100", cpus_per_task=2, mem_per_cpu="4G",
              time="3-00:00:00", account="", env_setup="source ~/venvs/fit4dstem/bin/activate",
              job_name="f4d", gres_type="", max_nodes=None, epochs_per_job=0, signal_seconds=900,
              min_start_seconds=1200, max_continuations=30)
    sl.update(slurm or {})
    if with_code:
        sl["env_setup"] = sl["env_setup"].rstrip() + '\nexport PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"'
        copy_code(os.path.join(job_dir, "code"))
    if total_counts_map is not None:
        np.save(os.path.join(job_dir, "total_counts.npy"), np.asarray(total_counts_map, float))
    if sl["max_nodes"] and sl["nodes"] > sl["max_nodes"]:
        raise ValueError(f"{sl['nodes']} nodes requested, the partition allows {sl['max_nodes']} per job")
    nt = sl["nodes"] * sl["gpus_per_node"] * sl["tasks_per_gpu"]
    hpc.save_model(os.path.join(job_dir, "model_e0.npz"), sm)
    with open(os.path.join(job_dir, "calibration.pkl"), "wb") as f:
        pickle.dump(cal, f)
    libfiles = {}
    for k, lib in libraries.items():
        libfiles[k] = f"geometry_{k}.h5"
        lib.geometry_only().save(os.path.join(job_dir, libfiles[k]))
    cfg = dict(version=2, dataset=dataset, calibration="calibration.pkl", libraries=libfiles, model="model_e0.npz",
               region=[int(v) for v in region], simulator=simulator,
               options=asdict(options) if not isinstance(options, dict) else options, schedule=schedule,
               tile_cells=8, slurm=sl, notify=dict(email=email, method="slurm") if email else {},
               seconds_per_visit=seconds_per_visit, nomad=dict(nomad) if nomad else None,
               experiment=experiment, cleanup=bool(cleanup))
    cfg["n_epochs"] = len(plan(dict(cfg, _dir=job_dir), sm))
    with open(os.path.join(job_dir, "config.json"), "w", newline="\n") as f:
        json.dump(cfg, f, indent=1)
    cfg["_dir"] = job_dir
    fmt = dict(job_name=sl["job_name"], partition=sl["partition"], nodes=sl["nodes"],
               tasks_per_node=sl["gpus_per_node"] * sl["tasks_per_gpu"], gpus_per_node=sl["gpus_per_node"],
               gres_type=(sl["gres_type"] + ":") if sl["gres_type"] else "",
               cpus_per_task=sl["cpus_per_task"], mem_per_cpu=sl["mem_per_cpu"], time=sl["time"],
               account_line=f"#SBATCH --account={sl['account']}\n" if sl["account"] else "",
               email=email or "", tasks_per_gpu=sl["tasks_per_gpu"], ntasks=nt, env_setup=sl["env_setup"],
               epochs_per_job=int(sl["epochs_per_job"]), signal_seconds=int(sl["signal_seconds"]),
               min_start_seconds=int(sl["min_start_seconds"]), max_continuations=int(sl["max_continuations"]),
               epochs_per_job_text=("as many epochs as fit" if not int(sl["epochs_per_job"]) else
                                    f"at most {int(sl['epochs_per_job'])} per job"))
    with open(os.path.join(job_dir, "run_epoch.slurm"), "w", newline="\n") as f:
        f.write(EPOCH_SLURM.format(**fmt))
    with open(os.path.join(job_dir, "submit.sh"), "w", newline="\n") as f:
        f.write(SUBMIT_SH.format(**fmt))
    os.chmod(os.path.join(job_dir, "submit.sh"), 0o755)
    P = plan(cfg, sm)
    lines = lines_in(sm, region)
    rows = []
    for p in P:
        v = p["n_segments"] * (2 if p["kind"] == "lines" else 1)
        est = f"  (~{v * seconds_per_visit / nt / 3600:.1f} h with {nt} tasks at {seconds_per_visit:.0f} s/visit)" \
            if seconds_per_visit else ""
        rows.append(f"    epoch {p['epoch']:2d}  {p['label']:13s} {p['n_segments']:6d} segments{est}")
    with open(os.path.join(job_dir, "README.md"), "w", newline="\n") as f:
        f.write(JOB_README.format(dataset_name=dataset_name or dataset, region=list(region),
                                  n_cols=sum(len(v) for v in lines.values()), n_lines=len(lines),
                                  layers=sm.n_layers, n_sc=simulator["n_sc"], n_epochs=len(P), plan="\n".join(rows),
                                  dataset=dataset, branch=branch, email=email or "-", job_name=sl["job_name"]))
    tar = job_dir.rstrip("/") + ".tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(job_dir, arcname=os.path.basename(job_dir.rstrip("/")))
    return tar, P


def copy_code(dest):
    """The installed fit4dstem package (Python files only) into dest/fit4dstem."""
    import shutil
    src = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(dest, "fit4dstem")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for f in sorted(os.listdir(src)):
        if f.endswith(".py"):
            shutil.copy2(os.path.join(src, f), os.path.join(out, f))
    return out


def stage_in_nomad(job_dir, api_url, token, upload_id, folder, data_upload, data_path, chunk_mb=32, host="hpc",
                   modules="", venv="~/venvs/fit4dstem", token_days=30, progress=None, log=print, api=None,
                   job_token=""):
    """Store a job folder (written by :func:`export_job` with ``nomad=``) in a NOMAD project, in requests of at
    most ``chunk_mb``, and make the start command for the user's computer.

    A token for the cluster: ``job_token`` if given (checked here), else a new personal access token limited to
    uploads, or an app token (``token_days``, at most what NOMAD allows; see :meth:`nomad_hpc.Api.job_token`).  The
    cluster fetches the job and the data set with it and pushes the results of every epoch.  It is only part of the
    start script (shown to the user or sent through SSH), never stored in NOMAD.  Returns dict(command, script,
    token_days, token_kind, requests, files)."""
    from . import nomad_hpc as nh
    import shutil
    api = api or nh.Api(api_url, token, log=log)
    if str(job_token).strip():
        app_token = str(job_token).strip()
        days, kind = nh.token_days_left(app_token), "the token entered for the cluster"
        nh.Api(api_url, app_token, log=log, retries=1).listdir(upload_id)          # fails here, not on the cluster
    else:
        app_token, days, kind = api.job_token(token_days, name="fit4dstem " + os.path.basename(job_dir.rstrip("/")))
    shutil.copy2(nh.__file__, os.path.join(job_dir, "nomad_hpc.py"))
    items = []
    for root, dirs, files in os.walk(job_dir):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "epochs", "updates", "models", "logs")]
        for f in files:
            if f.startswith(".") or f.endswith(".tar.gz"):
                continue
            p = os.path.join(root, f)
            items.append((p, os.path.relpath(p, job_dir).replace(os.sep, "/")))
    n = nh.push(api, upload_id, items, folder, chunk_mb, progress=progress, log=log)
    job = os.path.basename(os.path.abspath(job_dir))
    script = nh.bootstrap_script(job, api_url, upload_id, folder, data_upload, data_path, app_token, modules=modules,
                                 venv=venv, chunk_mb=chunk_mb)
    return dict(command=nh.start_command(script, host, job), script=script, token_days=days, token_kind=kind,
                requests=n, files=len(items))


# ---------------------------------------------------------------------------------------------- local + CLI
def completed_epochs(cfg):
    """Epochs whose report exists (epochs/eNN_*/summary.json)."""
    out = []
    for f in glob.glob(hpc._p(cfg, "epochs/e*_*/summary.json")):
        try:
            out.append(int(json.load(open(f))["epoch"]))
        except Exception:                                        # noqa: BLE001
            pass
    return sorted(set(out))


def run_local(cfg, tasks=1, epochs=None, log=print):
    sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
    P = plan(cfg, sm)
    for p in P[:epochs] if epochs else P:
        e = p["epoch"]
        for ph in (0, 1):
            for t in range(tasks):
                run_phase(cfg, e, ph, t, tasks, log=log)
            merge(cfg, e, ph, log)
        for t in range(tasks):
            run_evaluate(cfg, e, t, tasks)
        report(cfg, e, log)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fit4dstem.hpcjob")
    ap.add_argument("command", choices=["plan", "next", "label", "push", "mailinfo", "jobname", "jobend", "clean", "phase", "merge", "evaluate", "report", "benchmark",
                                        "run-local", "status"])
    ap.add_argument("config")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seconds-per-visit", type=float, default=None)
    ap.add_argument("--failed", action="store_true")
    ap.add_argument("--auto", action="store_true", help="clean: only if chosen in the dashboard (config cleanup)")
    a = ap.parse_args(argv)
    cfg = hpc.load_config(a.config)
    task, ntasks, local = hpc._slurm_ids(a)
    if a.command == "plan":
        sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
        P = plan(cfg, sm)
        sl = cfg.get("slurm", {})
        nt = sl.get("nodes", 1) * sl.get("gpus_per_node", 1) * sl.get("tasks_per_gpu", 1)
        spv = a.seconds_per_visit or cfg.get("seconds_per_visit")
        tot = 0
        for p in P:
            v = p["n_segments"] * (2 if p["kind"] == "lines" else 1)
            tot += v
            est = f", ~{v * spv / nt / 3600:.1f} h" if spv else ""
            print(f"epoch {p['epoch']:2d}  {p['label']:14s} {p['n_segments']:6d} segments{est}")
        if spv:
            print(f"total {tot} visits, ~{tot * spv / nt / 3600:.0f} h with {nt} tasks at {spv:.0f} s per visit")
    elif a.command == "next":          # first epoch without a report, and the number of epochs in the plan
        sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
        n = len(plan(cfg, sm))
        done = set(completed_epochs(cfg))
        nxt = next((e for e in range(1, n + 1) if e not in done), n + 1)
        print(nxt, n)
    elif a.command == "mailinfo":      # status block at the end of the job log (-> SLURM e-mail)
        print("\n".join(status_lines(cfg, a.epoch, a.failed)), flush=True)
    elif a.command == "jobname":
        print(job_name_for(cfg, a.epoch, a.failed))
    elif a.command == "clean":         # free the space here once all results are confirmed in NOMAD
        if cfg.get("cleanup", True) or not a.auto:
            clean(cfg)
    elif a.command == "jobend":        # end of this job's time limit (unix seconds)
        print(job_end_time(cfg))
    elif a.command == "push":          # reports not yet in the NOMAD project (login node: has internet)
        if cfg.get("nomad"):
            push_results(cfg)
    elif a.command == "label":         # label of an epoch, for the SLURM job name
        sm = hpc.load_model(hpc._p(cfg, cfg["model"]))
        print(epoch_info(cfg, sm, a.epoch)["label"])
    elif a.command == "status":
        hp = hpc._p(cfg, "history.json")
        for h in (json.load(open(hp)) if os.path.exists(hp) else []):
            cpp = h.get("chi2_per_pattern")
            print(f"epoch {h['epoch']:2d} {h['label']:14s} chi2 per pattern "
                  f"{cpp if cpp is not None else float('nan'):.4f} (segments: {h['chi2_total']:.4f}, median "
                  f"{h['chi2_median']:.4f}) {_hours(h.get('seconds'))} {h['time']}")
    elif a.command == "phase":
        run_phase(cfg, a.epoch, a.phase, task, ntasks, local)
    elif a.command == "merge":
        merge(cfg, a.epoch, a.phase)
    elif a.command == "evaluate":
        run_evaluate(cfg, a.epoch, task, ntasks, local)
    elif a.command == "report":
        report(cfg, a.epoch)
    elif a.command == "benchmark":
        hpc.benchmark(cfg, local)
    elif a.command == "run-local":
        run_local(cfg, a.tasks, a.epochs)


if __name__ == "__main__":
    main()
