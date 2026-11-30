# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Figures of the app (rendered to PNG, so they work the same in Jupyter, Voila, Solara and NOMAD)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def png(fig, dpi=90):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def pattern(frame, log=True, points=None, lattice=None, axes=None, title="", radius=None, vmax_pct=99.8):
    """Diffraction pattern with optional disc positions (points (n, 2)), lattice vectors (c, G) and crystal axes
    (dict(origin, x, y) in pixels)."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    a = np.asarray(frame, float)
    img = np.log10(np.clip(a, 0, None) + 1) if log else a
    ax.imshow(img, cmap="magma", vmax=np.percentile(img, vmax_pct), interpolation="nearest")
    if points is not None and len(points):
        p = np.asarray(points)
        if radius:
            for y, x in p:
                ax.add_patch(plt.Circle((x, y), radius, fill=False, ec="cyan", lw=0.6))
        else:
            ax.plot(p[:, 1], p[:, 0], "c+", ms=5)
    if lattice is not None:
        c, G = lattice
        for k, col in ((0, "lime"), (1, "yellow")):
            ax.annotate("", xy=(c[1] + G[1, k], c[0] + G[0, k]), xytext=(c[1], c[0]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
    if axes is not None:
        o = axes["origin"]
        for key, col, lab in (("x", "deepskyblue", "in-plane x"), ("y", "orange", "growth [001]")):
            v = axes[key]
            ax.annotate("", xy=(o[1] + v[1], o[0] + v[0]), xytext=(o[1], o[0]),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
            ax.text(o[1] + 1.1 * v[1], o[0] + 1.1 * v[0], lab, color=col, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return png(fig)


def compare(data, model, title=""):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
    v = np.percentile(np.sqrt(np.clip(data, 0, None)), 99.7)
    for ax, im, t in ((axs[0], np.sqrt(np.clip(data, 0, None)), "data (sqrt)"),
                      (axs[1], np.sqrt(np.clip(model, 0, None)), "model (sqrt)")):
        ax.imshow(im, cmap="magma", vmax=v)
        ax.set_title(t, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    r = 2 * (np.sqrt(np.clip(data, 0, None) + 0.375) - np.sqrt(np.clip(model, 0, None) + 0.375))
    axs[2].imshow(r, cmap="RdBu_r", vmin=-4, vmax=4)
    axs[2].set_title("Anscombe residual", fontsize=9)
    axs[2].set_xticks([])
    axs[2].set_yticks([])
    fig.suptitle(title, fontsize=9)
    return png(fig)


def maps(items, step_nm=None, ncols=3, quiver=None, figsize_per=(3.6, 3.0), suptitle=""):
    """items: list of (title, array, cmap, (vmin, vmax) or None). quiver: dict(u, w, step, scale) overlaid on every
    map (u along x, w along growth = up on the map if the growth direction is the scan y axis)."""
    n = len(items)
    ncols = min(ncols, n) or 1
    nrows = int(np.ceil(n / ncols)) or 1
    fig, axs = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, (t, a, cmap, lim) in zip(axs.ravel(), items):
        a = np.asarray(a, float)
        ext = None
        if step_nm:
            ext = [0, a.shape[1] * step_nm[1], a.shape[0] * step_nm[0], 0]
        if lim is None:
            fin = a[np.isfinite(a)]
            lim = (np.percentile(fin, 1), np.percentile(fin, 99)) if fin.size else (0, 1)
            if cmap in ("RdBu_r", "coolwarm", "seismic", "PuOr"):
                m = max(abs(lim[0]), abs(lim[1]))
                lim = (-m, m)
        im = ax.imshow(a, cmap=cmap, vmin=lim[0], vmax=lim[1], extent=ext, interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(t, fontsize=9)
        if quiver is not None and quiver.get("on_all", False) or (quiver is not None and t == quiver.get("on")):
            u, w = np.asarray(quiver["u"]), np.asarray(quiver["w"])
            s = int(quiver.get("step", 2))
            Y, X = np.mgrid[0:u.shape[0], 0:u.shape[1]]
            if step_nm:
                Yp, Xp = (Y + 0.5) * step_nm[0], (X + 0.5) * step_nm[1]
            else:
                Yp, Xp = Y, X
            ax.quiver(Xp[::s, ::s], Yp[::s, ::s], u[::s, ::s], -w[::s, ::s], color="k", scale=quiver.get("scale"),
                      width=0.006, pivot="mid")
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    return png(fig)


def distortion_field(D, shape, n=13):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ys, xs = np.meshgrid(np.linspace(0, shape[0] - 1, n), np.linspace(0, shape[1] - 1, n), indexing="ij")
    u = np.stack([ys.ravel(), xs.ravel()], 1)
    d = D.forward(u) - u
    ax.quiver(u[:, 1], u[:, 0], d[:, 1], -d[:, 0], np.hypot(d[:, 0], d[:, 1]), cmap="viridis", angles="xy")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(f"distortion (max {np.abs(d).max():.2f} px)", fontsize=9)
    return png(fig)


def profile(x, ys, labels, xlabel="", ylabel="", title="", errors=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for k, (y, lab) in enumerate(zip(ys, labels)):
        if errors is not None and errors[k] is not None:
            ax.errorbar(x, y, yerr=errors[k], marker="o", capsize=3, label=lab)
        else:
            ax.plot(x, y, marker="o", label=lab)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return png(fig)


def line_profiles(s_nm, params, names, chi2=None, feature=None, seg=None, title="", reference=None):
    """Fitted parameters of the line sums across the layers (one curve per segment along the lines)."""
    params = np.asarray(params, float)
    s_nm = np.asarray(s_nm, float)
    seg = np.zeros(len(s_nm), int) if seg is None else np.asarray(seg, int)
    panels = [(i, n) for i, n in enumerate(names) if np.isfinite(params[:, i]).any() and
              np.nanstd(params[:, i]) > 1e-6]                    # fixed parameters are not shown
    extra = (1 if chi2 is not None else 0) + (1 if feature is not None else 0)
    fig, axs = plt.subplots(len(panels) + extra, 1, figsize=(9, 1.6 * (len(panels) + extra) + 0.6), sharex=True,
                            squeeze=False)
    axs = axs[:, 0]
    for k in np.unique(seg):
        m = seg == k
        o = np.argsort(s_nm[m])
        for ax, (i, n) in zip(axs, panels):
            ln = ax.plot(s_nm[m][o], params[m, i][o], ".-", ms=3, lw=0.8, label=f"segment {k + 1}")
            if reference is not None and np.isfinite(np.asarray(reference)[m, i]).any():
                ax.plot(s_nm[m][o], np.asarray(reference)[m, i][o], "--", lw=0.8, color=ln[0].get_color(),
                        alpha=0.7)
            ax.set_ylabel(n.replace("_", " "), fontsize=8)
        j = len(panels)
        if chi2 is not None:
            axs[j].plot(s_nm[m][o], np.asarray(chi2)[m][o], ".-", ms=3, lw=0.8)
            axs[j].set_ylabel("reduced χ²", fontsize=8)
            j += 1
        if feature is not None:
            d, mo = feature
            axs[j].plot(s_nm[m][o], np.asarray(d)[m][o], ".-", ms=3, lw=0.8, color="k", label="data")
            axs[j].plot(s_nm[m][o], np.asarray(mo)[m][o], ".-", ms=3, lw=0.8, color="tab:red", label="model")
            axs[j].set_ylabel("feature size (px)", fontsize=8)
    if feature is not None:
        axs[-1].legend(fontsize=7, loc="upper right")
    if len(np.unique(seg)) > 1:
        axs[0].legend(fontsize=7, ncol=4, loc="upper right")
    for ax in axs:
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("position across the layers (nm)", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return png(fig)


def compare_detail(data, model, centre, half=40, title=""):
    """Data / model / residual of the central part of a pattern (crop of +-half pixels around the beam)."""
    cy, cx = int(round(centre[0])), int(round(centre[1]))
    ny, nx = data.shape
    sl = (slice(max(0, cy - half), min(ny, cy + half + 1)), slice(max(0, cx - half), min(nx, cx + half + 1)))
    return compare(np.asarray(data)[sl], np.asarray(model)[sl], title=title)


def compare_layers(data, model1, model2, centre, half=46, labels=("experiment", "model 1", "model 2"),
                   title=""):
    """Experiment, two models and their normalized residuals (data - model) / sqrt(model), cropped around the
    beam (+-half pixels)."""
    cy, cx = int(round(centre[0])), int(round(centre[1]))
    ny, nx = data.shape
    sl = (slice(max(0, cy - half), min(ny, cy + half + 1)), slice(max(0, cx - half), min(nx, cx + half + 1)))
    D, M1, M2 = (np.asarray(a, float)[sl] for a in (data, model1, model2))
    v = np.percentile(np.sqrt(np.clip(D, 0, None)), 99.5)
    fig, axs = plt.subplots(2, 3, figsize=(10, 6.6))
    for ax, im, t in zip(axs[0], (D, M1, M2), labels):
        ax.imshow(np.sqrt(np.clip(im, 0, None)), cmap="inferno", vmin=0, vmax=v)
        ax.set_title(t + " (sqrt)", fontsize=9)
    axs[1, 0].axis("off")
    for ax, M, t in zip(axs[1, 1:], (M1, M2), labels[1:]):
        r = np.where(M > 0, (D - M) / np.sqrt(np.maximum(M, 1)), np.nan)
        im = ax.imshow(r, cmap="RdBu_r", vmin=-4, vmax=4)
        ax.set_title(f"(exp. - {t}) / sqrt", fontsize=9)
    fig.colorbar(im, ax=axs[1, 1:], shrink=0.8)
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=9)
    return png(fig)


def dislocation_map(diffuse, residual, mask, counts):
    """Diffuse ratio, the same minus the profile along the layers, and the dislocation candidates."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    im = axs[0].imshow(diffuse, cmap="magma", vmin=np.percentile(diffuse, 1), vmax=np.percentile(diffuse, 99.5))
    fig.colorbar(im, ax=axs[0], shrink=0.8)
    axs[0].set_title("diffuse ratio (gaps / discs)", fontsize=9)
    v = np.nanpercentile(np.abs(residual), 98)
    im = axs[1].imshow(residual, cmap="RdBu_r", vmin=-v, vmax=v)
    fig.colorbar(im, ax=axs[1], shrink=0.8)
    axs[1].set_title("minus the profile along the layers", fontsize=9)
    axs[2].imshow(counts, cmap="gray")
    if mask is not None and mask.any():
        axs[2].contour(mask, [0.5], colors="r", linewidths=0.8)
    axs[2].set_title(f"dislocation candidates ({100 * np.mean(mask):.1f} %)", fontsize=9)
    for a in axs:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    return png(fig)


def ramp_landscape(ramp):
    """Mean relative excess cost of linear thickness ramps (thickness nearest the surface vs slope): the competing
    ramp families, and the chosen one."""
    L = ramp.info["landscape"]
    t0, b = ramp.info["landscape_t0"], ramp.info["landscape_slope"]
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    im = ax.imshow(L, origin="lower", aspect="auto", extent=(b[0], b[-1], t0[0], t0[-1]), cmap="viridis_r",
                   vmax=np.nanpercentile(L, 60))
    fig.colorbar(im, ax=ax, label="mean relative excess cost")
    ax.plot([ramp.b], [ramp.info["t_surface"]], "r+", ms=14, mew=2)
    ax.set_xlabel("slope (nm thickness per nm from the surface)", fontsize=8)
    ax.set_ylabel("thickness nearest the surface (nm)", fontsize=8)
    ax.set_title(f"thickness ramp: {ramp.info['t_surface']:.0f} -> {ramp.info['t_far']:.0f} nm "
                 f"(min. increase {100 * ramp.info['min_increase']:.0f} %)", fontsize=9)
    fig.tight_layout()
    return png(fig)
