"""Build fit4dstem_results.ipynb (results viewer of the coarse-to-fine GPU reconstruction + abTEM PRISM cell)."""
import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# fit4dstem — results of the GPU reconstruction

Viewer for the `epochs/` folder written by the coarse-to-fine reconstruction (`fit4dstem.hpcjob`): one sub-folder
`eNN_<label>/` per epoch with maps (`*.npy`), `summary.json` and `model.npz`.

1. **Select the epochs folder** (cell 2) — the dropdowns below are filled from it.
2. **Convergence**: χ² vs. epoch (linear and logarithmic).
3. **Ti displacement**: quiver plot (layer or mean over layers, lateral smoothing, epoch), and on top of the thickness map.
4. **Strain**: ε<sub>xx</sub>, ε<sub>yy</sub>, shear ε<sub>xy</sub>, rotation ω.
5. **Thickness**, **tilt** (x, y, quiver) and tilt on top of the thickness map.
6. **Experimental vs. matched CBED patterns** at selectable positions.
7. **abTEM PRISM simulation** of a sub-region of the 3D model (STEM image, annular detector, `.nxs` output, CPU or GPU).

Coordinates: maps are drawn in the scan frame (nm, scan *y* downwards). Crystal axes: *x* = [010] along the layers,
*y* = [001] growth direction, beam along [100]. Vectors (Ti displacement *u*, *w*; tilt) are given in the crystal frame
and drawn rotated into the scan frame. SrTiO₃ layers are shaded.

Requirements: `numpy scipy matplotlib ipywidgets h5py`; for section 6 also `abtem ase` (and `cupy` for the GPU).
""")

code(r"""
# 1  imports and helpers -----------------------------------------------------------------------------------------
%matplotlib inline
import glob, json, math, os, re, time, inspect
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Polygon
import ipywidgets as W
from IPython.display import display, clear_output
from scipy import ndimage, fft as sfft

plt.rcParams.update({"figure.dpi": 100, "image.origin": "upper"})


class Epoch:
    # One epoch folder: maps (lazy), summary, meta of the model
    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path.rstrip("/\\"))
        m = re.match(r"e(\d+)_(.*)", self.name)
        self.number = int(m.group(1)) if m else 0
        self.label = m.group(2) if m else self.name
        with open(os.path.join(path, "summary.json")) as f:
            self.summary = json.load(f)
        self._c = {}

    def has(self, name):
        return os.path.exists(os.path.join(self.path, name + ".npy"))

    def map(self, name):
        if name not in self._c:
            self._c[name] = np.load(os.path.join(self.path, name + ".npy"))
        return self._c[name]

    @property
    def complete(self):            # maps needed for the plots
        return all(self.has(n) for n in ("thickness_nm", "u_mean_pm", "w_mean_pm", "tilt_x_mrad", "tilt_y_mrad",
                                          "column_positions_scan_px", "SrTiO3_fraction"))

    @property
    def n_layers(self):
        return len(glob.glob(os.path.join(self.path, "u_layer*_pm.npy")))

    def meta(self):
        p = os.path.join(self.path, "model.npz")
        if not os.path.exists(p):
            return None
        with np.load(p, allow_pickle=True) as d:
            m = d["meta"]
        m = m.item() if m.shape == () else m
        return json.loads(m) if isinstance(m, (str, bytes)) else dict(m)


class Results:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        paths = sorted(p for p in glob.glob(os.path.join(self.folder, "e*_*"))
                       if os.path.exists(os.path.join(p, "summary.json")))
        if not paths:
            raise FileNotFoundError(f"no epoch folders (eNN_label/summary.json) in {self.folder}")
        self.epochs = sorted((Epoch(p) for p in paths), key=lambda e: e.number)
        self.meta = next((e.meta() for e in reversed(self.epochs) if e.meta()), None) or {}
        self.step_nm = float(self.meta.get("step_nm", 0.2996))
        self.a_nm = float(self.meta.get("a_nm", 0.399))
        roi = (self.meta.get("info") or {}).get("roi")
        sy, sx = self.meta.get("scan_shape", (267, 267))
        self.roi = tuple(roi) if roi else (0, sy, 0, sx)
        self.n_patterns = (self.roi[1] - self.roi[0]) * (self.roi[3] - self.roi[2])

    def complete(self):
        # epochs with maps, latest first
        return [e for e in reversed(self.epochs) if e.complete]

    def by_name(self, name):
        return next(e for e in self.epochs if e.name == name)


def chi2_per_pattern(R, e):
    # chi2 per detector pixel and pattern, the same normalization for all epochs: a coarse epoch fits segment
    # averages (the patterns of a segment summed), so its chi2 is divided by the number of patterns per segment
    s = e.summary
    if s.get("chi2_per_pattern") is not None:
        return float(s["chi2_per_pattern"])
    if s.get("kind") == "finest" or "_columns" in e.name:
        return float(s["chi2_total"])
    return float(s["chi2_total"]) * float(s["segments"]) / R.n_patterns


# ---- geometry of the column grid -----------------------------------------------------------------------------
def grid_nm(R, e):
    # (X, Y) scan coordinates (nm) of every unit-cell column, and the crystal axes ex, ey in the scan frame
    P = e.map("column_positions_scan_px").astype(float) * R.step_nm     # (J, I, 2) = (y, x)
    Y, X = P[..., 0], P[..., 1]
    ex = np.array([np.nanmedian(np.diff(X, axis=1)), np.nanmedian(np.diff(Y, axis=1))])
    ey = np.array([np.nanmedian(np.diff(X, axis=0)), np.nanmedian(np.diff(Y, axis=0))])
    return X, Y, ex / np.linalg.norm(ex), ey / np.linalg.norm(ey)


def smooth(m, sigma_nm, a_nm):
    # NaN-aware Gaussian smoothing on the column grid (sigma in nm; 0 = none)
    m = np.asarray(m, float)
    if not sigma_nm or sigma_nm <= 0:
        return m
    s = sigma_nm / a_nm
    ok = np.isfinite(m)
    num = ndimage.gaussian_filter(np.where(ok, m, 0.0), s, mode="nearest")
    den = ndimage.gaussian_filter(ok.astype(float), s, mode="nearest")
    out = num / np.maximum(den, 1e-9)
    out[den < 1e-3] = np.nan
    return out


def to_scan(vx, vy, ex, ey):
    # crystal-frame vector components -> scan frame
    return vx * ex[0] + vy * ey[0], vx * ex[1] + vy * ey[1]


def nice(v):
    # a round number close to v
    if not np.isfinite(v) or v <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(v))
    return min((1, 2, 5, 10), key=lambda k: abs(k * p - v)) * p


def shade_sto(ax, X, Y, f, label=True, color="#2fb5c8", edge="#1b7f8c", alpha=0.28):
    # transparent shading of the SrTiO3 layers (Sr fraction > 0.5)
    ax.contourf(X, Y, np.nan_to_num(f), levels=[0.5, 1.5], colors=[color], alpha=alpha, zorder=3)
    ax.contour(X, Y, np.nan_to_num(f), levels=[0.5], colors=[edge], linewidths=0.6, alpha=0.8, zorder=3)
    if label:
        return Patch(facecolor=color, alpha=alpha + 0.1, edgecolor=edge, label="SrTiO₃")


def shade_sto_on_colour(ax, X, Y, f, label=True):
    # variant for colour maps (thickness): white veil with dashed white edges
    ax.contourf(X, Y, np.nan_to_num(f), levels=[0.5, 1.5], colors=["white"], alpha=0.33, zorder=3)
    ax.contour(X, Y, np.nan_to_num(f), levels=[0.5], colors=["white"], linewidths=0.7, linestyles="--",
               alpha=0.9, zorder=3)
    if label:
        return Patch(facecolor="white", alpha=0.5, edgecolor="0.3", ls="--", label="SrTiO₃")


def frame(ax, X, Y, title=""):
    ax.set_xlim(np.nanmin(X) - 0.5, np.nanmax(X) + 0.5)
    ax.set_ylim(np.nanmax(Y) + 0.5, np.nanmin(Y) - 0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    if title:
        ax.set_title(title, fontsize=10)


def quiver(ax, X, Y, vx, vy, ex, ey, stride, unit, color=None, outline=False, key_label=None, a_nm=0.4):
    # arrows every `stride` columns; length scaled so that a typical arrow spans ~0.8 arrow spacings
    sl = (slice(stride // 2, None, stride), slice(stride // 2, None, stride))
    x, y = X[sl], Y[sl]
    dx, dy = to_scan(vx[sl], vy[sl], ex, ey)
    mag = np.hypot(vx[sl], vy[sl])
    ok = np.isfinite(dx) & np.isfinite(dy)
    ref = np.nanpercentile(mag[ok], 90) if ok.any() else 1.0
    ref = ref if ref > 0 else 1.0
    spacing_nm = stride * a_nm
    scale = ref / (0.8 * spacing_nm)                       # data units per nm of arrow
    kw = dict(angles="xy", scale_units="xy", scale=scale, width=0.0028, headwidth=3.2, headlength=3.5,
              headaxislength=3.0, minshaft=1.2, minlength=0.6, zorder=5)
    if outline:
        kw.update(color=color or "w", edgecolor="k", linewidth=0.35)
        q = ax.quiver(x[ok], y[ok], dx[ok], dy[ok], **kw)
    elif color is None:
        q = ax.quiver(x[ok], y[ok], dx[ok], dy[ok], mag[ok], cmap="plasma", **kw)
    else:
        q = ax.quiver(x[ok], y[ok], dx[ok], dy[ok], color=color, **kw)
    k = nice(ref)
    ax.quiverkey(q, 0.80, -0.085, k, key_label or f"arrow: {k:g} {unit}", labelpos="E", coordinates="axes",
                 fontproperties={"size": 8})
    return q


def auto_stride(shape, sigma_nm, a_nm, target=42):
    return int(max(1, round(sigma_nm / a_nm), math.ceil(max(shape) / target)))


R = None
print("helpers loaded")
""")

md("## 2 Select the epochs folder")

code(r"""
# 2  epochs folder --------------------------------------------------------------------------------------------------
def _guess():
    for c in ("epochs", os.path.join("..", "epochs"), os.path.join("fit4dstem_image21_job", "epochs")):
        if glob.glob(os.path.join(c, "e*_*", "summary.json")):
            return os.path.abspath(c)
    return os.path.abspath(".")

w_folder = W.Text(value=_guess(), description="epochs folder", layout=W.Layout(width="760px"),
                  style={"description_width": "110px"})
w_load = W.Button(description="load", icon="folder-open", button_style="primary")
w_info = W.HTML()
try:                                            # optional graphical folder chooser
    from ipyfilechooser import FileChooser
    w_chooser = FileChooser(w_folder.value, show_only_dirs=True, title="or choose the epochs folder:")
    w_chooser.register_callback(lambda c: (setattr(w_folder, "value", c.selected_path), _load()))
except Exception:
    w_chooser = W.HTML("<small>(pip install ipyfilechooser for a graphical folder chooser)</small>")

_listeners = []                                 # refresh functions of the sections below


def _load(*_):
    global R
    try:
        R = Results(w_folder.value.strip())
    except Exception as ex:
        w_info.value = f"<span style='color:#b00020'>{ex}</span>"
        return
    comp = R.complete()
    w_info.value = (f"{len(R.epochs)} epochs ({R.epochs[0].name} … {R.epochs[-1].name}); maps available for "
                    f"{len(comp)}: {', '.join(e.name for e in comp[:6])}{' …' if len(comp) > 6 else ''}. "
                    f"Scan step {R.step_nm:.4f} nm, unit cell {R.a_nm:.3f} nm, {R.n_patterns} patterns.")
    for f in _listeners:
        f()

w_load.on_click(_load)
display(W.VBox([W.HBox([w_folder, w_load]), w_chooser, w_info]))
_load()
""")

md(r"""
## 3 Convergence

χ² per detector pixel **and pattern**: coarse epochs fit averaged patterns of segments (a sum of *n* patterns), so
their χ² is divided by *n*; the finest epochs fit one (interpolated) pattern per column. The two kinds therefore fit
different data — a step between the last coarse and the first finest epoch is expected. The right panel shows the
rms change of the parameters in each epoch.
""")

code(r"""
# 3  convergence ------------------------------------------------------------------------------------------------------
out_conv = W.Output()
w_conv_raw = W.Checkbox(value=False, description="also the χ² as reported (not normalized)", indent=False)


def plot_convergence(*_):
    with out_conv:
        clear_output(wait=True)
        if R is None:
            print("load an epochs folder first"); return
        ep = np.array([e.number for e in R.epochs])
        c = np.array([chi2_per_pattern(R, e) for e in R.epochs])
        fin = np.array([e.summary.get("kind") == "finest" or "_columns" in e.name for e in R.epochs])
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
        for a, log in zip(ax[:2], (False, True)):
            a.plot(ep[~fin], c[~fin], "o-", c="C0", label="coarse epochs (segment averages)")
            a.plot(ep[fin], c[fin], "s-", c="C3", label="finest epochs (one pattern per column)")
            if w_conv_raw.value:
                a.plot(ep, [e.summary["chi2_total"] for e in R.epochs], "x:", c="0.5", label="as reported")
            if log:
                a.set_yscale("log")
            if fin.any():
                a.axvspan(ep[fin].min() - 0.5, ep[fin].max() + 0.5, color="C3", alpha=0.06)
            a.set_xlabel("epoch (iteration)")
            a.set_ylabel("χ² per pixel and pattern")
            a.set_title(("logarithmic" if log else "linear") + " scale", fontsize=10)
            a.set_xticks(ep)
            a.grid(alpha=0.3, which="both")
        ax[0].legend(fontsize=8)
        for i, e in enumerate(R.epochs):
            ax[0].annotate(e.label, (ep[i], c[i]), fontsize=6, rotation=55, xytext=(2, 4),
                           textcoords="offset points")
        keys = [("uw_pm", "Ti displacement (pm)", 1), ("tilt_mrad", "tilt (mrad) ×10", 10),
                ("thickness_nm", "thickness (nm) ×10", 10), ("strain_percent", "strain (%) ×10", 10)]
        for k, lab, f in keys:
            ax[2].plot(ep, [e.summary.get("change", {}).get(k, np.nan) * f for e in R.epochs], "o-", ms=3,
                       label=lab)
        ax[2].set_xlabel("epoch (iteration)")
        ax[2].set_ylabel("rms change in the epoch")
        ax[2].set_xticks(ep)
        ax[2].legend(fontsize=8)
        ax[2].grid(alpha=0.3)
        ax[2].set_title("parameter changes", fontsize=10)
        plt.tight_layout()
        plt.show()
        last = R.epochs[-1]
        print(f"latest: {last.name}: χ² per pattern {c[-1]:.3f}" +
              (f" ({100 * (c[-1] / c[-2] - 1):+.2f} % vs. the previous epoch)" if len(c) > 1 else ""))

w_conv_raw.observe(plot_convergence, names="value")
_listeners.append(plot_convergence)
display(W.VBox([w_conv_raw, out_conv]))
plot_convergence()
""")

md(r"""
## 4 Ti displacement

Shared controls (they act on the two plots below): **epoch** (latest first), **layer** (depth layer from the entrance
surface, or the mean of all layers), **smoothing** σ (nm, Gaussian, 0 = none: balance noise against resolution) and the
arrow spacing (0 = automatic, ≥ σ).
""")

code(r"""
# 4  controls shared by sections 4-7 ---------------------------------------------------------------------------------
w_epoch = W.Dropdown(description="epoch", layout=W.Layout(width="300px"))
w_layer = W.Dropdown(description="layer", layout=W.Layout(width="260px"))
w_sigma = W.BoundedFloatText(value=1.0, min=0, max=20, step=0.2, description="smoothing σ (nm)",
                             style={"description_width": "120px"}, layout=W.Layout(width="230px"))
w_stride = W.BoundedIntText(value=0, min=0, max=50, description="arrow every (cells)",
                            style={"description_width": "130px"}, layout=W.Layout(width="220px"))


def _fill_controls():
    if R is None:
        return
    comp = R.complete()
    old = w_epoch.value
    w_epoch.options = [(f"{e.name}" + ("  (latest)" if i == 0 else ""), e.name) for i, e in enumerate(comp)]
    w_epoch.value = old if old in [e.name for e in comp] else (comp[0].name if comp else None)
    _fill_layers()


def _fill_layers(*_):
    if R is None or not w_epoch.value:
        return
    n = R.by_name(w_epoch.value).n_layers
    old = w_layer.value
    opts = [("mean of all layers", 0)] + [(f"layer {k}" + (" (entrance)" if k == 1 else " (exit)" if k == n else ""), k)
                                          for k in range(1, n + 1)]
    w_layer.options = opts
    w_layer.value = old if old in [v for _, v in opts] else 0

w_epoch.observe(_fill_layers, names="value")
_listeners.insert(0, _fill_controls)
_fill_controls()
controls = W.HBox([w_epoch, w_layer, w_sigma, w_stride])


def current():
    # (epoch, X, Y, ex, ey, sigma, stride, STO fraction)
    e = R.by_name(w_epoch.value)
    X, Y, ex, ey = grid_nm(R, e)
    s = float(w_sigma.value or 0)
    st = int(w_stride.value) or auto_stride(X.shape, s, R.a_nm)
    return e, X, Y, ex, ey, s, st, e.map("SrTiO3_fraction")


def ti_uw(e, layer, s):
    if layer == 0:
        u, w = e.map("u_mean_pm"), e.map("w_mean_pm")
    else:
        u, w = e.map(f"u_layer{layer}_pm"), e.map(f"w_layer{layer}_pm")
    return smooth(u, s, R.a_nm), smooth(w, s, R.a_nm)


def live(out, fn):
    # redraw `out` with fn() whenever a shared control changes
    def redraw(*_):
        with out:
            clear_output(wait=True)
            if R is None or not w_epoch.value:
                print("load an epochs folder with maps first"); return
            fn()
    for w in (w_epoch, w_layer, w_sigma, w_stride):
        w.observe(redraw, names="value")
    _listeners.append(redraw)
    redraw()
    return redraw
""")

code(r"""
# 4a quiver plot of the Ti displacement -----------------------------------------------------------------------------
out_ti = W.Output()


def plot_ti():
    e, X, Y, ex, ey, s, st, f = current()
    L = w_layer.value
    u, w = ti_uw(e, L, s)
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw=dict(width_ratios=[1, 1]))
    mag = np.hypot(u, w)
    im = ax[0].pcolormesh(X, Y, mag, shading="nearest", cmap="Greys", vmin=0, vmax=np.nanpercentile(mag, 99))
    plt.colorbar(im, ax=ax[0], fraction=0.046, pad=0.02, label="|d| (pm)")
    h = shade_sto(ax[0], X, Y, f)
    quiver(ax[0], X, Y, u, w, ex, ey, st, "pm", color="crimson", a_nm=R.a_nm)
    lay = "mean of all layers" if L == 0 else f"layer {L}"
    frame(ax[0], X, Y, f"Ti displacement, {lay} — {e.name}\nσ = {s:g} nm, arrows every {st} cells")
    ax[0].legend(handles=[h], loc="lower right", fontsize=8)
    # displacement direction as colour (hue) and magnitude (value)
    ang = (np.degrees(np.arctan2(*to_scan(u, w, ex, ey)[::-1])) + 360) % 360
    import matplotlib.colors as mc
    hsv = np.stack([ang / 360, np.ones_like(ang), np.clip(mag / np.nanpercentile(mag, 98), 0, 1)], -1)
    rgb = mc.hsv_to_rgb(np.nan_to_num(hsv))
    ax[1].imshow(rgb, extent=(np.nanmin(X), np.nanmax(X), np.nanmax(Y), np.nanmin(Y)), interpolation="nearest")
    shade_sto(ax[1], X, Y, f, label=False)
    frame(ax[1], X, Y, "direction (hue) and magnitude (brightness)")
    wheel = ax[1].inset_axes([0.83, 0.02, 0.15, 0.15], projection="polar")
    th, rr = np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(0, 1, 20))
    wheel.pcolormesh(th, rr, th, cmap="hsv", shading="auto")
    wheel.set_theta_direction(-1)                # scan y points down
    wheel.set_xticks([]); wheel.set_yticks([])
    plt.tight_layout()
    plt.show()
    sto = f > 0.5
    print(f"mean (u, w): BaTiO3 ({np.nanmean(u[~sto]):+.1f}, {np.nanmean(w[~sto]):+.1f}) pm, "
          f"SrTiO3 ({np.nanmean(u[sto]):+.1f}, {np.nanmean(w[sto]):+.1f}) pm; "
          f"rms {np.sqrt(np.nanmean(u ** 2 + w ** 2)):.1f} pm")

display(controls, out_ti)
live(out_ti, plot_ti)
""")

code(r"""
# 4b thickness (colour) + Ti displacement (arrows) + SrTiO3 layers ------------------------------------------------
out_tti = W.Output()


def plot_thickness_ti():
    e, X, Y, ex, ey, s, st, f = current()
    L = w_layer.value
    u, w = ti_uw(e, L, s)
    t = e.map("thickness_nm")
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.pcolormesh(X, Y, t, shading="nearest", cmap="viridis")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="thickness (nm)")
    h = shade_sto_on_colour(ax, X, Y, f)
    quiver(ax, X, Y, u, w, ex, ey, st, "pm", color="w", outline=True, a_nm=R.a_nm)
    lay = "mean of all layers" if L == 0 else f"layer {L}"
    frame(ax, X, Y, f"thickness and Ti displacement ({lay}, σ = {s:g} nm) — {e.name}")
    ax.legend(handles=[h], loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.show()

display(controls, out_tti)
live(out_tti, plot_thickness_ti)
""")

md(r"""
## 5 Strain

ε<sub>xx</sub> (along the layers), ε<sub>yy</sub> (growth direction) and the shear ε<sub>xy</sub> are refined
parameters (relative to the BaTiO₃ reference cell). The fit uses a symmetric strain tensor, so the local **rotation**
ω = ½(∂u<sub>y</sub>/∂x − ∂u<sub>x</sub>/∂y) is not refined directly; it follows from the strain field through the
compatibility relations ∂ω/∂x = ∂ε<sub>xy</sub>/∂x − ∂ε<sub>xx</sub>/∂y, ∂ω/∂y = ∂ε<sub>yy</sub>/∂x − ∂ε<sub>xy</sub>/∂y,
integrated by a least-squares (Poisson) solver. ω is defined up to a constant (mean set to 0) and amplifies noise —
use some smoothing. A gradient of ε<sub>xx</sub> across the layers integrates into a large-scale rotation (bending);
since such a gradient can also be a fit artefact correlated with the thickness, the plane (uniform bending) is removed
by default, leaving the local rotation.
""")

code(r"""
# 5  strain maps -----------------------------------------------------------------------------------------------------
out_strain = W.Output()
w_detrend = W.Checkbox(value=True, description="rotation: remove the plane (overall bending)", indent=False,
                       layout=W.Layout(width="340px"))


def rotation_from_strain(exx, eyy, exy):
    # rotation (rad) on the column grid (spacing 1 cell; strains dimensionless), Neumann boundaries, mean 0
    def fill(a):
        a = np.array(a, float)
        bad = ~np.isfinite(a)
        if bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            a = a[tuple(idx)]
        return a
    exx, eyy, exy = fill(exx), fill(eyy), fill(exy)
    dexy_dy, dexy_dx = np.gradient(exy)
    dexx_dy, _ = np.gradient(exx)
    _, deyy_dx = np.gradient(eyy)
    gx = dexy_dx - dexx_dy                         # d omega / dx   (x = column index i, axis 1)
    gy = deyy_dx - dexy_dy                         # d omega / dy   (y = line index j, axis 0)
    div = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
    ny, nx = div.shape
    D = sfft.dctn(div, type=2, norm="ortho")
    ky = 2 * (np.cos(np.pi * np.arange(ny) / ny) - 1)
    kx = 2 * (np.cos(np.pi * np.arange(nx) / nx) - 1)
    den = ky[:, None] + kx[None, :]
    den[0, 0] = 1.0
    O = D / den
    O[0, 0] = 0.0
    return sfft.idctn(O, type=2, norm="ortho")


def plot_strain():
    e, X, Y, ex, ey, s, st, f = current()
    if not all(e.has(n) for n in ("strain_xx_percent", "strain_yy_percent", "strain_xy_percent")):
        print(f"{e.name} has no strain maps"); return
    exx = smooth(e.map("strain_xx_percent"), s, R.a_nm)
    eyy = smooth(e.map("strain_yy_percent"), s, R.a_nm)
    exy = smooth(e.map("strain_xy_percent"), s, R.a_nm)
    om = np.degrees(rotation_from_strain(exx / 100, eyy / 100, exy / 100))
    om[~np.isfinite(exx)] = np.nan
    if w_detrend.value:                              # remove a plane a + b x + c y (uniform bending / rotation)
        ok = np.isfinite(om)
        A = np.c_[np.ones(ok.sum()), X[ok], Y[ok]]
        coef = np.linalg.lstsq(A, om[ok], rcond=None)[0]
        om = om - (coef[0] + coef[1] * X + coef[2] * Y)
        print(f"rotation: removed plane with gradients {coef[1]:+.3f} °/nm (x), {coef[2]:+.3f} °/nm (y)")
    fig, ax = plt.subplots(2, 2, figsize=(14, 12.5))
    for a, m, t, u in zip(ax.flat, (exx, eyy, exy, om),
                          ("ε_xx, along the layers", "ε_yy, growth direction", "shear ε_xy",
                           "rotation ω (from the strain field)"), ("%", "%", "%", "°")):
        r = np.nanpercentile(np.abs(m - (0 if u == "%" else np.nanmedian(m))), 99)
        c0 = 0 if u == "%" else np.nanmedian(m)
        im = a.pcolormesh(X, Y, m, shading="nearest", cmap="RdBu_r", vmin=c0 - r, vmax=c0 + r)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02, label=f"{t.split(',')[0]} ({u})")
        a.contour(X, Y, np.nan_to_num(f), levels=[0.5], colors=["k"], linewidths=0.5, alpha=0.5)
        frame(a, X, Y, t)
    fig.suptitle(f"strain — {e.name}, σ = {s:g} nm (black lines: SrTiO₃ layer boundaries)", fontsize=11)
    plt.tight_layout()
    plt.show()
    sto = f > 0.5
    for n, m in (("ε_xx", exx), ("ε_yy", eyy), ("ε_xy", exy)):
        print(f"{n}: BaTiO3 {np.nanmean(m[~sto]):+.2f} ± {np.nanstd(m[~sto]):.2f} %, "
              f"SrTiO3 {np.nanmean(m[sto]):+.2f} ± {np.nanstd(m[sto]):.2f} %")

display(W.VBox([controls, w_detrend]), out_strain)
_redraw_strain = live(out_strain, plot_strain)
w_detrend.observe(_redraw_strain, names="value")
""")

md("## 6 Thickness")

code(r"""
# 6  thickness --------------------------------------------------------------------------------------------------------
out_t = W.Output()


def plot_thickness():
    e, X, Y, ex, ey, s, st, f = current()
    t = smooth(e.map("thickness_nm"), s, R.a_nm)
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.pcolormesh(X, Y, t, shading="nearest", cmap="viridis")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="thickness (nm)")
    cs = ax.contour(X, Y, t, levels=np.arange(np.floor(np.nanmin(t) / 5) * 5, np.nanmax(t) + 5, 5),
                    colors="w", linewidths=0.6, alpha=0.7)
    ax.clabel(cs, fmt="%g", fontsize=7)
    frame(ax, X, Y, f"thickness — {e.name}, σ = {s:g} nm  (contours every 5 nm)")
    plt.tight_layout()
    plt.show()
    print(f"thickness {np.nanmin(t):.1f} … {np.nanmax(t):.1f} nm, mean {np.nanmean(t):.1f} nm")

display(controls, out_t)
live(out_t, plot_thickness)
""")

md(r"""
## 7 Tilt

Local mistilt between the beam and the [100] zone axis (crystal frame: *x* along the layers, *y* growth direction).
""")

code(r"""
# 7a tilt x, tilt y and the tilt vectors ------------------------------------------------------------------------------
out_tilt = W.Output()


def plot_tilt():
    e, X, Y, ex, ey, s, st, f = current()
    tx = smooth(e.map("tilt_x_mrad"), s, R.a_nm)
    ty = smooth(e.map("tilt_y_mrad"), s, R.a_nm)
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))
    for a, m, t in zip(ax[:2], (tx, ty), ("tilt x (mrad)", "tilt y (mrad)")):
        r = np.nanpercentile(np.abs(m), 99)
        im = a.pcolormesh(X, Y, m, shading="nearest", cmap="RdBu_r", vmin=-r, vmax=r)
        plt.colorbar(im, ax=a, fraction=0.046, pad=0.02, label=t)
        a.contour(X, Y, np.nan_to_num(f), levels=[0.5], colors=["k"], linewidths=0.5, alpha=0.5)
        frame(a, X, Y, t)
    mag = np.hypot(tx, ty)
    im = ax[2].pcolormesh(X, Y, mag, shading="nearest", cmap="Greys", vmin=0, vmax=np.nanpercentile(mag, 99))
    plt.colorbar(im, ax=ax[2], fraction=0.046, pad=0.02, label="|tilt| (mrad)")
    shade_sto(ax[2], X, Y, f, label=False)
    quiver(ax[2], X, Y, tx, ty, ex, ey, st, "mrad", color="crimson", a_nm=R.a_nm)
    frame(ax[2], X, Y, f"tilt vectors (arrows every {st} cells)")
    fig.suptitle(f"tilt — {e.name}, σ = {s:g} nm", fontsize=11)
    plt.tight_layout()
    plt.show()

display(controls, out_tilt)
live(out_tilt, plot_tilt)
""")

code(r"""
# 7b thickness (colour) + tilt (arrows) + SrTiO3 layers --------------------------------------------------------------
out_ttilt = W.Output()


def plot_thickness_tilt(ax=None, rect=None, show=True):
    e, X, Y, ex, ey, s, st, f = current()
    tx = smooth(e.map("tilt_x_mrad"), s, R.a_nm)
    ty = smooth(e.map("tilt_y_mrad"), s, R.a_nm)
    t = e.map("thickness_nm")
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.pcolormesh(X, Y, t, shading="nearest", cmap="viridis")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="thickness (nm)")
    h = shade_sto_on_colour(ax, X, Y, f)
    quiver(ax, X, Y, tx, ty, ex, ey, st, "mrad", color="w", outline=True, a_nm=R.a_nm)
    frame(ax, X, Y, f"thickness and tilt (σ = {s:g} nm) — {e.name}")
    handles = [h]
    if rect is not None:
        ax.add_patch(Polygon(rect, closed=True, fill=False, ec="#ff3b30", lw=2.0, zorder=8))
        handles.append(Patch(fill=False, ec="#ff3b30", lw=2, label="simulated region"))
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    if own and show:
        plt.tight_layout()
        plt.show()

display(controls, out_ttilt)
live(out_ttilt, plot_thickness_tilt)
""")

md(r"""
## 8 Experimental vs. matched CBED patterns

The experimental pattern at a unit-cell column (bilinear interpolation of the 4 nearest probe positions, as in the
finest epochs) next to the pattern simulated from the refined 3D model of the chosen epoch (parametrized ptychography
forward model: 9 × 9 columns around it with their thickness, tilt, strain, Ti displacements per layer and Ba/Sr
occupation), and the normalized residual. Pick positions with the sliders (or the buttons for the worst / best fitted
columns) and *add*; *compare* simulates all listed positions (a few seconds per pattern on a CPU).

Needs the `fit4dstem` package and the job folder (the parent of the epochs folder: `config.json`, `calibration.pkl`,
`geometry_*.h5`) and the 4D-STEM data set (searched next to the job folder; otherwise enter its path).
""")

code(r"""
# 8  experimental vs matched CBED ---------------------------------------------------------------------------------
w_cx = W.FloatSlider(description="x (nm)", step=0.1, readout_format=".1f", style={"description_width": "60px"},
                     layout=W.Layout(width="520px"))
w_cy = W.FloatSlider(description="y (nm)", step=0.1, readout_format=".1f", style={"description_width": "60px"},
                     layout=W.Layout(width="520px"))
w_cmap = W.Dropdown(options=[("thickness", "thickness_nm"), ("reduced χ²", "reduced_chi2"),
                             ("Ti displacement u (mean)", "u_mean_pm"), ("Sr fraction", "SrTiO3_fraction")],
                    value="reduced_chi2", description="map", layout=W.Layout(width="300px"))
w_data = W.Text(description="4D-STEM data", placeholder="found automatically (or enter the path of the .nxs/.h5 file)",
                style={"description_width": "100px"}, layout=W.Layout(width="900px"))
w_cdisp = W.Dropdown(options=[("√ counts", "sqrt"), ("log counts", "log"), ("counts", "lin")], value="sqrt",
                     description="display", layout=W.Layout(width="220px"))
b_add = W.Button(description="add position", icon="plus")
b_worst = W.Button(description="worst fitted", icon="arrow-up", tooltip="add the column with the highest χ²")
b_best = W.Button(description="best fitted", icon="arrow-down", tooltip="add the column with the lowest χ²")
b_clear = W.Button(description="clear", icon="trash")
b_cmp = W.Button(description="compare", icon="play", button_style="success")
w_cinfo = W.HTML()
out_cmap = W.Output()
out_cbed = W.Output()
picks = []                                      # (j, i) on the map grid
_cbed = {"key": None, "ref": None}


def _job_dir():
    return os.path.dirname(R.folder)


def _find_dataset(cfg):
    name = os.path.basename(cfg["dataset"])
    jd = _job_dir()
    for c in (w_data.value.strip(), os.path.join(jd, cfg["dataset"]), os.path.join(jd, name),
              os.path.join(jd, "data", name), os.path.join(os.path.dirname(jd), name),
              os.path.join(os.path.dirname(jd), "nxs", name), os.path.join(os.path.dirname(jd), "data", name)):
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    hits = glob.glob(os.path.join(os.path.dirname(jd), "**", name), recursive=True)
    return hits[0] if hits else None


def _refiner(e):
    # fit4dstem refiner for the model of epoch e (cached; CPU unless CuPy is available)
    from fit4dstem import hpc, hpcjob as hj
    cfgp = os.path.join(_job_dir(), "config.json")
    if not os.path.exists(cfgp):
        raise FileNotFoundError(f"no config.json in {_job_dir()} (the job folder must contain the epochs folder)")
    cfg = hpc.load_config(cfgp)
    ds = _find_dataset(cfg)
    if ds is None:
        raise FileNotFoundError(f"data set {os.path.basename(cfg['dataset'])} not found: enter its path above")
    w_data.value = ds
    cfg["dataset"] = ds
    try:
        import cupy  # noqa: F401
        cfg["simulator"]["backend"] = cfg["simulator"].get("backend", "cpu")
    except Exception:
        cfg["simulator"]["backend"] = "cpu"
    key = (e.name, ds, cfg["simulator"]["backend"])
    if _cbed["key"] != key:
        sm, ref = hj._setup(cfg, os.path.join(e.path, "model.npz"))
        _cbed.update(key=key, ref=ref, sm=sm, hj=hj)
    return _cbed["ref"], _cbed["sm"], _cbed["hj"]


def _nearest(e, x, y):
    X, Y, *_ = grid_nm(R, e)
    d = (X - x) ** 2 + (Y - y) ** 2
    d[~np.isfinite(d)] = np.inf
    return np.unravel_index(np.argmin(d), d.shape)


def _draw_map(*_):
    if R is None or not w_epoch.value:
        return
    e = R.by_name(w_epoch.value)
    X, Y, *_ = grid_nm(R, e)
    if w_cx.max < np.nanmax(X) or w_cx.min > np.nanmin(X):
        w_cx.max, w_cy.max = float(np.nanmax(X)), float(np.nanmax(Y))
        w_cx.min, w_cy.min = float(np.nanmin(X)), float(np.nanmin(Y))
        w_cx.value, w_cy.value = float(np.nanmean(X)), float(np.nanmean(Y))
    with out_cmap:
        clear_output(wait=True)
        m = e.map(w_cmap.value) if e.has(w_cmap.value) else e.map("thickness_nm")
        fig, ax = plt.subplots(figsize=(7.5, 6.6))
        cm = "magma" if w_cmap.value == "reduced_chi2" else "PuOr" if w_cmap.value == "u_mean_pm" else "viridis"
        lim = np.nanpercentile(m, [1, 99])
        if cm == "PuOr":
            lim = (-np.nanpercentile(np.abs(m), 98), np.nanpercentile(np.abs(m), 98))
        im = ax.pcolormesh(X, Y, m, shading="nearest", cmap=cm, vmin=lim[0], vmax=lim[1])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=w_cmap.label)
        shade_sto_on_colour(ax, X, Y, e.map("SrTiO3_fraction"), label=False)
        j, i = _nearest(e, w_cx.value, w_cy.value)
        ax.plot(X[j, i], Y[j, i], "+", ms=16, mew=2, c="cyan", zorder=9)
        for k, (pj, pi) in enumerate(picks):
            ax.plot(X[pj, pi], Y[pj, pi], "o", ms=9, mfc="none", mec="w", mew=1.8, zorder=9)
            ax.annotate(str(k + 1), (X[pj, pi], Y[pj, pi]), color="w", fontsize=10, fontweight="bold",
                        xytext=(6, -6), textcoords="offset points", zorder=10)
        frame(ax, X, Y, f"{e.name}: + = cursor, ○ = selected positions")
        plt.tight_layout()
        plt.show()
    j, i = _nearest(e, w_cx.value, w_cy.value)
    w_cinfo.value = (f"cursor: column ({j}, {i}), {'SrTiO₃' if e.map('SrTiO3_fraction')[j, i] > 0.5 else 'BaTiO₃'}, "
                     f"thickness {e.map('thickness_nm')[j, i]:.1f} nm, reduced χ² {e.map('reduced_chi2')[j, i]:.2f}"
                     f" · selected: {', '.join(f'{k + 1}: {p}' for k, p in enumerate(picks)) or 'none'}")


def _add(*_):
    e = R.by_name(w_epoch.value)
    p = tuple(int(v) for v in _nearest(e, w_cx.value, w_cy.value))
    if p not in picks:
        picks.append(p)
    _draw_map()


def _add_extreme(worst):
    e = R.by_name(w_epoch.value)
    c = np.array(e.map("reduced_chi2"), float)
    c[~np.isfinite(c)] = -np.inf if worst else np.inf
    for p in picks:
        c[p] = -np.inf if worst else np.inf
    p = np.unravel_index(np.argmax(c) if worst else np.argmin(c), c.shape)
    picks.append(tuple(int(v) for v in p))
    _draw_map()


def _compare(*_):
    with out_cbed:
        clear_output(wait=True)
        if not picks:
            print("add positions first"); return
        e = R.by_name(w_epoch.value)
        try:
            ref, sm, hj = _refiner(e)
        except Exception as ex:
            print(f"cannot simulate: {ex}"); return
        from fit4dstem import fitting as fm
        P = e.map("column_positions_scan_px")
        rows = []
        for (pj, pi) in picks:
            Yp, Xp = (float(v) for v in P[pj, pi])
            jj_, ii_ = hj.column_of(sm, np.array([Yp]), np.array([Xp]))
            j, i = int(jj_[0]), int(ii_[0])
            t0 = time.time()
            red = ref.exp.reduced(Yp, Xp)
            sel = np.ones(len(red.y), bool)
            jb, ib = sm.block(j, i, ref.sim.n_sc)
            ncell = max(sm.n_layers, int(round(sm.t_nm[j, i] * 10 / ref.sim.Lz)))
            loss = ref.evaluate(j, i, red, sel, sm.tilt[j, i], sm.uw[np.ix_(jb, ib)], sm.strain[np.ix_(jb, ib)],
                                ncell, grad=False)[0]
            M = np.asarray(ref.last["M"], float)
            rows.append((pj, pi, j, i, Yp, Xp, red, M, float(loss) / len(red.y), time.time() - t0))
        sh = tuple(ref.exp.ds.det_shape)
        fig, ax = plt.subplots(len(rows), 4, figsize=(17, 4.1 * len(rows)), squeeze=False,
                               gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
        tr = {"sqrt": np.sqrt, "log": lambda v: np.log1p(np.maximum(v, 0)), "lin": lambda v: v}[w_cdisp.value]
        for r, (pj, pi, j, i, Yp, Xp, red, M, chi, dt) in enumerate(rows):
            pix = red.geo.pix
            yy, xx = np.unravel_index(pix, sh)
            y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1

            def img(v):
                z = np.full(int(np.prod(sh)), np.nan)
                z[pix] = v
                return z.reshape(sh)[y0:y1, x0:x1]
            Ei, Mi = img(red.y), img(M)
            vmax = np.nanpercentile(tr(Ei), 99.7)
            ax[r, 0].imshow(tr(Ei), cmap="inferno", vmin=0, vmax=vmax)
            ax[r, 1].imshow(tr(Mi), cmap="inferno", vmin=0, vmax=vmax)
            res = (Ei - Mi) / np.sqrt(np.maximum(Mi, 1))
            im = ax[r, 2].imshow(res, cmap="RdBu_r", vmin=-4, vmax=4)
            plt.colorbar(im, ax=ax[r, 2], fraction=0.046, pad=0.02, label="(exp − model)/√model")
            mat = "SrTiO₃" if e.map("SrTiO3_fraction")[pj, pi] > 0.5 else "BaTiO₃"
            ax[r, 0].set_ylabel(f"{r + 1}: column ({pj}, {pi}), {mat}\nscan ({Yp:.1f}, {Xp:.1f}) px", fontsize=9)
            ax[r, 0].set_title("experiment (interpolated)", fontsize=9)
            ax[r, 1].set_title(f"matched model ({e.name})", fontsize=9)
            ax[r, 2].set_title(f"residual — reduced χ² {chi:.2f}", fontsize=9)
            # line profile through the pattern centre (rows summed over a band)
            cy = int(round(red.c[0])) - y0
            band = slice(max(0, cy - 2), cy + 3)
            ax[r, 3].plot(np.nansum(Ei[band], 0), "k-", lw=1, label="experiment")
            ax[r, 3].plot(np.nansum(Mi[band], 0), "C3-", lw=1, label="model")
            ax[r, 3].set_title("horizontal profile through the centre (5 rows)", fontsize=9)
            ax[r, 3].legend(fontsize=8)
            uw = sm.uw[j, i]
            ax[r, 3].text(0.02, 0.97, f"t {sm.t_nm[j, i]:.1f} nm, tilt ({sm.tilt[j, i, 0]:.2f}, "
                          f"{sm.tilt[j, i, 1]:.2f}) mrad\nstrain εxx {100 * sm.strain[j, i, 0]:.2f}, εyy "
                          f"{100 * sm.strain[j, i, 1]:.2f}, εxy {100 * sm.strain[j, i, 2]:.2f} %\nTi u/w (pm) per layer: "
                          + "  ".join(f"{a:.0f}/{b:.0f}" for a, b in uw), transform=ax[r, 3].transAxes, va="top",
                          fontsize=7.5, bbox=dict(fc="w", alpha=0.8, lw=0))
            for a in ax[r, :3]:
                a.set_xticks([]); a.set_yticks([])
        plt.tight_layout()
        plt.show()
        print(" · ".join(f"{k + 1}: χ² {row[8]:.2f} ({row[9]:.1f} s)" for k, row in enumerate(rows)))


for w in (w_cx, w_cy, w_cmap):
    w.observe(_draw_map, names="value")
w_epoch.observe(_draw_map, names="value")
_listeners.append(_draw_map)
b_add.on_click(_add)
b_worst.on_click(lambda *_: _add_extreme(True))
b_best.on_click(lambda *_: _add_extreme(False))
b_clear.on_click(lambda *_: (picks.clear(), _draw_map()))
b_cmp.on_click(_compare)
display(W.VBox([controls, W.HBox([W.VBox([w_cmap, w_cx, w_cy, W.HBox([b_add, b_worst, b_best, b_clear]),
                                          W.HBox([w_cdisp, b_cmp])]), out_cmap]), w_cinfo, w_data, out_cbed]))
_draw_map()
""")

md(r"""
## 9 abTEM PRISM simulation of a sub-region

Builds the atomic model of the selected region from the refined 3D model of the chosen epoch (section 4 controls):
for every unit-cell column its thickness, the Ti displacement of each depth layer (with the O displacements of the
soft-mode pattern), the local strain, the Ba/Sr occupation (random, with the refined Sr fraction) and the local tilt
(atoms sheared by *z*·tilt) — the same parametrization the reconstruction fits. A margin of neighbouring columns
avoids wrap-around artefacts of the periodic PRISM box; only the inner region is scanned.

The STEM image is computed with PRISM (`abtem.SMatrix`), an annular detector, optional frozen phonons (TDS), on the
CPU or the GPU (CuPy). The result is written as NeXus (`.nxs`, HDF5: `NXentry/NXdata` with the image and axes in nm,
`NXinstrument` with the optics and the detector, `NXsample`, `NXprocess` with all parameters). *write script* exports
the structure and a standalone script, e.g. to run it on a GPU node with `sbatch`.
""")

code(r"""
# 9  abTEM PRISM -----------------------------------------------------------------------------------------------------
# perovskite ABO3 in the [100] zone: projection x = [010] (a), y = [001] (c), beam z = [100] (a); fractional
# positions (x, y, z) of A, Ti, O_x (face normal to the beam axis), O_y (normal to x), O_z (normal to y)
REF_CELL = (3.990, 4.030, 3.990)                 # BaTiO3 reference cell (Å), as in the fit
CELL_FRAC = np.array([[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
R_EQ, R_AP = -0.0105 / 0.0224, -0.0244 / 0.0224   # O displacements / Ti displacement (P4mm BaTiO3, Kwei 1993)
SIGMA_TDS = {"Ba": 0.072, "Sr": 0.080, "Ti": 0.071, "O": 0.087}   # rms thermal displacements (Å), ~room temperature


def layer_sizes(n, N):
    return [n // N + (1 if k < n % N else 0) for k in range(N)]


def cell_displacements(u_pm, w_pm):
    # (5, 2) lateral displacements (Å) of A, Ti, O_x, O_y, O_z for a Ti displacement (u, w) pm
    d = np.array([u_pm, w_pm]) / 100.0
    return np.array([[0, 0], d, R_EQ * d, R_EQ * d + (R_AP - R_EQ) * np.array([d[0], 0]),
                     R_EQ * d + (R_AP - R_EQ) * np.array([0, d[1]])])


def region_cells(e, x_nm, y_nm):
    # index box (j0, j1, i0, i1) of the columns whose centres lie in the scan-frame rectangle
    X, Y, *_ = grid_nm(R, e)
    inside = (X >= x_nm[0]) & (X <= x_nm[1]) & (Y >= y_nm[0]) & (Y <= y_nm[1])
    if not inside.any():
        return None
    jj, ii = np.where(inside)
    return int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1


def build_atoms(e, box, pad_cells=3, surface="entrance", tilt_sign=1.0, seed=1):
    # ase.Atoms of the columns box = (j0, j1, i0, i1) (+ pad_cells around), x along i, y along j, z along the beam.
    # Returns (atoms, inner extent (x0, x1, y0, y1) in Å, info)
    from ase import Atoms
    j0, j1, i0, i1 = box
    J, I = e.map("thickness_nm").shape
    ja, jb = max(0, j0 - pad_cells), min(J, j1 + pad_cells)
    ia, ib = max(0, i0 - pad_cells), min(I, i1 + pad_cells)
    Lx, Ly, Lz = REF_CELL
    t = e.map("thickness_nm")[ja:jb, ia:ib]
    tilt = np.stack([e.map("tilt_x_mrad"), e.map("tilt_y_mrad")], -1)[ja:jb, ia:ib] * 1e-3 * tilt_sign
    st = np.stack([e.map(n) for n in ("strain_xx_percent", "strain_yy_percent", "strain_xy_percent")],
                  -1)[ja:jb, ia:ib] / 100 if e.has("strain_xx_percent") else np.zeros(t.shape + (3,))
    N = max(1, e.n_layers)
    uw = np.stack([np.stack([e.map(f"u_layer{k}_pm"), e.map(f"w_layer{k}_pm")], -1) for k in range(1, N + 1)],
                  -2)[ja:jb, ia:ib] if N > 0 and e.has("u_layer1_pm") else np.zeros(t.shape + (1, 2))
    xsr = np.clip(np.nan_to_num(e.map("SrTiO3_fraction")[ja:jb, ia:ib]), 0, 1)
    t = np.nan_to_num(t, nan=np.nanmean(t))
    ncell = np.maximum(1, np.round(t * 10 / Lz).astype(int))
    nmax = int(ncell.max())
    rng = np.random.default_rng(seed)
    pos, sym = [], []
    for j in range(jb - ja):
        for i in range(ib - ia):
            n = ncell[j, i]
            sizes = layer_sizes(n, N)
            lay = np.repeat(np.arange(N), sizes)              # depth layer of every cell along the beam
            z0 = 0 if surface == "entrance" else (nmax - n)
            exx, eyy, exy = np.nan_to_num(st[j, i])
            E = np.array([[1 + exx, exy], [exy, 1 + eyy]])
            C = np.array([(i + 0.5) * Lx, (j + 0.5) * Ly])
            r = (CELL_FRAC[:, :2] - 0.5) * np.array([Lx, Ly])
            base = C + r @ E.T                                 # (5, 2)
            D = np.stack([cell_displacements(*np.nan_to_num(uw[j, i, L])) for L in range(N)])  # (N, 5, 2)
            k = np.arange(n)
            z = (z0 + k[:, None] + CELL_FRAC[None, :, 2]) * Lz                                   # (n, 5)
            xy = base[None] + D[lay]                                                            # (n, 5, 2)
            xy = xy + z[..., None] * np.nan_to_num(tilt[j, i])[None, None, :]                  # crystal tilt
            a_site = np.where(rng.random(n) < xsr[j, i], "Sr", "Ba")
            pos.append(np.concatenate([xy, z[..., None]], -1).reshape(-1, 3))
            sym += [s for kk in range(n) for s in (a_site[kk], "Ti", "O", "O", "O")]
    pos = np.concatenate(pos)
    cell = [(ib - ia) * Lx, (jb - ja) * Ly, (nmax + 1) * Lz]
    atoms = Atoms(sym, positions=pos, cell=cell, pbc=True)
    atoms.wrap()
    inner = ((i0 - ia) * Lx, (i1 - ia) * Lx, (j0 - ja) * Ly, (j1 - ja) * Ly)
    info = dict(box=box, padded=(ja, jb, ia, ib), n_layers=N, thickness_nm=(float(t.min()), float(t.max())),
                n_atoms=len(atoms), cells=int(ncell.sum()))
    return atoms, inner, info


def wavelength_A(E_eV):
    m, e, c, h = 9.10938e-31, 1.602177e-19, 2.99792458e8, 6.62607e-34
    return h / math.sqrt(2 * m * e * E_eV * (1 + e * E_eV / (2 * m * c * c))) * 1e10


_bench = {}


def device_speed(device, n):
    # seconds of one complex64 FFT of n x n, and complex MAC/s of a matrix product, on the device
    key = (device, n)
    if key in _bench:
        return _bench[key]
    if device == "gpu":
        import cupy as xp
    else:
        xp = np
    a = (xp.random.random((n, n)) + 1j * xp.random.random((n, n))).astype(xp.complex64)
    f = (lambda v: sfft.fft2(v, workers=-1)) if device == "cpu" else xp.fft.fft2
    f(a)
    sync = (lambda: xp.cuda.Stream.null.synchronize()) if device == "gpu" else (lambda: None)
    sync(); t0 = time.perf_counter()
    for _ in range(3):
        f(a)
    sync(); t_fft = (time.perf_counter() - t0) / 3
    m = 512 if device == "cpu" else 2048
    b = (xp.random.random((m, m)) + 1j * xp.random.random((m, m))).astype(xp.complex64)
    b @ b; sync(); t0 = time.perf_counter(); b @ b; sync()
    mac = m ** 3 / (time.perf_counter() - t0)
    _bench[key] = (t_fft, mac)
    return _bench[key]


def estimate(p, extent_A, depth_A, n_atoms, scan_extent_A):
    # time (s) and S-matrix memory (GB) of a PRISM run; a model calibrated against abTEM, typically within x2-3
    lam = wavelength_A(p["kV"] * 1e3)
    gx = int(math.ceil(extent_A[0] / p["sampling"])); gy = int(math.ceil(extent_A[1] / p["sampling"]))
    ns = int(math.ceil(depth_A / p["slice"]))
    k = p["alpha"] * 1e-3 / lam
    f = p["interp"]
    nbeams = max(1.0, 1.3 * math.pi * k * k * extent_A[0] * extent_A[1] / f ** 2)   # +30 %: beams on the grid
    nb_ = min(max(gx, gy), 2048)
    t_fft, mac = device_speed(p["device"], nb_)
    t_fft *= (gx * gy) / nb_ ** 2
    t_ms = nbeams * ns * 2.0 * t_fft                          # S-matrix multislice (calibrated with abTEM 1.0)
    t_pot = ns * 12 * t_fft + n_atoms * (4e-6 if p["device"] == "cpu" else 4e-7)
    npos = max(1, int(scan_extent_A[0] / p["step"]) * int(scan_extent_A[1] / p["step"]))
    win = (gx / f) * (gy / f) * (4 / 9)                       # interpolation window inside the antialias cut
    t_red = npos * nbeams * win / mac * 1.5
    ncfg = p["n_configs"] if p["tds"] else 1
    total = ncfg * (t_ms + t_pot + t_red) + 5
    mem = nbeams * gx * gy * (4 / 9) * 8 / 1e9
    return dict(seconds=total, mem_GB=mem, nbeams=int(nbeams), gpts=(gx, gy), slices=ns, positions=npos,
                max_angle_mrad=1e3 * lam / (2 * p["sampling"]) * 2 / 3)


def write_nxs(path, image, x_nm, y_nm, params, info):
    # NeXus/HDF5: /entry (NXentry) with NXdata (image, axes in nm), NXinstrument, NXsample, NXprocess
    import h5py
    with h5py.File(path, "w") as h:
        h.attrs.update(NX_class="NXroot", default="entry", creator="fit4dstem results notebook (abTEM PRISM)",
                       file_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        en = h.create_group("entry"); en.attrs.update(NX_class="NXentry", default="data")
        en["title"] = f"PRISM STEM image of {info.get('epoch', '')} region {info.get('box')}"
        en["start_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        d = en.create_group("data"); d.attrs.update(NX_class="NXdata", signal="intensity", axes=["y", "x"],
                                                    y_indices=0, x_indices=1)
        ds = d.create_dataset("intensity", data=np.asarray(image, np.float32), compression="gzip")
        ds.attrs.update(units="fraction of the incident beam", long_name="annular detector intensity")
        d.create_dataset("x", data=np.asarray(x_nm)).attrs.update(units="nm", long_name="x (along the layers)")
        d.create_dataset("y", data=np.asarray(y_nm)).attrs.update(units="nm", long_name="y (growth direction)")
        ins = en.create_group("instrument"); ins.attrs["NX_class"] = "NXinstrument"
        src = ins.create_group("source"); src.attrs["NX_class"] = "NXsource"
        src["probe"] = "electron"
        src.create_dataset("voltage", data=params["kV"] * 1e3).attrs["units"] = "V"
        op = ins.create_group("optics"); op.attrs["NX_class"] = "NXcollection"
        for k, u in (("alpha", "mrad"), ("Cs", "mm"), ("defocus", "nm"), ("step", "Å")):
            op.create_dataset({"alpha": "convergence_semi_angle", "Cs": "spherical_aberration_Cs",
                               "defocus": "defocus", "step": "scan_step"}[k], data=params[k]).attrs["units"] = u
        det = ins.create_group("detector"); det.attrs["NX_class"] = "NXdetector"
        det["type"] = "annular (ADF)"
        det.create_dataset("inner_angle", data=params["inner"]).attrs["units"] = "mrad"
        det.create_dataset("outer_angle", data=params["outer"]).attrs["units"] = "mrad"
        sa = en.create_group("sample"); sa.attrs["NX_class"] = "NXsample"
        sa["name"] = "BaTiO3/SrTiO3 superlattice, [100] zone, 3D model of the fit4dstem reconstruction"
        for k, v in info.items():
            sa.attrs[k] = json.dumps(v) if not isinstance(v, (int, float, str)) else v
        pr = en.create_group("simulation"); pr.attrs["NX_class"] = "NXprocess"
        pr["program"] = "abTEM"
        try:
            import abtem
            pr["version"] = abtem.__version__
        except Exception:
            pass
        pr["method"] = "PRISM (S-matrix)" + (f", frozen phonons ({params['n_configs']} configurations)"
                                              if params["tds"] else ", no thermal diffuse scattering")
        pr["parameters"] = json.dumps(params)


def run_prism(atoms, inner, p, log=print):
    # PRISM STEM image of `atoms`, scanning the inner rectangle (Å); returns (image (ny, nx), x_A, y_A)
    import abtem
    dev = p["device"]
    abtem.config.set({"device": dev, "precision": "float32"})
    pot_atoms = abtem.FrozenPhonons(atoms, num_configs=int(p["n_configs"]), sigmas=SIGMA_TDS,
                                    seed=1) if p["tds"] else atoms
    potential = abtem.Potential(pot_atoms, sampling=p["sampling"], slice_thickness=p["slice"],
                                projection="infinite", parametrization="lobato", device=dev)
    S = abtem.SMatrix(potential=potential, energy=p["kV"] * 1e3, semiangle_cutoff=p["alpha"],
                      interpolation=int(p["interp"]), device=dev)
    ctf = abtem.CTF(semiangle_cutoff=p["alpha"], energy=p["kV"] * 1e3,
                    aberration_coefficients={"C10": -p["defocus"] * 10.0, "C30": p["Cs"] * 1e7})
    scan = abtem.GridScan(start=(inner[0], inner[2]), end=(inner[1], inner[3]), sampling=p["step"])
    det = abtem.AnnularDetector(inner=p["inner"], outer=p["outer"])
    t0 = time.time()
    img = S.scan(scan=scan, detectors=det, ctf=ctf).compute()
    log(f"PRISM done in {time.time() - t0:.1f} s")
    a = np.asarray(img.array.get() if hasattr(img.array, "get") else img.array)
    while a.ndim > 2:                                 # ensemble (frozen phonons) not yet averaged
        a = a.mean(0)
    sx, sy = scan.sampling
    x = inner[0] + np.arange(a.shape[0]) * sx
    y = inner[2] + np.arange(a.shape[1]) * sy
    return a.T, x, y                                 # (ny, nx)
print("PRISM helpers ready")
""")

code(r"""
# 9b controls, preview, time estimate, run ------------------------------------------------------------------------
S_ = {"description_width": "150px"}
L_ = W.Layout(width="290px")
w_x = W.FloatRangeSlider(description="x range (nm)", style=S_, layout=W.Layout(width="590px"), step=0.1,
                         readout_format=".1f")
w_y = W.FloatRangeSlider(description="y range (nm)", style=S_, layout=W.Layout(width="590px"), step=0.1,
                         readout_format=".1f")
w_kV = W.BoundedFloatText(value=60, min=10, max=1000, description="high tension (kV)", style=S_, layout=L_)
w_alpha = W.BoundedFloatText(value=30, min=1, max=100, description="convergence α (mrad)", style=S_, layout=L_)
w_Cs = W.FloatText(value=0.0, description="Cs (mm)", style=S_, layout=L_)
w_df = W.FloatText(value=0.0, description="defocus (nm)", style=S_, layout=L_)
w_step = W.BoundedFloatText(value=0.2, min=0.01, max=5, step=0.05, description="scan step (Å)", style=S_, layout=L_)
w_in = W.BoundedFloatText(value=60, min=0, max=1000, description="detector inner (mrad)", style=S_, layout=L_)
w_out = W.BoundedFloatText(value=200, min=1, max=2000, description="detector outer (mrad)", style=S_, layout=L_)
w_tds = W.Checkbox(value=True, description="TDS (frozen phonons)", indent=False, layout=W.Layout(width="180px"))
w_ncfg = W.BoundedIntText(value=8, min=1, max=200, description="configurations", style={"description_width": "100px"},
                          layout=W.Layout(width="190px"))
w_samp = W.BoundedFloatText(value=0.05, min=0.005, max=0.5, step=0.005, description="sampling (Å)", style=S_,
                            layout=L_)
w_slice = W.BoundedFloatText(value=2.0, min=0.2, max=10, step=0.1, description="slice thickness (Å)", style=S_,
                             layout=L_)
w_interp = W.BoundedIntText(value=4, min=1, max=32, description="PRISM interpolation", style=S_, layout=L_)
w_pad = W.BoundedIntText(value=3, min=0, max=30, description="margin (cells)", style=S_, layout=L_)
w_surf = W.Dropdown(options=[("flat entrance surface", "entrance"), ("flat exit surface", "exit")],
                    value="entrance", description="surface", style=S_, layout=L_)
w_tsign = W.Dropdown(options=[("as refined", 1.0), ("reversed", -1.0), ("none (untilted)", 0.0)], value=1.0,
                     description="local tilt", style=S_, layout=L_)
try:
    import cupy  # noqa: F401
    _gpu = True
except Exception:
    _gpu = False
w_dev = W.ToggleButtons(options=[("CPU", "cpu"), ("GPU (CuPy)", "gpu")], value="gpu" if _gpu else "cpu",
                        description="device", style={"description_width": "60px"})
w_name = W.Text(value="prism_region", description="output name", style=S_, layout=W.Layout(width="420px"))
w_est = W.HTML()
b_est = W.Button(description="estimate", icon="clock-o")
b_run = W.Button(description="run simulation", icon="play", button_style="success")
b_script = W.Button(description="write script (cluster)", icon="file-code-o")
out_prev = W.Output()
out_run = W.Output()


def _params():
    return dict(kV=w_kV.value, alpha=w_alpha.value, Cs=w_Cs.value, defocus=w_df.value, step=w_step.value,
                inner=w_in.value, outer=w_out.value, tds=w_tds.value, n_configs=w_ncfg.value, sampling=w_samp.value,
                slice=w_slice.value, interp=w_interp.value, device=w_dev.value, pad=w_pad.value,
                surface=w_surf.value, tilt_sign=w_tsign.value)


def _init_ranges():
    if R is None or not w_epoch.value:
        return
    X, Y, *_ = grid_nm(R, R.by_name(w_epoch.value))
    _busy[0] = True
    try:
        for w, a in ((w_x, X), (w_y, Y)):
            lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
            keep = getattr(w, "_ready", False) and lo <= w.value[0] < w.value[1] <= hi
            w.max = max(w.max, hi)
            w.min = min(w.min, lo)
            if not keep:                                # default: 3 nm x 3 nm in the centre
                c = 0.5 * (lo + hi)
                w.value = (round(c - 1.5, 1), round(c + 1.5, 1))
            w.min, w.max = lo, hi
            w._ready = True
    finally:
        _busy[0] = False


def _selection():
    e = R.by_name(w_epoch.value)
    box = region_cells(e, w_x.value, w_y.value)
    if box is None:
        return e, None, None
    X, Y, *_ = grid_nm(R, e)
    j0, j1, i0, i1 = box
    hx, hy = 0.5 * R.a_nm, 0.5 * R.a_nm
    corners = [(X[j0, i0] - hx, Y[j0, i0] - hy), (X[j0, i1 - 1] + hx, Y[j0, i1 - 1] - hy),
               (X[j1 - 1, i1 - 1] + hx, Y[j1 - 1, i1 - 1] + hy), (X[j1 - 1, i0] - hx, Y[j1 - 1, i0] + hy)]
    return e, box, corners


_busy = [False]


def _update(*_):
    if R is None or not w_epoch.value or _busy[0]:
        return
    e, box, corners = _selection()
    with out_prev:
        clear_output(wait=True)
        fig, ax = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
        plot_thickness_tilt(ax=ax[0], rect=corners, show=False)
        if box is not None:
            X, Y, ex, ey = grid_nm(R, e)
            j0, j1, i0, i1 = box
            m = 3
            sl = (slice(max(0, j0 - m), j1 + m), slice(max(0, i0 - m), i1 + m))
            t = e.map("thickness_nm")
            im = ax[1].pcolormesh(X[sl], Y[sl], t[sl], shading="nearest", cmap="viridis")
            plt.colorbar(im, ax=ax[1], fraction=0.046, pad=0.02, label="thickness (nm)")
            shade_sto_on_colour(ax[1], X[sl], Y[sl], e.map("SrTiO3_fraction")[sl], label=False)
            u, w = ti_uw(e, 0, 0)
            zs = auto_stride(t[sl].shape, 0, R.a_nm, target=24)
            quiver(ax[1], X[sl], Y[sl], u[sl], w[sl], ex, ey, zs, "pm", color="w", outline=True, a_nm=R.a_nm)
            ax[1].add_patch(Polygon(corners, closed=True, fill=False, ec="#ff3b30", lw=2))
            frame(ax[1], X[sl], Y[sl], f"zoom: {j1 - j0} × {i1 - i0} columns (arrows: Ti displacement, mean)")
        plt.tight_layout()
        plt.show()
    _estimate()


def _estimate(*_):
    if R is None or not w_epoch.value:
        return
    e, box, _c = _selection()
    if box is None:
        w_est.value = "<span style='color:#b00020'>no unit-cell column inside the selected range</span>"
        return
    p = _params()
    j0, j1, i0, i1 = box
    J, I = e.map("thickness_nm").shape
    nj = min(J, j1 + p["pad"]) - max(0, j0 - p["pad"])
    ni = min(I, i1 + p["pad"]) - max(0, i0 - p["pad"])
    t = e.map("thickness_nm")[max(0, j0 - p["pad"]):j1 + p["pad"], max(0, i0 - p["pad"]):i1 + p["pad"]]
    extent = (ni * REF_CELL[0], nj * REF_CELL[1])
    depth = (np.nanmax(t) * 10 + REF_CELL[2])
    n_atoms = int(np.nansum(np.round(t * 10 / REF_CELL[2])) * 5)
    scan_ext = ((i1 - i0) * REF_CELL[0], (j1 - j0) * REF_CELL[1])
    try:
        est = estimate(p, extent, depth, n_atoms, scan_ext)
    except Exception as ex:
        w_est.value = f"<span style='color:#b00020'>no estimate: {ex}</span>"
        return
    s = est["seconds"]
    ts = f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h"
    warn = []
    if p["outer"] > est["max_angle_mrad"]:
        warn.append(f"outer angle beyond the simulated maximum {est['max_angle_mrad']:.0f} mrad: use sampling ≤ "
                    f"{wavelength_A(p['kV'] * 1e3) / (3 * p['outer'] * 1e-3):.3f} Å")
    if p["step"] > 0.5 * 1e3 * wavelength_A(p["kV"] * 1e3) / (2 * p["alpha"]) * 2:
        warn.append("scan step coarser than the probe's Nyquist limit")
    if p["device"] == "gpu" and not _gpu:
        warn.append("CuPy is not installed here: the GPU run needs a CUDA machine (use 'write script')")
    w_est.value = (f"<b>{j1 - j0} × {i1 - i0} columns</b> scanned (+ margin {p['pad']} cells: "
                   f"{extent[0] / 10:.1f} × {extent[1] / 10:.1f} nm box), {n_atoms:,} atoms, depth "
                   f"{depth / 10:.0f} nm = {est['slices']} slices, grid {est['gpts'][0]} × {est['gpts'][1]}, "
                   f"{est['nbeams']:,} plane waves (interpolation {p['interp']}), {est['positions']:,} probe "
                   f"positions{', ' + str(p['n_configs']) + ' phonon configurations' if p['tds'] else ''}.<br>"
                   f"<b>Expected time on the {p['device'].upper()}: ≈ {ts}</b> (estimate, typically within a factor "
                   f"2–3); S-matrix memory ≈ {est['mem_GB']:.1f} GB."
                   + "".join(f"<br><span style='color:#b00020'>⚠ {x}</span>" for x in warn))


def _run(*_):
    e, box, _c = _selection()
    if box is None:
        return
    p = _params()
    with out_run:
        clear_output(wait=True)
        if p["device"] == "gpu" and not _gpu:
            print("CuPy is not available: choose the CPU or 'write script' for a GPU machine"); return
        t0 = time.time()
        atoms, inner, info = build_atoms(e, box, p["pad"], p["surface"], p["tilt_sign"])
        info["epoch"] = e.name
        info["results_folder"] = R.folder
        print(f"{len(atoms):,} atoms built in {time.time() - t0:.1f} s; running PRISM on the {p['device'].upper()} …")
        img, x, y = run_prism(atoms, inner, p)
        X0, Y0, *_ = grid_nm(R, e)
        j0, _, i0, _ = box
        x_nm = (x - inner[0]) / 10 + float(X0[j0, i0]) - 0.5 * R.a_nm
        y_nm = (y - inner[2]) / 10 + float(Y0[j0, i0]) - 0.5 * R.a_nm
        path = os.path.abspath(w_name.value.strip() + ".nxs")
        write_nxs(path, img, x_nm, y_nm, p, info)
        fig, ax = plt.subplots(figsize=(7, 7 * img.shape[0] / max(img.shape[1], 1) + 0.6))
        ax.imshow(img, cmap="gray", extent=(x_nm[0], x_nm[-1], y_nm[-1], y_nm[0]))
        ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)")
        ax.set_title(f"PRISM ADF {p['inner']:g}–{p['outer']:g} mrad, {p['kV']:g} kV, α {p['alpha']:g} mrad"
                     f"{', TDS' if p['tds'] else ''} — {e.name}", fontsize=9)
        plt.show()
        print(f"saved {path} ({time.time() - t0:.0f} s in total)")


def _script(*_):
    e, box, _c = _selection()
    if box is None:
        return
    p = _params()
    with out_run:
        clear_output(wait=True)
        from ase.io import write as ase_write
        name = w_name.value.strip()
        os.makedirs(name, exist_ok=True)
        atoms, inner, info = build_atoms(e, box, p["pad"], p["surface"], p["tilt_sign"])
        info.update(epoch=e.name, results_folder=R.folder)
        ase_write(os.path.join(name, "atoms.traj"), atoms)
        X0, Y0, *_ = grid_nm(R, e)
        j0, _, i0, _ = box
        origin = (float(X0[j0, i0]) - 0.5 * R.a_nm, float(Y0[j0, i0]) - 0.5 * R.a_nm)
        json.dump(dict(params=dict(p, device="gpu"), inner=inner, info=info, origin_nm=origin),
                  open(os.path.join(name, "params.json"), "w"), indent=1)
        src = "\n\n".join(inspect.getsource(f) for f in (wavelength_A, write_nxs, run_prism))
        with open(os.path.join(name, "run_prism.py"), "w") as f:
            f.write("# PRISM STEM image of a region of the fit4dstem 3D model (written by the results notebook)\n"
                    "# usage: python run_prism.py [cpu|gpu]\n"
                    "import json, math, sys, time\nimport numpy as np\nfrom ase.io import read\n\n"
                    f"SIGMA_TDS = {SIGMA_TDS!r}\n\n" + src + "\n\n"
                    "if __name__ == '__main__':\n"
                    "    cfg = json.load(open('params.json'))\n"
                    "    p = cfg['params']\n"
                    "    if len(sys.argv) > 1:\n        p['device'] = sys.argv[1]\n"
                    "    atoms = read('atoms.traj')\n"
                    "    img, x, y = run_prism(atoms, cfg['inner'], p)\n"
                    "    ox, oy = cfg['origin_nm']\n"
                    "    x_nm = (np.asarray(x) - cfg['inner'][0]) / 10 + ox\n"
                    "    y_nm = (np.asarray(y) - cfg['inner'][2]) / 10 + oy\n"
                    "    write_nxs('result.nxs', img, x_nm, y_nm, p, cfg['info'])\n"
                    "    print('saved result.nxs')\n")
        print(f"written {os.path.abspath(name)}/ (atoms.traj, params.json, run_prism.py). On a GPU node, e.g.:\n"
              f"  srun -p gpu_a100 --gres=gpu:a10080gb:1 -t 4:00:00 bash -c "
              f"'source ~/venvs/fit4dstem/bin/activate; cd {name}; python run_prism.py gpu'\n"
              f"(needs abtem, ase, h5py and cupy in that environment)")


for w in (w_x, w_y):
    w.observe(_update, names="value")
for w in (w_kV, w_alpha, w_step, w_in, w_out, w_tds, w_ncfg, w_samp, w_slice, w_interp, w_pad, w_dev):
    w.observe(_estimate, names="value")
b_est.on_click(_estimate)
b_run.on_click(_run)
b_script.on_click(_script)
w_epoch.observe(lambda *_: (_init_ranges(), _update()), names="value")
_listeners.append(lambda: (_init_ranges(), _update()))

display(W.VBox([
    W.HTML("<b>Region</b> (epoch and smoothing of the preview: controls of section 4)"), controls, w_x, w_y,
    out_prev,
    W.HTML("<b>Microscope</b>"), W.HBox([w_kV, w_alpha, w_Cs, w_df]),
    W.HBox([w_step, w_in, w_out]), W.HBox([w_tds, w_ncfg]),
    W.HTML("<b>Numerics and model</b>"), W.HBox([w_samp, w_slice, w_interp]), W.HBox([w_pad, w_surf, w_tsign]),
    W.HBox([w_dev, w_name]), W.HBox([b_est, b_run, b_script]), w_est, out_run]))
_init_ranges()
_update()
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/home/claude/nb/fit4dstem_results.ipynb")
print("written", len(cells), "cells")
