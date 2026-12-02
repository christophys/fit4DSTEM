import io
import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from fit4dstem import calibration as calm  # noqa: E402
from fit4dstem import crystal as cr  # noqa: E402
from fit4dstem import eln  # noqa: E402
from fit4dstem import fitting as fm  # noqa: E402
from fit4dstem import io as fio  # noqa: E402
from fit4dstem import multislice as ms  # noqa: E402
from fit4dstem import nxem  # noqa: E402
from fit4dstem import strain as st  # noqa: E402
from fit4dstem import synthetic as syn  # noqa: E402
from fit4dstem.nomad import RemoteFile  # noqa: E402


@pytest.fixture(scope="session")
def libs(tmp_path_factory):
    d = tmp_path_factory.mktemp("libs")
    out = {}
    for name in ("BaTiO3", "SrTiO3"):
        p = str(d / f"lib_{name}.h5")
        ms.build_library(cr.MATERIALS[name], "[100]", 60e3, radius_mrad=5.0, step_mrad=0.7, g_max_inv_A=0.6,
                         max_thickness_nm=14, u_pm=(-20, 0, 20), w_pm=(-20, 0, 20), sampling=0.12, path=p, log=None)
        out[name] = ms.Library.load(p)
    return out


def test_zone_cells():
    for zone, n in (("[100]", 5), ("[110]", 10)):
        at = cr.zone_cell(cr.MATERIALS["BaTiO3"], zone, 10, -5)
        assert len(at) == n
    P = cr.polarization(cr.MATERIALS["BaTiO3"], "[110]", 0.0, 9.0)
    assert P[1] > 20 and abs(P[0]) < 1e-9


def test_engine_reciprocity_and_tilt():
    eng = ms.Engine(cr.MATERIALS["BaTiO3"], "[100]", 60e3, sampling=0.12)
    hk, g = cr.reflections(cr.MATERIALS["BaTiO3"], "[100]", 0.6)
    I = eng.run([(5, 0, 0)], [[0, 0], [1.0, 0.5]], hk)
    assert I.shape == (1, 2, len(hk))
    assert np.all(I >= 0) and I[0, 0].sum() <= 1.0 + 1e-4
    # centrosymmetric projection at zero tilt: I(g) = I(-g)
    i = {tuple(h): k for k, h in enumerate(hk)}
    for h in hk:
        assert abs(I[0, 0, i[tuple(h)]] - I[0, 0, i[(-h[0], -h[1])]]) < 1e-5


def test_library_interpolation(libs):
    lib = libs["BaTiO3"]
    c = lib.curves(lib.cells[3], lib.u[1], lib.w[2])
    assert np.allclose(c, lib.data[1, 2, 3].astype(np.float32), atol=1e-6)


def test_remote_file_h5(tmp_path):
    p = tmp_path / "d.h5"
    data = np.random.default_rng(0).random((4, 5, 16, 16)).astype(np.float32)
    fio.write_nion_h5(str(p), data)
    raw = p.read_bytes()
    rf = RemoteFile(reader=lambda off, n: raw[off:off + n], size=len(raw), block_size=4096)
    ds = fio.open_hdf5(rf, name="remote")
    assert ds.shape == (4, 5, 16, 16)
    assert np.allclose(ds.frame(2, 3), data[2, 3])
    assert ds.meta["energy_eV"] == 60e3 and abs(ds.meta["convergence_mrad"] - 4.0) < 1e-9
    assert rf.bytes_fetched < len(raw) * 1.5


def test_calibration_and_fit(libs):
    S = syn.make_dataset(libs, scan_shape=(4, 5), det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0, dose=4e5,
                         truth=syn.truth_fields((4, 5), t_range_nm=(9.0, 12.0), amp_pm=12.0))
    d = S["data"]
    pos = fio.coarse_positions((4, 5), 3)
    fr = np.array([d[p] for p in pos])
    cal = calm.initial_calibration(fr)
    calm.coarse_calibration(fr, pos, cal, distortion_order=3)
    m = cal.measure(d[1, 2])
    assert np.hypot(*(m["c"] - S["centre"][1, 2])) < 0.3
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry = best["B"]
    cal.mrad_per_px = cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    model = fm.DetectorModel(libs, cal)
    fit = fm.PatternFitter(model, fm.FitOptions(mixture=True, t_grid_step_nm=1.0, seed_uw=(-10, 0, 10)))
    red = fm.reduce_frame(d[1, 2], m["c"], m["G"], model)
    p, cost, s = fit.fit(red, global_search=True, n_local=2)
    T = S["truth"]
    assert abs(p[0] - T["thickness_nm"][1, 2]) < 0.5
    assert abs(p[3] - T["u_pm"][1, 2]) < 3 and abs(p[4] - T["w_pm"][1, 2]) < 3


def test_strain_identity():
    G = np.tile(np.array([[10.0, 1.0], [-1.0, 10.0]]), (3, 4, 1, 1))
    G[1, 1] = G[1, 1] @ np.diag([1.0, 1 / 1.02])        # 2 % larger lattice along y (reciprocal shorter)
    s = st.strain_maps(G, np.eye(2))
    assert abs(s["eyy"][1, 1] - 0.02 * 11 / 12) < 5e-3  # relative to the mean of all 12 positions
    assert abs(s["exx"][0, 0]) < 1e-9


def test_nxem_and_eln(tmp_path):
    maps = {"thickness": (np.ones((5, 6)), "nm", "thickness", "test"),
            "Ti_displacement_u": (np.zeros((5, 6)), "pm", "u", "test")}
    p = str(tmp_path / "r.nxs")
    meta = nxem.default_metadata()
    meta["sample"]["is_simulation"] = True
    nxem.write_results(p, maps, (0.2, 0.2), metadata=meta, convergence_mrad=4.0, mean_pattern=np.ones((8, 8)),
                       mrad_per_px=0.5)
    with h5py.File(p) as f:
        assert f["entry1/definition"][()] in (b"NXem", "NXem")
    ok, problems, _ = nxem.validate(p)
    if ok is not None:
        assert ok, problems
    files = eln.write_eln(str(tmp_path), "t", "data.h5", "ref.h5", "r.nxs", ["lib.h5"],
                          settings=dict(energy_eV=np.float64(60e3)))
    import yaml
    wf = yaml.safe_load(open(files["t.workflow.archive.yaml"]))["workflow2"]
    assert len(wf["tasks"]) == 4 and wf["inputs"][0]["section"].endswith("#/data/Files/0")
    svg = open(files["svg"]).read()
    assert svg.count("<rect") == len(wf["inputs"]) + len(wf["tasks"]) + len(wf["outputs"])


def test_app_builds(tmp_path):
    from fit4dstem.app import App
    app = App(data_dir=str(tmp_path), work_dir=str(tmp_path / "w"))
    assert len(app.tabs.children) == 5                  # 1 load, 2 calibrate, 3 fit, 4 export, 5 GPU cluster


def test_nion_convert_npy_and_zip(tmp_path):
    import json
    import zipfile

    from fit4dstem import convert as cv

    rng = np.random.default_rng(0)
    data = rng.poisson(3, (4, 5, 8, 8)).astype(np.float32)
    meta = {
        "spatial_calibrations": [{"scale": 0.1, "offset": 0, "units": "nm"}] * 2
        + [{"scale": 1, "offset": 0, "units": "eV"}] * 2,
        "metadata": {"instrument": {"high_tension": 60000.0}},
    }
    np.save(tmp_path / "A.npy", data)
    (tmp_path / "A.json").write_text(json.dumps(meta))
    buf = io.BytesIO()
    np.save(buf, data)
    with zipfile.ZipFile(tmp_path / "B.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("B.npy", buf.getvalue())
        z.writestr("B.json", json.dumps(meta))
    for name, src in [("A", "A.npy"), ("B", "B.zip")]:
        out = tmp_path / f"{name}.nxs"
        cv.convert(str(tmp_path / src), str(out), log=lambda *a: None)
        with h5py.File(out) as h:
            d = h["entry1/measurement/event1/image1/image_4d/real"]
            assert d.dtype == np.uint16
            assert np.array_equal(d[()], data)


def test_library_tilt_centre():
    mat = cr.MATERIALS["SrTiO3"]
    kw = dict(zone="[100]", energy_eV=60e3, step_mrad=0.5, g_max_inv_A=0.5, max_thickness_nm=6, u_pm=(0,), w_pm=(0,),
              sampling=0.15, log=None)
    a = ms.build_library(mat, radius_mrad=4.0, **kw)
    b = ms.build_library(mat, radius_mrad=2.0, k_centre_mrad=(1.5, -1.0), min_thickness_nm=3.0, **kw)
    assert b.thickness_nm[0] >= 2.5 and np.allclose(b.k0, (1.5, -1.0))
    n = b.cells[2]
    ca = a.curves(n, 0, 0)
    cb = b.curves(n, 0, 0)
    gi = np.arange(len(a.hk))
    kx, ky = np.full(len(gi), 1.2), np.full(len(gi), -0.6)          # absolute directions (mrad)
    assert np.allclose(a.sample(ca, gi, kx, ky), b.sample(cb, gi, kx, ky), rtol=2e-3, atol=1e-6)


def test_line_sums_and_pattern_fits(libs, tmp_path):
    from fit4dstem import layers as ly
    shape = (6, 5)
    T = syn.truth_fields(shape, t_range_nm=(10.0, 10.0), amp_pm=12.0, tilt_amp_mrad=0.0)
    S = syn.make_dataset(libs, scan_shape=shape, det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0, dose=4e5,
                         descan_px=(0.0, 0.0), descan_quad_px=0.0, field_mrad=0.0, truth=T)
    d = S["data"]
    np.save(tmp_path / "s.npy", d)
    ds = fio.open_dataset(str(tmp_path / "s.npy"))
    pos = fio.coarse_positions(shape, 3)
    fr = np.array([d[p] for p in pos])
    cal = calm.initial_calibration(fr)
    calm.coarse_calibration(fr, pos, cal, distortion_order=3)
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry = best["B"]
    cal.mrad_per_px = cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    calm.apply_interpolated(cal, shape)
    g = ly.line_groups(shape, 0.0, 1.0, 1, min_patterns=1)
    assert g.count == shape[0]
    la = ly.average_patterns(ds, g, cal)
    model = fm.DetectorModel(libs, cal)
    fit = fm.PatternFitter(model, fm.FitOptions(mixture=True, t_grid_step_nm=1.0, fixed_uw=(0.0, 0.0),
                                                feature_weight=10.0, refine_lattice=False))
    res, reds = ly.fit_lines(la, fit)
    assert np.all(np.abs(res.params[:, 0] - 10.0) < 1.0), res.params[:, 0]
    assert np.all(res.params[:, 3:5] == 0)
    assert np.all(np.isfinite(res.feature_data)) and np.all(np.abs(np.log(res.feature_model / res.feature_data)) < 0.3)
    fit2 = fm.PatternFitter(model, fm.FitOptions(mixture=True, seed_uw=(-10, 0, 10), refine_lattice=False))
    R = ly.fit_patterns_streaming(ds, cal, fit2, ly.line_prior(g, res), block=3)
    assert R.done.all()
    err_u = np.abs(R.params[..., 3] - T["u_pm"])
    assert np.median(err_u) < 3.0, err_u


def test_centred_library_matches_zone_library(libs):
    """A library around a crystal tilt T (directions centred on -T) renders the same pattern as a zone-centred
    library; the fitter's tilt bounds are centred on T."""
    mat = cr.MATERIALS["BaTiO3"]
    kw = dict(zone="[100]", energy_eV=60e3, step_mrad=0.5, g_max_inv_A=0.6, max_thickness_nm=6, u_pm=(0,), w_pm=(0,),
              sampling=0.12, log=None)
    T = (1.5, -1.0)
    zone = ms.build_library(mat, radius_mrad=7.0, **kw)
    cent = ms.build_library(mat, radius_mrad=5.0, k_centre_mrad=ms.library_centre_for_tilt(T), **kw)
    S = syn.make_dataset(libs, scan_shape=(3, 3), det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0)
    cal = calm.initial_calibration(S["data"].reshape(-1, 96, 96))
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry, cal.mrad_per_px = best["B"], cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    m = cal.measure(S["data"][0, 0])
    out = []
    for lib in (zone, cent):
        model = fm.DetectorModel({"BaTiO3": lib}, cal)
        red = fm.reduce_frame(S["data"][0, 0], m["c"], m["G"], model)
        out.append(model.render(model.curves(5.0, 0.0, 0.0), red.geo, T))
        if lib is cent:
            assert np.allclose(model.limits()["tilt_centre"], T)
            assert getattr(model, "n_outside", 0) == 0
            model.window(red.geo, T, margin=0.0)
            assert getattr(model, "n_outside", 0) == 0
    assert np.abs(out[0] - out[1]).max() < 2e-3 * out[0].max()


def test_binned_pipeline_with_monotonic_weights(libs, tmp_path):
    """4 x 1 bins -> thickness/tilt (annealed weights) -> u, w of the bins -> single patterns."""
    from fit4dstem import layers as ly, monotonic as mo
    shape = (3, 8)
    T = syn.truth_fields(shape, t_range_nm=(10.0, 10.0), amp_pm=12.0, tilt_amp_mrad=0.0)
    T["u_pm"][:] = 10.0
    T["w_pm"][:] = -8.0
    S = syn.make_dataset(libs, scan_shape=shape, det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0, dose=4e5,
                         descan_px=(0.0, 0.0), descan_quad_px=0.0, field_mrad=0.0, truth=T)
    np.save(tmp_path / "s.npy", S["data"])
    ds = fio.open_dataset(str(tmp_path / "s.npy"))
    pos = fio.coarse_positions(shape, 3)
    fr = np.array([S["data"][p] for p in pos])
    cal = calm.initial_calibration(fr)
    calm.coarse_calibration(fr, pos, cal, distortion_order=3)
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry = best["B"]
    cal.mrad_per_px = cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    calm.apply_interpolated(cal, shape)
    model = fm.DetectorModel(libs, cal)
    fit = fm.PatternFitter(model, fm.FitOptions(mixture=True, refine_lattice=False, t_grid_step_nm=1.0))
    g = ly.bin_groups(shape, None, (1, 4))
    assert g.count == 6
    k = np.linspace(-6, 6, 13)
    gi = np.arange(len(model.hk))
    rng = np.random.default_rng(1)
    sc = rng.uniform(0, 1, (len(gi), 13, 13))
    maps = mo.MonotonicityMaps(k, (0.0, 0.0), gi, model.g, sc, sc, sc, sc)
    bins, R = mo.binned_pipeline(ds, cal, fit, g, maps, lambda y, x: [12.0, 0.0, 0.0, 0.0, 0.0, 0.5],
                                 lambda y, x: (np.full(6, np.nan), np.full(6, np.inf)), maps_uw=maps,
                                 alphas_tt=(9.0, 0.0), alphas_uw=(30.0, 0.0), t_ladder=(-4, 4))
    assert np.all(np.abs(bins["P_tt"][:, 0] - 10.0) < 1.0), bins["P_tt"][:, 0]
    assert np.all(np.abs(bins["P"][:, 3] - 10.0) < 4.0), bins["P"][:, 3]
    assert R.done.all() and R.params.shape[:2] == shape
    assert np.median(np.abs(R.params[..., 3] - 10.0)) < 4.0 and np.median(np.abs(R.params[..., 4] + 8.0)) < 4.0


def _synthetic_pattern(libs, t_nm=12.0, u=12.0, w=-6.0):
    shape = (3, 3)
    T = syn.truth_fields(shape, t_range_nm=(t_nm, t_nm), amp_pm=0.0, tilt_amp_mrad=0.0)
    T["u_pm"][:] = u
    T["w_pm"][:] = w
    S = syn.make_dataset(libs, scan_shape=shape, det_shape=(96, 96), mrad_per_px=0.6, alpha_mrad=3.0, dose=2e6,
                         descan_px=(0.0, 0.0), descan_quad_px=0.0, field_mrad=0.0, truth=T)
    pos = fio.coarse_positions(shape, 3)
    fr = np.array([S["data"][p] for p in pos])
    cal = calm.initial_calibration(fr)
    calm.coarse_calibration(fr, pos, cal, distortion_order=3)
    best = min(calm.zone_candidates(cal.G0, libs["BaTiO3"].g[np.hypot(*libs["BaTiO3"].g.T) < 0.4]),
               key=lambda c: np.abs(c["M"] - S["M0"]).sum())
    cal.B_cry = best["B"]
    cal.mrad_per_px = cr.wavelength_A(60e3) * 1e3 / best["px_per_invA"]
    cal.radius_px, cal.edge_px = 3.0 / 0.6, 0.8
    calm.apply_interpolated(cal, shape)
    model = fm.DetectorModel({"BaTiO3": libs["BaTiO3"]}, cal)
    red = fm.reduce_frame(S["data"][1, 1].astype(float), cal.centre_map[1, 1], cal.G_map[1, 1], model)
    return model, red


def test_depth_fit_absorption_gradient(libs):
    """Single pattern, 2 equally thick depth layers with free absorption, tilt correction and the gradient
    criterion: the absorption of the simulation (0.03) is found from a start at 0, chi2 does not get worse."""
    from fit4dstem import depth as dp
    model, red = _synthetic_pattern(libs)
    r = dp.fit_depth_pattern(red, model, [12.0, 0.0, 0.0, 12.0, -6.0], n_slabs=2, gradient_weight=0.5,
                             fit_absorption=True, absorption=0.0, fit_tilt=True, max_nfev=6)
    assert abs(r.info["absorption"] - 0.03) < 0.02, r.info["absorption"]
    assert r.info["chi2_I"] <= r.info["chi2_I_single"] * 1.05
    assert r.info["M"].shape == red.y.shape and np.isfinite(r.info["chi2_grad"])
    assert r.boundaries_cells[1] * 2 == r.boundaries_cells[2] == r.info["n_cells"]      # equal layers


def test_transfer_matrix_layer_fit(libs):
    """Layer transfer matrices (precomputed (u, w) grid, products for the stack) recover the displacement of a
    synthetic pattern."""
    from fit4dstem import transfer as tr
    model, red = _synthetic_pattern(libs)
    lib = libs["BaTiO3"]
    meta = lib.meta
    eng = ms.Engine(cr.Material(**meta["material"]), meta["zone"], meta["energy_eV"], meta.get("sampling", 0.12),
                    meta.get("slices_per_cell"), meta.get("debye_waller_B"), meta.get("absorption", 0.0), "cpu")
    step = float(lib.k[1] - lib.k[0])
    k, mask, dirs = tr.window_for(red, model, (0.0, 0.0), step)
    n_total = int(round(12.0 * 10 / eng.Lz))
    lt = tr.LayerTransfer(eng, dirs, model.hk, n_total // 2, g_max_inv_A=1.5)
    lt.precompute([0.0, 10.0, 20.0, 30.0], [-20.0, -10.0, 0.0, 10.0])
    out = tr.fit_layers_transfer(red, model, [12.0, 0.0, 0.0, 5.0, 0.0], lt, k, mask, 2, max_nfev=15)
    assert abs(out["single"][0] - 12.0) < 3.0 and abs(out["single"][1] + 6.0) < 3.0, out["single"]
    assert out["chi2_I"] <= out["chi2_I_single"] * 1.05
