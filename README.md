# fit4DSTEM — quantitative 4D-STEM (CBED) maps of ferroelectric superlattices

**fit4dstem** maps the **local thickness, crystal tilt, Ti displacement (polarization), BaTiO₃/SrTiO₃ phase,
strain and projected electric field** of perovskite superlattices pattern by pattern. It fits plane-wave multislice
rocking curves to non-overlapping CBED patterns of a 4D-STEM scan. It was written for (BaTiO₃)ₘ/(SrTiO₃)ₙ
superlattices with polar vortices, such as those of [Hevelke et al., *Nat. Commun.* 17, 9648 (2026)](https://doi.org/10.1038/s41467-026-77270-0),
mapped by diffraction at **60 kV** on a Nion HERMES instead of by HAADF imaging at 200 kV.

**User manual for beginners (fitCBED):** [PDF](docs/fitCBED_User_Manual.pdf) (opens in the browser) · [PowerPoint](docs/fitCBED_User_Manual.pptx)

The tool is a widget app with four tabs. It runs in **Jupyter**, as a **Voilà** or **Solara** web app, and as a
**NOMAD dashboard**, with lazy loading from a NOMAD Oasis.

| tab | what it does |
|---|---|
| **1 Load** | Opens 4D-STEM data lazily: HDF5 (any layout), NeXus/**NXem**, **Nion Swift** (`.h5`, `.ndata`), `.npy`, and other formats via RosettaSciIO. Files in a **NOMAD** upload (production, test or any Oasis) are read with **HTTP range requests**, so only the frames that are needed are transferred from data sets of tens of GB. Also opens a **vacuum reference scan** (smaller frames allowed). |
| **2 Calibrate** | Works on a **coarse sample** of patterns that covers the whole scan. It finds the disc radius and edge, the lattice of the discs and the **polynomial distortions** (orders 2…N, e.g. from the energy filter, vanishing at the centre). It also finds **weak discs at half-cell positions** (a centred pattern such as perovskite ⟨100⟩, where the odd reflections are weak). It fits the **incoherent background** from the gaps between the discs, with the smoothing chosen by cross-validation on whole left-out gaps. It assigns the crystal zone and checks the angular scale against the convergence angle and the disc radius of the vacuum reference. If another zone axis fits better, it says so. It builds the **beam-position map**: interpolated from the coarse sample, then refined by a full pass over all patterns. From the **vacuum reference** it gets the descan and hence the **beam deflection** (projected field). |
| **3 Fit maps** | Fits thickness, tilt, Ti displacement (u in-plane, w along growth) and SrTiO₃ fraction for every pattern. Neighbouring patterns are used as starting points, and refinement passes escape local minima. A **model-based lattice refinement** gives strain and beam position. Maps can be **smoothed** (Gaussian, optionally **layer-aware** so that the sharp interfaces stay sharp). The tab also gives **strain** relative to the mean BaTiO₃ lattice, the **polarization** (Born effective charges), the **field**, and a **depth-resolved** (slab) Ti displacement. Rocking-curve libraries are built here. |
| **4 Export** | **NXem** (NeXus) file of all maps, validated with `pynxtools`. **NOMAD ELN** entry based on `MappingMeasurement` of [nomad-measurements](https://github.com/FAIRmat-NFDI/nomad-measurements). **Workflow** archive (`workflow2`: data + reference + libraries → load → calibrate → fit → export → NXem + ELN), with a **preview of the workflow graph**. Upload to NOMAD. |
| **5 GPU cluster** | Prepares the coarse-to-fine reconstruction of the whole field of view for a **SLURM GPU cluster**: checks calibration and background (tab 2, with shortcut buttons) and the start values, then sets the sample model, epochs, priors (incl. the **smoothness of the Ti displacement along the beam**), and SLURM resources (partition, GPU type, nodes, GPUs per node, tasks per GPU, time limit per job, epochs per job, modules), with a time estimate. The package (configuration, initial 3D model, calibration, geometry libraries, scripts and the code) is **stored in the NOMAD project of the data set**, in chunks. **Start it from the dashboard** (SSH login with password and one-time code, host key confirmed first; queue, log and cancel) or with **one command** on your computer: a start script is sent through `ssh`; the cluster then fetches the job and the data set from NOMAD (in chunks, resumable), sets up Python, submits the epochs, and **pushes the maps of every epoch to the same NOMAD project**. |

Tab 1 starts with the **data source panel** shared by all NOMAD dashboards of the distribution (`emingest.datasource` from [EMingest](https://github.com/christophys/EMingest)): data from a NOMAD project (by default the NOMAD the dashboard runs in; any other NOMAD with an API token, which is also used for uploading results) at the top, and files from your computer below (drag and drop, any size, optionally stored in a folder of the NOMAD project), with collapsible explanations. The results block (where the results go: the NOMAD and project of tab 1, or another NOMAD or project; folder, base name, file naming convention, README.md, authors) is also shared by the dashboards (`emingest.target`); settings entered there are remembered in the browser (never tokens). The cluster block (SLURM over SSH, or a Galaxy server such as usegalaxy.eu) is the shared `emingest.hpc`; servers and their SLURM settings are remembered in the browser (never passwords).

| | |
|---|---|
| ![tab 1](docs/screenshots/tab1.png) | ![tab 2](docs/screenshots/tab2.png) |
| **1 Load**: local / NOMAD, lazy; acquisition parameters; preview | **2 Calibrate**: background, beam-position maps, deflection from the vacuum reference |
| ![tab 3](docs/screenshots/tab3.png) | ![tab 4](docs/screenshots/tab4.png) |
| **3 Fit maps**: test fit (data, model, residual) and maps with layer-aware smoothing | **4 Export**: NXem (validated), ELN + workflow with preview, NOMAD upload |

## Quick start

```bash
git clone https://github.com/christophys/fit4DSTEM && cd fit4DSTEM
pip install -e ".[web,nexus,notebooks]"

voila notebooks/fit4dstem_app.ipynb                 # Voilà app
solara run webapp/solara_app.py                     # stand-alone web app, http://localhost:8765
python examples/run_synthetic.py work               # end-to-end example on synthetic data (also a test)
pytest tests                                        # unit tests (~30 s)
nion2nxs /path/to/nion_export                       # Nion .npy+.json / .zip -> NXem .nxs (lossless, resumable)
```

In Python:

```python
from fit4dstem import io, calibration as calm, fitting as fm, multislice as ms, crystal as cr
ds  = io.open_dataset("scan.h5")                    # lazy (Nion / NXem / HDF5)
lib = ms.build_library(cr.MATERIALS["BaTiO3"], "[110]", 60e3, radius_mrad=7, path="lib_BTO_110.h5")
cal = calm.initial_calibration(ds.frames(io.coarse_positions(ds.scan_shape, 12)))
...                                                  # see examples/run_synthetic.py for the whole chain
```

**NOMAD plugin.** The package has three NOMAD entry points: the dashboard (`fit4dstem_nomad.dashboards`), the
ELN schema (`fit4dstem_nomad.schema_packages`, which needs `nomad-measurements`) and an action
(`fit4dstem_nomad.actions:fit4dstem_map_fit`). In a NOMAD distribution, add the repository as a package
(`uv add packages/fit4DSTEM --extra nomad`). The app then appears under `/nomad-oasis/dashboards/fit4dstem/` and uses
the user's NOMAD login; in tab 1, files can also be uploaded from the user's computer (chunked, with progress). Set
`FIT4DSTEM_DASHBOARD_URL` to serve it separately.

**NOMAD action: maps with the parameters of a previous analysis.** Once one scan has been analysed in the app (tab 4:
NXem results + ELN entry in a NOMAD upload), further scans recorded under the same conditions can be analysed on a
NOMAD worker without the GUI. The action *fit4dstem: fit 4D-STEM maps with the parameters of a previous analysis*
takes the data set (and optionally a vacuum reference) and **`parameters_from`**: the previous NXem results file or
its ELN entry (`*.archive.yaml`). From it, it reads the calibration (aperture, polynomial distortion, crystal
assignment of the disc lattice, mrad/px, background), the fit options, the high tension and convergence angle, the
**crystal structures** (lattice parameters, A-site, O displacement pattern), the zone axis and the libraries (the
library files listed in the ELN, or `lib_*.h5` next to the results; with `build_missing_libraries` they are rebuilt
from the stored structures and build parameters). It then recalibrates the new scan starting from the previous
calibration, runs the full pass and the map fit, and adds NXem + ELN + workflow (and rebuilt libraries) to the
upload. Start it from NOMAD's *Actions* page (form), via the API
(`POST …/api/v1/actions/fit4dstem_nomad.actions:fit4dstem_map_fit/start`), or in Python with
`fit4dstem.pipeline.run(data, "previous_results.nxs", "out")`. Run a CPU worker for it (`uv run poe cpuworker` in
nomad-distro-dev).

**Libraries.** Building a library takes long, so tab 3 keeps a built (or uploaded) library in the session and
stores it where you tick: the *library folder* (editable; on a server only below the session folder, the data folder
or `FIT4DSTEM_LIBRARIES`), the *NOMAD project* (folder `libraries`, sent from memory) and/or a *download to your
computer*. Libraries are listed from the library folder, the session and the NOMAD project, and are read from NOMAD
directly into memory. A full disk is reported before writing, and the library stays usable; press *store* to retry.
On a NOMAD Oasis, set `FIT4DSTEM_LIBRARIES` to a persistent folder to share libraries between users.

## Method in brief

* **Why non-overlapping CBED.** Each detector pixel inside disc *g* is reached by exactly one incident direction
  *k*, so the pattern is the set of rocking curves *I_g(k)* of plane waves. It does **not depend on the probe
  position, focus or aberrations**, which is checked numerically. Patterns of a homogeneous region can therefore
  be summed without loss, and a crystal tilt τ simply shifts the rocking curves inside the fixed discs.
* **Forward model.** A plane-wave multislice of the zone cell is computed for a grid of incident directions
  (`fit4dstem.multislice`). Slice potentials are evaluated analytically in Fourier space from the Peng
  5-Gaussian scattering factors, which is exact for any sub-pixel atom position. They include Debye–Waller
  factors and an optional absorptive potential. Propagation agrees with abTEM to 10⁻³ for the same potential.
  **Libraries** store *I_g(k; t, u, w)* for both materials. The Ti displacement (u, w) carries the O ions along
  in the P4mm soft-mode pattern (Kwei et al. 1993).
* **Fit.** Each pattern is fitted on its disc pixels only. The model includes the pixel's incident direction from
  the distortion-corrected lattice, the aperture edge, and the background from tab 2 with free scale. The
  objective is the Anscombe (Poisson) least squares; uncertainties come from the Jacobian.
* **Positions.** The lattice of the discs, and hence **strain**, **lattice rotation** and **beam position**, is
  refined with the fitted model. Unlike edge detection, this is not biased by the intensity inside the discs. The
  same disc-by-disc model positions give the **distortion** (tab 3, "refine distortion").
* **Field.** The deflection equals the beam position minus the descan from the vacuum reference. The projected
  field is ∫E dz = −θ·pv/e, and E is that divided by the local thickness.
* **Depth.** N slabs along the beam, each with its own (u, w), are fitted jointly to the patterns of a region with
  on-the-fly multislice. The sensitivity comes from dynamical scattering. The correlations between the slabs show
  what is actually determined.

## Experience with experimental data (Nion, 60 kV, α = 5 mrad)

Lessons from (BaTiO₃)₁₂/(SrTiO₃)₅ superlattice cross-sections (Dectris ELA, 180² pixels, 267² scan):

* **Check the zone axis.** A square disc lattice with weak discs in the cell centres is ⟨100⟩, not ⟨110⟩. The app
  warns when the lattice only matches another zone at the scale expected from α and the disc radius. The libraries
  must be built for the right zone.
* **Survey the crystal tilt before building libraries.** A bent FIB lamella can be tilted by 5–7 mrad. A library
  built for small tilts (α + 2 mrad) pushes every fit to the tilt limit or into wrong minima. Use *survey crystal
  tilt* (tab 3, ~2 min). The app also warns when fitted tilts reach the library limit. The global search covers the
  whole tilt range of the library.
* **Thick specimens are only partly described.** At 35–50 nm (EELS t/λ ≈ 1), thermal diffuse scattering puts strong
  Kikuchi lines into the discs that the elastic model lacks. The reduced χ² then stays well above 1 (7–17 here).
  The fit gives a smaller *crystalline* thickness (about 20 nm) than EELS (possibly amorphous FIB surface layers).
  Tilt and thickness are reproducible between neighbouring patterns. The Ti displacements are **not** reliable
  under these conditions. An optional thickness range (tab 3) can encode an EELS prior.

## Layers: fit per line first (tab 3, "layers")

In a superlattice cross-section, all patterns on a line parallel to the layers share their position in the layer
stack. Summing them gives about 10⁸ counts per line without mixing the layers (unlike square binning).

1. **Layer angle**: from the strongest periodicity of the virtual image, refined by maximizing the contrast of the
   profile across the lines. It need not be a scan axis and can be edited. **Segments** cut every line along the
   layers, e.g. for a bent lamella.
2. **Fit thickness and tilt per line** with the Ti displacement fixed at 0. One-structure libraries are enough,
   so they can cover a wide range (e.g. to 100 nm and 20 mrad in minutes). Neighbouring lines seed each other,
   with a global search every 8 lines. An optional **smoothing** pass re-fits each line with a penalty towards
   the running median of its neighbours.
3. **Library around the line results**: the builder takes the median tilt as the centre of its direction grid
   (`k_centre_mrad`), the spread of the tilts as its range and the thickness range of the lines. Such a library
   is much smaller than one centred on the zone axis.
4. **Fit all patterns of the lines** with the Ti displacement. Every pattern starts from the result of its line
   and from its fitted neighbours. The data are streamed in row blocks, so whole scans fit in memory. This takes
   about 0.5 s per pattern on two cores with a local library.

**Constraints between patterns** (fits of thick crystals have several nearly equivalent minima):

* **Thickness ramp.** A lamella of surface layers is thinnest at the surface. For every third line the cost is
  computed as a function of thickness (tilt and fraction optimized). The linear ramp t = a + b·d + c·q is then
  chosen to be most consistent with the local minima of all lines. Here d is the distance from the surface
  (b ≥ 0) and |c| is small, so the ramp runs roughly perpendicular to the layers. The surface side is detected
  from the counts or set by hand.
* **Tilt field.** A cubic B-spline with 6 × 6 control points across the field of view, fitted robustly (Huber).
  It is fitted separately in the regions bounded by dislocations, so the tilt can change abruptly only there.
* **Dislocations.** The diffuse ratio (counts between the discs / counts inside them) minus its profile along the
  layers. Local outliers above a threshold count as dislocations. Thickness stripes (FIB curtaining) can look
  similar.
* The lines are re-fitted with penalties towards the ramp and the field: the cost is multiplied by
  1 + w·Σ((p − p_ref)/σ)², with defaults w = 0.2, σ_t = 4 nm and σ_tilt = 0.5 mrad. The same priors are used for
  the single patterns. The Ti displacement is fitted only for single patterns, never for line sums.
* **Depth layers.** For a single pattern of the map, *fit Ti displacement per depth layer* (viewer, default 3
  layers) fits one (u, w) per layer. Thickness and tilt stay at the pattern's fit, and the multislice is
  computed only for that pattern's directions (a few minutes). It reports the χ² of one displacement vs. the
  layers and the correlations.

### Differential QCBED and absorption

Following Nakashima et al. (Science 331, 1583 (2011); the angular difference method of Nakashima & Muddle, PRB 81,
115135 (2010)), the fits can be matched against the lateral gradient of the intensities dI/dθ as well. The gradient
is insensitive to slowly varying inelastic and thermal diffuse scattering.

* **Gradient weight λ** (fit options in the GUI, `FitOptions.gradient_weight`). The cost is
  (1 − λ)·χ²(I) + λ·χ²(dI/dθ).
  * The gradients are central differences (I(+1) − I(−1))/2 along x and y, between pixels of the same disc
    (aperture ≥ 0.5), with Poisson σ² = (M₊ + M₋)/4.
  * Scale and background are solved for the same combined criterion (`linear_scale_combined`).
  * `PatternFitter.chi2_parts` reports both χ².
* **Absorption factor κ = V′/V.**
  * Fitted in the on-the-fly multislice fits (`depth.fit_depth_pattern(fit_absorption=True)`), with κ in
    0–0.25.
  * `Engine.set_absorption` keeps the elastic potentials and rebuilds only the transmission functions.
  * The prefix cache of the slab propagator is keyed by κ.
  * Library fits use the κ the library was built with (builder field "absorption").
* **Depth layers.**
  * All N layers are equally thick: round(t/(N·c)) unit cells each, so the thickness used is N times that
    (`info["layer_thickness_nm"]`, `info["thickness_used_nm"]`).
  * `fit_depth_pattern` fits one displacement first, then N layers, both with the same freedom (κ, tilt
    corrections of ±0.5 mrad, λ).
  * `info` holds both model patterns (`M_single`, `M`) and χ²(I) and χ²(dI) of both stages.
  * In the GUI (compare viewer): "depth layers" (1–8), "fit absorption" and "refine tilt". The result shows
    experiment / one displacement / N layers with normalized residuals.

### 3D sample model and supercell probe propagation (`fit4dstem.supercell`)

* **How the library and depth fits simulate patterns.** The discs are filled with individual plane waves: one
  multislice per incident direction on a 0.75 mrad grid, through one periodic unit cell. Each detector pixel is
  interpolated from the beam intensities of those directions. That is exact for a laterally homogeneous crystal
  as long as the discs don't overlap (here 5.4 mrad radius, 12.2 mrad spacing). A probe through a periodic
  supercell of n×n cells gives the same intensities at its incident directions (λ/(n·a) apart; tested to 10⁻³),
  so its only disadvantage is the coarser angular sampling.
* **`SampleModel`.** A grid of unit-cell columns covering the scanned region plus a margin, aligned with the
  layers. Each column stores thickness, tilt, A-site species (BaTiO3/SrTiO3) and the Ti displacement (u, w) in N
  equally thick layers. It is initialised from per-pattern fits (`from_maps`).
* **`SupercellSimulator`.** Builds a periodic n_sc×n_sc supercell (default 9×9) around a column on the fly.
  * Every column has its own displacements in every layer. A column's potential is the sum of its five rigid
    sublattices (A, Ti, Oₓ, O_y, O_z), each shifted by a phase factor, and equals the engine's potential to 10⁻⁶.
  * Thickness and tilt are those of the central column.
  * The probe (semi-angle α, centred on −tilt) is focused on the central Ti column at the entrance surface.
  * The waves after each layer are cached, so refining a deep layer re-uses the entrance part.
* **`ExperimentInterpolator`.** The experimental pattern at a column centre is the bilinear interpolation of the
  4 nearest probe positions (frames, descan centres and lattices).
* **`refine_region`.** Column by column:
  * thickness: the best of n−1, n, n+1 cells per layer;
  * then a few least-squares iterations of tilt and the N layer displacements;
  * displacements are regularized towards the mean of the 4 neighbouring columns;
  * a tilt change is passed on to the neighbours, weighted by exp(−d²/(2σ²)) with σ = 1.5 cells;
  * optionally the central disc is left out of χ² (`RefineOptions.exclude_central`).
* **Cost.** One propagation through 9×9 columns and 80 nm (432×450 grid, 1200 slices) takes ~3 s; one column
  (~50 propagations) ~2 min on one CPU core.
* **Angular sampling.** The 9×9 supercell samples incident directions every 1.36 mrad. Interpolating the
  detector pixels from that grid costs ~15–20% rms against dense plane waves of a perfect crystal (16×16: ~10%).

### Parametrized ptychographic refinement (`fit4dstem.ptycho`)

After Diederichs et al. (Nat. Commun. 15, 101 (2024)): the potential of the supercell is built from atom positions,
which are functions of a few physical parameters per column. The gradients of the misfit with respect to all of
them come from back-propagating the wave through the multislice (adjoint method, as automatic differentiation
does).

* **Atoms.** R = C + (1 + ε)·r_ref + D_tag·(u, w)_layer per column, with ε the 2D strain tensor (εxx along the
  layers, εyy along the growth direction, εxy).
  * The box of n_sc cells is scaled by the normal strain of the central column; the other columns' strain acts
    on their atoms.
  * SrTiO3 columns start contracted to their own lattice (εyy = −3.1%).
  * Slice potentials are built directly in reciprocal space: Σ_groups F_group(q)·Σ_atoms e^(−2πi q·R), with Peng
    factors, Debye–Waller damping and erf integration along the beam.
* **Tilt.** A phase ramp e^(2πik·r) on the incident probe and the opposite ramp on the exit wave. On the periodic
  grid this is done exactly by propagating the envelope with the Fresnel propagator at q + k (the tilted
  propagator of the paper; no discontinuity at the box edge; tested against explicit ramps).
* **Thickness.** In single unit cells, added in turn to layers 1, 2, …, N, 1, … (`layer_sizes`).
* **Gradients.**
  * The adjoint wave dL/dψ* is propagated back slice by slice; the forward waves are recomputed cell by cell
    from checkpoints.
  * Its overlap with the forward wave gives the potential sensitivity of every slice.
  * That sensitivity is projected onto the atom positions (one matrix product per group), and by the chain rule
    onto (u, w) of every column and layer.
  * The tilt gradient comes from the derivative of the propagators. It is equivalent to the phase-ramp
    sensitivity of the back-propagated wave at the entrance plane minus that at the exit plane.
  * Tested against finite differences.
* **Per probe position** (column centre, experiment interpolated from the 4 nearest probe positions):
  * thickness ±1 cell;
  * L-BFGS with adjoint gradients on the layer displacements of the 3×3 columns around the probe and on the
    tilt, with neighbour-mean regularization and a tilt prior;
  * one damped Gauss–Newton step on the central column's strain (finite differences), with a prior around the
    material's lattice;
  * the tilt change spreads to the neighbours with a Gaussian (σ = 1.5 cells).
* **Cost.** About 9 gradient evaluations of ~11 s each per probe position (432×450 grid, 205 cells, 6 slices
  per cell, 2 cores): ~3.5 min.
* **Strain only acts through dynamical scattering.** Disc positions on the detector are already matched by the
  calibration (measured local disc lattice), so strain changes only the excitation errors and the structure.

### Several epochs, intermixing, GPU clusters

* **Epochs.** `ptycho.refine_epochs` makes several sweeps over the columns, alternating the direction. After every
  sweep all columns are evaluated with the current model, giving χ² per epoch and the rms parameter changes.
* **Intermixing.** The A site keeps its position, but Ba and Sr are swapped.
  * `intermixing_profile` sets the Sr fraction per column: the SrTiO3 layers broadened along the growth
    direction, 10–90% over one unit cell, so a column half a cell from an interface has 90% / 10%.
  * In mixed columns every unit cell along the beam is Ba or Sr by a random (reproducible) draw. To keep this
    affordable, K configurations per layer (default 5) alternate cell by cell.
  * The adjoint gradients include this.
* **GPU clusters (`fit4dstem.hpc`).** `PtychoSupercell(backend="gpu")` keeps waves, potentials and gradients on an
  NVIDIA GPU (cupy); parameters and optimizer stay on the host.
  * `export_job` writes a job folder (and .tar.gz) with config.json, the initial 3D model, the calibration,
    geometry-only libraries (a few kB instead of 0.5 GB) and run.slurm. The GUI has a button for it in the layers
    panel.
  * The region's columns are cut into tiles coloured like a checkerboard. Each epoch is two `srun` phases (one
    colour each), each followed by a merge, then an evaluation (history.json).
  * Tasks are spread over GPUs and nodes, optionally several per A100 through CUDA MPS.
  * `python -m fit4dstem.hpc benchmark config.json` measures the seconds per probe position on the cluster.
    `run-local` runs the whole job without SLURM.

### Direct schedule, tilt starts and the experimental pattern

New jobs use the **direct schedule** (tab 5, *schedule*): the first epoch fits every line in a few segments
(default 4 per line, averaged patterns) only to obtain start values -- the thickness of every column
(segment values interpolated and smoothed) and the tilt as a gradient (a plane fitted robustly to the segment
tilts) -- and assigns SrTiO3 / BaTiO3 from the Z contrast; the Ti displacements start from zero (perfect
crystal). All further epochs work on the final grid (one pattern per column). The former coarse-to-fine
schedule (lines, halves, quarters, ...) remains selectable.

**Tilt starts** (`PtychoOptions.tilt_starts`, dashboard *tilt starts*): per visit, besides the current tilt,
the mirror image (tilt x and the Ti displacement u reversed) and/or tilt x ± an offset are tried; the current
start and the best `tilt_refine_top − 1` screened others are refined, and another start replaces the current
one only if it lowers the misfit by more than `tilt_switch_gain` (1 %). Tilt x and u can compensate each other:
single-pattern fits of 10 Image-21 frames (BaTiO3 layer centres) from three starts ended at tilt x ≈ −6, 0 and
+6 mrad with misfits within a few per cent (best of three vs. a single start: 0.4–2.5 % lower median χ²);
screening without refinement picked the best start in only 5 of 10 cases. Dashboard default: mirror start,
2 refined starts (about twice the time per visit).

**Experimental pattern** (`config["experiment"]`, dashboard *experiment*): `interpolate` -- bilinear
interpolation of the 4 frames around the column (less noise, blurred by up to half a scan step) -- or `nearest`
-- the frame closest to the column, with the simulated probe placed at that frame's position
(`ExperimentInterpolator(mode="nearest")`, `PtychoRefiner.probe_offset`). On the 10 test frames the interpolated pattern gave
a 10 % lower χ² with practically the same parameters (tilt within 0.06 mrad, Ti displacements within 3 pm rms);
default: interpolate.

### Spline schedule: coarse control grid first (`fit4dstem.splinefit`)

Schedule mode `spline` (dashboard default) keeps the start epoch of the direct schedule (perfect crystal,
thickness per column and a gradient tilt from line segments), then runs `spline_epochs` epochs in which the Ti
displacements are **not** free per unit cell but a tensor-product cubic B-spline in (line, column, depth slab):

    uw[j, i, L] = Σ Bj[j, a] · Bi[i, b] · Dz[L, c] · C[a, b, c]

with uniform control spacings `spline_spacing_cells` (default 3 cells across the layers, 4 along them) and
`spline_depth_knots` values along the beam (0 = one per slab; fewer → natural cubic spline in depth). The
spacing is chosen so that the polar vortices of Hevelke et al. (Nat. Commun. 17, 9648 (2026), same sample
family: (4.8 nm BaTiO3 / 2.0 nm SrTiO3)×10, vortex period 6.5–7 nm along the layers, vortices ≈ 3.5 nm, 12 u.c.
BaTiO3) remain representable: a 3.5 nm vortex spans ≈ 2–3 control intervals in both directions (unit test:
a synthetic vortex field is reproduced to < 1.5 pm rms; with twice the spacing the error is > 4× larger).
The neighbouring-slab smoothness (σ 10 pm) is applied as before. The tilt is a 2D cubic B-spline with spacing
`tilt_spacing_frac × tilt_length_nm` and a **high-pass penalty**: Σ |t − G∗t|² / σ², G a Gaussian low-pass
(σ_G = L/4) on the tilt control grid, so tilt variations on length scales below `tilt_length_nm` (default
7 nm, the vortex period; dashboard *tilt length*) cost (`tilt_sigma_mrad`, default 0.2 mrad). This breaks the
tilt-x / u compensation found in the single-pattern fits (mirror minima at ±6 mrad): a vortex can no longer
be imitated by a tilt pattern of the same period.

Each visit fits the control points of a tile (2 × 2 control intervals, checkerboard of two phases as before)
to a **random subset of patterns**: `spline_density` (default 3) patterns per displacement control point, i.e.
a density of 3 / (h_j · h_i) per unit cell (25 % of the columns for 3 × 4 cells), never more than one per
cell; the draw is new for every epoch and tile (seeded by epoch and tile, reproducible on restart) -- a
stochastic subsampling that speeds up the coarse stage and varies the misfit landscape between epochs, which
helps to leave local minima (`spline_density` 0: every `spline_stride`-th line and column instead). L-BFGS on the
control values; the gradient comes from the adjoint gradients of the supercell model by the chain rule
(∂χ²/∂C = Σ Bj Bi Dz ∂χ²/∂uw). The spline state is stored as `models/spline_e<E>.npz`; the model files
contain the evaluated fields. A list `spline_spacings` (one spacing per spline epoch) gives a multilevel
schedule; when the spacing changes, the new control points are least-squares fitted to the current field.
The final epochs (`finest_epochs`) refine Ti displacements and strain per unit cell starting from the spline
values, with the tilt kept fixed (`final_refine_tilt` = False, no tilt starts needed).

Test on Image-21 (CPU; one BaTiO3 layer with its SrTiO3 borders, 14 lines × 18 columns): start = perfect
crystal, smoothed epoch-16 thickness, plane tilt; one visit (6 L-BFGS iterations, 24 patterns, 64 Ti + 56 tilt
control points). Median χ² of 30 columns **not** used in the fit: 12.90 (start) → 11.56, against 11.21 after
16 per-cell epochs of the old schedule -- 80 % of the gain after one visit. The spline field is a smooth,
rotating displacement pattern (rms 5.6 pm) and the tilt stays smooth (rms variation 0.1 mrad, vs 1–1.6 mrad in
epoch 16, where tilt and u compensated each other).

Literature behind the procedure: free-form deformations with cubic B-spline control grids and a
coarse-to-fine control-point hierarchy (Rueckert et al., IEEE TMI 18, 712 (1999); Schnabel et al., MICCAI
2001; multilevel B-splines: Lee, Wolberg & Shin, IEEE TVCG 3, 228 (1997)) -- the control spacing sets the
smallest resolvable feature and acts as an implicit regularizer, refinement to the next level is done by
re-fitting the finer grid to the current field; multigrid / multilevel solvers for ptychography (Fung et al.,
arXiv:1810.05628; MAGPIE, arXiv:2504.10118) -- solve coarse first, then use the result as the start of the fine
problem, which converges faster and avoids local minima; regularized optimization for ptychography (ROP,
arXiv:2005.01530) -- explicit priors to separate parameters the data cannot distinguish.

### GPU cluster via NOMAD (tab 5, `fit4dstem.nomad_hpc`)

1. Open the data set from a NOMAD upload (tab 1), calibrate it (tab 2: lattice, background, full pass) and load the
   libraries (tab 3). Line fits (thickness ramp + tilt field), map fits or the 3D model of step 7 give better start
   values; without them the job starts from a constant thickness.
2. Set the parameters in tab 5 and press *prepare the package and store it in NOMAD*. The job goes into
   `hpc_jobs/<job name>/` of the data set's project (or the project chosen in tab 1). Every request is at most the
   chunk size (32 MB by default): small files are grouped into zips, larger files are stored as numbered parts with
   a manifest (size + SHA-256) and joined again on the cluster.
3. Start it, either **directly from the dashboard** (section 7 of tab 5) or with the command shown:
   * **Directly**: enter the login node, user name and password (and the one-time code, if the cluster asks for
     one) and press *log in and start*. On first contact the dashboard shows the SHA-256 fingerprint of the host key
     and sends nothing until you have compared it with the one published by your computing centre and ticked the
     box. The password is passed to the SSH library (`paramiko`) for this login only; it is never stored, logged or
     written to NOMAD, and the field is cleared afterwards. The start script goes through stdin and runs detached on
     the login node (`nohup setsid`), so closing the dashboard does not stop it; its output is shown while it runs.
     *queue and log* shows the SLURM jobs of the reconstruction and the end of the newest job log; *cancel the job*
     cancels the running job and its queued continuation. In the NOMAD dashboard the password field is used only if
     the page is served through https; `FIT4DSTEM_SSH_ALLOWED` (hosts) and `FIT4DSTEM_SSH_HOSTKEYS` (confirmed
     fingerprints) restrict it further. Without `paramiko` the tab offers to install it (own computer) or names the
     administrators (NOMAD).
   * **From your computer** (PowerShell, cmd, bash or zsh, with `ssh <host>` access to the cluster):

         echo <start script, base64> | ssh hpc "umask 077; mkdir -p ~/fit4dstem_jobs; base64 -di > ...; bash ..."

   The start script deletes itself, keeps the token in `~/fit4dstem_jobs/<job>/.nomad_token` (mode 600), loads the
   modules, fetches the job and the data set (`GET …/raw/…?offset=&length=` in chunks; an interrupted download
   continues; the data set is kept once in `~/fit4dstem_jobs/_data/`; settings, scripts and code are always fetched
   again, so a job stored again with new settings of the same size is not mixed up) and repairs Windows line ends.
   It needs **Python 3.10 to 3.13**: an existing environment with an older Python is moved aside
   (`<venv>.old.<date>`); a new one is made with the first suitable `python3.12`, `python3.11`, … found (after the
   modules are loaded); if the system has none, Python 3.12 is installed into `~/fit4dstem_jobs/_python` with `uv`
   (downloaded from PyPI, checksum verified); if that fails too, the script stops and lists the Python modules of the
   cluster. Missing packages (numpy, scipy, h5py, matplotlib, scikit-image, ase, pyyaml, `cupy-cuda12x`) are
   installed, and the script reports whether cupy sees a GPU. `submit.sh` refuses to submit with a Python older than
   3.10, and every task stops at once with a clear message if cupy cannot use the GPU of its node (no `--gres`,
   missing CUDA module, driver too old for `cupy-cuda12x`). Module scripts may use unset variables: they are loaded
   with `set +u`. All job files are written with Unix line ends, also on Windows. Running the start again resumes:
   finished downloads and epochs are skipped, and nothing is submitted while epochs of the job are still queued.
4. After every epoch the report (`epochs/eNN_<label>/`: maps as `.npy` + `.jpg`, convergence plot, summary, model)
   and `history.json` are pushed to `hpc_jobs/<job name>/results/`. If a compute node cannot reach NOMAD, the next
   epoch or `python -m fit4dstem.hpcjob push config.json` (login node; also run by `./submit.sh`) pushes them.

**Space on the cluster.** With *free the space on the cluster afterwards* (tab 5, on by default), the job ends, once
all epochs are done, with `python -m fit4dstem.hpcjob clean config.json`: it pushes what is still missing, then reads
every result file (all files of `epochs/eNN_*`, `history.json`, `layers.json`) back from NOMAD and compares it with
the one on the cluster, byte by byte; a file that is missing or different is sent again. Only if all epochs are
finished, no job of the reconstruction is still queued and all files are identical, the data are deleted on the
cluster: the epochs, models and records (`epochs/`, `models/`, `updates/`), the inputs of the job (libraries,
calibration, start model: they are in the job folder in NOMAD) and the data set in `~/fit4dstem_jobs/_data/` (kept if
another unfinished job there uses it, or if NOMAD does not have it with the same size). Settings, scripts, code and
logs stay, and `cleaned.json` records it. Otherwise nothing is deleted, and the log says why. A finished job is not
computed again when it is started again (unless its settings change, or `cleaned.json` is deleted). For a job that is
already finished (also one of an older version), use *delete data of the job* in section 7. The Python environment
(several GB, `~/venvs/fit4dstem` by default) stays for the next job; pip and uv keep no download caches.

**Token for the cluster.** The dashboard makes one for the job: a personal access token limited to uploads
(`uploads:read`, `uploads:write`; NOMAD ≥ 1.4.3), else an app token, each valid for up to *token valid (days)* or the
maximum the NOMAD allows. If the dashboard's own token may not create others, that token is used itself if it lives
long enough; otherwise the tab explains how to make a personal access token in NOMAD (profile menu > Settings >
Tokens) and paste it into *token for the cluster*. The token is only part of the start script, never stored in NOMAD:
do not share the command. Storing waits while NOMAD still processes the previous files of the upload (NOMAD answers
at once and refuses further files until its background process has finished).

**Two things at a time.** Work on NOMAD and the cluster (storing the job, starting it, queue, cancel, storing
calibrations and libraries in NOMAD, pushing files, downloads) runs in its own thread with its own progress bar and
stop button (*NOMAD, cluster*), next to the computations on the data (*computation here*); each of the two runs one
thing at a time.

### Background between the discs

`calibration.background` estimates the diffuse background from the pixels between the discs (mask margin
`bg_margin`):

* **smooth**: Gaussian normalized convolution (σ = `bg_sigma`; cross-validated choice in tab 2);
* **radial**: B(r, φ) = s₀(r) + Σₘ sₘ(r)·cos/sin(mφ) with cubic B-splines in r (knot spacing σ) and a
  second-difference roughness penalty (P-spline), so the model stays smooth where no free pixel constrains it
  (inside and between close discs, near the centre). The earlier piecewise-linear version ignored σ and could
  produce sharp features there;
* **penalty for negative counts** (`bg_neg_penalty`, tab 2): pixels (also inside the discs) where data −
  background is negative by more than `bg_neg_tolerance` Poisson σ enter the fit with this weight and the data as
  target (iteratively reweighted), so the background does not exceed the data in the dark parts of the discs.
  Without it, the background of the Image-21 patterns exceeds the data in about 45 % of the disc pixels; with a
  penalty of 10 in about 20 % (mostly within the noise), and its share of the counts drops from about 45 % to 25 %.

The complete calibration (settings and the maps of beam position, lattice, counts) is saved as
`<name>.f4dcal.npz` (`Calibration.save` / `Calibration.load`, JSON + arrays, no pickle) and, in the dashboard,
stored in the NOMAD project chosen in tab 1; *list* / *load calibration* in tab 2 find stored calibrations here
and in the NOMAD projects (selected project, project of the data set).

### Smoothness of the Ti displacement along the beam

With several depth layers, a layer displacement that the data do not determine can wander. All multi-layer fits
(`ptycho` / the GPU job, `supercell.refine_cell`, `depth.fit_depth_pattern`, `depth.fit_depth`,
`transfer.fit_layers_transfer`) therefore have a penalty that pulls neighbouring layers of a column slightly
towards equal values: `Σ_L |uw_{L+1} − uw_L|² / σ²` with the same weight as the other priors (`n_pixels / 100`);
σ = 10 pm by default (`PtychoOptions.sigma_depth_pm`, `RefineOptions.sigma_depth_pm`, `sigma_depth_pm=` of the
depth fits; dashboard: *layer smoothness σ*, 0 = off). Differences that the data support clearly survive; layers
without information follow their neighbours.

### Coarse-to-fine refinement of a whole field of view (`fit4dstem.hpcjob`)

`hpcjob.export_job` writes a job folder for a SLURM GPU cluster. `submit.sh` submits one job that runs the epochs
one after the other (`run_epoch.slurm`), so the whole time limit (`slurm.time`, e.g. 3 days) is used and there is one
queue wait per job rather than per epoch:

* 15 min before the limit (`slurm.signal_seconds`, via `#SBATCH --signal=B:USR1@…`) the job submits its
  continuation (`--dependency=afterany:<this job>`, so it starts only after this one has ended) and goes on working
  until SLURM stops it. The continuation picks up the interrupted epoch where it stopped, because every finished
  segment is already on disk; only the segments in progress at that moment are refined again.
* A new epoch is not started with less than 20 min left (`slurm.min_start_seconds`, for the start-up cost). An
  epoch that does not fit completely is still started, because the remaining time is used either way.
* `slurm.epochs_per_job` > 0 limits the epochs per job (1 = the previous one-job-per-epoch chain). At most
  `slurm.max_continuations` (30) jobs follow each other automatically.
* If an epoch fails, no continuation is submitted (the job is renamed `…_STOPPED`). Stop a running reconstruction
  with `scancel` of the job and of its queued continuation (`squeue -u $USER`).
* SLURM e-mails come per job (END, FAIL). The job name is updated after each epoch to show the last finished epoch
  and its χ², and the job log lists all epochs so far.

1. **Epoch 1, one averaged pattern per line.** A line is a row of unit-cell columns parallel to the layers. Its
   pattern is the descan-aligned average of all its probe positions.
   * Which lines are SrTiO3 comes from the Z contrast: SrTiO3 keeps more counts on the detector, because Ba
     scatters more beyond it. The line profile of the total counts, without the thickness trend, is fitted by a
     square-wave layer model (period, share, phase); then the Ba/Sr intermixing profile is applied.
   * Every line is also refined as BaTiO3 and as SrTiO3 (thickness, tilt, strain, N-layer Ti displacement).
     These χ² values are only a check: they are not decisive, because thickness, tilt and strain compensate.
2. **Epochs 2, 3, …** Every line is split into 2, 4, 8, … segments. Each segment starts from its parent's values
   and is refined with tied parameters (gradients summed over its columns) against its own average pattern.
3. **Finest epochs.** One interpolated pattern per column, with the 3×3 refinement of `ptycho`.

Every epoch writes `epochs/eNN_<label>/`: maps of thickness, tilt, Ti displacement per layer, strain, SrTiO3 fraction
and χ² (`.npy` and `.jpg`), `convergence.jpg`, `summary.json` and the model. An e-mail is sent if the nodes have
`mail`.

**Restarting.** Every finished segment is appended at once to a record file of its phase. A restarted phase (any
number of tasks) replays the records and skips what was done; merges replay the records onto the model.
`submit.sh` starts at the first epoch without a report. So after a crash or the last epoch, run `./submit.sh`
again (with more `finest_epochs` in config.json to continue further).

### Layer transfer matrices (`fit4dstem.transfer`)

At a fixed layer thickness, a layer with displacement (u, w) acts linearly on the diffracted beams of each incident
direction. `LayerTransfer` computes these matrices with the multislice, using every beam of a basis as input
(exact inside the layer), on a (u, w) grid. A stack is then the product S_N ⋯ S_1 e₀, and displacements between
grid points are interpolated bicubically (10 pm steps: 1–3% intensity error). `fit_layers_transfer` fits one
displacement and then N layers. In the GUI, choose method → "precomputed layer transfer matrices".

Measured for 80 nm BaTiO3 [100] at 60 kV with 4 layers and 421 directions (`transfer.benchmark`), the method is
neither more accurate nor faster here than the exact multislice:

| interface basis | rms intensity error | one layer matrix (2 CPU cores) |
|---|---|---|
| 69 beams (\|g\| ≤ 1.2 Å⁻¹) | 6.9% | 8 min |
| 137 beams (\|g\| ≤ 1.6 Å⁻¹) | 5.2% | 16 min |

* **Why the error:** the exit wave of a thick crystal channels on the atom columns and has a broad spectrum, so
  truncating the basis between the layers costs accuracy.
* **Why the cost:** a 7×7 (u, w) grid takes hours, while the exact stack multislice takes ~20 s per evaluation.
* **When it pays off:** on a GPU, at higher voltage or for lighter crystals (fewer beams), or when one grid serves
  many fits with the same direction window and layer thickness.
* **Check:** with the full band limit as basis, the matrix product reproduces the multislice to < 10⁻⁴.

### Monotonic pixels first (steps 5, 6)

A detector pixel belongs to one disc (fixed g) and one incident direction. Its excitation error s_g changes with
the crystal tilt. `fit4dstem.monotonic` asks which pixels pin a parameter down without nearby local minima:

* **Step 5, Bloch-wave analysis.** abTEM Bloch waves of BaTiO3 for the directions around the line results and
  thicknesses 0–150 nm (one diagonalization per direction, about 0.1 s). For the strongest discs (default 35)
  three scores are computed:
  * thickness: the length of the monotonic stretch of I(t) around the current thickness, after a 2 nm
    smoothing, with full score at ≥ 15 nm;
  * tilt: the monotonicity of I when the direction is moved ±3 mrad along g, i.e. when s_g changes;
  * after the thickness is known, u and w: the monotonicity of I over ±40 pm (9 structures each).

  No pixel is monotonic over 0–150 nm at 60 kV. The curves have 20–30 extrema, so the thickness score measures
  the stretch around the estimate.
* **Step 6, annealed weights.** Each pixel's weight is 1 + α·score. The first stage is strongly weighted
  (α = 9 for thickness/tilt, 30 for u/w) and picks the best of several starts, including a thickness ladder of
  ±6/12/20 nm. Each later stage starts from the previous solution with a smaller α (9 → 3 → 1 → 0; 30 → 3 → 0).
  A stage is accepted only when the unweighted reduced χ² does not get worse.
* **Bins.** The scan is first binned (default 4 horizontal × 1 vertical). The bins are fitted for thickness and
  tilt (u = w = 0), then the displacement monotonicity is computed, then u, w (with thickness and tilt held
  near the bin result). Finally the bins are dissolved, and every single pattern is refined from its bin with
  priors towards it.
* **Sign check.** In thick BaTiO3 the sign of the displacement changes χ² by only ~1 %. After the u, w stage,
  every bin is therefore refitted from (−u, w), (u, −w) and (−u, −w), and the lowest cost is kept.
* **Pure layers.** A square wave of the layer period is fitted to the line results, with the SrTiO3 share and
  phase free and blurred by a Gaussian for the probe (`constraints.LayerModel`), then set to 0/1. It is the
  prior for the SrTiO3 fraction f (σ_f = 0.15), so mixtures remain only at the interfaces.

A library for crystal tilts around T is centred on the incident directions −T (the direction relative to the
crystal is pixel direction − tilt; `multislice.library_centre_for_tilt`). The builder takes the crystal tilt.

**Disc feature size** is an additional figure of merit. It is √(V/D), with V the variance of the pixels about
their disc mean and D the mean squared difference of adjacent pixels. Both are corrected for Poisson noise, so
the measure is unbiased for single patterns. Thin crystals give slowly varying discs (large values), thick
crystals fine detail. The cost is multiplied by 1 + w·ln²(L_model/L_data) (option *feature-size weight*, default
10). **Compare data and model** shows any pattern of the map or any line sum next to its fitted model, with the
residual, χ² and both feature sizes.

## Validation (synthetic data, `examples/run_synthetic.py`)

The test data set is a [100] cross-section of a (BaTiO₃)₁₂/(SrTiO₃)₅ superlattice with a vortex-like
displacement field (±20 pm), a thickness wedge (24–34 nm), bending, descan, ±0.06 mrad field deflections at the
interfaces, a 2 % shorter c-axis in SrTiO₃, energy-filter-like distortions, background and Poisson noise
(2·10⁵ electrons per pattern). It is a 28 × 20 scan with 128² pixels at 0.6 mrad/px and α = 4 mrad, run on 2 CPU
cores.

![synthetic example](docs/synthetic_example.png)

| quantity | rms error vs. truth | Cramér–Rao σ (median) |
|---|---|---|
| thickness | 0.05 nm | 0.03 nm |
| tilt (x, y) | 0.02 mrad | 0.014 mrad |
| Ti displacement u, w | 0.19, 0.20 pm | 0.14, 0.15 pm |
| BaTiO₃/SrTiO₃ classification | 0 of 560 wrong | |
| strain ε_yy in SrTiO₃ (true −0.020) | −0.0199 ± 0.0005 (model-based lattice) | ±0.0037 with edge detection only |
| beam deflection (step ±0.06 mrad) | 0.012 mrad | 0.04 mrad with edge detection only |
| distortion (non-linear part, detector corners) | 0.2 px (model-based) | 1.4 px with edge detection only |

The NXem file passes `pynxtools` validation. The measurement ELN parses in NOMAD 2.0 with the plugin, and the
workflow archive loads as a valid `workflow2`. The map fit (neighbour seeding, model-based lattice refinement, one
refinement pass) takes about 1.2 s per pattern on one core; multithreading and scan binning are available.

## Practical settings (60 kV)

From the CBED information study that led to this tool:

* **Convergence semi-angle:** α ≈ 4 mrad. It must stay below half the 100 disc spacing (6.1 mrad).
* **Detector:** an electron-counting detector with ≈ 0.6–1.2 mrad per pixel.
* **Recorded angle:** at least ±60–75 mrad.
* **Dose:** sum patterns of homogeneous regions to about 10⁶ electrons.

Libraries for the [110] zone (g ≤ 1.2 Å⁻¹, directions to 7 mrad, 7 × 7 displacements, up to 50 nm) take
about 30 min per material on a laptop and need about 0.5 GB. A ⟨100⟩ library to 14 mrad (tilts up to ~9 mrad,
0.75 mrad steps) takes about 60 min and 1.4 GB in memory per material. Fits interpolate only the part of the
direction grid that a pattern needs, so wide libraries are not slower to fit.

## Limitations

* **Thermal diffuse scattering (TDS)** enters only as Debye–Waller damping, an absorptive potential and the
  fitted background. TDS inside the discs is not modelled.
* **Interface columns** of mixed composition are approximated as an incoherent mixture of the two libraries.
* The **absolute** Ti displacement is limited by the potential model to about 1 pm, while relative changes are
  more precise.
* **Depth profiles** are only weakly determined: the slab displacements are about an order of magnitude less
  precise than the mean.
* The **field map** is a projection along the beam.

## Repository layout

```
fit4dstem/        package: io (lazy readers, NOMAD range reads), calibration, multislice (engine, libraries),
                  fitting (pattern + map fits), strain, reference (descan, field), depth, nxem, eln, app, plots,
                  convert (Nion export -> NXem, CLI nion2nxs)
fit4dstem_nomad/  NOMAD plugin: dashboard (Solara) and ELN schema (ELNFourDSTEMMeasurement)
webapp/           stand-alone Solara app
notebooks/        fit4dstem_app.ipynb (Jupyter / Voilà), 00_download_github_repo.ipynb
examples/         run_synthetic.py (end-to-end example)
tests/            pytest suite
docs/             figures
```

## License

BSD 3-Clause License, © 2026 Christoph T. Koch. See [LICENSE](LICENSE).
