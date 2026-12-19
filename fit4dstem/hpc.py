# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Run the parametrized ptychographic refinement of a 3D sample model on a GPU cluster (SLURM).

A job folder holds everything the cluster needs: config.json (paths, simulator, options, decomposition, SLURM
settings), the initial model (model_e0.npz), the calibration (calibration.pkl), geometry-only libraries (a few kB:
reflections, g vectors, direction axis) and run.slurm.  The experimental data set is referenced by path.

Parallelization: the columns of the region are cut into tiles of tile_cells x tile_cells columns, coloured like a
checkerboard.  Every epoch runs in two phases (colour 0, colour 1); in a phase every task (one or more per GPU)
refines its share of the tiles of that colour independently (the 9 x 9 supercells of neighbouring tiles of the
same colour are refined at the same time; each probe position changes only the 3 x 3 columns around it, and a
tile keeps only the changes of its own columns), then a merge step writes the new model.  After each epoch every
column is evaluated with the current model (chi2 per epoch, history.json).

Command line (run by run.slurm; task / number of tasks / GPU from SLURM_PROCID, SLURM_NTASKS, SLURM_LOCALID):

    python -m fit4dstem.hpc phase config.json --epoch E --phase P
    python -m fit4dstem.hpc merge config.json --epoch E --phase P
    python -m fit4dstem.hpc evaluate config.json --epoch E
    python -m fit4dstem.hpc merge-eval config.json --epoch E
    python -m fit4dstem.hpc status config.json            # history
    python -m fit4dstem.hpc benchmark config.json         # seconds per probe position on this GPU
    python -m fit4dstem.hpc run-local config.json --tasks 2   # the whole job without SLURM (tests, small regions)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import time
from dataclasses import asdict

import numpy as np

from . import crystal as cr
from . import fitting as fm
from . import io as fio
from . import multislice as ms
from . import ptycho as pt
from . import supercell as sc

MODEL_FIELDS = ("t_nm", "tilt", "uw", "sto", "strain", "x_sr")


# ---------------------------------------------------------------------------------------------- model files
def save_model(path, sm):
    arrays = {k: getattr(sm, k) for k in MODEL_FIELDS if getattr(sm, k, None) is not None}
    meta = dict(scan_shape=list(sm.scan_shape), step_nm=sm.step_nm, a_nm=sm.a_nm, angle_deg=sm.angle_deg,
                p0=sm.p0, s0=sm.s0, info={k: (list(v) if isinstance(v, tuple) else v) for k, v in sm.info.items()
                                          if isinstance(v, (int, float, str, list, tuple))})
    tmp = str(path) + ".part.npz"
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)


def load_model(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    sm = sc.SampleModel(tuple(meta["scan_shape"]), meta["step_nm"], meta["a_nm"], meta["angle_deg"], meta["p0"],
                        meta["s0"], z["t_nm"], z["tilt"], z["uw"], z["sto"].astype(bool), info=meta.get("info", {}))
    for k in ("strain", "x_sr"):
        setattr(sm, k, z[k] if k in z.files else None)
    return sm


# ---------------------------------------------------------------------------------------------- decomposition
def tiles(cells, tile_cells):
    """{(tj, ti): [cells]} and the colour of every tile ((tj + ti) % 2)."""
    out = {}
    for (j, i) in cells:
        out.setdefault((j // tile_cells, i // tile_cells), []).append((j, i))
    return out


def share(tile_dict, colour, task, ntasks):
    """Tiles of one colour for one task (greedy balance by the number of columns)."""
    ts = sorted([k for k in tile_dict if (k[0] + k[1]) % 2 == colour], key=lambda k: -len(tile_dict[k]))
    load = [0] * ntasks
    mine = []
    owner = {}
    for k in ts:
        t = int(np.argmin(load))
        owner[k] = t
        load[t] += len(tile_dict[k])
    for k in sorted(owner):
        if owner[k] == task:
            mine.append(k)
    return mine


# ---------------------------------------------------------------------------------------------- setup
def _slurm_ids(args):
    task = int(os.environ.get("SLURM_PROCID", getattr(args, "task", 0) or 0))
    ntasks = int(os.environ.get("SLURM_NTASKS", getattr(args, "ntasks", 1) or 1))
    local = int(os.environ.get("SLURM_LOCALID", task))
    return task, ntasks, local


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    cfg["_dir"] = os.path.dirname(os.path.abspath(path))
    return cfg


def _p(cfg, name):
    return name if os.path.isabs(name) else os.path.join(cfg["_dir"], name)


def setup(cfg, model_path, local_rank=0):
    """Data set, calibration, detector model, simulator and refiner for one task."""
    s = cfg["simulator"]
    backend = s.get("backend", "cpu")
    if backend == "gpu":
        try:
            import cupy
            found = cupy.cuda.runtime.getDeviceCount()
        except Exception as e:                                                  # noqa: BLE001
            raise RuntimeError(
                "a GPU was requested, but cupy cannot use one on %s (%s). Usual reasons: the job did not get a GPU "
                "(--gres), the CUDA module is missing, or this cupy needs a newer GPU driver than the node has "
                "(cupy-cuda12x: driver for CUDA 12)." % (os.uname().nodename, str(e).splitlines()[0][:200])) from None
        if not found:
            raise RuntimeError("a GPU was requested, but none is visible on %s (CUDA_VISIBLE_DEVICES=%s)"
                               % (os.uname().nodename, os.environ.get("CUDA_VISIBLE_DEVICES", "")))
        ngpu = int(cfg.get("slurm", {}).get("gpus_per_node", found) or 1)
        cupy.cuda.Device(local_rank % max(min(ngpu, found), 1)).use()
    ds = fio.open_dataset(_p(cfg, cfg["dataset"]))
    with open(_p(cfg, cfg["calibration"]), "rb") as f:
        cal = pickle.load(f)
    libs = {k: ms.Library.load(_p(cfg, v)) for k, v in cfg["libraries"].items()}
    model = fm.DetectorModel(libs, cal)
    mats = tuple(cr.MATERIALS[m] for m in s["materials"])
    sim = pt.PtychoSupercell(mats, s["zone"], s["energy_eV"], n_sc=s["n_sc"], px_per_cell=tuple(s["px_per_cell"]),
                             slices_per_cell=s["slices_per_cell"], B=s.get("B"), absorption=s["absorption"],
                             alpha_mrad=s["alpha_mrad"], backend=backend)
    sm = load_model(model_path)
    opt = pt.PtychoOptions(**cfg["options"])
    exp = sc.ExperimentInterpolator(ds, cal, model, mode=cfg.get("experiment", "interpolate"))
    return sm, pt.PtychoRefiner(sim, sm, exp, model, opt)


def region_cells(cfg, sm):
    cells = sorted(sm.cells_in(tuple(cfg["region"])))
    stride = int(cfg.get("visit_stride", 1))
    if stride > 1:
        cells = [(j, i) for (j, i) in cells if j % stride == 0 and i % stride == 0]
    return cells


def model_path(cfg, epoch, phase=None):
    """Model after (epoch, phase); phase None: after the epoch (= phase 1)."""
    if epoch == 0:
        return _p(cfg, cfg["model"])
    ph = 1 if phase is None else phase
    return _p(cfg, f"models/model_e{epoch}_p{ph}.npz")


def _input_model(cfg, epoch, phase):
    if phase == 0:
        return model_path(cfg, epoch - 1)
    return model_path(cfg, epoch, 0)


# ---------------------------------------------------------------------------------------------- steps
def run_phase(cfg, epoch, phase, task, ntasks, local=0, log=print):
    sm, ref = setup(cfg, _input_model(cfg, epoch, phase), local)
    cells = region_cells(cfg, sm)
    td = tiles(cells, int(cfg.get("tile_cells", 8)))
    mine = share(td, phase, task, ntasks)
    t0 = time.time()
    out = dict(cells=[], uw=[], tilt=[], t_nm=[], strain=[], chi2=[], chi2_start=[])
    owned = set()
    for k in mine:
        cs = td[k] if epoch % 2 == 1 else list(reversed(td[k]))
        owned.update(td[k])
        for (j, i) in cs:
            r = ref.refine(j, i)
            out["chi2"].append(r["chi2"])
            out["chi2_start"].append(r["chi2_start"])
            log(f"[task {task}] epoch {epoch} phase {phase} column ({j}, {i}): chi2 {r['chi2_start']:.3f} -> "
                f"{r['chi2']:.3f} ({r['seconds']:.1f} s)")
    # owned columns of the tiles plus the 3x3 neighbourhoods changed by the visits (inside the own tiles only)
    for (j, i) in sorted(owned):
        out["cells"].append((j, i))
        out["uw"].append(sm.uw[j, i])
        out["tilt"].append(sm.tilt[j, i])
        out["t_nm"].append(sm.t_nm[j, i])
        out["strain"].append(sm.strain[j, i])
    os.makedirs(_p(cfg, "updates"), exist_ok=True)
    np.savez(_p(cfg, f"updates/e{epoch}_p{phase}_t{task}.npz"), cells=np.array(out["cells"], int).reshape(-1, 2),
             uw=np.array(out["uw"]), tilt=np.array(out["tilt"]), t_nm=np.array(out["t_nm"]),
             strain=np.array(out["strain"]), chi2=np.array(out["chi2"]), chi2_start=np.array(out["chi2_start"]),
             seconds=time.time() - t0)


def merge(cfg, epoch, phase, log=print):
    sm = load_model(_input_model(cfg, epoch, phase))
    files = sorted(glob.glob(_p(cfg, f"updates/e{epoch}_p{phase}_t*.npz")))
    n = 0
    for f in files:
        z = np.load(f)
        for a, (j, i) in enumerate(z["cells"]):
            sm.uw[j, i], sm.tilt[j, i], sm.t_nm[j, i], sm.strain[j, i] = z["uw"][a], z["tilt"][a], z["t_nm"][a], \
                z["strain"][a]
            n += 1
    os.makedirs(_p(cfg, "models"), exist_ok=True)
    save_model(model_path(cfg, epoch, phase), sm)
    log(f"merged epoch {epoch} phase {phase}: {len(files)} task files, {n} columns")


def run_evaluate(cfg, epoch, task, ntasks, local=0):
    sm, ref = setup(cfg, model_path(cfg, epoch), local)
    cells = sorted(sm.cells_in(tuple(cfg["region"])))[task::ntasks]
    per, _ = pt.evaluate_all(ref, cells) if cells else ({}, 0.0)
    os.makedirs(_p(cfg, "updates"), exist_ok=True)
    with open(_p(cfg, f"updates/eval_e{epoch}_t{task}.json"), "w") as f:
        json.dump({f"{j},{i}": v for (j, i), v in per.items()}, f)


def merge_eval(cfg, epoch, log=print):
    per = {}
    for f in glob.glob(_p(cfg, f"updates/eval_e{epoch}_t*.json")):
        with open(f) as fh:
            per.update(json.load(fh))
    vals = np.array(list(per.values())) if per else np.array([np.nan])
    hpath = _p(cfg, "history.json")
    hist = []
    if os.path.exists(hpath):
        with open(hpath) as fh:
            hist = json.load(fh)
    hist = [h for h in hist if h["epoch"] != epoch]
    hist.append(dict(epoch=epoch, chi2_mean=float(np.nanmean(vals)), chi2_median=float(np.nanmedian(vals)),
                     columns=len(per), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    hist.sort(key=lambda h: h["epoch"])
    with open(hpath, "w") as fh:
        json.dump(hist, fh, indent=1)
    np.savez(_p(cfg, f"models/chi2_e{epoch}.npz"), keys=np.array(list(per.keys())), chi2=vals)
    log(f"epoch {epoch}: mean reduced chi2 {hist[-1]['chi2_mean']:.4f} (median {hist[-1]['chi2_median']:.4f}, "
        f"{len(per)} columns)")


def benchmark(cfg, local=0, n=2, log=print):
    """Seconds per probe position (refinement of one column) on this device."""
    sm, ref = setup(cfg, _p(cfg, cfg["model"]), local)
    cells = region_cells(cfg, sm)
    mid = cells[len(cells) // 2: len(cells) // 2 + n]
    t0 = time.time()
    for (j, i) in mid:
        ref.refine(j, i)
    s = (time.time() - t0) / len(mid)
    log(f"{s:.1f} s per probe position; {len(region_cells(cfg, sm))} positions per epoch -> "
        f"{s * len(region_cells(cfg, sm)) / 3600:.1f} device-hours per epoch")
    return s


def run_local(cfg, tasks=1, log=print):
    """The whole job in this process (no SLURM): epoch 0 evaluation, then phases, merges and evaluations."""
    E = int(cfg["epochs"])
    os.makedirs(_p(cfg, "models"), exist_ok=True)
    for t in range(tasks):
        run_evaluate(cfg, 0, t, tasks)
    merge_eval(cfg, 0, log)
    for e in range(1, E + 1):
        for ph in (0, 1):
            for t in range(tasks):
                run_phase(cfg, e, ph, t, tasks, log=log)
            merge(cfg, e, ph, log)
        for t in range(tasks):
            run_evaluate(cfg, e, t, tasks)
        merge_eval(cfg, e, log)


# ---------------------------------------------------------------------------------------------- export
SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes={nodes}
#SBATCH --ntasks-per-node={tasks_per_node}
#SBATCH --gres=gpu:{gpu_type}:{gpus_per_node}
#SBATCH --cpus-per-task={cpus_per_task}
#SBATCH --mem-per-cpu={mem_per_cpu}
#SBATCH --time={time}
{partition_line}{account_line}#SBATCH --output=logs/%x_%j.out
# fit4dstem: parametrized ptychographic refinement of a 3D sample model ({n_cells} columns, {epochs} epochs,
# {ntasks} tasks = {nodes} node(s) x {gpus_per_node} GPU(s) x {tasks_per_gpu} task(s) per GPU)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs models updates
{env_setup}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
if [ {tasks_per_gpu} -gt 1 ]; then
  # several processes share a GPU: CUDA multi-process service, one daemon per node
  srun --ntasks-per-node=1 --overlap bash -c 'export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID; \\
       export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID; nvidia-cuda-mps-control -d' || true
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID
fi
CFG=config.json
START=${{START_EPOCH:-1}}
if [ "$START" -le 1 ] && [ ! -f history.json ]; then
  srun python -m fit4dstem.hpc evaluate $CFG --epoch 0
  srun -n 1 -N 1 --overlap python -m fit4dstem.hpc merge-eval $CFG --epoch 0
fi
for E in $(seq $START {epochs}); do
  for PH in 0 1; do
    srun python -m fit4dstem.hpc phase $CFG --epoch $E --phase $PH
    srun -n 1 -N 1 --overlap python -m fit4dstem.hpc merge $CFG --epoch $E --phase $PH
  done
  srun python -m fit4dstem.hpc evaluate $CFG --epoch $E
  srun -n 1 -N 1 --overlap python -m fit4dstem.hpc merge-eval $CFG --epoch $E
done
python -m fit4dstem.hpc status $CFG
"""

README_TEMPLATE = """# fit4dstem GPU job: parametrized ptychographic refinement

Region: scan pixels {region} of {dataset_name} ({n_cells} unit-cell columns, model {model_shape}).

1. Copy this folder to the cluster and put the data set where config.json says ("dataset": "{dataset}"); paths
   are relative to this folder unless absolute.
2. Python environment with fit4dstem (branch with fit4dstem.hpc) and cupy for CUDA 12:
       pip install "fit4dstem[gpu] @ git+https://github.com/christophys/fit4DSTEM@<branch>"   (or: pip install -e .)
   and put the activation into config.json -> slurm.env_setup (re-export with export_job, or edit run.slurm).
3. Calibrate the run time on one GPU:   python -m fit4dstem.hpc benchmark config.json
4. Submit:                              sbatch run.slurm
   Resume after an interruption:        START_EPOCH=<next epoch> sbatch run.slurm
5. Progress:  history.json (chi2 per epoch), models/model_e<E>_p1.npz (model after epoch E; load with
   fit4dstem.hpc.load_model), logs/.

Estimated time: {estimate}
"""


def export_job(job_dir, dataset, cal, libraries, sm, region, simulator, options, epochs=5, tile_cells=8,
               visit_stride=1, slurm=None, seconds_per_visit=None, dataset_name=None):
    """Write a job folder (and job_dir.tar.gz) for the cluster.

    dataset: path of the data set on the cluster (relative to the job folder or absolute); cal: calibration object;
    libraries: {name: multislice.Library} (stored geometry-only); sm: initial supercell.SampleModel (with strain,
    x_sr); region: (y0, y1, x0, x1) scan pixels; simulator: dict of PtychoSupercell arguments (+ "materials" names,
    "backend"); options: PtychoOptions or dict; slurm: dict (nodes, gpus_per_node, tasks_per_gpu, gpu_type,
    cpus_per_task, mem_per_cpu, time, partition, account, env_setup, job_name)."""
    import tarfile
    os.makedirs(job_dir, exist_ok=True)
    sl = dict(nodes=1, gpus_per_node=4, tasks_per_gpu=4, gpu_type="a100", cpus_per_task=2, mem_per_cpu="4G",
              time="24:00:00", partition="", account="", env_setup="# source ~/miniconda3/bin/activate fit4dstem",
              job_name="fit4dstem-ptycho")
    sl.update(slurm or {})
    ntasks = sl["nodes"] * sl["gpus_per_node"] * sl["tasks_per_gpu"]
    if sm.strain is None:
        sm.strain = pt.initial_strain(sm, tuple(cr.MATERIALS[m] for m in simulator["materials"]))
    if getattr(sm, "x_sr", None) is None:
        sm.x_sr = pt.intermixing_profile(sm, 1.0)
    save_model(os.path.join(job_dir, "model_e0.npz"), sm)
    with open(os.path.join(job_dir, "calibration.pkl"), "wb") as f:
        pickle.dump(cal, f)
    libfiles = {}
    for k, lib in libraries.items():
        fn = f"geometry_{k}.h5"
        lib.geometry_only().save(os.path.join(job_dir, fn))
        libfiles[k] = fn
    opt = asdict(options) if not isinstance(options, dict) else dict(options)
    cfg = dict(version=1, dataset=dataset, calibration="calibration.pkl", libraries=libfiles, model="model_e0.npz",
               region=[int(v) for v in region], simulator=dict(simulator, backend=simulator.get("backend", "gpu")),
               options=opt, epochs=int(epochs), tile_cells=int(tile_cells), visit_stride=int(visit_stride),
               slurm=sl)
    with open(os.path.join(job_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    cells = sm.cells_in(tuple(region))
    n_visits = len([c for c in cells if visit_stride <= 1 or (c[0] % visit_stride == 0 and c[1] % visit_stride == 0)])
    if seconds_per_visit:
        h = n_visits * seconds_per_visit / ntasks / 3600 * 1.15
        est = (f"about {h:.1f} h per epoch with {ntasks} tasks at {seconds_per_visit:.0f} s per probe position "
               f"({n_visits} positions per epoch); run `benchmark` on the cluster to replace this guess")
    else:
        est = "run `python -m fit4dstem.hpc benchmark config.json` on one GPU"
    with open(os.path.join(job_dir, "run.slurm"), "w") as f:
        f.write(SLURM_TEMPLATE.format(
            job_name=sl["job_name"], nodes=sl["nodes"], tasks_per_node=sl["gpus_per_node"] * sl["tasks_per_gpu"],
            gpu_type=sl["gpu_type"], gpus_per_node=sl["gpus_per_node"], cpus_per_task=sl["cpus_per_task"],
            mem_per_cpu=sl["mem_per_cpu"], time=sl["time"],
            partition_line=f"#SBATCH --partition={sl['partition']}\n" if sl["partition"] else "",
            account_line=f"#SBATCH --account={sl['account']}\n" if sl["account"] else "",
            n_cells=len(cells), epochs=int(epochs), ntasks=ntasks, tasks_per_gpu=sl["tasks_per_gpu"],
            env_setup=sl["env_setup"]))
    with open(os.path.join(job_dir, "README.md"), "w") as f:
        f.write(README_TEMPLATE.format(region=list(region), dataset=dataset, dataset_name=dataset_name or dataset,
                                       n_cells=len(cells),
                                       model_shape=list(sm.shape), estimate=est))
    tar = job_dir.rstrip("/") + ".tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(job_dir, arcname=os.path.basename(job_dir.rstrip("/")))
    return tar, cfg


# ---------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fit4dstem.hpc")
    ap.add_argument("command", choices=["phase", "merge", "evaluate", "merge-eval", "status", "benchmark",
                                        "run-local"])
    ap.add_argument("config")
    ap.add_argument("--epoch", type=int, default=0)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--tasks", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    task, ntasks, local = _slurm_ids(a)
    if a.command == "phase":
        run_phase(cfg, a.epoch, a.phase, task, ntasks, local)
    elif a.command == "merge":
        merge(cfg, a.epoch, a.phase)
    elif a.command == "evaluate":
        run_evaluate(cfg, a.epoch, task, ntasks, local)
    elif a.command == "merge-eval":
        merge_eval(cfg, a.epoch)
    elif a.command == "status":
        p = _p(cfg, "history.json")
        print(open(p).read() if os.path.exists(p) else "no history yet")
    elif a.command == "benchmark":
        benchmark(cfg, local)
    elif a.command == "run-local":
        run_local(cfg, a.tasks)


if __name__ == "__main__":
    main()
