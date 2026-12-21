# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Starting cluster jobs from the dashboard: the SSH session of the HPC block shared by the dashboards
(:mod:`emingest.hpc_ssh`), with the job folder and SLURM job names of fit4DSTEM."""
from __future__ import annotations

import re

from emingest.hpc_ssh import Cluster as _Cluster
from emingest.hpc_ssh import SubmitError, UnknownHost, fingerprint, has_ssh, install_ssh, parse_address

from . import nomad_hpc


class Cluster(_Cluster):
    jobs_dir = "~/fit4dstem_jobs"
    clean_module = nomad_hpc

    def status(self, job):
        """Queue of this job (its SLURM jobs are named <job>_eNN...) and the last lines of its newest log."""
        job = re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        _, q = self.run("squeue -u \"$USER\" -o '%.12i %.40j %.9T %.10M %.6D %R' 2>&1 | grep -E 'JOBID| {j}_e' || true"
                        .format(j=job))
        _, l = self.run("cd {d}/{j} 2>/dev/null && f=$(ls -t logs/* 2>/dev/null | head -1) && "
                        "[ -n \"$f\" ] && echo \"== $f\" && tail -n 15 \"$f\" || true".format(j=job, d=self.jobs_dir))
        return (q.strip() or "(no jobs in the queue)") + ("\n" + l.strip() if l.strip() else "")

    def cancel(self, job):
        """Cancel the running job and its queued continuation (all SLURM jobs named <job>_e...)."""
        job = re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        return self.run("ids=$(squeue -h -u \"$USER\" -o '%i %j' | awk '$2 ~ /^{j}_e/ {{print $1}}'); "
                        "if [ -n \"$ids\" ]; then scancel $ids && echo cancelled $ids; else echo 'no jobs to cancel'; fi"
                        .format(j=job))[1]


__all__ = ["Cluster", "SubmitError", "UnknownHost", "parse_address", "fingerprint", "has_ssh", "install_ssh",
           "nomad_hpc"]
