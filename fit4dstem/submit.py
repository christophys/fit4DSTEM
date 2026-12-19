# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Starting cluster jobs from the dashboard (from fitLARBED): an SSH session to the login node of the SLURM cluster.

The password (and one-time code, if the cluster asks for one) is used for the login only: it is passed to the SSH
library, never stored, logged or written to NOMAD.  The host key of the cluster must be known or be confirmed by the
user before anything is sent (:class:`UnknownHost` carries its fingerprint), since a password would otherwise be given
to whoever answers at that address.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import re
import shlex
import subprocess
import sys
import time

from . import nomad_hpc


class SubmitError(RuntimeError):
    pass


def has_ssh():
    importlib.invalidate_caches()
    return importlib.util.find_spec("paramiko") is not None


def install_ssh(log=lambda t: None):
    """Install paramiko into the Python environment that runs this program."""
    r = subprocess.run([sys.executable, "-m", "pip", "install", "paramiko>=3"], capture_output=True, text=True)
    if r.returncode or not has_ssh():
        log((r.stdout + r.stderr)[-3000:])
        raise SubmitError("the installation failed (details in the log). Run this in a terminal and restart the "
                          f'dashboard:  "{sys.executable}" -m pip install paramiko')


class UnknownHost(SubmitError):
    """First contact: the user has to compare the fingerprint with the one published by the computing centre."""

    def __init__(self, host, key, changed=False):
        self.host, self.key, self.changed = host, key, changed
        self.fingerprint = fingerprint(key)
        super().__init__(("The host key of %s has CHANGED" if changed else "The host key of %s is not known yet") % host
                         + f": {key.get_name()} {self.fingerprint}")


def fingerprint(key):
    return "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")


def parse_address(address, user=""):
    """"hpc.example.org", "user@host:2222", "ssh://host" or "https://host/..." -> (host, port, user)."""
    a = re.sub(r"^[a-z]+://", "", str(address).strip(), flags=re.I).split("/")[0]
    if "@" in a:
        u, a = a.rsplit("@", 1)
        user = user or u
    port = 22
    if re.search(r":\d+$", a):
        a, p = a.rsplit(":", 1)
        port = int(p)
    if not re.fullmatch(r"[A-Za-z0-9.\-]+", a or " ") or a.startswith("-") or not 0 < port < 65536:
        raise SubmitError("enter the address of the login node, e.g. hpc.example.org")
    if not re.fullmatch(r"[A-Za-z0-9._\-]+", user or " "):
        raise SubmitError("enter your user name on the cluster")
    return a, port, user


class Cluster:
    """One SSH session.  trusted: {"host:port": fingerprint} of confirmed host keys."""

    def __init__(self, address, user="", trusted=None, timeout=20):
        self.host, self.port, self.user = parse_address(address, user)
        self.trusted = trusted if trusted is not None else {}
        self.timeout, self.t = timeout, None

    @property
    def label(self):
        return f"{self.host}:{self.port}"

    def connect(self, password, code=""):
        """Log in with password, or keyboard-interactive with password and one-time code."""
        import socket

        if not has_ssh():
            raise SubmitError("the Python package 'paramiko' (SSH) is missing on the computer that runs this dashboard. "
                              f'Install it with:  "{sys.executable}" -m pip install paramiko')
        import paramiko
        self.close()
        try:
            sock = socket.create_connection((self.host, self.port), self.timeout)
        except OSError as e:
            raise SubmitError(f"{self.label} is not reachable from this server ({e}). Is it behind a VPN or firewall?")
        t = paramiko.Transport(sock)
        try:
            t.start_client(timeout=self.timeout)
            key = t.get_remote_server_key()
            known = self.trusted.get(self.label)
            if known != fingerprint(key):
                raise UnknownHost(self.label, key, changed=known is not None)      # nothing sent so far
            try:
                self._login(t, password, code)
            except paramiko.BadAuthenticationType as e:
                raise SubmitError("this cluster does not accept passwords (allowed: %s); use the start command with "
                                  "your ssh key instead" % ", ".join(e.allowed_types))
            except paramiko.AuthenticationException:
                raise SubmitError("login refused: check user name, password and one-time code")
        except paramiko.SSHException as e:
            t.close()
            raise SubmitError(f"SSH connection to {self.label} failed: {e}")
        except BaseException:
            t.close()
            raise
        t.set_keepalive(30)
        self.t = t
        return self

    def _login(self, t, password, code):
        import paramiko

        def answer(_title, _instructions, prompts):
            out = []
            for text, _echo in prompts:
                out.append(password if "password" in text.lower() and "one-time" not in text.lower() else code)
            return out
        left = []
        if not code:
            try:
                left = t.auth_password(self.user, password, fallback=False)
            except paramiko.BadAuthenticationType as e:
                if "keyboard-interactive" not in e.allowed_types:
                    raise
                left = ["keyboard-interactive"]
        else:
            try:
                left = t.auth_interactive(self.user, answer)
            except paramiko.BadAuthenticationType as e:
                if "password" not in e.allowed_types:
                    raise
                left = t.auth_password(self.user, password, fallback=False)
        if left and not t.is_authenticated():
            t.auth_interactive(self.user, answer)
        if not t.is_authenticated():
            raise paramiko.AuthenticationException("not authenticated")

    @property
    def connected(self):
        return self.t is not None and self.t.is_active() and self.t.is_authenticated()

    def close(self):
        if self.t is not None:
            self.t.close()
        self.t = None

    def run(self, command, stdin=b"", timeout=60, on_line=None, stop=None):
        """Run a shell command; returns (exit status, output).  on_line gets every line as it arrives."""
        if not self.connected:
            raise SubmitError("not connected to the cluster")
        ch = self.t.open_session(timeout=self.timeout)
        ch.set_combine_stderr(True)
        ch.exec_command(command)
        if stdin:
            ch.sendall(stdin)
        ch.shutdown_write()
        out, rest, t0 = [], b"", time.time()
        while True:
            if ch.recv_ready():
                b = ch.recv(65536)
                rest += b
                *lines, rest = rest.split(b"\n")
                for ln in lines:
                    ln = ln.decode(errors="replace")
                    out.append(ln)
                    if on_line:
                        on_line(ln)
                continue
            if ch.exit_status_ready() and not ch.recv_ready():
                if ch.eof_received or ch.closed:
                    break
            if timeout and time.time() - t0 > timeout:
                ch.close()
                raise SubmitError(f"no answer from the cluster within {timeout} s")
            if stop and stop():
                ch.close()
                raise InterruptedError
            time.sleep(0.05)
        if rest:
            out.append(rest.decode(errors="replace"))
            if on_line:
                on_line(out[-1])
        return ch.recv_exit_status(), "\n".join(out)

    # ------------------------------------------------------------------ jobs
    def start(self, script, job, on_line=None, stop=None, timeout=3600):
        """Send the start script (it contains the NOMAD token) through stdin and run it detached: it continues when
        the dashboard is closed; its output is shown until it ends."""
        name = "start_" + re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        sh = ("set -e; umask 077; mkdir -p ~/fit4dstem_jobs; cd ~/fit4dstem_jobs; base64 -di > {n}.sh; : > {n}.log; "
              "rm -f {n}.rc; nohup setsid bash -lc 'bash {n}.sh; echo $? > {n}.rc' > {n}.log 2>&1 < /dev/null & "
              "cd ~/fit4dstem_jobs; tail -n +1 -f {n}.log & T=$!; while [ ! -f {n}.rc ]; do sleep 1; done; sleep 1; "
              "kill $T; exit $(cat {n}.rc)").format(n=name)
        rc, out = self.run("bash -c " + shlex.quote(sh), base64.b64encode(script.encode()), timeout, on_line, stop)
        if rc:
            raise SubmitError("the start script ended with status %s: %s" % (rc, out[-400:]))
        return out

    def status(self, job):
        """Queue of this job (its SLURM jobs are named <job>_eNN...) and the last lines of its newest log."""
        job = re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        _, q = self.run("squeue -u \"$USER\" -o '%.12i %.40j %.9T %.10M %.6D %R' 2>&1 | grep -E 'JOBID| {j}_e' || true"
                        .format(j=job))
        _, l = self.run("cd ~/fit4dstem_jobs/{j} 2>/dev/null && f=$(ls -t logs/* 2>/dev/null | head -1) && "
                        "[ -n \"$f\" ] && echo \"== $f\" && tail -n 15 \"$f\" || true".format(j=job))
        return (q.strip() or "(no jobs in the queue)") + ("\n" + l.strip() if l.strip() else "")

    def clean(self, job):
        """Delete data and results of a finished reconstruction on the cluster after they were read back from NOMAD.
        The program is sent along, so that this also works for jobs of older versions."""
        job = re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        with open(nomad_hpc.__file__, "rb") as f:
            code = f.read().replace(b"\r\n", b"\n")
        rc, out = self.run("cd ~/fit4dstem_jobs/{j} && python3 - clean .".format(j=job), code, 3600)
        if rc:
            raise SubmitError("the data were not deleted: " + out[-400:])
        return out

    def cancel(self, job):
        """Cancel the running job and its queued continuation (all SLURM jobs named <job>_e...)."""
        job = re.sub(r"[^A-Za-z0-9_\-]", "_", job)
        return self.run("ids=$(squeue -h -u \"$USER\" -o '%i %j' | awk '$2 ~ /^{j}_e/ {{print $1}}'); "
                        "if [ -n \"$ids\" ]; then scancel $ids && echo cancelled $ids; else echo 'no jobs to cancel'; fi"
                        .format(j=job))[1]


__all__ = ["Cluster", "SubmitError", "UnknownHost", "parse_address", "fingerprint", "nomad_hpc"]
