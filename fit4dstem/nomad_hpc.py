# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Moving a GPU reconstruction between NOMAD and a SLURM cluster, in chunks.

The NOMAD dashboard prepares the job (calibration, initial 3D model, geometry libraries, SLURM scripts, the code)
and stores it in a folder of the NOMAD project.  One command, run on the user's computer (which has the ssh key of
the cluster), sends a short start script to the cluster.  The cluster then fetches the job and the data set from
NOMAD with the REST API and submits the epochs.  Every finished epoch (maps, convergence plot, model) is pushed to
the same NOMAD project.

The NOMAD API limits the size of a single request, so all transfers go in chunks:

* download: ``GET /uploads/{id}/raw/{path}?offset=&length=`` in pieces of ``chunk_mb`` (resumable: an interrupted
  download continues where it stopped; finished files are skipped);
* upload: ``PUT /uploads/{id}/raw/{folder}?file_name=x.zip`` with zips of at most ``chunk_mb`` (NOMAD extracts them
  into the folder); a single file larger than that is stored as numbered parts plus a manifest
  (``name.parts.json``), which :func:`fetch_folder` joins again.

Standard library only and Python >= 3.6, so that it also runs with the system Python of a cluster login node.
Run as a script on the cluster::

    python nomad_hpc.py fetch-job --api URL --upload ID --folder hpc_jobs/JOB --dest .
    python nomad_hpc.py fetch --api URL --upload ID --path data/scan.nxs --dest data/scan.nxs
    python nomad_hpc.py push --api URL --upload ID --folder results/e01 FILE ...

The token is read from ``--token-file`` (default ``.nomad_token``) or the environment variable NOMAD_TOKEN; it is
never printed.
"""
import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

DEFAULT_CHUNK_MB = 32
MANIFEST = ".parts.json"


class TransferError(RuntimeError):
    pass


def _q(path):
    return urllib.parse.quote(str(path or "").strip("/"))


BUSY = ("blocked by another process", "currently being processed", "already running")
JOB_SCOPES = ["uploads:read", "uploads:write"]


def _no_scope(e):
    return "scope" in str(e).lower() and "(403)" in str(e)


def token_days_left(token):
    """Days until a token with a readable expiry (JWT) ends; None for other tokens, such as personal access tokens."""
    try:
        part = str(token).split(".")[1]
        exp = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))).get("exp")
        return None if exp is None else (float(exp) - time.time()) / 86400
    except (IndexError, ValueError, TypeError, AttributeError):
        return None


class Api:
    """NOMAD API v1 (urllib only) with retries: network errors, 5xx, 429 and "upload is being processed"."""

    def __init__(self, url, token, timeout=600, retries=6, log=None, opener=None, busy_wait=1800):
        self.url = str(url).rstrip("/")
        self.token = str(token or "").strip()
        self.timeout = timeout
        self.retries = retries
        self.busy_wait = busy_wait                            # s; how long to wait for another process of the upload
        self.log = log or (lambda m: None)
        self.opener = opener or urllib.request.urlopen

    def request(self, method, path, params=None, data=None, raw=False, ctype="application/octet-stream"):
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        hdr = {"Accept": "*/*" if raw else "application/json", "Authorization": "Bearer " + self.token}
        if data is not None:
            hdr["Content-Type"] = ctype
        delay, attempt, t0 = 5.0, -1, time.time()
        while True:
            attempt += 1
            req = urllib.request.Request(self.url + path + q, data=data, headers=hdr, method=method)
            try:
                with self.opener(req, timeout=self.timeout) as r:
                    body = r.read()
                return body if raw else json.loads(body.decode() or "{}")
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode(errors="replace")[:400]
                except Exception:  # noqa: BLE001
                    detail = ""
                if e.code in (400, 409) and any(b in detail.lower() for b in BUSY):
                    if time.time() - t0 < self.busy_wait:     # another process works on this upload: wait for it
                        self.log("NOMAD is still processing this upload, next attempt in %.0f s" % min(delay, 30))
                        time.sleep(min(delay, 30))
                        delay *= 2
                        continue
                elif (e.code >= 500 or e.code == 429) and attempt < self.retries:
                    self.log("NOMAD %s (%d: %s), retrying in %.0f s" % (method, e.code, detail[:120], delay))
                    time.sleep(delay)
                    delay = min(delay * 2, 300)
                    continue
                if e.code in (401, 403):
                    raise TransferError("NOMAD refused the request (%d): the token is invalid, expired or has no "
                                        "access to this upload. %s" % (e.code, detail))
                raise TransferError("NOMAD %s %s failed (%d): %s" % (method, path, e.code, detail))
            except (urllib.error.URLError, OSError) as e:
                if attempt < self.retries:
                    self.log("NOMAD not reachable (%s), retrying in %.0f s" % (getattr(e, "reason", e), delay))
                    time.sleep(delay)
                    delay = min(delay * 2, 300)
                    continue
                raise TransferError("NOMAD is not reachable (%s)" % (getattr(e, "reason", e),))
    # ------------------------------------------------------------------ reading
    def stat(self, upload_id, path):
        """Size of a file, or None if it does not exist / is a folder."""
        try:
            r = self.request("GET", "/uploads/%s/rawdir/%s" % (_q(upload_id), _q(path)))
        except TransferError as e:
            if "(404)" in str(e):
                return None
            raise
        fm = r.get("file_metadata") or {}
        return int(fm["size"]) if "size" in fm else None

    def listdir(self, upload_id, path=""):
        """[(name, is_file, size)] of a folder (all pages)."""
        out, page = [], 1
        while True:
            r = self.request("GET", "/uploads/%s/rawdir/%s" % (_q(upload_id), _q(path)),
                             {"page_size": 500, "page": page})
            dm = r.get("directory_metadata")
            if dm is None:
                break
            items = dm.get("content", [])
            out += [(e.get("name"), bool(e.get("is_file")), e.get("size")) for e in items]
            pag = r.get("pagination") or {}
            if len(items) < 500 or page * 500 >= int(pag.get("total", 0) or 0):
                break
            page += 1
        return out

    def walk(self, upload_id, folder):
        """[(path relative to folder, size)] of all files below folder."""
        out, todo = [], [""]
        while todo:
            sub = todo.pop()
            base = "/".join(s for s in (folder.strip("/"), sub) if s)
            for name, is_file, size in self.listdir(upload_id, base):
                rel = sub + "/" + name if sub else name
                if is_file:
                    out.append((rel, int(size or 0)))
                else:
                    todo.append(rel)
        return sorted(out)

    def read(self, upload_id, path, offset=None, length=None):
        p = {"decompress": "false", "ignore_mime_type": "true"}
        if offset is not None:
            p.update(offset=int(offset), length=int(length))
        return self.request("GET", "/uploads/%s/raw/%s" % (_q(upload_id), _q(path)), p, raw=True)

    def app_token(self, days=30):
        """(token, days) for the cluster; see :meth:`job_token`."""
        tok, d, _kind = self.job_token(days)
        return tok, d

    def job_token(self, days=30, name="fit4dstem"):
        """A token for the cluster: (token, days it is valid or None if unknown, what it is).

        1. NOMAD >= 1.4.3: a new personal access token that may only read and write uploads,
        2. older versions: a new app token,
        3. if this token is not allowed to create others (it is a personal or app token itself): this token, if it
           lives long enough.  A browser login expires within minutes or hours and is of no use for a job."""
        wish = [d for d in sorted({float(days), 30.0, 14.0, 7.0, 1.0}, reverse=True) if d <= float(days)]
        errors = []
        for d in wish:
            body = {"metadata": {"name": str(name)[:60], "scopes": JOB_SCOPES,
                                 "description": "cluster job, made by the fit4dstem dashboard"},
                    "expires_in_days": max(1, int(d))}
            try:
                r = self.request("POST", "/auth/pats", data=json.dumps(body).encode(), ctype="application/json")
                if r.get("raw_token"):
                    return r["raw_token"], d, "personal access token (uploads only)"
            except TransferError as e:
                errors.append(str(e))
                if "(404)" in str(e) or "(405)" in str(e) or _no_scope(e):
                    break                                             # not available, or not allowed at all
        for d in wish:
            try:
                r = self.request("GET", "/auth/app_token", {"expires_in": int(d * 86400)})
                if r.get("app_token"):
                    return r["app_token"], d, "app token"
            except TransferError as e:
                errors.append(str(e))
                if _no_scope(e):
                    break
        if any(_no_scope(e) for e in errors):
            left = token_days_left(self.token)
            if left is None or left > 0.5:
                return self.token, left, "the token of the dashboard"
            raise TransferError(
                "the token in use is valid for only %.1f more hours and may not create another one. Make a personal "
                "access token in NOMAD (profile menu > Settings > Tokens, scopes uploads:read and uploads:write) and "
                "enter it in tab 5, 'token for the cluster'" % (24 * max(left, 0)))
        raise TransferError("NOMAD did not issue a token for the job (%s). Make a personal access token in NOMAD "
                            "(profile menu > Settings > Tokens, scopes uploads:read and uploads:write) and enter it in "
                            "tab 5, 'token for the cluster'" % (errors[-1] if errors else "no answer"))

    # ------------------------------------------------------------------ writing
    def put(self, upload_id, folder, name, data):
        """One request: a zip is extracted into folder by NOMAD, any other file is stored as it is.

        NOMAD answers at once and stores the file in a background process; this waits until it is done (the option
        wait_for_processing of NOMAD is of no use here: it is refused for zip files)."""
        r = self.request("PUT", "/uploads/%s/raw/%s" % (_q(upload_id), _q(folder)), {"file_name": name}, data=data)
        self.wait(upload_id)
        return r

    def wait(self, upload_id):
        """Wait until NOMAD has finished processing the upload; an error if that failed."""
        t0, delay = time.time(), 0.5
        while True:
            d = self.request("GET", "/uploads/%s" % _q(upload_id)).get("data") or {}
            if not d.get("process_running"):
                break
            if time.time() - t0 > self.busy_wait:
                raise TransferError("NOMAD is still processing the upload after %.0f min (%s)" % (
                    self.busy_wait / 60, d.get("last_status_message") or d.get("current_process") or ""))
            time.sleep(delay)
            delay = min(delay * 1.5, 10)
        if str(d.get("process_status", "")).upper() == "FAILURE":
            raise TransferError("NOMAD could not process the files: " + "; ".join(map(str, d.get("errors") or [
                d.get("last_status_message") or "no reason given"]))[:400])


# ---------------------------------------------------------------------------------------------- download
def download(api, upload_id, path, dest, chunk_mb=DEFAULT_CHUNK_MB, size=None, progress=None, fresh=False):
    """One raw file in chunks to ``dest``; resumable (``dest.partial``); skipped if ``dest`` is complete (has the right
    size), unless fresh."""
    size = api.stat(upload_id, path) if size is None else size
    if size is None:
        raise TransferError("%s is not a file of upload %s" % (path, upload_id))
    if os.path.isfile(dest) and os.path.getsize(dest) == size and not fresh:
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".partial"
    done = os.path.getsize(part) if os.path.isfile(part) and not fresh else 0
    if done > size:
        done = 0
    step = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    t0 = time.time()
    with open(part, "r+b" if done else "wb") as f:
        f.seek(done)
        f.truncate()
        while done < size:
            n = min(step, size - done)
            b = api.read(upload_id, path, done, n)
            if len(b) != n:
                raise TransferError("%s: got %d of %d bytes at offset %d" % (path, len(b), n, done))
            f.write(b)
            f.flush()
            done += n
            if progress:
                progress(path, done, size, time.time() - t0)
    os.replace(part, dest)
    return dest


def fetch_folder(api, upload_id, folder, dest, chunk_mb=DEFAULT_CHUNK_MB, progress=None, skip=()):
    """All files of a NOMAD folder into ``dest`` (parts joined again).  Returns the local paths.  Files up to 4 MB
    (settings, scripts, code) are always fetched: they may have changed without a change of their size."""
    files = [(rel, size) for rel, size in api.walk(upload_id, folder)
             if not any(rel == s or rel.startswith(s.rstrip("/") + "/") for s in skip)]
    got, done_parts = [], set()
    for rel, size in files:                    # manifests first: parts of files already joined are not fetched
        if rel.endswith(MANIFEST):
            local = os.path.join(dest, *rel.split("/"))
            download(api, upload_id, folder.strip("/") + "/" + rel, local, chunk_mb, size, progress)
            got.append(local)
            with open(local) as f:
                man = json.load(f)
            target = os.path.join(os.path.dirname(local), man["name"])
            if os.path.isfile(target) and os.path.getsize(target) == man["size"]:
                sub = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
                done_parts.update(sub + p for p in man["parts"])
    for rel, size in files:
        if rel.endswith(MANIFEST) or rel in done_parts:
            continue
        local = os.path.join(dest, *rel.split("/"))
        download(api, upload_id, folder.strip("/") + "/" + rel, local, chunk_mb, size, progress, (size or 0) <= 4 << 20)
        got.append(local)
    for m in [g for g in got if g.endswith(MANIFEST)]:
        join_parts(m)
    return got


def join_parts(manifest):
    """Join the parts listed in ``name.parts.json`` into ``name`` (checks size and sha256), then remove them."""
    with open(manifest) as f:
        man = json.load(f)
    d = os.path.dirname(manifest)
    target = os.path.join(d, man["name"])
    if not (os.path.isfile(target) and os.path.getsize(target) == man["size"]):
        h = hashlib.sha256()
        with open(target + ".joining", "wb") as fo:
            for p in man["parts"]:
                with open(os.path.join(d, p), "rb") as fi:
                    while True:
                        b = fi.read(1 << 22)
                        if not b:
                            break
                        h.update(b)
                        fo.write(b)
        if os.path.getsize(target + ".joining") != man["size"] or h.hexdigest() != man["sha256"]:
            raise TransferError("joining %s failed: size or checksum differ" % man["name"])
        os.replace(target + ".joining", target)
    for p in man["parts"]:
        if os.path.isfile(os.path.join(d, p)):
            os.remove(os.path.join(d, p))
    return target


# ---------------------------------------------------------------------------------------------- upload
def push(api, upload_id, items, folder, chunk_mb=DEFAULT_CHUNK_MB, progress=None, log=None):
    """Files ``items`` = [(local path, name in folder)] into ``folder`` of the upload, in requests of at most
    ``chunk_mb``: small files are grouped into zips, a larger file is sent as raw parts with a manifest.
    Returns the number of requests."""
    log = log or (lambda m: None)
    limit = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    items = [(p, a.replace(os.sep, "/").strip("/")) for p, a in items if os.path.isfile(p)]
    for _p, a in items:
        if ".." in a.split("/"):
            raise TransferError("invalid name " + a)
    total = sum(os.path.getsize(p) for p, _a in items) or 1
    sent = [0]
    n_req = [0]

    def send(name, data, sub=""):
        f = "/".join(s for s in (folder.strip("/"), sub) if s)
        api.put(upload_id, f, name, data)
        n_req[0] += 1

    batch, bsize = [], 0

    def flush():
        if not batch:
            return
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for p, a in batch:
                z.write(p, a)
        send("fit4dstem_%d_%d.zip" % (os.getpid(), int(time.time() * 1000)), buf.getvalue())
        for p, _a in batch:
            sent[0] += os.path.getsize(p)
        if progress:
            progress(sent[0], total)
        del batch[:]

    for p, a in items:
        s = os.path.getsize(p)
        if s + 512 > limit:                                   # a large file: raw parts + manifest
            flush()
            sub, name = (a.rsplit("/", 1) if "/" in a else ("", a))
            h = hashlib.sha256()
            parts = []
            with open(p, "rb") as fi:
                k = 0
                while True:
                    b = fi.read(limit)
                    if not b:
                        break
                    h.update(b)
                    pn = "%s.part%04d" % (name, k)
                    send(pn, b, sub)
                    parts.append(pn)
                    sent[0] += len(b)
                    if progress:
                        progress(sent[0], total)
                    k += 1
            man = json.dumps({"name": name, "size": s, "sha256": h.hexdigest(), "parts": parts}).encode()
            send(name + MANIFEST, man, sub)
            log("%s sent in %d parts" % (a, len(parts)))
            continue
        if bsize + s + 512 > limit:
            flush()
            bsize = 0
        batch.append((p, a))
        bsize += s + 512
    flush()
    return n_req[0]


# ---------------------------------------------------------------------------------------------- start script
BOOTSTRAP = r"""#!/bin/bash
# fit4dstem GPU reconstruction "{job}": start script generated by the NOMAD dashboard ({date}).
# Fetches the job and the data set from NOMAD (in chunks), sets up the Python environment once and submits the
# epochs.  Running it again resumes: finished downloads and epochs are skipped, queued jobs are not submitted twice.
set -euo pipefail
rm -f -- "$0"                                 # this file contains the access token
API='{api}'
UPLOAD='{upload}'
FOLDER='{folder}'
DATA_UPLOAD='{data_upload}'
DATA_PATH='{data_path}'
CHUNK_MB={chunk_mb}
JOBDIR="{base}/{job}"
DATADIR="{base}/_data/$DATA_UPLOAD"
mkdir -p "$JOBDIR/data" "$DATADIR"
cd "$JOBDIR"
( umask 077; printf '%s\n' '{token}' > .nomad_token )
set +u
{modules}
set -u
PY=$(command -v python3)
echo "fit4dstem: job folder $JOBDIR ($($PY --version 2>&1))"
"$PY" - "$API" "$UPLOAD" "$FOLDER/nomad_hpc.py" <<'PYEOF'
import sys, urllib.request, urllib.parse
api, up, path = sys.argv[1:4]
tok = open(".nomad_token").read().strip()
url = api.rstrip("/") + "/uploads/" + urllib.parse.quote(up) + "/raw/" + urllib.parse.quote(path)
req = urllib.request.Request(url, headers={{"Authorization": "Bearer " + tok}})
open("nomad_hpc.py", "wb").write(urllib.request.urlopen(req, timeout=600).read())
PYEOF
"$PY" nomad_hpc.py fetch-job --api "$API" --upload "$UPLOAD" --folder "$FOLDER" --dest . --chunk-mb "$CHUNK_MB"
if "$PY" nomad_hpc.py finished; then
  "$PY" nomad_hpc.py clean-inputs                # fetched again a moment ago
  echo "fit4dstem: this job is finished, its results are in NOMAD ($FOLDER/results) and its data here were deleted."
  echo "  To repeat it, use another job name, or delete $JOBDIR/cleaned.json and start it again."
  exit 0
fi
"$PY" nomad_hpc.py fetch --api "$API" --upload "$DATA_UPLOAD" --path "$DATA_PATH" \
    --dest "$DATADIR/$DATA_PATH" --chunk-mb "$CHUNK_MB"
ln -sfn "$DATADIR/$DATA_PATH" "data/$(basename "$DATA_PATH")"
VENV="{venv}"
good() {{ "$1" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; }}
if [ -e "$VENV/bin/python" ] && ! good "$VENV/bin/python"; then
  OLD="$VENV.old.$(date +%Y%m%d%H%M%S)"
  echo "fit4dstem: the Python environment is too old ($("$VENV/bin/python" --version 2>&1)); moved to $OLD"
  mv "$VENV" "$OLD"
fi
if [ ! -x "$VENV/bin/python" ]; then
  NEW=""
  for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null && good "$c" && "$c" -c 'import venv, ensurepip' 2>/dev/null; then
      NEW=$(command -v "$c"); break
    fi
  done
  if [ -z "$NEW" ]; then                      # the system is too old: a Python of its own in the home folder
    echo "fit4dstem: $($PY --version 2>&1) is too old, installing Python 3.12 in {base}/_python"
    "$PY" - "{base}/_python" <<'PYEOF' || true
import hashlib, io, json, os, platform, sys, urllib.request, zipfile
dest, m = sys.argv[1], platform.machine()
try:
    d = json.loads(urllib.request.urlopen("https://pypi.org/pypi/uv/json", timeout=60).read().decode())
    f = [u for u in d["urls"] if u["filename"].endswith(".whl") and "linux" in u["filename"] and m in u["filename"]]
    f.sort(key=lambda u: "musllinux_1_1" not in u["filename"])          # static: runs with every C library
    b = urllib.request.urlopen(f[0]["url"], timeout=600).read()
    if hashlib.sha256(b).hexdigest() != f[0]["digests"]["sha256"]:
        raise ValueError("wrong checksum")
    z = zipfile.ZipFile(io.BytesIO(b))
    if not os.path.isdir(dest):
        os.makedirs(dest)
    uv = os.path.join(dest, "uv")
    with open(uv, "wb") as h:
        h.write(z.read([n for n in z.namelist() if n.endswith("/scripts/uv")][0]))
    os.chmod(uv, 0o755)
except Exception as e:
    print("fit4dstem: download from pypi.org failed: %s" % e)
PYEOF
    export UV_PYTHON_INSTALL_DIR="{base}/_python" UV_CACHE_DIR="{base}/_python/cache" UV_PYTHON_PREFERENCE=only-managed
    if [ -x "{base}/_python/uv" ] && "{base}/_python/uv" python install --no-bin 3.12; then
      NEW=$("{base}/_python/uv" python find 3.12)
      rm -rf -- "{base}/_python/cache"
    fi
  fi
  if [ -z "$NEW" ] || ! good "$NEW"; then
    echo "fit4dstem: no Python 3.10 to 3.13 found, and it could not be installed. Enter a module that provides it in"
    echo "  tab 5 (field 'modules') and store and start the job again. Modules of this cluster:"
    (module avail -t 2>&1 || true) | grep -i -E 'python|conda' | head -20 || true
    exit 1
  fi
  echo "fit4dstem: making the Python environment $VENV with $("$NEW" --version 2>&1)"
  "$NEW" -m venv "$VENV"
fi
set +u; source "$VENV/bin/activate"; set -u
if ! python -c "import numpy, scipy, h5py, matplotlib, skimage, ase, yaml, cupy" 2>/dev/null; then
  echo "fit4dstem: installing numpy, scipy, h5py, matplotlib, scikit-image, ase, pyyaml and {cupy} (takes a few minutes)"
  python -m pip install --quiet --upgrade pip
  python -m pip install --quiet --no-cache-dir numpy scipy h5py matplotlib scikit-image ase pyyaml {cupy}
fi
python - <<'PYEOF' || true
try:
    import cupy
    n = cupy.cuda.runtime.getDeviceCount()
    print("fit4dstem: cupy %s sees %d GPU(s) on this node" % (cupy.__version__, n))
except Exception as e:
    print("fit4dstem: cupy cannot use a GPU on this login node (%s). That is normal if the login node has no GPU; "
          "on the GPU nodes the jobs check again." % str(e).splitlines()[0][:200])
PYEOF
for f in ./*.sh ./*.slurm; do                 # line ends of Windows
  if [ -f "$f" ]; then sed -i 's/\r$//' "$f"; fi
done
chmod +x submit.sh
./submit.sh
echo "fit4dstem: submitted; results of every epoch go to NOMAD upload $UPLOAD, folder $FOLDER/results"
"""


def bootstrap_script(job, api, upload, folder, data_upload, data_path, token, modules="", venv="~/venvs/fit4dstem",
                     base="$HOME/fit4dstem_jobs", chunk_mb=DEFAULT_CHUNK_MB, cupy="cupy-cuda12x"):
    for v in (job, api, upload, folder, data_upload, data_path, token):
        if "'" in str(v) or "\n" in str(v):
            raise ValueError("quotes and line breaks are not allowed in job names, paths and tokens")
    for v in (job, modules, venv, base, cupy):
        if any(c in str(v) for c in "`;|&<>\n\"\\") or "$(" in str(v):
            raise ValueError("special characters are not allowed in job name, modules and paths")
    if not job.replace("-", "").replace("_", "").isalnum():
        raise ValueError("job name: only letters, digits, - and _")
    mods = ("module load " + modules.strip()) if modules.strip() else "# (no modules)"
    venv = venv.replace("~/", "$HOME/", 1) if venv.startswith("~/") else venv
    return BOOTSTRAP.format(job=job, date=time.strftime("%Y-%m-%d %H:%M"), api=api.rstrip("/"), upload=upload,
                            folder=folder.strip("/"), data_upload=data_upload, data_path=data_path.strip("/"),
                            chunk_mb="%g" % float(chunk_mb), base=base, token=token, modules=mods, venv=venv, cupy=cupy)


def start_command(script, host="hpc", job="job"):
    """The command for the user's computer (PowerShell, cmd, bash, zsh): sends the start script through ssh on
    stdin (base64, so no quoting problems; the token never appears on a command line of the cluster)."""
    b64 = base64.b64encode(script.encode()).decode()
    return 'echo %s | ssh %s "%s"' % (b64, host, remote_command(job))


def remote_command(job):
    """Shell command on the cluster that reads the base64 start script from stdin and runs it."""
    name = "start_%s.sh" % "".join(c if c.isalnum() or c in "-_" else "_" for c in job)
    return ("umask 077; mkdir -p ~/fit4dstem_jobs; base64 -di > ~/fit4dstem_jobs/%s && bash ~/fit4dstem_jobs/%s"
            % (name, name))


# ---------------------------------------------------------------------------------------------- free space on the cluster
CLEANED = "cleaned.json"
KEEP_TOP = ("config.json", "nomad_hpc.py", CLEANED, ".nomad_token")      # besides scripts, README, code/, logs/
INPUT_EXT = (".h5", ".npz", ".npy", ".pkl", ".nxs", ".partial")


def _settings(c):
    """Checksum of everything in the configuration that changes the results."""
    d = {k: v for k, v in c.items() if k not in ("slurm", "nomad", "cleanup", "notify") and not k.startswith("_")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def finished(job_dir="."):
    """True if this job, with the same settings, was finished and its data were deleted here."""
    try:
        with open(os.path.join(job_dir, CLEANED)) as f, open(os.path.join(job_dir, "config.json")) as g:
            return json.load(f)["settings"] == _settings(json.load(g))
    except (OSError, ValueError, KeyError):
        return False


def same_in_nomad(api, upload_id, path, local, chunk_mb=DEFAULT_CHUNK_MB):
    """Reads the file back from NOMAD (or its parts) and compares it with the local one, byte by byte."""
    step = max(1 << 16, int(float(chunk_mb) * (1 << 20)))
    size = api.stat(upload_id, path)
    if size is not None:
        pieces = [(path, size)]
    else:
        if api.stat(upload_id, path + MANIFEST) is None:
            return False
        man = json.loads(api.read(upload_id, path + MANIFEST).decode())
        base = path.rsplit("/", 1)[0] + "/" if "/" in path else ""
        pieces = [(base + p, api.stat(upload_id, base + p)) for p in man["parts"]]
    if any(s is None for _p, s in pieces) or sum(s for _p, s in pieces) != os.path.getsize(local):
        return False
    with open(local, "rb") as f:
        for p, s in pieces:
            at = 0
            while at < s:
                n = min(step, s - at)
                if api.read(upload_id, p, at, n) != f.read(n):
                    return False
                at += n
    return True


def _queued(c, own=None):
    """SLURM jobs of this reconstruction (named <job_name>_e...) in the queue, except the job ``own``."""
    name = (c.get("slurm") or {}).get("job_name") or ""
    try:
        p = subprocess.Popen(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i %j"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = p.communicate(timeout=60)[0].decode(errors="replace")
    except (OSError, subprocess.SubprocessError):
        return []
    return [ln.split()[0] for ln in out.splitlines() if len(ln.split()) > 1 and ln.split()[1].startswith(name + "_e")
            and ln.split()[0] != str(own or "")]


def _drop_inputs(job_dir):
    """Delete the large input files of the job folder (libraries, calibration, models): they are in NOMAD."""
    n = 0
    for f in os.listdir(job_dir):
        p = os.path.join(job_dir, f)
        if f not in KEEP_TOP and os.path.isfile(p) and not os.path.islink(p) and f.endswith(INPUT_EXT):
            n += os.path.getsize(p)
            os.remove(p)
    return n


def clean(job_dir, log=print, api=None, n_epochs=None, own_job=None):
    """Delete the data of a finished reconstruction here, after every result was read back from NOMAD and found
    equal: the data set (unless another unfinished job here uses it, or NOMAD does not have it with the same size),
    the epochs, models and records, and the input files of the job (libraries, calibration, start model: they are in
    the job folder in NOMAD).  Settings, scripts, code, logs and the Python environment stay.  Nothing is deleted if an
    epoch is missing, a job of this reconstruction is still queued, or a result differs.  Returns the number of bytes
    freed, None if everything was kept."""
    job_dir = os.path.realpath(job_dir)
    j = lambda *a: os.path.join(job_dir, *a)                                          # noqa: E731
    with open(j("config.json")) as f:
        c = json.load(f)
    nm = c.get("nomad")

    def keep(why):
        log("nothing was deleted: " + why)
        return None
    if not nm:
        return keep("the job has no NOMAD project")
    if finished(job_dir) and not os.path.isdir(j("epochs")):
        log("the data of this job were deleted before")
        return 0
    n = n_epochs or c.get("n_epochs")
    if not n:
        return keep("the number of epochs of the job is not known")
    q = _queued(c, own_job if own_job is not None else os.environ.get("SLURM_JOB_ID"))
    if q:
        return keep("jobs of this reconstruction are still in the queue (%s)" % " ".join(q))
    eps = {}
    for d in sorted(os.listdir(j("epochs"))) if os.path.isdir(j("epochs")) else []:
        if d[:1] == "e" and d[1:3].isdigit() and os.path.isfile(j("epochs", d, "summary.json")):
            eps[int(d[1:3])] = d
    miss = [e for e in range(1, int(n) + 1) if e not in eps]
    if miss:
        return keep("%d of %d epochs are not finished (%s)" % (len(miss), n, ", ".join(map(str, miss[:6]))))
    if api is None:
        try:
            with open(j(nm.get("token_file", ".nomad_token"))) as f:
                api = Api(nm["api"], f.read().strip(), log=log, retries=3)
        except OSError:
            return keep("the NOMAD token of the job is missing; store and start the job again")
    up, top, mb = nm["upload_id"], nm["folder"].strip("/"), nm.get("chunk_mb", DEFAULT_CHUNK_MB)
    res = (nm.get("results") or top + "/results").strip("/")
    # ---- 1. every result has to be in NOMAD
    files = []
    for e in sorted(eps):
        d = eps[e]
        files += [(j("epochs", d, f), res + "/epochs/" + d) for f in sorted(os.listdir(j("epochs", d)))
                  if not f.startswith(".") and os.path.isfile(j("epochs", d, f))]
    files += [(j(f), res) for f in ("history.json", "layers.json") if os.path.isfile(j(f))]
    try:
        for p, folder in files:
            name = os.path.basename(p)
            if not same_in_nomad(api, up, folder + "/" + name, p, mb):
                log("%s is not (or not completely) in NOMAD, sending it again" % os.path.relpath(p, job_dir))
                push(api, up, [(p, name)], folder, mb)
                if not same_in_nomad(api, up, folder + "/" + name, p, mb):
                    return keep("%s in NOMAD differs from the one here" % os.path.relpath(p, job_dir))
        log("all %d result files were read back from NOMAD and are identical" % len(files))
        # ---- 2. the data set: in NOMAD with the same size, and not needed by another unfinished job here
        base = os.path.dirname(job_dir)
        store = os.path.realpath(os.path.join(base, "_data"))
        raw, why = None, ""
        link = j(c.get("dataset", ""))
        if c.get("dataset") and os.path.islink(link):
            target = os.path.realpath(link)
            rel = os.path.relpath(target, store).replace(os.sep, "/")
            if target.startswith(store + os.sep) and os.path.isfile(target) and "/" in rel:
                du, dpath = rel.split("/", 1)
                users = []
                for o in sorted(os.listdir(base)):
                    oq = os.path.join(base, o)
                    if os.path.realpath(oq) == job_dir or o.startswith("_") or not os.path.isdir(oq) or finished(oq):
                        continue
                    for lk in [os.path.join(oq, "data", x) for x in os.listdir(os.path.join(oq, "data"))] \
                            if os.path.isdir(os.path.join(oq, "data")) else []:
                        if os.path.realpath(lk) == target:
                            users.append(o)
                if users:
                    why = "the job %s uses it too" % ", ".join(users)
                elif api.stat(du, dpath) != os.path.getsize(target):
                    why = "it is not in NOMAD with the same size"
                else:
                    raw = target
    except (TransferError, ValueError, KeyError) as e:
        return keep("the results could not be checked in NOMAD (%s)" % e)
    if why:
        log("the data set is kept: " + why)
    # ---- 3. delete
    free = [0]

    def drop(p):
        if os.path.islink(p):
            os.remove(p)
        elif os.path.isfile(p):
            free[0] += os.path.getsize(p)
            os.remove(p)
    with open(j(CLEANED), "w") as f:
        json.dump(dict(settings=_settings(c), time=time.strftime("%Y-%m-%d %H:%M:%S"), results=res, upload_id=up,
                       epochs=int(n)), f, indent=1)
    for d in ("epochs", "models", "updates"):
        for root, dirs, fs in os.walk(j(d), topdown=False):
            for x in fs + [y for y in dirs if os.path.islink(os.path.join(root, y))]:
                drop(os.path.join(root, x))
            try:
                os.rmdir(root)
            except OSError:
                pass
    for x in ("history.json", "layers.json"):
        drop(j(x))
    if os.path.isdir(j("data")):
        for x in os.listdir(j("data")):
            if os.path.islink(j("data", x)):                                    # never files that somebody put there
                os.remove(j("data", x))
    free[0] += _drop_inputs(job_dir)
    if raw:
        drop(raw)
        drop(raw + ".partial")
        d = os.path.dirname(raw)
        while d.startswith(store + os.sep) and not os.listdir(d):
            os.rmdir(d)
            d = os.path.dirname(d)
    log("deleted here: %d result files%s and the inputs of the job, %.2f GB freed; the results are in NOMAD, %s"
        % (len(files), " and the data set" if raw else "", free[0] / 1e9, res))
    return free[0]


# ---------------------------------------------------------------------------------------------- CLI
def _token(args):
    if os.environ.get("NOMAD_TOKEN"):
        return os.environ["NOMAD_TOKEN"].strip()
    with open(args.token_file) as f:
        return f.read().strip()


def _progress():
    last = [0.0]

    def p(path, done, size, dt):
        now = time.time()
        if done == size or now - last[0] > 10:
            last[0] = now
            print("  %s: %.0f %% (%.0f of %.0f MB, %.1f MB/s)" % (path, 100.0 * done / max(size, 1), done / 1e6,
                                                                size / 1e6, done / 1e6 / max(dt, 1e-3)), flush=True)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["clean"]:                                 # clean [job folder]: also for jobs of older versions
        clean(argv[1] if len(argv) > 1 else ".", log=lambda m: print(m, flush=True))
        return 0
    if argv[:1] == ["finished"]:
        return 0 if finished(argv[1] if len(argv) > 1 else ".") else 1
    if argv[:1] == ["clean-inputs"]:                          # a finished job was fetched again: no inputs needed
        _drop_inputs(os.path.realpath(argv[1] if len(argv) > 1 else "."))
        return 0
    ap = argparse.ArgumentParser(prog="nomad_hpc.py", description="chunked transfers between NOMAD and a cluster")
    ap.add_argument("command", choices=["fetch-job", "fetch", "push"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--api", required=True)
    ap.add_argument("--upload", required=True)
    ap.add_argument("--folder", default="")
    ap.add_argument("--path", default="")
    ap.add_argument("--dest", default=".")
    ap.add_argument("--chunk-mb", type=float, default=DEFAULT_CHUNK_MB)
    ap.add_argument("--token-file", default=".nomad_token")
    a = ap.parse_args(argv)
    api = Api(a.api, _token(a), log=lambda m: print(m, flush=True))
    if a.command == "fetch-job":
        got = fetch_folder(api, a.upload, a.folder, a.dest, a.chunk_mb, _progress(), skip=("results",))
        print("fetched %d file(s) of %s" % (len(got), a.folder))
    elif a.command == "fetch":
        download(api, a.upload, a.path, a.dest, a.chunk_mb, progress=_progress())
        print("data set ready: %s (%.2f GB)" % (a.dest, os.path.getsize(a.dest) / 1e9))
    else:
        n = push(api, a.upload, [(f, os.path.basename(f)) for f in a.files], a.folder, a.chunk_mb)
        print("pushed %d file(s) in %d request(s)" % (len(a.files), n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
