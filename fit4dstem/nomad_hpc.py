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


class Api:
    """NOMAD API v1 (urllib only) with retries: network errors, 5xx, 429 and "upload is being processed"."""

    def __init__(self, url, token, timeout=600, retries=6, log=None, opener=None):
        self.url = str(url).rstrip("/")
        self.token = str(token or "").strip()
        self.timeout = timeout
        self.retries = retries
        self.log = log or (lambda m: None)
        self.opener = opener or urllib.request.urlopen

    def request(self, method, path, params=None, data=None, raw=False):
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        hdr = {"Accept": "*/*" if raw else "application/json", "Authorization": "Bearer " + self.token}
        if data is not None:
            hdr["Content-Type"] = "application/octet-stream"
        delay = 5.0
        for attempt in range(self.retries + 1):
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
                busy = e.code == 400 and ("process" in detail.lower() or "running" in detail.lower())
                if (e.code >= 500 or e.code == 429 or busy) and attempt < self.retries:
                    self.log("NOMAD %s (%d), retrying in %.0f s" % (method, e.code, delay))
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
        raise TransferError("NOMAD request failed")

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
        """A long-lived app token (the dashboard's login token expires after hours): the longest of ``days``
        that this NOMAD allows (its maximum is a setting, one month by default)."""
        last = None
        for d in sorted({float(days), 30.0, 14.0, 7.0, 1.0}, reverse=True):
            if d > float(days):
                continue
            try:
                r = self.request("GET", "/auth/app_token", {"expires_in": int(d * 86400)})
                tok = r.get("app_token")
                if tok:
                    return tok, d
            except TransferError as e:
                last = e
        raise TransferError("NOMAD did not issue an app token (%s)" % last)

    # ------------------------------------------------------------------ writing
    def put(self, upload_id, folder, name, data):
        """One request: a zip is extracted into folder by NOMAD, any other file is stored as it is."""
        p = {"file_name": name, "wait_for_processing": "true"}
        return self.request("PUT", "/uploads/%s/raw/%s" % (_q(upload_id), _q(folder)), p, data=data)


# ---------------------------------------------------------------------------------------------- download
def download(api, upload_id, path, dest, chunk_mb=DEFAULT_CHUNK_MB, size=None, progress=None):
    """One raw file in chunks to ``dest``; resumable (``dest.partial``); skipped if ``dest`` is complete."""
    size = api.stat(upload_id, path) if size is None else size
    if size is None:
        raise TransferError("%s is not a file of upload %s" % (path, upload_id))
    if os.path.isfile(dest) and os.path.getsize(dest) == size:
        return dest
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    part = dest + ".partial"
    done = os.path.getsize(part) if os.path.isfile(part) else 0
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
    """All files of a NOMAD folder into ``dest`` (parts joined again).  Returns the local paths."""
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
        download(api, upload_id, folder.strip("/") + "/" + rel, local, chunk_mb, size, progress)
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


# ---------------------------------------------------------------------------------------------- start command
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
"$PY" nomad_hpc.py fetch --api "$API" --upload "$DATA_UPLOAD" --path "$DATA_PATH" \
    --dest "$DATADIR/$DATA_PATH" --chunk-mb "$CHUNK_MB"
ln -sfn "$DATADIR/$DATA_PATH" "data/$(basename "$DATA_PATH")"
VENV={venv}
if [ ! -x "$VENV/bin/python" ]; then "$PY" -m venv "$VENV"; fi
source "$VENV/bin/activate"
python -c "import numpy, scipy, h5py, matplotlib, cupy" 2>/dev/null || \
    pip install --quiet --upgrade pip numpy scipy h5py matplotlib scikit-image ase pyyaml {cupy}
chmod +x submit.sh
./submit.sh
echo "fit4dstem: submitted; results of every epoch go to NOMAD upload $UPLOAD, folder $FOLDER/results"
"""


def bootstrap_script(job, api, upload, folder, data_upload, data_path, token, modules="", venv="~/venvs/fit4dstem",
                     base="$HOME/fit4dstem_jobs", chunk_mb=DEFAULT_CHUNK_MB, cupy="cupy-cuda12x"):
    for v in (job, api, upload, folder, data_upload, data_path, token):
        if "'" in str(v) or "\n" in str(v):
            raise ValueError("quotes and line breaks are not allowed in job names, paths and tokens")
    mods = ("module load " + modules.strip()) if modules.strip() else "# (no modules)"
    venv = venv.replace("~/", "$HOME/", 1) if venv.startswith("~/") else venv
    return BOOTSTRAP.format(job=job, date=time.strftime("%Y-%m-%d %H:%M"), api=api.rstrip("/"), upload=upload,
                            folder=folder.strip("/"), data_upload=data_upload, data_path=data_path.strip("/"),
                            chunk_mb="%g" % float(chunk_mb), base=base, token=token, modules=mods, venv=venv, cupy=cupy)


def start_command(script, host="hpc", job="job"):
    """The command for the user's computer (PowerShell, cmd, bash, zsh): sends the start script through ssh on
    stdin (base64, so no quoting problems; the token never appears on a command line of the cluster)."""
    b64 = base64.b64encode(script.encode()).decode()
    name = "start_%s.sh" % "".join(c if c.isalnum() or c in "-_" else "_" for c in job)
    remote = ("umask 077; mkdir -p ~/fit4dstem_jobs; base64 -di > ~/fit4dstem_jobs/%s && "
              "bash ~/fit4dstem_jobs/%s" % (name, name))
    return 'echo %s | ssh %s "%s"' % (b64, host, remote)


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
