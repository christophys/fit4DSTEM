# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Run a Solara app in its own process and proxy it into a FastAPI app that NOMAD mounts.

Solara keeps global state per process (the app shown at "/", its root path, the kernels of the
sessions).  Mounted directly in the NOMAD app process, only one Solara dashboard could exist per NOMAD
installation.  Here every dashboard starts its own Solara server (uvicorn on 127.0.0.1, free port) as
a child process, and the FastAPI app returned to NOMAD forwards HTTP requests and the websockets to it:

* the path below the NOMAD mount is forwarded unchanged, the mount path is sent as ``x-script-name``
  (Solara's root path, so that the page loads its assets through NOMAD);
* ``Host``, ``Cookie`` (the NOMAD login) and the other request headers are forwarded, plus
  ``x-forwarded-host``/``x-forwarded-proto``;
* the child process ends with the NOMAD process (atexit and, on Linux, the parent-death signal);
* when NOMAD runs several worker processes (gunicorn ``--workers N``, as in the Oasis images), they share
  one Solara server: the first process that gets the lock file ``<tmp>/solara-<name>-<uid>-<group>.lock``
  (group: same parent process and Python environment) starts it
  and writes its port next to it, the others forward to that port (a browser session must always reach the
  same Solara server, whichever worker serves a request).  If that process ends, another one takes over.

Updating a dashboard without restarting NOMAD (``update_nomad.sh --dashboards`` of the Oasis distribution):

* the new code of the dashboards is unpacked into a folder of its own (the *overlay*), and the path of that folder is
  written to the file ``NOMAD_DASHBOARDS_OVERLAY`` (default ``<tmp>/nomad-dashboards/current``);
* the process that runs a dashboard's Solara server sees the change within a few seconds and starts a second server,
  with the overlay first on ``PYTHONPATH``; once it answers, new page loads go there;
* sessions that are open stay on the old server (a cookie ``solara_gen_<name>`` with its port routes their requests
  and websockets), so nobody loses their work; people get the new version when they reload the page;
* the old server ends when its last session has closed (checked every 30 s), at the latest after
  ``SOLARA_DRAIN_HOURS`` (default 24) hours.

NOMAD itself (schemas, parsers, actions, the dashboards' names on the overview page) keeps the code it was started
with; only what runs in the Solara servers is updated.

The heavy computations of the app therefore run in a separate process and do not slow down the NOMAD API.
This file is identical in the EMingest, inlineHolo, fit4DSTEM and fitLARBED plugins.
"""
import asyncio
import atexit
import inspect
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

log = logging.getLogger("solara_proxy")

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
              "transfer-encoding", "upgrade", "content-length", "host"}
INFO_PATH = "/_solara_proxy/sessions"         # answered by the child wrapper (number of open websockets)
WATCH_SECONDS = 3.0
DRAIN_CHECK_SECONDS = 30.0

# The child: Solara's ASGI app wrapped so that it counts its open websockets (the sessions), for draining
_CHILD = r"""
import sys, uvicorn
from solara.server.starlette import app
n = [0]
async def counted(scope, receive, send):
    if scope["type"] == "websocket":
        n[0] += 1
        try:
            await app(scope, receive, send)
        finally:
            n[0] -= 1
    elif scope["type"] == "http" and scope.get("path") == %r:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": str(n[0]).encode()})
    else:
        await app(scope, receive, send)
uvicorn.run(counted, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning", ws_max_size=256 * 2 ** 20)
""" % INFO_PATH


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent():
    """preexec_fn: the child gets SIGTERM when the NOMAD process ends (Linux only)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)    # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001
        pass


def overlay_file():
    return os.environ.get("NOMAD_DASHBOARDS_OVERLAY") or os.path.join(tempfile.gettempdir(), "nomad-dashboards",
                                                                       "current")


def read_overlay():
    """(folder, mtime) of the overlay with the newest dashboard code, or (None, 0)."""
    p = overlay_file()
    try:
        st = os.stat(p)
        if st.st_mode & 0o002:                    # world-writable: ignored
            return None, 0
        with open(p) as f:
            d = f.read().strip()
    except OSError:
        return None, 0
    if d and os.path.isdir(d) and not os.stat(d).st_mode & 0o002:
        return d, st.st_mtime
    return None, 0


def solara_env(page, extra=None, overlay=None):
    """Environment of the Solara child process (offline assets of solara-assets, no telemetry)."""
    env = dict(os.environ)
    env.update(SOLARA_APP=page, SOLARA_TELEMETRY_MIXPANEL_ENABLE="False", MPLBACKEND="Agg",
               SOLARA_THEME_SHOW_BANNER="False")
    if "SOLARA_ASSETS_PROXY_CACHE_DIR" not in env:
        for root in (sys.prefix, sys.base_prefix, "/usr/local", "/usr"):
            cdn = os.path.join(root, "share", "solara", "cdn")
            if os.path.isdir(cdn):
                env["SOLARA_ASSETS_PROXY_CACHE_DIR"] = cdn
                break
    env.update(extra or {})
    if overlay:
        env["PYTHONPATH"] = os.pathsep.join([overlay] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def _get(url, timeout=2.0):
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


class SolaraProcess:
    """The Solara server of one app as a child process, shared by the worker processes of NOMAD.

    ``port`` is the server that new page loads go to; ``ports()`` all servers that still run (the current one and
    the ones of an earlier version that still have open sessions)."""

    def __init__(self, page, name="solara", env=None, port=None, shared=True):
        self.page, self.name = page, name
        self.extra_env = env
        self.overlay, self.overlay_mtime = read_overlay()
        self.env = solara_env(page, env, self.overlay)
        self.port = port or _free_port()
        self.proc = None
        self.owner = False
        self.restarts = 0
        self._lock = None
        self.draining = {}                        # port -> (process, since) of servers of an earlier version
        self._live = (0.0, [])                    # (mtime, ports) of the shared list, for non-owners
        self._port_mtime = 0.0
        self._watcher = None
        self._stopped = threading.Event()
        self._mutex = threading.RLock()
        # one shared server per group of worker processes (same parent, i.e. the gunicorn master, and same
        # Python environment); other NOMAD installations on the same computer get their own
        import hashlib
        group = hashlib.sha1(f"{sys.prefix}|{os.getppid()}".encode()).hexdigest()[:10]
        uid = os.getuid() if hasattr(os, "getuid") else 0
        self.lock_path = (os.path.join(tempfile.gettempdir(), f"solara-{name}-{uid}-{group}.lock") if shared
                          else None)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    # ------------------------------------------------------------------------------------------ shared state
    def _try_lock(self):
        """True if this process now owns the shared server (lock file acquired)."""
        if self.lock_path is None or self._lock is not None:
            return True
        try:
            import fcntl
        except ImportError:                       # (Windows: no sharing)
            return True
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._lock = fd                           # kept open (and locked) while this process lives
        return True

    def _read_port(self, timeout=30.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            try:
                with open(self.lock_path + ".port") as f:
                    return int(f.read().strip())
            except (OSError, ValueError):
                time.sleep(0.1)
        return None

    def _write(self, suffix, text):
        tmp = self.lock_path + f"{suffix}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, self.lock_path + suffix)

    def _publish(self):
        """Port of the current server and the list of all running ones, for the other worker processes."""
        if self.lock_path:
            self._write(".live", json.dumps(self.ports()))
            self._write(".port", str(self.port))

    def refresh(self):
        """Non-owners: follow the port file (it changes after an update or a takeover)."""
        if self.owner or self.lock_path is None:
            return
        try:
            m = os.stat(self.lock_path + ".port").st_mtime
        except OSError:
            return
        if m != self._port_mtime:
            port = self._read_port(1.0)
            if port:
                self.port, self._port_mtime = port, m

    def ports(self):
        """Ports of all servers that run: the current one first."""
        if self.owner or self.lock_path is None:
            return [self.port] + [p for p in self.draining if p != self.port]
        try:
            p = self.lock_path + ".live"
            m = os.stat(p).st_mtime
            if m != self._live[0]:
                with open(p) as f:
                    self._live = (m, [int(x) for x in json.load(f)])
        except (OSError, ValueError, TypeError):
            pass
        return [self.port] + [p for p in self._live[1] if p != self.port]

    # ------------------------------------------------------------------------------------------ the server
    def _spawn(self, port, env):
        cmd = [sys.executable, "-c", _CHILD, str(port)]
        kw = {"preexec_fn": _die_with_parent} if sys.platform.startswith("linux") else {}
        return subprocess.Popen(cmd, env=env, **kw)

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return self
        if not self.owner and not self._try_lock():   # another worker process runs the server
            port = self._read_port()
            if port:
                self.port = port
                return self
            if not self._try_lock():
                return self
        self.owner = True
        if self.lock_path:
            self.port = _free_port()
        self.overlay, self.overlay_mtime = read_overlay()
        self.env = solara_env(self.page, self.extra_env, self.overlay)
        self.proc = self._spawn(self.port, self.env)
        if self.lock_path:
            self._publish()
        atexit.register(self.stop)
        self._watch()
        return self

    def takeover(self):
        """The shared server is gone (its process ended): start it here if no other process did."""
        if self.owner or self.lock_path is None:
            return False
        if self._try_lock():
            self.start()
            return True
        port = self._read_port(1.0)
        if port and port != self.port:
            self.port = port
            return True
        return False

    def stop(self):
        self._stopped.set()
        w = self._watcher
        if w is not None and w is not threading.current_thread():
            w.join(WATCH_SECONDS + 15)
        procs = [self.proc] + [p for p, _ in self.draining.values()]
        for p in procs:
            if p is not None and p.poll() is None:
                p.terminate()
        for p in procs:
            if p is not None:
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()

    def ready(self, timeout=0.0):
        """True when the server answers (waits up to ``timeout`` seconds)."""
        self.refresh()
        t_end = time.time() + timeout
        while True:
            try:
                if _get(self.url + "/readyz")[0] == 200:
                    return True
            except Exception:  # noqa: BLE001
                pass
            with self._mutex:
                if self.proc is not None and self.proc.poll() is not None:
                    if self.restarts >= 5:
                        raise RuntimeError(f"{self.name}: the Solara server ended (exit code {self.proc.returncode})")
                    self.restarts += 1                # crashed or killed: start it again
                    self.proc = None
                    self.start()
            if not self.owner:
                self.takeover()
            if time.time() >= t_end:
                return False
            time.sleep(0.25)

    # ------------------------------------------------------------------------------------------ updates
    def _watch(self):
        if self._watcher is None:
            self._watcher = threading.Thread(target=self._watch_loop, name=f"solara-{self.name}-update", daemon=True)
            self._watcher.start()

    def _watch_loop(self):
        last_drain = 0.0
        while not self._stopped.wait(WATCH_SECONDS):
            try:
                d, m = read_overlay()
                if d and (d, m) != (self.overlay, self.overlay_mtime):
                    self.update(d, m)
                if self.draining and time.time() - last_drain >= DRAIN_CHECK_SECONDS:
                    last_drain = time.time()
                    self.drain()
            except Exception:  # noqa: BLE001
                log.exception("%s: update check failed", self.name)

    def update(self, overlay, mtime, timeout=180.0):
        """Start a server with the code of ``overlay``; once it answers, new page loads go to it."""
        env = solara_env(self.page, self.extra_env, overlay)
        port = _free_port()
        proc = self._spawn(port, env)
        t_end = time.time() + timeout
        while time.time() < t_end:
            if proc.poll() is not None:
                break
            try:
                if _get(f"http://127.0.0.1:{port}/readyz")[0] == 200:
                    with self._mutex:
                        if self.proc is not None and self.proc.poll() is None:
                            self.draining[self.port] = (self.proc, time.time())
                        self.proc, self.port, self.env = proc, port, env
                        self.overlay, self.overlay_mtime = overlay, mtime
                        self.restarts = 0
                        self._publish()
                    log.warning("%s: new version from %s on port %d; %d older server(s) until their sessions end",
                                self.name, overlay, port, len(self.draining))
                    return True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        if proc.poll() is None:
            proc.kill()
        self.overlay, self.overlay_mtime = overlay, mtime     # not again until the overlay changes
        log.error("%s: the new version from %s did not start; the running one stays", self.name, overlay)
        return False

    def sessions(self, port):
        try:
            return int(_get(f"http://127.0.0.1:{port}{INFO_PATH}")[1])
        except Exception:  # noqa: BLE001
            return None

    def drain(self, max_hours=None):
        """End the servers of earlier versions that have no open session any more."""
        max_s = 3600.0 * float(max_hours if max_hours is not None else os.environ.get("SOLARA_DRAIN_HOURS", 24))
        changed = False
        for port, (proc, since) in list(self.draining.items()):
            n = self.sessions(port) if proc.poll() is None else 0
            if proc.poll() is not None or n == 0 or time.time() - since > max_s:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                with self._mutex:
                    self.draining.pop(port, None)
                changed = True
                log.warning("%s: server of the earlier version (port %d) ended", self.name, port)
        if changed:
            with self._mutex:
                self._publish()


def _is_page_load(headers):
    """A top-level page or frame being loaded (it gets the newest version); everything else stays with its server."""
    dest = headers.get("sec-fetch-dest", "")
    if dest:
        return dest in ("document", "iframe", "frame", "embed", "object")
    return "text/html" in headers.get("accept", "")


def proxy_app(child: SolaraProcess, title="dashboard", extra_routes=None, start_timeout=120.0):
    """FastAPI app that forwards everything to ``child`` (HTTP and websockets)."""
    import httpx
    from fastapi import FastAPI, Request, WebSocket
    from fastapi.responses import PlainTextResponse, StreamingResponse

    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)
    clients = {}
    cookie = f"solara_gen_{child.name}"

    def client(port):
        if port not in clients:
            for p in [p for p in clients if p not in child.ports()]:      # servers that have ended
                c = clients.pop(p)
                asyncio.ensure_future(c.aclose())
            clients[port] = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                              timeout=httpx.Timeout(300.0, connect=10.0))
        return clients[port]

    def target(headers, cookies):
        """Port for a request: page loads go to the newest server, the rest to the server of their page."""
        child.refresh()
        if _is_page_load(headers):
            return child.port
        try:
            port = int(cookies.get(cookie, ""))
        except ValueError:
            return child.port
        return port if port in child.ports() else child.port

    async def wait_ready():
        if child.ready(0):
            return True
        t_end = time.time() + start_timeout
        while time.time() < t_end:
            await asyncio.sleep(0.5)
            if await asyncio.to_thread(child.ready, 0):
                return True
        return False

    def fwd_headers(scope_headers, root_path, scheme, host):
        h = [(k, v) for k, v in scope_headers if k.lower() not in HOP_BY_HOP and not k.lower().startswith("sec-websocket")]
        h += [("host", host), ("x-script-name", root_path.rstrip("/") or "/"),
              ("x-forwarded-proto", scheme), ("x-forwarded-host", host)]
        return h

    for path, fn in (extra_routes or {}).items():
        app.add_api_route(path, fn, include_in_schema=False)

    @app.websocket("/{path:path}")
    async def ws_proxy(ws: WebSocket, path: str):
        import websockets

        if not await wait_ready():
            await ws.close(code=1013)
            return
        port = target({}, ws.cookies)
        root = ws.scope.get("root_path", "")
        host = ws.headers.get("host", "localhost")
        scheme = "https" if ws.url.scheme == "wss" else "http"
        url = f"ws://127.0.0.1:{port}/{path}" + (f"?{ws.url.query}" if ws.url.query else "")
        hdrs = [(k, v) for k, v in fwd_headers(ws.headers.items(), root, scheme, host)
                if k.lower() != "host"]           # websockets sends its own; recent uvicorn versions reject two Host headers
        protos = [p.strip() for p in ws.headers.get("sec-websocket-protocol", "").split(",") if p.strip()]
        try:
            kw = {"additional_headers": hdrs}
            if "proxy" in inspect.signature(websockets.connect.__init__).parameters:
                kw["proxy"] = None                # 127.0.0.1: never through a proxy of the environment
            try:
                upstream = await websockets.connect(url, subprotocols=protos or None, max_size=None,
                                                    open_timeout=30, **kw)
            except TypeError:                     # websockets < 13
                upstream = await websockets.connect(url, subprotocols=protos or None, max_size=None,
                                                    open_timeout=30, extra_headers=hdrs)
        except Exception:  # noqa: BLE001
            await ws.close(code=1011)
            return
        await ws.accept(subprotocol=upstream.subprotocol)

        async def down():                         # Solara -> browser
            async for msg in upstream:
                if isinstance(msg, bytes):
                    await ws.send_bytes(msg)
                else:
                    await ws.send_text(msg)

        async def up():                           # browser -> Solara
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    await upstream.send(m["bytes"])
                elif m.get("text") is not None:
                    await upstream.send(m["text"])

        tasks = [asyncio.create_task(down()), asyncio.create_task(up())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await upstream.close()
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
    async def http_proxy(request: Request, path: str):
        if "/" + path == INFO_PATH:
            return PlainTextResponse("not found", status_code=404)
        if not await wait_ready():
            return PlainTextResponse(f"{title} is starting, please reload in a moment", status_code=503)
        port = target(request.headers, request.cookies)
        root = request.scope.get("root_path", "")
        host = request.headers.get("host", "localhost")
        hdrs = fwd_headers(request.headers.items(), root, request.url.scheme, host)
        c = client(port)
        req = c.build_request(request.method, "/" + path, params=request.url.query or None, headers=hdrs,
                              content=await request.body())
        r = await c.send(req, stream=True)
        out_headers = [(k, v) for k, v in r.headers.multi_items() if k.lower() not in HOP_BY_HOP]
        resp = StreamingResponse(r.aiter_raw(), status_code=r.status_code, background=_close(r))
        for k, v in out_headers:
            resp.headers.append(k, v)
        if request.cookies.get(cookie) != str(port):
            resp.set_cookie(cookie, str(port), path=(root.rstrip("/") or "") + "/", httponly=True, samesite="lax",
                            secure=request.url.scheme == "https" or
                            request.headers.get("x-forwarded-proto") == "https")
        return resp

    return app


def _close(r):
    from starlette.background import BackgroundTask

    return BackgroundTask(r.aclose)
