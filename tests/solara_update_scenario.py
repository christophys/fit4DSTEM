"""Scenario of test_solara_update.py, run in a process of its own (Solara, uvicorn and websockets are not imported
into the test process: with PyTorch loaded as well, that process could crash when it ends).

python solara_update_scenario.py <module of solara_proxy> <empty folder>
"""
import asyncio
import importlib
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import websockets

sp = importlib.import_module(sys.argv[1])

PAGE = '''
import os, pathlib
pathlib.Path(os.environ["MARK_DIR"], "imported_%s").touch()
import solara
@solara.component
def Page():
    solara.Text("version %s")
'''


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app):
    import uvicorn

    port = _port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    server.thread = threading.Thread(target=server.run, daemon=True)
    server.thread.start()
    for _ in range(100):
        if server.started:
            return server, port
        time.sleep(0.1)
    raise RuntimeError("proxy did not start")


def _wait(cond, timeout=90):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(0.3)
    return False


async def _session(port, gen):
    """A Solara session through the proxy, routed by the cookie of its page."""
    url = f"ws://127.0.0.1:{port}/jupyter/api/kernels/k{gen}/channels?session_id=s{gen}"
    hdr = {"Cookie": f"solara_gen_t={gen}; solara-session-id=s{gen}"}
    try:
        return await websockets.connect(url, additional_headers=hdr, proxy=None)
    except TypeError:
        return await websockets.connect(url, extra_headers=hdr)


def main(tmp_path):
    base, new, marks = tmp_path / "base", tmp_path / "overlay-2", tmp_path / "marks"
    for d, v in ((base, "1"), (new, "2")):
        d.mkdir()
        (d / "tpage.py").write_text(PAGE % (v, v))
    marks.mkdir()
    (tmp_path / "nd").mkdir()
    ofile = tmp_path / "nd" / "current"
    os.environ["NOMAD_DASHBOARDS_OVERLAY"] = str(ofile)
    sp.WATCH_SECONDS, sp.DRAIN_CHECK_SECONDS = 0.3, 0.5

    child = sp.SolaraProcess("tpage:Page", name="t", shared=False,
                             env={"PYTHONPATH": str(base), "MARK_DIR": str(marks)}).start()
    server, port = _serve(sp.proxy_app(child, title="t"))
    try:
        assert child.ready(90)
        r = httpx.get(f"http://127.0.0.1:{port}/", headers={"accept": "text/html", "sec-fetch-dest": "document"},
                      timeout=60, trust_env=False)
        assert r.status_code == 200
        old = child.port
        assert r.cookies.get("solara_gen_t") == str(old)
        assert _wait(lambda: (marks / "imported_1").exists())
        # the info path of the child is not reachable from outside
        assert httpx.get(f"http://127.0.0.1:{port}{sp.INFO_PATH}", trust_env=False).status_code == 404

        async def scenario():
            ws_old = await _session(port, old)
            assert _wait(lambda: child.sessions(old) == 1, 30)

            ofile.write_text(str(new))                       # update_nomad.sh --dashboards
            assert await asyncio.to_thread(_wait, lambda: child.port != old)
            assert (marks / "imported_2").exists() or await asyncio.to_thread(
                _wait, lambda: (marks / "imported_2").exists(), 30)
            assert set(child.ports()) == {child.port, old}

            # a page load goes to the new version and moves the cookie; the open session stays where it is
            r2 = httpx.get(f"http://127.0.0.1:{port}/", headers={"sec-fetch-dest": "iframe"}, timeout=60,
                           trust_env=False, cookies={"solara_gen_t": str(old)})
            assert r2.cookies.get("solara_gen_t") == str(child.port)
            ws_new = await _session(port, child.port)
            assert await asyncio.to_thread(_wait, lambda: child.sessions(child.port) == 1, 30)
            await asyncio.sleep(1.5)                         # a few drain checks: the old server still has a session
            assert old in child.ports() and child.sessions(old) == 1

            await ws_old.close()                             # last session of the old version closed: it ends
            assert await asyncio.to_thread(_wait, lambda: old not in child.ports(), 30)
            await ws_new.close()

        asyncio.run(scenario())
        assert child.proc.poll() is None and child.restarts == 0
        # a cookie naming a port that is not a server of this dashboard is ignored
        r3 = httpx.get(f"http://127.0.0.1:{port}/readyz", cookies={"solara_gen_t": "22"}, trust_env=False)
        assert r3.status_code == 200 and r3.cookies.get("solara_gen_t") == str(child.port)
    finally:
        server.should_exit = True
        server.thread.join(15)
        child.stop()
        assert not child._watcher.is_alive()



if __name__ == "__main__":
    main(Path(sys.argv[2]))
    print("OK")
