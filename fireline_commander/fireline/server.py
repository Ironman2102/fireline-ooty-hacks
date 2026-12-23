"""Local dashboard server; standard library only, no internet.  Run: python -m fireline.server"""
import json
import re
import threading
import time
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import torch
from .command import rotate
from .ops import Operations, STRATEGIES
from .preprocess import REPORTS, ROOT, N
from .message_model import read
from .story import replay

LOCK, ENGINE = threading.Lock(), None


def setup(q):
    """Validate everything from the browser."""
    global ENGINE
    cells = [int(c) for c in q["cells"]][:2]
    assert q["strategy"] in STRATEGIES and cells and all(0 <= c < N * N for c in cells), "unknown strategy or cell"
    bad = [k for k in ("wind_ms", "wind_from", "turn", "delay", "success", "world") if not isinstance(q.get(k), (int, float)) or not np.isfinite(q[k])]
    assert not bad, "please give a number for " + ", ".join(bad)
    ms, frm, turn = float(np.clip(q["wind_ms"], 0, 20)), np.radians(float(q["wind_from"])), np.radians(float(q["turn"]))
    ang = np.where(np.arange(73) >= 6, frm + turn, frm)
    wind = np.stack([-ms * np.sin(ang), -ms * np.cos(ang)], 1)
    def crews(times):
        global ENGINE
        ops = Operations(ENGINE, success=float(np.clip(q["success"], .1, 1))); ENGINE = ops.e
        if q.get("standby"):                                   # what-if: crews wait at the points chosen in standby.py
            at = {x["unit"]: x["cell"] for x in json.loads((REPORTS / "standby.json").read_text())["positions"]}
            ops.home = torch.tensor([[at[n] // N, at[n] % N] for n in ops.names], dtype=torch.float32, device=ops.e.device)
        return ops.with_crews(times)
    return cells, wind, int(np.clip(q["delay"], 0, 36)), crews, dict(embers=float(np.clip(q.get("embers", 0), 0, .05)), flare=float(np.clip(q.get("flare", 0), 0, .05)))


def simulate(q):
    cells, wind, delay, crews, extra = setup(q)
    with LOCK:
        t = time.time(); ops = crews(int(np.clip(q.get("crews", 1), 1, 3)))
        assert all(bool(ops.e.burnable[c // N, c % N]) for c in cells), "rock cannot burn"
        r = replay(ops, q["strategy"], int(np.clip(q["world"], 0, 9999)), cells, wind, delay, **extra)
    return r | {"wind": wind.round(2).tolist(), "seconds": round(time.time() - t, 1)}


def what_wins(q, worlds=32):
    """Chance of stopping this fire with more crews or an earlier start; trained rule, so it answers in seconds."""
    cells, wind, delay, crews, extra = setup(q); rows = []
    with LOCK:
        t = time.time()
        for m in (1, 2, 3):
            ops = crews(m)
            for d in sorted({0, delay // 2, delay}):
                r = ops.run("trained_rule", list(range(400, 400 + worlds)), cells, wind, dispatch_from=d, **extra)
                rows.append(dict(crews=6 * m, delay_min=10 * d, stopped=int(r.contained_min.notna().sum()), fires=worlds, burned_ha=round(float(r.burned_ha.mean()))))
    return {"rows": rows, "seconds": round(time.time() - t, 1)}


def report(q):
    """Read one field message. Nothing is added to the map until a person confirms it."""
    m = str(q["message"])[:400]; r = read(m)
    return {"message": m, "record": r}


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        code = 200
        try:
            f = {"/api/run": simulate, "/api/win": what_wins, "/api/report": report}.get(self.path); assert f, "unknown address"
            out = f(json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 10_000))))
        except Exception as e:
            code, out = 400, {"error": str(e) or type(e).__name__}
        b = json.dumps(out).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        """Browsers ask for a film in parts; without this a viewer cannot skip ahead."""
        p, m = Path(self.translate_path(self.path)), re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not m or p.suffix != ".mp4" or not p.is_file():
            return super().do_GET()
        size = p.stat().st_size; a = int(m[1]); b = min(int(m[2] or size - 1), size - 1)
        if a > b:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.send_header("Content-Length", "0"); return self.end_headers()
        self.send_response(206); self.send_header("Content-Type", "video/mp4"); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}"); self.send_header("Content-Length", str(b - a + 1)); self.end_headers()
        try:
            with open(p, "rb") as f:
                f.seek(a); left = b - a + 1
                while left and (x := f.read(min(left, 262144))): self.wfile.write(x); left -= len(x)
        except ConnectionError:
            pass                                                   # the viewer skipped to another place

    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()

    def log_message(self, *a): pass


if __name__ == "__main__":
    url = "http://127.0.0.1:8245"
    s = ThreadingHTTPServer(("127.0.0.1", 8245), partial(Handler, directory=str(ROOT / "web")))
    print("Fireline is running at", url, "\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    import sys
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    s.serve_forever()
