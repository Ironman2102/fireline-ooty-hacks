"""Local dashboard server; standard library only, no internet.  Run: python -m fireline.server [--port 8245] [--no-browser]"""
import json
import os
import re
import socket
import socketserver
import sys
import threading
import time
import traceback
import webbrowser
from functools import lru_cache, partial
from http.client import HTTPConnection
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from numbers import Real
from pathlib import Path
from urllib.parse import unquote


def stop(*lines):
    print("\nFireline cannot start.\n" + "\n".join(lines), flush=True); raise SystemExit(1)


def check():
    """Before the slow imports: say in plain words what is missing and what to do about it."""
    from importlib.util import find_spec
    here = Path(__file__).resolve().parents[1]; again = "Extract the whole zip again into a new folder, then start Fireline from there."
    if sys.stdout: sys.stdout.reconfigure(errors="replace")      # a folder name must not stop the start on an old console
    if sys.version_info < (3, 12):
        stop("It needs Python 3.12 or newer. This is Python " + sys.version.split()[0] + ".", "Get a newer one from https://www.python.org/downloads/ and tick 'Add python.exe to PATH'.")
    for f in ("web/index.html", "web/app.js", "web/home.js", "web/scene.js", "web/style.css", "web/data/static.json", "web/data/CAL01.json", "web/data/BLIND01.json", "web/data/BLIND02.json", "models/dispatch_rule.json", "models/messages.joblib",
              "reports/ignition_model.json", "reports/standby.json", "data/clean/terrain.parquet", "data/raw/core_reference/resources.csv"):
        try:
            b = (here / f).read_bytes(); ok = len(b) > 0
            if f.endswith(".json"): json.loads(b)
            if f.endswith(".parquet"): ok = b[:4] == b[-4:] == b"PAR1"
        except FileNotFoundError:
            stop(f"This file is missing: {f}", again)
        except OSError as e:
            stop(f"This file cannot be read: {f} ({e.strerror})", "Close programs that may be using it, or copy the folder to another place.")
        except ValueError:
            ok = False
        if not ok: stop(f"This file is damaged: {f}", again)
    lost = [n for m, n in (("numpy", "numpy"), ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("joblib", "joblib"), ("torch", "torch")) if find_spec(m) is None]
    if lost:
        stop("Python packages are missing: " + ", ".join(lost) + ".", "Install them once (needs internet; the download is large). Copy this line into a command window:", "",
             f'  "{sys.executable}" -m pip install -r "{here / "requirements.txt"}"', "", "Then start Fireline again.")
    print("Starting Fireline. The first start can take a minute.", flush=True)
    try:
        import torch                                               # noqa: F401
    except OSError as e:
        stop(f"PyTorch is installed but Windows cannot load it ({e}).", "This is most often cured by installing https://aka.ms/vs/17/release/vc_redist.x64.exe and starting again.", "If it says the paging file is too small, close other programs first.")


if __name__ == "__main__":
    if not __package__:                                            # started as a file instead of with -m
        sys.path[0] = str(Path(__file__).resolve().parents[1]); __package__ = "fireline"; import fireline      # noqa: F401
    check()

import numpy as np
import pandas as pd
import torch
from .ops import Operations, STRATEGIES
from .preprocess import CLEAN, REPORTS, ROOT, N
from .message_model import read
from .story import replay

LOCK, ENGINE = threading.Lock(), None
BUSY = threading.BoundedSemaphore(4)                               # one fire is calculated at a time; three more may wait
MAX_BODY, HEAD_S, BODY_S = 10_000, 15, 4                           # bytes; seconds to send the headers; seconds to send the message


class Refused(AssertionError, ValueError):
    """The request is wrong. The text is written for the user, so it is the only error text the page ever shows."""


# name: (words for the user, lowest, highest, whole number?, value when left out; None = must be given)
NUMBERS = {"wind_ms": ("wind speed in m/s", 0, 20, False, None), "wind_from": ("wind direction in degrees", -36000, 36000, False, None),
           "turn": ("wind turn in degrees", -36000, 36000, False, None), "delay": ("crew delay in steps of 10 minutes", 0, 36, True, None),
           "success": ("chance that treatment works", .1, 1, False, None), "world": ("luck number", 0, 9999, True, None),
           "crews": ("number of crew sets", 1, 3, True, 1), "embers": ("ember rate", 0, .05, False, 0), "flare": ("flare-up rate", 0, .05, False, 0)}


def number(v, lo, hi, whole=False):
    """True for a real number in range. NaN and infinity fail the range test; true and false are not numbers."""
    return isinstance(v, Real) and not isinstance(v, bool) and bool(lo <= v <= hi) and (not whole or v == int(v))


@lru_cache(1)
def rock():
    """The cells that cannot burn, from the same table as the fire engine, so a bad start is refused without waiting for the GPU."""
    t = pd.read_parquet(CLEAN / "terrain.parquet", columns=["cell", "burnable"])
    return frozenset(t.cell[~t.burnable].tolist())


def setup(q):
    """Validate everything from the browser. A wrong value is refused, never changed to another one."""
    if not isinstance(q, dict):
        raise Refused("the request must be a list of named settings")
    bad, cells = [], q.get("cells")
    if not isinstance(q.get("strategy"), str) or q["strategy"] not in STRATEGIES:
        bad.append("strategy must be one of " + ", ".join(STRATEGIES))
    if not isinstance(cells, (list, tuple)) or not 1 <= len(cells) <= 2 or not all(number(c, 0, N * N - 1, True) for c in cells):
        bad.append(f"cells must be a list of one or two whole numbers from 0 to {N * N - 1}")
    elif hit := [int(c) for c in cells if int(c) in rock()]:
        bad.append("cells: " + " and ".join(f"C{c:04d}" for c in dict.fromkeys(hit)) + " is rock and rock cannot burn")
    v = {}
    for k, (words, lo, hi, whole, default) in NUMBERS.items():
        v[k] = q.get(k, default)
        if not number(v[k], lo, hi, whole):
            bad.append(f"{k} ({words}) must be a {'whole ' * whole}number from {lo} to {hi}")
    if not isinstance(q.get("standby", False), bool):
        bad.append("standby must be true or false")
    if bad:
        raise Refused("; ".join(bad))
    ms, frm, turn = float(v["wind_ms"]), np.radians(float(v["wind_from"])), np.radians(float(v["turn"]))
    ang = np.where(np.arange(73) >= 6, frm + turn, frm)
    wind = np.stack([-ms * np.sin(ang), -ms * np.cos(ang)], 1)
    def crews(times):
        global ENGINE
        ops = Operations(ENGINE, success=float(v["success"])); ENGINE = ops.e
        if q.get("standby"):                                   # what-if: crews wait at the points chosen in standby.py
            at = {x["unit"]: x["cell"] for x in json.loads((REPORTS / "standby.json").read_text())["positions"]}
            ops.home = torch.tensor([[at[n] // N, at[n] % N] for n in ops.names], dtype=torch.float32, device=ops.e.device)
        return ops.with_crews(times)
    return [int(c) for c in cells], wind, int(v["delay"]), crews, dict(embers=float(v["embers"]), flare=float(v["flare"]))


def simulate(q):
    cells, wind, delay, crews, extra = setup(q)
    with LOCK:
        t = time.time(); ops = crews(int(q.get("crews", 1)))
        r = replay(ops, q["strategy"], int(q["world"]), cells, wind, delay, **extra)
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
    m = q.get("message") if isinstance(q, dict) else None
    if not isinstance(m, str) or len(m) > 400:                     # a cut message could lose its "not" or its second place
        raise Refused("message must be text of at most 400 characters")
    return {"message": m, "record": read(m)}


class Handler(SimpleHTTPRequestHandler):
    timeout = HEAD_S                                               # only until the headers are in; see parse_request

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass                                                   # the browser has gone, or the viewer skipped to another place

    def parse_request(self):
        ok = super().parse_request(); self.connection.settimeout(None)      # no limit on a simulation or on a film
        return ok

    def body(self):
        """The JSON sent with a request. A wrong length or a half-sent message is refused in seconds."""
        n = [x.strip(" \t") for x in self.headers.get_all("Content-Length", [])]
        if len(set(n)) != 1 or not re.fullmatch(r"[0-9]+", n[0]):
            raise Refused("the request must state its length once, as a whole number (Content-Length)")
        if len(n[0].lstrip("0")) > 9 or int(n[0]) > MAX_BODY:
            raise Refused(f"the request is too long; the limit is {MAX_BODY} bytes")
        left, b, end = int(n[0]), b"", time.monotonic() + BODY_S
        try:
            while left and (s := end - time.monotonic()) > 0:
                self.connection.settimeout(s); x = self.rfile.read1(left)
                if not x: break
                b += x; left -= len(x)
        except TimeoutError:
            pass
        finally:
            self.connection.settimeout(None)
        if left:
            raise Refused("the request is shorter than the length it stated")
        try:
            return json.loads(b)
        except (ValueError, RecursionError):
            raise Refused("the request is not valid JSON") from None

    def answer(self):
        """(code, JSON). Only Refused texts reach the user; anything unexpected goes to the console."""
        try:
            ours = {f"http://{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
            if not {o.lower() for o in self.headers.get_all("Origin", [])} <= ours:      # browsers always send it with POST, so another website cannot start work here
                return 403, json.dumps({"error": "only the Fireline page itself may use this address"})
            f = {"/api/run": simulate, "/api/win": what_wins, "/api/report": report}.get(self.path)
            if f is None:
                raise Refused("unknown address")
            q = self.body()
            if f is report:
                return 200, json.dumps(f(q), allow_nan=False)
            setup(q)                                               # a wrong request is told so even when others are waiting
            if not BUSY.acquire(blocking=False):
                return 503, json.dumps({"error": "Fireline is still working on earlier requests; try again in a minute"})
            try:
                return 200, json.dumps(f(q), allow_nan=False)
            finally:
                BUSY.release()
        except Refused as e:
            return 400, json.dumps({"error": str(e)})
        except ConnectionError:
            raise                                                  # the browser has gone; handle() deals with it
        except Exception:
            traceback.print_exc()
            return 500, json.dumps({"error": "something went wrong inside Fireline; the details are in its console window"})

    def do_POST(self):
        code, out = self.answer(); b = out.encode()
        try:
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            if code != 200:                                        # throw away what was not read, or Windows drops our answer with it
                self.connection.shutdown(socket.SHUT_WR); end = time.monotonic() + 2
                while (s := end - time.monotonic()) > 0:
                    self.connection.settimeout(s)
                    if not self.connection.recv(65536): break
        except OSError:
            pass                                                   # the browser has gone
        self.close_connection = True

    def list_directory(self, path):
        self.send_error(404)

    def send_head(self):
        if re.search(r"[\\\0]", unquote(self.path)):               # no page has these; "/\\\\site" would send the browser to another website
            return self.send_error(404)
        return super().send_head()

    def do_GET(self):
        """Browsers ask for a film in parts; without this a viewer cannot skip ahead."""
        p, m = Path(name := self.translate_path(self.path)), re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", self.headers.get("Range", ""))
        if not m or not (m[1] or m[2]) or not name.endswith(".mp4") or not p.is_file():
            return super().do_GET()
        size = p.stat().st_size; a = int(m[1]) if m[1] else max(0, size - int(m[2])); b = min(int(m[2]), size - 1) if m[1] and m[2] else size - 1
        if a > b:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.send_header("Content-Length", "0"); return self.end_headers()
        self.send_response(206); self.send_header("Content-Type", "video/mp4"); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}"); self.send_header("Content-Length", str(b - a + 1)); self.end_headers()
        with open(p, "rb") as f:
            f.seek(a); left = b - a + 1
            while left and (x := f.read(min(left, 262144))): self.wfile.write(x); left -= len(x)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store"); super().end_headers()

    def log_message(self, *a): pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"                          # on Windows this would let two programs share one port, and either may answer

    def server_bind(self):
        if os.name == "nt": self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)      # and no later program may take it from us
        socketserver.TCPServer.server_bind(self)                   # the standard one also looks up the computer's name, which is slow without a network
        self.server_name, self.server_port = self.server_address[:2]


def ours(port):
    """True when the program on this port is Fireline."""
    try:
        c = HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/"); return b"<title>Fireline" in c.getresponse().read(4000)
    except Exception:
        return False


def listen(port, tries=20):
    """(server, port). The server is None when Fireline already runs there. A port used by another program is passed over."""
    for p in range(port, min(port + tries, 65536)):
        try:
            return Server(("127.0.0.1", p), partial(Handler, directory=str(ROOT / "web"))), p
        except OSError:
            if ours(p): return None, p
            print(f"Port {p} is used by another program; trying the next one.", flush=True)
    stop(f"Ports {port} to {p} are all in use.", "Restart the computer, or choose another port: python -m fireline.server --port 9000")


def show(url):
    """Open the page without waiting for the browser: some block, and some computers have none."""
    def go():
        try: webbrowser.open(url)
        except Exception: pass                                     # the address is on the screen
    threading.Thread(target=go, daemon=True).start()


def main(args):
    port = 8245
    if "--port" in args:
        v = (args[args.index("--port") + 1:] or [""])[0]
        if not (v.isascii() and v.isdigit() and 1 <= int(v[:6]) <= 65535): stop("--port needs a whole number from 1 to 65535, for example --port 9000")
        port = int(v)
    try:
        Operations(); read("fire at C2015, 10 minutes ago")       # opens every data and model file the page needs
    except Exception as e:
        traceback.print_exc(); stop(f"A data or model file could not be used ({type(e).__name__}; details above).", "Install the exact package versions in requirements.txt, or extract the whole zip again into a new folder.")
    s, port = listen(port); url = f"http://127.0.0.1:{port}"
    if s is None:
        print("Fireline is already running at", url, "\nTo restart it, close its other window first.", flush=True)
    else:
        print("Fireline is running at", url, "\nIf no page opens, type that address into a browser.\nKeep this window open. Press Ctrl+C to stop.", flush=True)
        if not torch.cuda.is_available(): print("No NVIDIA GPU was found, so simulations run on the processor.\nThe trained rule answers in seconds. Our planner needs about half a minute for one fire, and several minutes for two.", flush=True)
    if "--no-browser" not in args:
        show(url)
    if s is None:
        return time.sleep(2 * ("--no-browser" not in args))        # give the browser time to open
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("Fireline has stopped.")


if __name__ == "__main__":
    main(sys.argv[1:])
