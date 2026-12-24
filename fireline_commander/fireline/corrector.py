"""A neural network that corrects the simulated fires.  Trained only on invented fires (see synth.py).

    python -m fireline.corrector data 0 500      make training examples for fires 0 to 499
    python -m fireline.corrector exam 80000 80108    the same for the exam fires (see hard_tests.py)
    python -m fireline.corrector cal01               the same for CAL01, for testing only
    python -m fireline.corrector train           train, using separate fires to decide when to stop

The simulation gives each cell five chances: not reached within 60 minutes, reached in 31-60, reached in 1-30, burning
now, burnt out.  The network sees those chances, the recent readings, the wind and the land, and nudges the five chances.
Because it works on the five together, burning <= affected and 30 minutes <= 60 minutes always hold.
CAL01 labels are never used to train it; they enter only through the sensor model, as before.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .belief import CENTRES, CHECKPOINTS, SOURCES, evidence, phase_belief, usable, without
from .faults import inside
from .preprocess import REPORTS, ROOT, N, available_by

BIG = Path(os.environ.get("FIRELINE_BIG", Path.home() / "OotyHacks/big_datasets/blackout_synth"))       # about 1 GB, so not in OneDrive
WEIGHTS = ROOT / "models/corrector.pt"
TARGETS = ["burning_now", "affected_now", "new_affected_3", "new_affected_6"]
PAIRS = ((5, 6), (7, 8), (15, 16))                                                # (east, north) channels, turned with the map; the last two channels too


def five(f):
    b, a, n3, n6 = (f[k] for k in TARGETS)
    x = np.stack([1 - a - n6, n6 - n3, n3, b, a - b]); x = np.clip(x, 1e-4, None); return x / x.sum(0)


def four(x):
    return dict(zip(TARGETS, (x[3], x[3] + x[4], x[2], x[1] + x[2])))


def smooth(x, s=2.0):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x, s, mode="constant")


def features(b, scenario, q, sensor, f, st, wind):
    """[channels, 64, 64].  Uses only packets that had arrived by checkpoint q."""
    e = b.engine; T, W = without(b.thermal[b.thermal.scenario_id == scenario], st.get("broken")), b.weather[b.weather.scenario_id == scenario]
    full = lambda v: np.full((N, N), float(v)); land = b.land(); p = usable(T, q).sort_values("event_step", kind="stable")
    x = list(np.log(five(f)))                                                     # 0-4
    now, before = wind[q], wind[max(q - 6, 0)]
    x += [full(now[0] / 8), full(now[1] / 8), full((now - before)[0] / 8), full((now - before)[1] / 8)]            # 5-8
    recent = available_by(W, q); recent = recent[recent.event_step >= q - 3].dropna(subset=["wind_u"])
    x += [full(len(recent) / 60), full(q / 72)] + land                             # 9-10, then land 11-16
    row, col, ev, heat = p.cell.to_numpy() // N, p.cell.to_numpy() % N, p.event_step.to_numpy(), p.heat.to_numpy(); src = p.source_id.to_numpy()
    belief = phase_belief(st, p); expect = np.zeros(len(p))
    for i, s in enumerate(SOURCES):
        m = src == s; expect[m] = belief[m] @ (np.exp(sensor.density(i)) @ CENTRES)
    for i, s in enumerate(SOURCES):
        m = src == s; last, age, bad, res, cnt = full(.2), full(1), full(0), full(0), full(0)
        last[row[m], col[m]] = heat[m]; age[row[m], col[m]] = np.minimum((q - ev[m]) / 12, 1)               # the newest reading wins
        for v in st["faults"].get(s, []):
            r, c = np.mgrid[:N, :N]; bad += inside(v, r, c, np.full((N, N), min(q, v["steps"][1]))) * v["probability"] * v["bias"]
        k = m & (ev >= q - 8); np.add.at(res, (row[k], col[k]), heat[k] - expect[k]); np.add.at(cnt, (row[k], col[k]), 1)
        x += [last, age, bad, smooth(res) / (smooth(cnt) + .02)]                   # does this source disagree with the simulation here?
    L = evidence(T, q, sensor, st["faults"]).reshape(N, N, -1)
    z = L - L.max(-1, keepdims=True); z = np.exp(z); z /= z.sum(-1, keepdims=True)       # what the packets say with no fire physics at all
    alone, lit = z[..., -1], z[..., max(q - 5, 0):q + 1].sum(-1)
    x += [alone, lit, smooth(alone, 1.5), smooth(lit, 1.5)]
    w, a = st["weight"], st["arrival"].float(); t = lambda v: v.cpu().numpy()
    hit = (a <= q).float() * w; mean = (hit * (q - a)).sum(0) / hit.sum(0).clamp_min(1e-3)
    sd = ((hit * (q - a - mean) ** 2).sum(0) / hit.sum(0).clamp_min(1e-3)).clamp_min(0).sqrt()
    x += [t(mean) / 24, t(sd) / 6, t((w * st["bias"]).sum(0)), t((w * st["drift"][:, 0, None, None]).sum(0)), t((w * st["drift"][:, 1, None, None]).sum(0))]
    return np.stack(x).astype(np.float32)


class Block(nn.Module):
    def __init__(self, i, o, drop=0.0):
        super().__init__(); self.a, self.b = nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1)
        self.n, self.m = nn.GroupNorm(8, o), nn.GroupNorm(8, o); self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity(); self.d = nn.Dropout2d(drop)

    def forward(self, x):
        return F.silu(self.skip(x) + self.m(self.b(self.d(F.silu(self.n(self.a(x)))))))


class Net(nn.Module):
    def __init__(self, inputs, width=40):
        super().__init__(); w = width
        self.d1, self.d2, self.d3 = Block(inputs, w), Block(w, 2 * w, .1), Block(2 * w, 4 * w, .2)
        self.u2, self.u1, self.out = Block(6 * w, 2 * w, .1), Block(3 * w, w), nn.Conv2d(w, 5, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)             # starts as "change nothing"
        self.register_buffer("mean", torch.zeros(1, inputs, 1, 1)); self.register_buffer("sd", torch.ones(1, inputs, 1, 1))

    def forward(self, x):
        z = ((x - self.mean) / self.sd).clamp(-6, 6); up = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)
        a = self.d1(z); b = self.d2(F.max_pool2d(a, 2)); c = self.d3(F.max_pool2d(b, 2))
        return x[:, :5] + self.out(self.u1(torch.cat([a, up(self.u2(torch.cat([b, up(c)], 1)))], 1)))


def turn(x, k, y=None):
    """One of the 8 ways to turn or mirror a map; east-north pairs turn with it."""
    x = x.clone()
    if k & 1: x = x.flip(-1); x[:, [e for e, _ in PAIRS + ((-2, -1),)]] *= -1; y = y if y is None else y.flip(-1)
    if k & 2: x = x.flip(-2); x[:, [n for _, n in PAIRS + ((-2, -1),)]] *= -1; y = y if y is None else y.flip(-2)
    if k & 4:
        x = x.transpose(-1, -2).clone(); y = y if y is None else y.transpose(-1, -2)
        for e, n in PAIRS + ((-2, -1),): x[:, [e, n]] = x[:, [n, e]]
    return x, y


def unturn(y, k):
    if k & 4: y = y.transpose(-1, -2)
    if k & 2: y = y.flip(-2)
    return y.flip(-1) if k & 1 else y


class Corrector:
    """Several networks, each looking at the map in all 8 directions, averaged."""

    def __init__(self, path=WEIGHTS, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu"); d = torch.load(path, map_location=self.device, weights_only=True)
        self.nets, self.share = [], d["share"]
        for s in d["nets"]: n = Net(s["mean"].shape[1], d["width"]).to(self.device); n.load_state_dict(s); self.nets.append(n.eval())

    @torch.no_grad()
    def __call__(self, x):
        """[batch, channels, 64, 64] -> [batch, 5, 64, 64] chances"""
        x = torch.as_tensor(x, device=self.device).float(); out = 0
        for n in self.nets:
            for k in range(8): out = out + unturn(torch.softmax(n(turn(x, k)[0]), 1), k)
        new = out / (8 * len(self.nets)); return (self.share * new + (1 - self.share) * torch.softmax(x[:, :5], 1)).cpu().numpy()


def label(f, q):
    A, L = f["arrival"], f["life"]
    return np.select([A > q + 6, A > q + 3, A > q, q < A + L], [0, 1, 2, 3], 4).astype(np.int8)


def add(b, f):
    """Let the Blackout model see one invented fire (and forget the previous one)."""
    import pandas as pd
    for k in ("thermal", "weather"): d = getattr(b, k); setattr(b, k, pd.concat([d[~d.scenario_id.str.startswith("SYN")], f[k]]))
    b.start[f["name"]] = f["start"]


def cal01():
    """Inputs and answers for the one labelled fire, six runs per checkpoint.  For testing only, never for training."""
    import pandas as pd
    from .belief import SensorModel
    from .blackout import RUNS, Blackout
    from .preprocess import RAW
    b, t, X, Y = Blackout(), pd.read_csv(RAW / "calibration_truth.csv"), [], []
    for q in CHECKPOINTS:
        s = SensorModel(exclude_cutoff=q); X.append([features(b, "CAL01", q, s, *b.run("CAL01", q, s, seed=j)) for j in range(RUNS)])
        d = t[t.cutoff_step == q].sort_values("cell_id"); Y.append(np.select([d.burning_now == 1, d.affected_now == 1, d.new_affected_3 == 1, d.new_affected_6 == 1], [3, 4, 2, 1], 0).reshape(N, N))
    np.savez(BIG / "cal01.npz", x=np.array(X).astype(np.float16), y=np.stack(Y))


def data(lo, hi, exam=False):
    from .belief import SensorModel
    from .blackout import Blackout
    from .synth import KINDS, SEEN, make
    BIG.mkdir(parents=True, exist_ok=True); b, s, t0 = Blackout(), SensorModel(), time.time()
    for i in range(lo, hi):
        out = BIG / (f"exam_{i:05d}.npz" if exam else f"{i:05d}.npz")
        if out.exists(): continue
        r = np.random.default_rng(i); kind = "ordinary" if r.random() < .4 else str(r.choice(SEEN))
        if exam: kind = list(KINDS)[i % len(KINDS)]                               # fires 80000 and up are never used for training or tuning
        f = make(b, i, kind, s); add(b, f); X, Y = [], []
        for q in CHECKPOINTS:
            o, st, wind = b.run(f["name"], q, s, seed=i, **({} if exam else dict(members=768, judges=192))); X.append(features(b, f["name"], q, s, o, st, wind)); Y.append(label(f, q))
        np.savez(out, x=np.stack(X).astype(np.float16), y=np.stack(Y), kind=kind)
        if i % 10 == lo % 10: print(i, kind, f"{(time.time() - t0) / (i - lo + 1):.1f}s each", flush=True)


def scores(p, y):
    """Mean squared error of the four asked-for chances."""
    t = F.one_hot(y.long(), 5).movedim(-1, 1).float()
    g = lambda v: torch.stack([v[:, 3], v[:, 3] + v[:, 4], v[:, 2], v[:, 1] + v[:, 2]], 1); return (g(p) - g(t)) ** 2


def train(width=40, epochs=40, nets=4, val=60, out=WEIGHTS, start=ROOT / "models/pretrained.pt", report="corrector_training.json", patterns=("00*.npz", "01*.npz")):
    dev = torch.device("cuda"); files = [f for p in patterns for f in sorted(BIG.glob(p))]; held = [f for f in files if 580 <= int(f.stem) < 580 + val]; files = [f for f in files if f not in held] + held; first = np.load(files[0])["x"].shape       # one fire at a time: little memory
    X = torch.empty(len(files) * 5, *first[1:], dtype=torch.float16, device=dev); Y = torch.empty(len(files) * 5, N, N, dtype=torch.int8, device=dev)
    for i, f in enumerate(files): d = np.load(f); X[5 * i:5 * i + 5] = torch.from_numpy(d["x"]).to(dev); Y[5 * i:5 * i + 5] = torch.from_numpy(d["y"]).to(dev)
    n = len(files); cut = (n - val) * 5; Xv, Yv = X[cut:].float(), Y[cut:]; base = scores(torch.softmax(Xv[:, :5], 1), Yv).mean((0, 2, 3)); states, hist, t0 = [], [], time.time()
    mean, sd = X[:cut:7].float().mean((0, 2, 3), keepdim=True), X[:cut:7].float().std((0, 2, 3), keepdim=True).clamp_min(1e-2); print(n, "fires", X.shape, "simulation alone", base.tolist(), flush=True)
    for j in range(nets):
        torch.manual_seed(j); net = Net(X.shape[1], width).to(dev)
        if start and Path(start).exists() and j % 2 == 0: net.load_state_dict(torch.load(start, map_location=dev, weights_only=True))
        net.mean.copy_(mean); net.sd.copy_(sd); ema = {k: v.clone() for k, v in net.state_dict().items()}
        opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=.03); steps = epochs * cut // 32; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); best = (9, None); test = Net(X.shape[1], width).to(dev).eval()
        for i in range(steps):
            k = torch.randint(cut, (32,), device=dev); x, y = turn(X[k].float(), int(torch.randint(8, (1,))), Y[k])
            with torch.autocast("cuda", torch.bfloat16): z = net(x)
            z = z.float(); loss = .3 * F.cross_entropy(z, y.long()) + 4 * scores(torch.softmax(z, 1), y).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); a = min(.998, (i + 1) / (i + 10))
            with torch.no_grad():
                for key, v in net.state_dict().items(): ema[key].lerp_(v, 1 - a) if v.is_floating_point() else ema[key].copy_(v)
            if (i + 1) % (steps // 12) == 0:
                test.load_state_dict(ema)
                with torch.no_grad(): v = torch.cat([scores(torch.softmax(test(c), 1), l) for c, l in zip(Xv.split(50), Yv.split(50))]).mean((0, 2, 3))
                rel = float((v / base).mean()); hist.append(dict(net=j, step=i + 1, val=v.tolist(), relative=rel)); print(j, i + 1, f"{time.time() - t0:.0f}s", [round(float(q), 4) for q in v], round(rel, 4), flush=True)
                if rel < best[0]: best = (rel, {k: v.clone() for k, v in ema.items()})
        states.append(best[1])
    torch.save(dict(nets=states, width=width, share=1.0), out)
    (REPORTS / report).write_text(json.dumps(dict(training_fires=n - val, stopping_fires=val, simulation_alone=dict(zip(TARGETS, base.tolist())), history=hist), indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if os.name == "nt":                                                           # stay awake while this program runs; no setting is changed
        import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if what in ("data", "exam"): data(int(sys.argv[2]), int(sys.argv[3]), what == "exam")
    elif what == "cal01": cal01()
    else: train()
