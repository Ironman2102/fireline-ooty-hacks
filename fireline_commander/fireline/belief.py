"""Blackout core: reconstruct a hidden fire from late, missing and contradictory packets.

1. `SensorModel`  how each source reads unburnt / burning / burnt ground, with a junk component.
2. `evidence`     L[c, s] = log-likelihood of every ARRIVED packet on cell c if fire reached it at step s.
                  Late packets need no special case: they are scored at the step they were measured.
3. `reconstruct`  simulated fires whose ignition draws are tilted by that evidence (look-ahead
                  proposal), then weighted region by region so one bad corner cannot kill a good fire.
4. `forecast`     the same fires simply run on, so burning <= affected and new30 <= new60 always hold.
"""
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter1d
from .engine import FireEngine, NEVER, masks
from .faults import BIASES, inside, scan
from .risk import equilibrium_moisture
from .preprocess import CLEAN, RAW, N, available_by

SOURCES = ["DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]
CHECKPOINTS = (18, 30, 42, 54, 66)
BURN_STEPS = (4, 5, 6, 7)                    # a cell burns 40-70 minutes (measured on CAL01)
K = 50                                       # heat bins
CENTRES = (np.arange(K) + .5) / K


def heat_bin(h):
    return np.clip((np.asarray(h) * K).astype(int), 0, K - 1)


class SensorModel:
    """How each source reads unburnt / burning / burnt ground. Learned from CAL01 labels only.

    Readings inside a detected regional fault are left out, so the model describes HEALTHY sensors.
    """

    def __init__(self, exclude_cutoff=None, prior=40.0, junk=0.02, clean=True):
        t = pd.read_parquet(CLEAN / "thermal_packets.parquet")
        t = t[(t.scenario_id == "CAL01") & t.heat.notna()]
        c = pd.read_csv(RAW / "calibration_truth.csv")
        rows, e = [], t.event_step.to_numpy()
        for q in CHECKPOINTS:
            if q == exclude_cutoff:
                continue
            k = c[c.cutoff_step == q].sort_values("cell_id")
            burn, aff = k.burning_now.to_numpy()[t.cell] == 1, k.affected_now.to_numpy()[t.cell] == 1
            phase = np.full(len(t), -1)
            phase[~aff & (e <= q)] = 0                                   # still unburnt later, so unburnt then
            phase[burn & (e == q)] = 1
            phase[aff & ~burn & (e >= q)] = 2                            # already out, so out from then on
            rows.append(t.assign(phase=phase)[phase >= 0])
        d = pd.concat(rows).drop_duplicates(["packet_id", "phase"])
        self.prior, self.junk = prior, junk
        self._fit(d)
        self.calibration_faults = {}
        for _ in range(2 if clean else 0):
            bad = np.zeros(len(d), bool)
            for i, s in enumerate(SOURCES):
                m = (d.source_id == s).to_numpy(); x = d[m]
                f = scan(x.cell.to_numpy() // N, x.cell.to_numpy() % N, x.event_step.to_numpy(),
                         [self.density(i, bias)[x.phase, heat_bin(x.heat)] - self.density(i)[x.phase, heat_bin(x.heat)]
                          for bias in BIASES], 72)
                if f["probability"] > .5:
                    self.calibration_faults[s] = f
                    bad[m] = inside(f, x.cell.to_numpy() // N, x.cell.to_numpy() % N, x.event_step.to_numpy())
            self._fit(d[~bad])

    def _fit(self, d):
        b = heat_bin(d.heat)
        self.p = np.zeros((len(SOURCES), 3, K))
        sm = lambda v: gaussian_filter1d(v.astype(float), 1.5, mode="nearest")
        for ph in range(3):
            pool = sm(np.bincount(b[d.phase == ph], minlength=K)) + .02
            for i, s in enumerate(SOURCES):
                n = sm(np.bincount(b[(d.phase == ph) & (d.source_id == s)], minlength=K))
                self.p[i, ph] = (n + self.prior * pool / pool.sum()) / (n.sum() + self.prior)

    def density(self, source, bias=0.0):
        """[3, K] log-probability of each heat bin when the source reads `bias` too hot (clipped to 0-1)."""
        moved = np.zeros((3, K))
        np.add.at(moved.T, heat_bin(np.clip(CENTRES + bias, 0, 1)), self.p[source].T)
        if bias:
            moved = gaussian_filter1d(moved, .7, axis=1, mode="nearest")
        return np.log((1 - self.junk) * moved + self.junk / K)


def usable(packets, cutoff):
    p = available_by(packets, cutoff)
    return p[p.heat.notna() & (p.event_step <= cutoff)]


def packet_loglik(p, sensor, faults=None):
    """[packets, 3] log-likelihood of each reading by ground phase, averaged over 'healthy' and 'faulty'."""
    out = np.zeros((len(p), 3)); b = heat_bin(p.heat); src = p.source_id.to_numpy()
    r, c, e = p.cell.to_numpy() // N, p.cell.to_numpy() % N, p.event_step.to_numpy()
    for i, s in enumerate(SOURCES):
        m = src == s; out[m] = sensor.density(i)[:, b[m]].T
        for f in (faults or {}).get(s, []):
            k = m & inside(f, r, c, e); q = np.clip(f["probability"], 1e-9, 1 - 1e-9)
            out[k] = np.logaddexp(np.log1p(-q) + out[k], np.log(q) + sensor.density(i, f["bias"])[:, b[k]].T)
    return out


def evidence(packets, cutoff, sensor, faults=None, burn=BURN_STEPS):
    """[N*N, cutoff + 2] log-likelihood table; the last column means 'not reached by the cutoff'."""
    p = usable(packets, cutoff)
    ll, e, cell = packet_loglik(p, sensor, faults), p.event_step.to_numpy(), p.cell.to_numpy()
    k, tabs = np.arange(len(p)), []
    for d in burn:
        L = np.zeros((N * N, cutoff + 2))
        for s in range(cutoff + 2):
            arrive = s if s <= cutoff else NEVER
            np.add.at(L[:, s], cell, ll[k, np.where(e < arrive, 0, np.where(e < arrive + d, 1, 2))])
        tabs.append(L)
    return np.logaddexp.reduce(tabs, 0) - np.log(len(burn))


def phase_belief(st, p):
    """[packets, 3] probability that each packet's cell was unburnt / burning / burnt when measured."""
    dev = st["arrival"].device
    r, c = torch.tensor(p.cell.to_numpy() // N, device=dev), torch.tensor(p.cell.to_numpy() % N, device=dev)
    e = torch.tensor(p.event_step.to_numpy(), device=dev)
    a, w, b = st["arrival"][:, r, c], st["weight"][:, r, c], st["burn"][:, r, c]
    lit, out = a <= e, e >= a + b
    q = torch.stack([(w * ~lit).sum(0), (w * (lit & ~out)).sum(0), (w * (lit & out)).sum(0)], 1).cpu().numpy()
    return np.clip(q, .01, None) / np.clip(q, .01, None).sum(1, keepdims=True)


def put_on_trial(engine, packets, wind, cutoff, sensor, start_cell, rounds=2, members=512, **kw):
    """Judge each source against the other three. Returns {source: [fault, ...]} with probabilities."""
    p, faults, verdict = usable(packets, cutoff), {}, {}
    for _ in range(rounds):
        verdict = {}
        for i, s in enumerate(SOURCES):
            x = p[p.source_id == s]
            others = evidence(packets[packets.source_id != s], cutoff, sensor, faults)
            belief = np.log(phase_belief(reconstruct(engine, others, wind, cutoff, start_cell, members=members, **kw), x))
            mix = lambda bias: np.logaddexp.reduce(belief + sensor.density(i, bias)[:, heat_bin(x.heat)].T, 1)
            h0 = mix(0.0)
            verdict[s] = scan(x.cell.to_numpy() // N, x.cell.to_numpy() % N, x.event_step.to_numpy(),
                              [mix(b) - h0 for b in BIASES], cutoff)
        faults = {s: [f] for s, f in verdict.items() if f["probability"] > .05}
    return faults, verdict


def wind_history(weather, cutoff, last_step, smooth=1):
    """Robust network wind per step from ARRIVED packets; the last estimate persists into the future."""
    w = available_by(weather, cutoff).dropna(subset=["wind_u", "wind_v"])
    out, n = np.full((last_step + 1, 2), np.nan), np.zeros(last_step + 1, int)
    for s in range(cutoff + 1):
        near = w[(w.event_step - s).abs() <= smooth]
        n[s] = len(near)
        if n[s] >= 3:
            out[s] = near[["wind_u", "wind_v"]].median()
    return pd.DataFrame(out).ffill().bfill().to_numpy(), n


def moisture_bias(weather, cutoff, last_step, coef):
    """Spread change per step from temperature and humidity, via equilibrium fuel moisture.

    'Normal' is the organisers' average-day table. Only ARRIVED packets are used; the last value persists.
    """
    n = pd.read_parquet(CLEAN / "weather_normal.parquet")
    w = available_by(weather, cutoff); out = np.full(last_step + 1, np.nan)
    ref = equilibrium_moisture(n.temp_c.mean(), n.humidity_pct.mean())
    for s in range(cutoff + 1):
        x = w[(w.event_step - s).abs() <= 2]
        if len(x) >= 5:
            out[s] = coef["moisture"] * (equilibrium_moisture(x.temp_c.median(), x.humidity_pct.median()) - ref)
    return pd.Series(out).ffill().bfill().fillna(0).to_numpy()


def _regional(x, radius):
    """Sum each cell's log-weight over its neighbourhood."""
    k = 2 * radius + 1
    return torch.nn.functional.avg_pool2d(x[:, None], k, 1, radius, count_include_pad=True)[:, 0] * k * k


def reconstruct(engine, L, wind, cutoff, start_cell, members=512, burn=BURN_STEPS, bias=0.0, wind_gain=1.0,
                wind_sd=0.6, bias_sd=0.0, guide=1.0, hold=0.03, radius=4, temper=0.3, seed=0, moist=None):
    dev = engine.device
    gen = torch.Generator(dev).manual_seed(seed)
    ev = torch.tensor(L, dtype=torch.float32, device=dev).T.reshape(cutoff + 2, N, N) * guide
    V = ev.clone()                                     # V[s]: value of being unburnt just before step s
    for s in range(cutoff, 0, -1):
        V[s] = torch.logaddexp(np.log(hold) + ev[s], np.log1p(-hold) + V[s + 1])
    a = engine.start(members, start_cell)
    burn_steps = torch.tensor(burn, dtype=torch.int16, device=dev)[
        torch.randint(len(burn), (members, N, N), device=dev, generator=gen)]
    drift = torch.randn(members, 2, device=dev, generator=gen) * wind_sd
    # every fire gets its own physics: varying weather alone leaves an ensemble overconfident
    bias = bias + torch.randn(members, 1, 1, device=dev, generator=gen) * bias_sd
    logw = torch.zeros(members, N, N, device=dev)
    w = torch.tensor(wind, dtype=torch.float32, device=dev)
    m = np.zeros(cutoff + 1) if moist is None else moist
    for s in range(cutoff):
        lam = engine.hazard(a, s, w[s] + drift, burn_steps, bias=bias + m[s], wind_gain=wind_gain)
        p = -torch.expm1(-lam)
        yes, no = torch.log(p.clamp_min(1e-12)) + ev[s + 1], -lam + V[s + 2 if s + 1 < cutoff else cutoff + 1]
        total = torch.logaddexp(yes, no)
        free = a == NEVER
        logw += torch.where(free, total - V[s + 1], 0.0)
        a[free & (lam > 0) & (torch.rand(p.shape, device=dev, generator=gen) < torch.exp(yes - total))] = s + 1
    local = _regional(logw, radius) * temper
    weight = torch.softmax(local, 0)
    return {"arrival": a, "weight": weight, "drift": drift, "bias": bias, "burn": burn_steps, "gen": gen,
            "ess": float((1 / (weight ** 2).sum(0)).median())}


def forecast(engine, st, wind, cutoff, wind_gain=1.0, turn_chance=0.02, horizons=(3, 6), moist=None):
    """turn_chance: per-step chance of a wind turn we cannot see coming (random direction, same speed)."""
    a, dev, burn_steps, gen = st["arrival"].clone(), engine.device, st["burn"], st["gen"]
    w = torch.tensor(wind, dtype=torch.float32, device=dev)
    avg = lambda m: (m.float() * st["weight"]).sum(0).cpu().numpy()
    burn, aff = masks(a, cutoff, burn_steps)
    out = {"burning_now": avg(burn), "affected_now": avg(aff)}
    turn = torch.zeros(len(a), dtype=torch.bool, device=dev)
    ang = torch.rand(len(a), device=dev, generator=gen) * 2 * np.pi
    turned = torch.stack([ang.cos(), ang.sin()], 1) * w[cutoff].norm()
    for s in range(cutoff, cutoff + max(horizons)):
        turn |= torch.rand(len(a), device=dev, generator=gen) < turn_chance
        now = torch.where(turn[:, None], turned, w[s] + st["drift"])
        engine.step(a, s, now, burn_steps, gen, bias=st["bias"] + (0 if moist is None else moist[s]), wind_gain=wind_gain)
        if s + 1 - cutoff in horizons:
            out[f"new_affected_{s + 1 - cutoff}"] = avg((a <= s + 1) & ~aff)
    st["future"] = a
    return out
