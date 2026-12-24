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
from scipy.ndimage import gaussian_filter1d, uniform_filter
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
        if t.empty:                                                      # without it every value looks equally likely and healthy sensors get blamed
            raise ValueError("thermal_packets has no readings of CAL01, the only fire the sensor model can learn from")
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
    """Readings that had arrived, are possible, and count once: one source has one reading per cell and step."""
    p = available_by(packets, cutoff)
    p = p[p.heat.between(0, 1) & p.event_step.between(0, cutoff) & (p.event_step <= p.available_step) & p.cell.between(0, N * N - 1)
          & p.source_id.isin(SOURCES)]
    key = ["source_id", "cell", "event_step"]
    if p.duplicated(key).any():                                       # repeated or contradicting packets: keep the middle value
        p = p.assign(heat=p.groupby(key).heat.transform("median")).drop_duplicates(key)
    return p


# --- Can the readings be believed at all? ---------------------------------------------------------------------------
# A biased sensor still tells hot from cold, so faults.py can correct it.  A broken one (stuck, random, upside down) tells
# us nothing, and every correction makes it worse.  Two checks find such sources.  Neither can fire on healthy data:
# the limits were set on invented fires, and tests/test_attacks_hidden.py checks them on CAL01, BLIND01 and BLIND02.
CHECK_STEPS = 6                              # readings are judged in blocks of one hour
FLAT = 0.03                                  # healthy readings spread by .18 or more in every hour, even 0.5 too cold by .07
LOST = 0.45                                  # log-likelihood per reading by which a source must fail (healthy: .35 at worst on invented fires, 0 on CAL01)
MIN_JUDGED = 25
FREEDOM = 12.0                               # a source's own table of values fits by chance about this much better


def without(packets, broken):
    """Packets with the broken sources' bad hours removed."""
    for s, b in (broken or {}).items():
        packets = packets[~((packets.source_id == s) & packets.event_step.between(*b["steps"]))]
    return packets


def flat_sensors(p, cutoff):
    """Sources that repeat (almost) one value: from the first to the last such hour."""
    out = {}
    for s in SOURCES:
        x = p[p.source_id == s]; g = x.heat.groupby(x.event_step // CHECK_STEPS).agg(["std", "size"])
        k = g[(g["std"] < FLAT) & (g["size"] >= 10)]
        if k["size"].sum() >= MIN_JUDGED:
            lo, hi = k.index.min(), k.index.max()
            if (g.loc[lo:hi, "std"].fillna(0) < FLAT).mean() > .7:
                out[s] = dict(steps=(int(lo * CHECK_STEPS), int(min(hi * CHECK_STEPS + CHECK_STEPS - 1, cutoff))), reason="stuck on one value")
    return out


def unexplained(st, p, sensor, faults, cutoff, known=()):
    """The source (at most one at a time) whose readings no simulated fire can explain, not even with its bias corrected.

    Two explanations of a source's readings are compared: the final belief about the fire, and "no link to any fire", which
    is simply how often this source reports each value.  A useful sensor is explained at least as well by the fire.
    `known`: sources already found broken.  Less proof is asked against them, and against the rest once two have failed.
    """
    ll, belief, src, worst = packet_loglik(p, sensor, faults), np.log(phase_belief(st, p)), p.source_id.to_numpy(), None; weak = {}
    step, bins, B = p.event_step.to_numpy() // CHECK_STEPS, heat_bin(p.heat), cutoff // CHECK_STEPS + 1
    fire = np.logaddexp.reduce(belief + ll, 1)
    for s in SOURCES:
        m = src == s
        if m.sum() < MIN_JUDGED:
            continue
        limit = LOST / 3 if s in known else LOST / 1.8 if len(known) > 1 else LOST
        seen = np.bincount(step[m] * K + bins[m], minlength=B * K).reshape(B, K).cumsum(0); seen = np.r_[np.zeros((1, K)), seen]
        by_fire = np.r_[0, np.bincount(step[m], fire[m], B).cumsum()]
        for i in range(B):                                            # every run of hours: a sensor may fail half way
            h = seen[i + 1:] - seen[i]; n = h.sum(1)
            own = gaussian_filter1d(h, 1, axis=1, mode="nearest") + .5; own = (h * np.log(own / own.sum(1, keepdims=True))).sum(1)
            v = own - (by_fire[i + 1:] - by_fire[i]) - FREEDOM
            span = lambda j: dict(steps=(i * CHECK_STEPS, min((i + j + 1) * CHECK_STEPS - 1, cutoff)), reason="readings do not match any possible fire")
            fails = lambda limit: np.where((n >= MIN_JUDGED) & (v > limit * n) & (v > 30), v - limit * n / 2, -np.inf)    # rewards long bad runs
            score = fails(limit); j = int(score.argmax())
            if score[j] > (0 if worst is None else worst[0]):
                worst = (score[j], s, span(j))
            score = fails(LOST / 3); j = int(score.argmax())
            if score[j] > weak.get(s, (0,))[0]:
                weak[s] = (score[j], s, span(j))
    if worst is None and len(weak) >= 3:                              # three sources that all fit badly: never seen in healthy data
        worst = max(weak.values(), key=lambda x: x[0])
    if worst is None:
        return {}
    _, s, b = worst; e = p.event_step.to_numpy()[src == s]; lo, hi = b["steps"]           # a few readings left over at either end go too
    lo, hi = 0 if (e < lo).sum() < 2 * MIN_JUDGED else lo, cutoff if (e > hi).sum() < 2 * MIN_JUDGED else hi
    return {s: dict(b, steps=(lo, hi))}


def no_link(agree, st, p, sensor, faults, cutoff):
    """True when the sources have nothing to do with each other or with any fire, as if the readings had been shuffled.

    Two signs are needed.  They agree with each other hardly better than chance (shuffled readings score 0, give or take 2;
    healthy ones 5 or more from step 12 on, or 2,400 readings of a normal feed; with fewer the test cannot tell), and the fire explains them worse than no fire at all."""
    k = [a for a in agree.values() if a[1] > 0]
    if cutoff < 12 or len(p) < 2400 or not k or np.sum(k, 0)[0] / np.sqrt(len(k)) >= 5:
        return False
    lost = -np.logaddexp.reduce(np.log(phase_belief(st, p)) + packet_loglik(p, sensor, faults), 1).sum(); bins, src = heat_bin(p.heat), p.source_id.to_numpy()
    for s in SOURCES:
        h = np.bincount(bins[src == s], minlength=K); own = gaussian_filter1d(h.astype(float), 1, mode="nearest") + .5
        lost += (h * np.log(own / own.sum())).sum()
    return bool(lost / len(p) > .05)


def other_start(L, cutoff, start_cell, burnable):
    """A place 1 km or more from the reported start where the early readings point much more clearly, or None."""
    m = max(min(7, cutoff), 1); T = L.reshape(N, N, -1)
    early = np.clip(np.logaddexp.reduce(T[..., :m], -1) - np.log(m) - T[..., -1], -8, 8)
    s = np.where(burnable, uniform_filter(early, 5, mode="constant") * 25, -np.inf); k = int(s.argmax()); r, c = divmod(int(start_cell), N)
    return k if s.flat[k] > 10 and s.flat[k] > s[r, c] + 10 and np.hypot(k // N - r, k % N - c) >= 10 else None


def fit(st, p, sensor, faults):
    """Log-likelihood of all readings under the final belief."""
    return float(np.logaddexp.reduce(np.log(phase_belief(st, p)) + packet_loglik(p, sensor, faults), 1).sum())


def join_broken(a, b):
    """Merge two findings; the same source keeps one span that covers both."""
    out = dict(a)
    for s, x in b.items():
        out[s] = x if s not in a else dict(steps=(min(a[s]["steps"][0], x["steps"][0]), max(a[s]["steps"][1], x["steps"][1])), reason=x["reason"])
    return out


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
    tabs, w = [], cutoff + 2
    # Each reading is a step function of the arrival step s: burnt (s <= e-d), burning (e-d < s <= e), unburnt (s > e).
    # Adding only the jumps and summing along s once gives the same table much faster than looping over s.
    add = lambda col, v: np.bincount(cell * w + col, weights=v, minlength=N * N * w)
    late = add(np.zeros(len(p), int), ll[:, 2]) + add(e + 1, ll[:, 0] - ll[:, 1])
    for d in burn:
        tabs.append((late + add(np.maximum(e - d + 1, 0), ll[:, 1] - ll[:, 2])).reshape(N * N, w).cumsum(1))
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


def _agreement(expected, heat):
    if len(heat) < MIN_JUDGED or heat.std() < 1e-6 or expected.std() < 1e-6:
        return 0.0, 0.0
    n = np.sqrt(len(heat)); return float(n * np.corrcoef(expected, heat)[0, 1]), float(n * min(expected.std() / heat.std(), 1))


def put_on_trial(engine, packets, wind, cutoff, sensor, start_cell, rounds=2, members=512, agree=None, **kw):
    """Judge each source against the other three. Returns {source: [fault, ...]} with probabilities.

    `agree`, if given, is filled with {source: (found, promised)}: how strongly (in standard errors) its readings follow what
    the other sources predict, and how strongly they should if all is well."""
    p, faults, verdict = usable(packets, cutoff), {}, {}
    for _ in range(rounds):
        verdict = {}
        # the four "everyone except this source" beliefs are simulated together: same method, far fewer GPU calls
        others = np.stack([evidence(packets[packets.source_id != s], cutoff, sensor, faults) for s in SOURCES])
        st = reconstruct(engine, others, wind, cutoff, start_cell, members=members, **kw)
        for i, s in enumerate(SOURCES):
            x, mine = p[p.source_id == s], slice(i * members, (i + 1) * members)
            belief = np.log(phase_belief({k: st[k][mine] for k in ("arrival", "weight", "burn")}, x))
            if agree is not None:
                agree[s] = _agreement(np.exp(belief) @ (np.exp(sensor.density(i)) @ CENTRES), x.heat.to_numpy(float))
            mix = lambda bias: np.logaddexp.reduce(belief + sensor.density(i, bias)[:, heat_bin(x.heat)].T, 1)
            h0 = mix(0.0)
            verdict[s] = scan(x.cell.to_numpy() // N, x.cell.to_numpy() % N, x.event_step.to_numpy(),
                              [mix(b) - h0 for b in BIASES], cutoff)
        faults = {s: [f] for s, f in verdict.items() if f["probability"] > .05}
    return faults, verdict


def wind_history(weather, cutoff, last_step, smooth=1):
    """Robust network wind per step from ARRIVED packets; the last estimate persists into the future.

    With fewer than 3 reports at every step, the few there are count.  With none at all the wind is 0, and `wind_doubt`
    makes the simulated fires try winds from every side."""
    w = _wind_reports(weather, cutoff)
    out, n = np.full((last_step + 1, 2), np.nan), np.zeros(last_step + 1, int)
    for s in range(cutoff + 1):
        near = w[(w.event_step - s).abs() <= smooth]
        n[s] = len(near)
        if n[s] >= 3:
            out[s] = _middle(near)
    if np.isnan(out).all():
        w = w[np.hypot(w.wind_u, w.wind_v) <= MAX_WIND]
        for s in w.event_step.unique():
            out[s] = _middle(w[w.event_step == s])
    return pd.DataFrame(out).ffill().bfill().fillna(0).to_numpy(), n


MAX_WIND = 25.0                              # m/s; the spread equation was learned from winds up to 12 m/s


def _wind_reports(weather, cutoff):
    w = available_by(weather, cutoff).dropna(subset=["wind_u", "wind_v"])
    return w[np.isfinite(w.wind_u) & np.isfinite(w.wind_v) & w.event_step.between(0, cutoff) & (w.event_step <= w.available_step)]


def _middle(near):
    """Median wind.  One station that floods the network gets one vote; an impossible median is not used."""
    uv = ["wind_u", "wind_v"]
    if "station_id" in near and len(near) > 6 and near.station_id.value_counts().iloc[0] > max(6, len(near) / 3):
        near = near.groupby("station_id")[uv].median()
    m = near[uv].median()
    if np.hypot(*m) > MAX_WIND:
        m = near.loc[np.hypot(near.wind_u, near.wind_v) <= MAX_WIND, uv].median()       # blank if nothing is left
    return m


def wind_doubt(weather, cutoff):
    """Extra spread (m/s) between the simulated fires' winds: 0 when the network ever reported, more when it did not."""
    w = _wind_reports(weather, cutoff); w = w[np.hypot(w.wind_u, w.wind_v) <= MAX_WIND]
    near = [((w.event_step - s).abs() <= 1).sum() for s in range(cutoff + 1)] if len(w) else [0]
    return 0.0 if max(near) >= 3 else 2.5 if len(w) else 5.0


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
    """L: one evidence table, or a stack of G tables, which gives G separate groups of `members` fires each."""
    dev = engine.device
    gen = torch.Generator(dev).manual_seed(seed)
    L = np.asarray(L)[None] if np.ndim(L) == 2 else np.asarray(L)
    G, each, members = len(L), members, members * len(L)
    ev = torch.tensor(L, dtype=torch.float32, device=dev).permute(2, 0, 1).reshape(cutoff + 2, G, N, N) * guide
    V = ev.clone()                                     # V[s]: value of being unburnt just before step s
    for s in range(cutoff, 0, -1):
        V[s] = torch.logaddexp(np.log(hold) + ev[s], np.log1p(-hold) + V[s + 1])
    starts = np.atleast_1d(start_cell)                 # one place, or several when a second fire is suspected
    a = engine.start(members, int(starts[0]))
    for c in starts[1:]:
        a[:, int(c) // N, int(c) % N] = 0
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
        own = lambda x: x.repeat_interleave(each, 0) if G > 1 else x                # each group reads its own table
        yes, no = torch.log(p.clamp_min(1e-12)) + own(ev[s + 1]), -lam + own(V[s + 2 if s + 1 < cutoff else cutoff + 1])
        total = torch.logaddexp(yes, no)
        free = a == NEVER
        logw += torch.where(free, total - own(V[s + 1]), 0.0)
        a[free & (lam > 0) & (torch.rand(p.shape, device=dev, generator=gen) < torch.exp(yes - total))] = s + 1
    local = _regional(logw, radius) * temper
    weight = torch.softmax(local.view(G, each, N, N), 1).view(members, N, N)
    return {"arrival": a, "weight": weight, "drift": drift, "bias": bias, "burn": burn_steps, "gen": gen,
            "ess": float((G / (weight ** 2).sum(0)).median())}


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
