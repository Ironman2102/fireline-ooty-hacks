"""Invented fires in the organisers' Blackout format, built to make the model fail.

Run: python -m fireline.synth export     writes one example of every kind as raw CSV files

Every fire has known truth.  The fire, the wind and the sensors all differ from what our model assumes.  Packet places
and times start from CAL01's layout (never from the BLIND files) and half of the fires turn, shift and thin that layout.
These fires are invented: they show how the method copes, not how accurate it is on BLIND01 and BLIND02.
"""
import sys
import numpy as np
import pandas as pd
import torch
from .belief import CENTRES, CHECKPOINTS, SOURCES, moisture_bias
from .engine import DIRS, NEVER, shift
from .preprocess import ROOT, N

KINDS = {
    "ordinary": "Different fire, wind and sensors, nothing special",
    "dead_region": "All sensors go silent over part of the map",
    "two_liars": "Two sources report the same false reading in the same place",
    "three_liars": "Three of the four sources are wrong in the same place",
    "stuck_sensor": "One source repeats almost the same value everywhere",
    "hot_ground": "Patches of unburnt ground look warm to every sensor",
    "very_late": "Packets take about three times longer to arrive",
    "few_packets": "Four of every five thermal packets are lost",
    "wind_lies": "Four in ten weather stations report a wrong wind",
    "no_wind": "Weather packets stop part way through",
    "turn_after": "The wind turns just after a checkpoint, so nobody can see it coming",
    "embers": "Embers start new fires 300 to 800 m downwind",
    "second_fire": "A second fire starts that nobody reported",
    "fast_fire": "The fire spreads much faster than our equation says",
    "slow_fire": "The fire spreads much slower than our equation says",
    "wrong_start": "The reported starting place is 300 to 600 m wrong",
    "other_equation": "Spread follows a different published style of equation",
    "everything": "Several of these at once",
}
UNSEEN = ("three_liars", "stuck_sensor", "hot_ground", "embers", "wrong_start")          # never used for training
SEEN = tuple(k for k in KINDS if k not in UNSEEN)


def noise(g, dev, size=8):
    x = torch.randn(1, 1, size, size, device=dev, generator=g)
    return torch.nn.functional.interpolate(x, (N, N), mode="bicubic", align_corners=True)[0, 0]


def other_hazard(e, a, s, wind, life):
    """A cellular-automaton style rule: base chance times fuel, wind and slope factors (exponentials, not a logistic)."""
    burning = (a <= s) & (s < a + life); lam = torch.zeros(a.shape, device=e.device); speed = wind.norm(dim=1)
    for i, (dr, dc) in enumerate(DIRS):
        cos = (wind @ e.unit[i]) / speed.clamp_min(.1)
        logit0 = e.static[i]                                                      # fuel, dampness and slope enter through one score
        p = .16 * torch.exp(.55 * (logit0 + 1.6).clamp(-4, 3)) * torch.exp(speed * (.045 + .10 * (cos - 1)))[:, None, None]
        lam += shift(burning, dr, dc, False) * -torch.log1p(-p.clamp(max=.95))
    return lam * e.burnable


def fire(b, r, g, kinds):
    e, dev, has = b.engine, b.engine.device, kinds.__contains__
    turns = sorted(r.integers(10, 66, r.integers(1, 4)))
    if has("turn_after"): turns = sorted(turns[:1] + [int(r.choice(CHECKPOINTS)) + 1])
    ang, ms, wind, target = r.uniform(0, 2 * np.pi), r.uniform(4, 11), np.zeros((79, 2)), None
    slow = r.random() < .5; target = ang
    for s in range(79):                                                           # turns are sudden or take about an hour
        if s in turns: target = ang + r.choice([-1, 1]) * r.uniform(np.pi / 4, np.pi); ms = np.clip(ms * r.uniform(.7, 1.4), 3, 13)
        ang += (target - ang) * (.35 if slow else 1.) + r.normal(0, .04)
        target += r.normal(0, .03); wind[s] = ms * np.cos(ang), ms * np.sin(ang)
    if r.random() < .5: start = 2015
    else: start = int(r.integers(14, 50) * N + r.integers(14, 50))
    while not e.burnable[start // N, start % N]: start += 1
    lives = [[4, 5, 6, 7], [3, 4, 5, 6], [5, 6, 7, 8, 9]][r.choice(3, p=[.7, .15, .15])]
    life = torch.tensor(lives, dtype=torch.int16, device=dev)[torch.randint(len(lives), (1, N, N), device=dev, generator=g)]
    shiftb = r.normal(-.1, .25) + (.8 if has("fast_fire") else -.8 if has("slow_fire") else 0)
    odd = float(shiftb) + float(r.uniform(0, .5)) * noise(g, dev); gain = float(r.uniform(.75, 1.3)); gust = r.uniform(.2, 1.)
    dry = float(r.normal(0, .15)); moist = moisture_bias(b.weather[b.weather.scenario_id == "CAL01"], 72, 78, e.coef) + dry
    a = e.start(1, start); second = int(r.integers(6, 48)) if has("second_fire") else -1; jump = r.uniform(.004, .015)
    for s in range(78):
        w = torch.tensor(wind[s] + r.normal(0, gust, 2), dtype=torch.float32, device=dev)[None]
        lam = other_hazard(e, a, s, w, life) if has("other_equation") else e.hazard(a, s, w, life, bias=odd + float(moist[s]), wind_gain=gain)
        new = (torch.rand(lam.shape, device=dev, generator=g) < -torch.expm1(-lam)) & (a == NEVER)
        if has("embers"):
            hot = ((a <= s) & (s < a + life))[0].nonzero().cpu().numpy(); hot = hot[r.random(len(hot)) < jump]
            u = wind[s][::-1] / np.hypot(*wind[s])                                # (row, column)
            to = np.rint(hot + u * r.uniform(3, 8, (len(hot), 1)) + r.normal(0, .8, hot.shape)).astype(int)
            for i, j in to[((to >= 0) & (to < N)).all(1)]:
                new[0, i, j] |= bool(e.burnable[i, j]) and bool(a[0, i, j] == NEVER)
        if s == second:
            i, j = r.integers(8, 56, 2)
            new[0, i:i + 2, j:j + 2] |= (e.burnable[i:i + 2, j:j + 2]) & (a[0, i:i + 2, j:j + 2] == NEVER)
        a[new] = s + 1
    told = start
    if has("wrong_start"):
        t = r.uniform(0, 2 * np.pi); d = r.uniform(3, 6)
        told = int(np.clip(start // N + round(d * np.sin(t)), 0, 63) * N + np.clip(start % N + round(d * np.cos(t)), 0, 63))
    return a[0].cpu().numpy(), life[0].cpu().numpy(), wind, told


def layout(b, r, kinds):
    """Which source looks where, when, and how late the packet is."""
    has = kinds.__contains__
    t = b.thermal[b.thermal.scenario_id == "CAL01"][["source_id", "cell", "event_step", "delay_steps", "heat"]].copy()
    miss = t.pop("heat").isna().to_numpy()
    if r.random() < .5:
        row, col = t.cell.to_numpy() // N, t.cell.to_numpy() % N; e = t.event_step.to_numpy().copy()
        for s in SOURCES[:3]:                                                     # drones and satellite: turned, shifted in time
            m = (t.source_id == s).to_numpy(); k = r.integers(4)
            x, y = np.rot90(np.arange(N * N).reshape(N, N), k).ravel()[row[m] * N + col[m]], (e[m] + r.integers(0, 73)) % 73
            row[m], col[m], e[m] = x // N, x % N, y
        t["cell"], t["event_step"] = row * N + col, e
        keep = r.random(len(t)) < r.uniform(.6, 1); t, miss = t[keep], miss[keep]
    if has("few_packets"): keep = r.random(len(t)) < .2; t, miss = t[keep], miss[keep]
    if has("very_late"): t["delay_steps"] = np.minimum(np.rint(t.delay_steps * r.uniform(2.5, 3.5) + r.integers(0, 4, len(t))), 30).astype(int)
    if has("dead_region"):
        h, w = r.integers(26, 45, 2); r0, c0, s0 = r.integers(0, N - h + 1), r.integers(0, N - w + 1), r.integers(3, 30)
        row, col = t.cell // N, t.cell % N
        gone = (row >= r0) & (row < r0 + h) & (col >= c0) & (col < c0 + w) & (t.event_step >= s0) & (t.event_step < s0 + r.integers(18, 48))
        t, miss = t[~gone], miss[~gone.to_numpy()]
    return t.reset_index(drop=True), miss


def read(b, r, g, t, miss, A, L, sensor, kinds):
    """What the sensors say.  Every fire gets sensors that behave a little differently from CAL01's."""
    has = kinds.__contains__; src = t.source_id.map(SOURCES.index).to_numpy(); ev = t.event_step.to_numpy(); cell = t.cell.to_numpy()
    at, life = A.ravel()[cell], L.ravel()[cell]; phase = np.where(ev < at, 0, np.where(ev < at + life, 1, 2)); heat = np.zeros(len(t))
    for i in range(4):
        gain, off, sd, junk = r.uniform(.88, 1.1), r.normal(0, .025), r.uniform(0, .06), r.uniform(0, .04)
        for p in range(3):
            m = (src == i) & (phase == p); q = np.exp(sensor.density(i)[p])
            heat[m] = r.choice(CENTRES, m.sum(), p=q / q.sum()) * gain + off + r.uniform(-.01, .01, m.sum()) + r.normal(0, sd, m.sum())
        m = (src == i) & (r.random(len(t)) < junk); heat[m] = r.random(m.sum())
    if has("hot_ground"):
        warm = (noise(g, b.engine.device, 14) > 1.1).cpu().numpy().ravel()[cell]; heat += (warm & (phase != 1)) * r.uniform(.15, .3)
    faults = {}; row, col = cell // N, cell % N

    def lie(who, bias):
        h, w = r.integers(20, 65, 2); h, w = min(h, N), min(w, N)
        r0, c0, s0, n = r.integers(0, N - h + 1), r.integers(0, N - w + 1), int(r.integers(6, 48)), int(r.integers(12, 40))
        for i in who:
            m = (src == i) & (row >= r0) & (row < r0 + h) & (col >= c0) & (col < c0 + w) & (ev >= s0) & (ev < s0 + n); heat[m] += bias
            faults[SOURCES[i]] = dict(bias=round(float(bias), 2), start=s0, last=s0 + n - 1)
    size = lambda: r.choice([-1, 1]) * r.uniform(.12, .35)
    for k, n in (("two_liars", 2), ("three_liars", 3)):
        if has(k): lie(r.choice(4, n, replace=False), size())
    if not faults:
        for i in r.choice(4, r.integers(0, 3), replace=False): lie([i], size())
    if has("stuck_sensor"):
        i, s0 = r.integers(4), r.integers(6, 40); m = (src == i) & (ev >= s0); heat[m] = r.uniform(.1, .8) + r.normal(0, .01, m.sum())
        faults[SOURCES[i]] = dict(bias=None, start=int(s0), last=72)
    out = t.assign(available_step=t.event_step + t.delay_steps, heat=np.where(miss, np.nan, np.clip(heat, 0, 1)))
    return out, faults


def weather(b, r, wind, kinds):
    has = kinds.__contains__; w = b.weather[b.weather.scenario_id == "CAL01"].copy()
    mid = w.groupby("event_step")[["wind_u", "wind_v"]].transform("median"); uv = (w[["wind_u", "wind_v"]] - mid).to_numpy() * r.uniform(.7, 1.6) + wind[w.event_step]
    if has("wind_lies"):
        st = w.station_id.unique(); bad = w.station_id.isin(r.choice(st, int(.4 * len(st)), replace=False)).to_numpy()
        t = r.uniform(np.pi / 2, np.pi) * r.choice([-1, 1]); c, s = np.cos(t), np.sin(t); uv[bad] = uv[bad] @ np.array([[c, s], [-s, c]]) * r.uniform(.5, 1.3)
    uv[np.hypot(*uv.T) > 60] = np.nan                                             # our cleaning removes winds above 60 m/s
    w[["wind_u", "wind_v"]] = uv
    if has("no_wind"): w = w[w.event_step < r.integers(8, 50)]
    if has("very_late"): w["available_step"] = w.event_step + np.minimum((w.available_step - w.event_step) * 3 + 1, 30)
    return w


def make(b, seed, kind, sensor):
    """One complete invented fire: thermal, weather, reported start, arrival step, burning time, faults."""
    r = np.random.default_rng(50_000 + seed); g = torch.Generator(b.engine.device).manual_seed(50_000 + seed)
    for _ in range(20):
        kinds = set(r.choice([k for k in SEEN if k not in ("ordinary", "everything", "slow_fire")], 4, replace=False)) if kind == "everything" else {kind}
        A, L, wind, told = fire(b, r, g, kinds)
        if (A <= 18).sum() >= 15 and (A <= 78).sum() < 3900: break                 # a fire that dies at once, or fills the map, tests nothing
    t, miss = layout(b, r, kinds); T, faults = read(b, r, g, t, miss, A, L, sensor, kinds); W = weather(b, r, wind, kinds)
    name = f"SYN{seed:05d}"; T["scenario_id"] = W["scenario_id"] = name
    return dict(name=name, kind=kind, thermal=T, weather=W, start=told, arrival=A, life=L, faults=faults, kinds=sorted(kinds))


def truth(f, q):
    A, L = f["arrival"], f["life"]
    return {"burning_now": (A <= q) & (q < A + L), "affected_now": A <= q, "new_affected_3": (A > q) & (A <= q + 3), "new_affected_6": (A > q) & (A <= q + 6)}


def raw_tables(f, r):
    """The same fire written as the organisers write it: mixed units, -999, blanks, impossible values and repeated rows."""
    T, W = f["thermal"], f["weather"]; n = len(T); pct = r.random(n) < .5; bad = T.heat.isna().to_numpy(); v = T.heat.to_numpy() * np.where(pct, 100, 1)
    v = np.where(bad, r.choice([-999., np.nan], n), v)
    th = pd.DataFrame(dict(scenario_id=f["name"], packet_id=[f"{f['name']}-T{i:06d}" for i in range(n)], source_id=T.source_id, cell_id=[f"C{c:04d}" for c in T.cell],
                           event_step=T.event_step, available_step=T.available_step, thermal_value=np.round(v, 5), thermal_unit=np.where(pct, "pct", "fraction"), quality_hint=np.round(r.uniform(.3, 1, n), 3)))
    n = len(W); kmh = r.random(n) < .5; ms = np.hypot(W.wind_u, W.wind_v).to_numpy(); deg = np.degrees(np.arctan2(-W.wind_u, -W.wind_v)).to_numpy() % 360
    we = pd.DataFrame(dict(scenario_id=f["name"], packet_id=[f"{f['name']}-W{i:05d}" for i in range(n)], station_id=W.station_id, event_step=W.event_step, available_step=W.available_step,
                           x_m=W.x_m, y_m=W.y_m, wind_speed=np.where(np.isnan(ms), -999., ms * np.where(kmh, 3.6, 1)).round(4), speed_unit=np.where(kmh, "km/h", "m/s"),
                           wind_from_deg=np.where(np.isnan(deg), 400., deg).round(3), temp_c=W.temp_c, humidity_pct=W.humidity_pct))
    again = lambda d: pd.concat([d, d.sample(frac=.01, random_state=1)]).sample(frac=1, random_state=2)
    rows = []
    for q in CHECKPOINTS:
        rows.append(pd.DataFrame(dict(scenario_id=f["name"], cutoff_step=q, cell_id=[f"C{i:04d}" for i in range(N * N)], **{k: x.ravel().astype(int) for k, x in truth(f, q).items()})))
    return again(th), again(we), pd.concat(rows)


def main():
    from .belief import SensorModel
    from .blackout import Blackout
    b, s = Blackout(), SensorModel(); out = ROOT.parent / "datasets/18_blackout_synthetic"; out.mkdir(parents=True, exist_ok=True); cat, parts = [], []
    for i, kind in enumerate(KINDS):
        f = make(b, 90_000 + i, kind, s); parts.append(raw_tables(f, np.random.default_rng(i)))
        cat.append(dict(scenario_id=f["name"], kind=kind, meaning=KINDS[kind], used_in_training=kind in SEEN, initial_ignition_cell=f"C{f['start']:04d}", cells_reached_by_step_72=int((f["arrival"] <= 72).sum()), faults=str(f["faults"])))
    for name, x in zip(("thermal_packets", "weather_packets", "truth"), zip(*parts)): pd.concat(x).to_csv(out / f"{name}.csv.gz", index=False)
    pd.DataFrame(cat).to_csv(out / "scenario_catalog.csv", index=False); print(pd.DataFrame(cat)[["scenario_id", "kind", "cells_reached_by_step_72"]].to_string())


if __name__ == "__main__":
    main()
