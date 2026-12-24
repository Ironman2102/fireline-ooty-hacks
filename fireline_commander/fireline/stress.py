"""Does the Blackout method work on fires it was not set up on?  Run: python -m fireline.stress [fires]

Invents fires with known truth: new wind turns, fire physics that differ from ours, and faulty sensors at random.
Packet times, places and delays are copied from CAL01, so late and missing data stay realistic.  Limit: the fires
come from our own spread equation plus deliberate errors, so this tests the method, not the equation."""
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss
from .belief import CENTRES, CHECKPOINTS, SOURCES, SensorModel, moisture_bias
from .blackout import Blackout, TARGETS
from .engine import masks
from .preprocess import REPORTS, N


def smooth_noise(gen, dev, size=8):
    x = torch.randn(1, 1, size, size, device=dev, generator=gen)
    return torch.nn.functional.interpolate(x, (N, N), mode="bicubic", align_corners=True)[0, 0]


def invent(b, k, sensor):
    """One fire with truth, packets and known faults."""
    r, e, dev = np.random.default_rng(1000 + k), b.engine, b.engine.device; g = torch.Generator(dev).manual_seed(1000 + k)
    turns = sorted(r.integers(12, 60, r.integers(1, 4))); ang, ms = r.uniform(0, 2 * np.pi), r.uniform(5, 11); wind = np.zeros((79, 2))
    for s in range(79):
        if s in turns:
            ang += r.choice([-1, 1]) * r.uniform(np.pi / 4, np.pi)
        wind[s] = ms * np.cos(ang), ms * np.sin(ang)
    start = int(r.integers(20, 44) * N + r.integers(20, 44))
    while not e.burnable[start // N, start % N]: start += 1
    life = torch.tensor([4, 5, 6, 7], dtype=torch.int16, device=dev)[torch.randint(4, (1, N, N), device=dev, generator=g)]
    moist = moisture_bias(b.weather[b.weather.scenario_id == "CAL01"], 72, 78, e.coef)
    odd = float(r.normal(-.1, .35)) + .4 * smooth_noise(g, dev)                       # physics our model does not know
    a = e.start(1, start)
    for s in range(78):
        e.step(a, s, torch.tensor(wind[s] + r.normal(0, .5, 2), dtype=torch.float32, device=dev)[None], life, g, bias=odd + moist[s])
    A, L = a[0].cpu().numpy(), life[0].cpu().numpy()
    t = b.thermal[b.thermal.scenario_id == "CAL01"].copy(); ev, at, bl = t.event_step.to_numpy(), A.ravel()[t.cell], L.ravel()[t.cell]
    phase = np.where(ev < at, 0, np.where(ev < at + bl, 1, 2)); heat = np.zeros(len(t)); src = t.source_id.map(SOURCES.index).to_numpy()
    for i in range(4):
        for p in range(3):
            m = (src == i) & (phase == p); q = np.exp(sensor.density(i)[p]); heat[m] = r.choice(CENTRES, m.sum(), p=q / q.sum()) + r.uniform(-.01, .01, m.sum())
    faults = {}
    for i in r.choice(4, r.integers(0, 3), replace=False):                            # none, one or two faulty sources
        h, w = r.integers(28, 65, 2); r0, c0, s0 = r.integers(0, N - min(h, N) + 1), r.integers(0, N - min(w, N) + 1), int(r.integers(6, 36)); bias = float(r.choice([-1, 1]) * r.uniform(.15, .3))
        m = (src == i) & (t.cell // N >= r0) & (t.cell // N < r0 + h) & (t.cell % N >= c0) & (t.cell % N < c0 + w) & (ev >= s0) & (ev < s0 + 30)
        heat[m] += bias; faults[SOURCES[i]] = dict(bias=round(bias, 2), start=s0, last=s0 + 29)
    t["heat"] = np.where(t.heat.isna(), np.nan, np.clip(heat, 0, 1)); t["scenario_id"] = f"TEST{k}"
    w = b.weather[b.weather.scenario_id == "CAL01"].copy(); mid = w.groupby("event_step")[["wind_u", "wind_v"]].transform("median")
    w[["wind_u", "wind_v"]] = w[["wind_u", "wind_v"]] - mid + wind[w.event_step]; w["scenario_id"] = f"TEST{k}"
    return t, w, start, A, L, faults


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; b, s, rows, trials, t0 = Blackout(), SensorModel(), [], [], time.time()
    for k in range(n):
        T, W, start, A, L, faults = invent(b, k, s); sc = f"TEST{k}"; b.thermal, b.weather = pd.concat([b.thermal, T]), pd.concat([b.weather, W]); b.start[sc] = start
        for q in CHECKPOINTS:
            y = {"burning_now": (A <= q) & (q < A + L), "affected_now": A <= q, "new_affected_3": (A > q) & (A <= q + 3), "new_affected_6": (A > q) & (A <= q + 6)}
            for name, o in {"no_sensors": dict(guide=0., temper=0., trial=False), "sensors_trusted": dict(trial=False), "fireline": {}}.items():
                f, st, _ = b.run(sc, q, s, seed=k, members=1024, **o)
                for x in TARGETS:
                    v, p = y[x].ravel(), np.clip(f[x].ravel(), 1e-4, 1 - 1e-4)
                    if v.any(): rows.append(dict(fire=k, checkpoint=q, model=name, target=x, brier=brier_score_loss(v, p), average_precision=average_precision_score(v, p), predicted=p.sum(), actual=v.sum()))
            for i in SOURCES:                                                          # a fault counts once it has run for an hour, and still counts after it ends ("running" = not yet ended)
                trials.append(dict(fire=k, checkpoint=q, source=i, faulty=i in faults and q >= faults[i]["start"] + 6, running=i in faults and faults[i]["start"] + 6 <= q <= faults[i]["last"], starting=i in faults and faults[i]["start"] <= q < faults[i]["start"] + 6, accused=st["verdict"][i]["probability"] > .5))
        print(k, f"{time.time()-t0:.0f}s", faults, flush=True)
    d, v = pd.DataFrame(rows), pd.DataFrame(trials); d.to_csv(REPORTS / "stress_scores.csv", index=False); v.to_csv(REPORTS / "stress_trials.csv", index=False)
    m = d.groupby(["target", "model"]).brier.mean().unstack(); ap = d.groupby(["target", "model"]).average_precision.mean().unstack()
    by = d.groupby(["fire", "target", "model"]).brier.mean().unstack(); wins = (by.fireline < by.no_sensors).groupby("target").sum()
    c = v[~v.starting]
    out = {"fires": n, "brier": m.round(4).to_dict("index"), "average_precision": ap.round(3).to_dict("index"), "fires_better_than_no_sensors": wins.to_dict(),
           "fires_better_than_trusting": (by.fireline < by.sensors_trusted).groupby("target").sum().to_dict(),
           "faults_found": [int((c.faulty & c.accused).sum()), int(c.faulty.sum())], "faults_found_while_running": [int((c.running & c.accused).sum()), int(c.running.sum())], "false_accusations": [int((~c.faulty & c.accused).sum()), int((~c.faulty).sum())]}
    (REPORTS / "stress.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
