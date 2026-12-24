"""Pre-compute everything the dashboard replays.  Run: python -m fireline.story SCENARIO | static

"Known then" uses only packets that had arrived. "Known now" is the same moment judged two hours later.
"""
import base64
import json
import sys
import numpy as np
import pandas as pd
import torch
from .belief import CHECKPOINTS, SOURCES, SensorModel, usable, without
from .blackout import Blackout, TARGETS
from .command import Commander
from .compare import CASES
from .engine import NEVER, masks
from .ops import Operations, core_wind, load_units
from .preprocess import CLEAN, RAW, REPORTS, ROOT, N, available_by

OUT = ROOT / "web/data"
FRAMES = list(range(6, 67, 3))
LATER = 12


def pack(x, scale=200):
    return base64.b64encode(np.clip(np.round(np.asarray(x, float).ravel() * scale), 0, 255).astype(np.uint8).tobytes()).decode()


def as_of(st, step):
    """The belief of a later run, wound back to an earlier step."""
    a = st["arrival"].clone(); a[a > step] = NEVER
    return st | {"arrival": a}


def disputes(p, st, cutoff, top=6):
    """Pairs of sources that read the same cell within one step and disagree by more than 0.4."""
    r = p[p.event_step >= cutoff - 9]; m = r.merge(r, on="cell", suffixes=("_a", "_b"))
    m = m[(m.source_id_a < m.source_id_b) & ((m.event_step_a - m.event_step_b).abs() <= 1) & ((m.heat_a - m.heat_b).abs() > .4)]
    out = []
    for x in m.itertuples():
        hot, cold = ("a", "b") if x.heat_a > x.heat_b else ("b", "a")
        g = lambda k, s: getattr(x, f"{k}_{s}")
        e = int(g("event_step", hot)); burn, _ = masks(st["arrival"], e, st["burn"])
        r_, c_ = x.cell // N, x.cell % N
        pr = float((burn[:, r_, c_] * st["weight"][:, r_, c_]).sum())
        fault = {s: next((f for f in st["faults"].get(g("source_id", s), [])
                          if f["rows"][0] <= r_ <= f["rows"][1] and f["cols"][0] <= c_ <= f["cols"][1]
                          and f["steps"][0] <= g("event_step", s) <= f["steps"][1]), None) for s in (hot, cold)}
        out.append({"cell": int(x.cell), "step": e, "hot": g("source_id", hot), "hot_value": round(g("heat", hot), 2), "cold": g("source_id", cold),
                    "cold_value": round(g("heat", cold), 2), "p_fire": round(pr, 3),
                    "hot_fault": round(fault[hot]["probability"], 2) if fault[hot] else 0, "cold_fault": round(fault[cold]["probability"], 2) if fault[cold] else 0})
    return sorted(out, key=lambda d: (-max(d["hot_fault"], d["cold_fault"]), -d["step"]))[:top]


def scenario(sc):
    b = Blackout(); c = Commander(b.engine); full, runs, frames = SensorModel(), {}, []
    for q in FRAMES + [72]:
        sen = SensorModel(exclude_cutoff=q) if sc == "CAL01" and q in CHECKPOINTS else full
        f, st, w = b.run(sc, q, sen, members=1024); f = b.correct(sc, q, sen, f, st, w)
        if q in CHECKPOINTS:                                 # show exactly what is in the submitted forecasts
            f = b.average(sc, q, sen)[0]
        runs[q] = (f, {k: v for k, v in st.items() if k != "future"}, w)
    T = b.thermal[b.thermal.scenario_id == sc]
    for q in FRAMES:
        f, st, w = runs[q]; later = min([x for x in runs if x >= min(q + LATER, 72)]); lst = as_of(runs[later][1], q)
        burn, aff = masks(lst["arrival"], q, lst["burn"]); avg = lambda m: (m * lst["weight"]).sum(0).cpu().numpy()
        p = usable(without(T, st["broken"]), q); seen = np.full(N * N, 255); last = p.groupby("cell").event_step.max(); seen[last.index] = q - last.to_numpy()
        plan, hind = c.plan(st, q, w[q]), c.plan(lst, q, runs[later][2][q])
        frames.append({"step": q, "maps": {k: pack(f[k]) for k in TARGETS}, "age": base64.b64encode(seen.astype(np.uint8).tobytes()).decode(),
                       "now": {"burning_now": pack(avg(burn)), "affected_now": pack(avg(aff)), "as_of": later},
                       "wind": [round(float(x), 2) for x in w[q]], "effective_fires": round(st["ess"]),
                       "expected_ha": {k: round(float(f[k].sum())) for k in TARGETS},
                       "sensors": {s: st["verdict"][s] for s in SOURCES}, "warnings": st["warnings"], "ignored": {s: x["reason"] for s, x in st["broken"].items()}, "disputes": disputes(p, st, q), "plan": plan,
                       "hindsight": {"posture": hind["posture"], "orders": [{k: o[k] for k in ("unit", "cell")} for o in hind["orders"]]},
                       "arrived": int(len(available_by(T, q))), "late": int(((T.event_step <= q) & (T.available_step > q)).sum())})
        print(sc, q, plan["posture"], flush=True)
    pk = [[int(x.cell), SOURCES.index(x.source_id), int(x.event_step), int(x.available_step), None if pd.isna(x.heat) else round(x.heat, 2)] for x in T.itertuples()]
    d = {"scenario": sc, "frames": frames, "packets": pk}
    if sc == "CAL01":
        t = pd.read_csv(RAW / "calibration_truth.csv")
        d["truth"] = {int(q): {k: pack(g.sort_values("cell_id")[k]) for k in TARGETS} for q, g in t.groupby("cutoff_step")}
    (OUT / f"{sc}.json").write_text(json.dumps(d))


def replay(o, strategy, world, cells, wind, delay=0, steps=72, **kw):
    """One fire, compact: when each cell caught, went out or became fire line, and where units were."""
    rec, log = [], []
    k = o.run(strategy, [world], cells, wind, steps=steps, record=rec, dispatch_from=delay, audit=True, log=log if strategy == "optimised" else None, **kw)
    last = rec[-1]; line, out = np.full((N, N), 255), np.full((N, N), 255); units = []
    for s in rec:
        x = s.blocked[0].cpu().numpy(); line[x & (line == 255)] = s.step
        dead = ((s.arrival[0] <= s.step) & ~o.burning(s)[0]).cpu().numpy(); out[dead & (out == 255)] = s.step
        units.append([[*map(int, s.pos[0, u].tolist()), int(s.target[0, u]), round(min(float(s.done[0, u]), 9999)), round(float(s.ready[0, u])), round(float(s.km[0, u]), 1),
                       int(s.trips[0, u]), int(s.via[0, u])] for u in range(o.U)])
    a = last.arrival[0].cpu().numpy(); b64 = lambda x: base64.b64encode(np.minimum(x, 255).astype(np.uint8).tobytes()).decode()
    r = k.iloc[0].to_dict(); r["contained_min"] = None if pd.isna(r["contained_min"]) else float(r["contained_min"])
    return {"arrival": b64(a), "out": b64(out), "line": b64(line), "units": units, "names": o.names, "steps": len(rec),
            "result": {k2: (v if isinstance(v, (str, type(None))) else round(float(v), 1)) for k2, v in r.items()},
            "orders": [{"step": x["step"], "unit": x["unit"], "cell": x["cell"], "via": x["via"]} for x in log]}


def static():
    from .risk import X, add_anomalies, ignition_map
    from .engine import FireEngine
    import joblib
    e = FireEngine(); t = pd.read_parquet(CLEAN / "terrain.parquet")
    base = joblib.load(ROOT / "models/fire_weather.joblib").predict_proba(pd.DataFrame({X[0]: [0.0], X[1]: [0.0]}))[0, 1]
    ig = ignition_map(t, 1.0, e.coef); ex = np.full((N, N), 0.0); ops = Operations(e)
    # Exposure: how much burns in two hours if a fire starts here (every fourth cell, 16 fires each, average-day wind)
    g = [(r, c) for r in range(2, N, 4) for c in range(2, N, 4)]; F_, H = 16, 12
    a = torch.full((len(g) * F_, N, N), NEVER, dtype=torch.int16, device=e.device)
    for i, (r, c) in enumerate(g): a[i * F_:(i + 1) * F_, r, c] = 0
    gen = torch.Generator(e.device).manual_seed(5); W = torch.tensor(core_wind(12, H), dtype=torch.float32, device=e.device)
    for s in range(H): e.step(a, s, W[s].expand(len(a), 2), 5, gen)
    ha = (a < NEVER).sum((1, 2)).float().view(len(g), F_).mean(1).cpu().numpy()
    for (r, c), h in zip(g, ha): ex[r - 2:r + 2, c - 2:c + 2] = h
    ex *= e.burnable.cpu().numpy(); vul = ig * ex
    n = lambda x: pack(x / x.max())
    cmp_ = {c: pd.read_csv(REPORTS / f"compare_{c}.csv").to_dict("records") for c in CASES if (REPORTS / f"compare_{c}.csv").exists()}
    first = replay(Operations(e), "optimised", 3, [2015], np.repeat([[-6.0, 0.0]], 73, 0), 3) | {"wind": np.repeat([[-6.0, 0.0]], 73, 0).tolist()}     # shown when the page opens
    d = {"first": first, "elevation": pack((t.elevation_m - t.elevation_m.min()) / np.ptp(t.elevation_m)), "elevation_range": [float(t.elevation_m.min()), float(t.elevation_m.max())],
         "fuel": pack(t.fuel_density), "moisture": pack(t.fuel_moisture / .4), "cover": [["forest", "grass", "shrub", "rock"].index(x) for x in t.land_cover],
         "ignition": n(ig), "exposure": n(ex), "exposure_max_ha": float(ex.max()), "vulnerable": n(vul), "average_day_risk": float(base),
         "units": load_units().drop(columns="start_cell").to_dict("records"), "compare": cmp_,
         "standby": json.loads((REPORTS / "standby.json").read_text()), "field": json.loads((REPORTS / "field_reports.json").read_text()), "hard": json.loads((REPORTS / "hard_tests.json").read_text()), "stress": json.loads((REPORTS / "stress.json").read_text()), "limits": json.loads((REPORTS / "limits.json").read_text()),
         "scores": pd.read_csv(REPORTS / "blackout_cal01_scores.csv").to_dict("records"),
         "ignition_model": json.loads((REPORTS / "ignition_model.json").read_text()), "risk_model": json.loads((REPORTS / "ignition_risk.json").read_text()),
         "quality": json.loads((REPORTS / "data_quality.json").read_text())}
    (OUT / "static.json").write_text(json.dumps(d).replace("NaN", "null"))


if __name__ == "__main__":
    {"static": static}.get(sys.argv[1], lambda: scenario(sys.argv[1]))()
