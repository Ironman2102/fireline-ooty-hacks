"""Mission 1 comparison on identical fires.  Run: python -m fireline.compare [case] [worlds]
python -m fireline.compare intervals     how sure the saved averages are (reads the saved tables, changes nothing)"""
import sys
import numpy as np
import pandas as pd
from .ops import Operations, STRATEGIES, core_wind
from .preprocess import REPORTS


def reversal(w):
    w = w.copy(); w[6:] *= -1; return w


CASES = {   # name: (ignition cells, first dispatch step, wind change, treatment success)
    "prompt": ([2015], 0, None, 1.0),
    "wind_reversal": ([2015], 0, reversal, 1.0),
    "late_60min": ([2015], 6, None, 1.0),
    "two_fires": ([2015, 1000], 0, None, 1.0),
    "treatment_70pct": ([2015], 0, None, 0.7),
    "everything_hard": ([2015, 1000], 6, reversal, 0.7),
    "new_places": (None, 3, None, 1.0),      # every fire starts somewhere else, picked at random
}


def start(world):
    """A random place that can burn, fixed for each fire number."""
    from .engine import FireEngine
    global _spots
    if "_spots" not in globals():
        _spots = np.random.default_rng(2026).permutation(np.flatnonzero(FireEngine().burnable.cpu().numpy().ravel()))
    if not 0 <= world < len(_spots): raise ValueError(f"fire number must be 0 to {len(_spots) - 1}")
    return [int(_spots[world])]


def intervals(case, draws=20000):
    """Planner against every other strategy on the same fires: mean difference in hectares with a 95% range (whole fires resampled)."""
    p = pd.read_csv(REPORTS / f"compare_{case}.csv").pivot(index="world", columns="strategy", values="burned_ha"); rows, n = [], len(p)
    pick = np.random.default_rng(0).integers(0, n, (draws, n))
    for s in STRATEGIES[:-1]:
        x = (p.optimised - p[s]).to_numpy(float); b = x[pick].mean(1); less = 100 * (1 - p.optimised.to_numpy(float)[pick].mean(1) / p[s].to_numpy(float)[pick].mean(1))
        rows.append(dict(case=case, against=s, fires=n, planner_ha=p.optimised.mean(), other_ha=p[s].mean(), difference_ha=x.mean(), low=np.percentile(b, 2.5), high=np.percentile(b, 97.5),
                         less_burned_pct=100 * (1 - p.optimised.mean() / p[s].mean()), pct_low=np.percentile(less, 2.5), pct_high=np.percentile(less, 97.5), better=int((x < 0).sum()), worse=int((x > 0).sum())))
    return pd.DataFrame(rows)


def add_rule(case):
    """Adds the trained rule to a finished comparison, on the same fires."""
    cells, delay, change, success = CASES[case]; f = REPORTS / f"compare_{case}.csv"; d = pd.read_csv(f)
    w = core_wind(12, 72); w = change(w) if change else w
    r = Operations(success=success).run("trained_rule", sorted(d.world.unique().tolist()), cells, w, dispatch_from=delay, audit=True).assign(case=case)
    pd.concat([d[d.strategy != "trained_rule"], r]).to_csv(f, index=False)
    p = pd.concat([d[d.strategy != "trained_rule"], r]).pivot(index="world", columns="strategy", values="burned_ha")
    print(case, p.mean().round(1).to_dict(), "planner better than trained rule on", int((p.optimised < p.trained_rule).sum()), "worse", int((p.optimised > p.trained_rule).sum()))


def run_case(case, worlds=12):
    if case not in CASES: raise SystemExit(f"unknown case '{case}'. Choose one of: {', '.join(CASES)}")
    if worlds < 1: raise SystemExit("at least 1 fire (world) is needed")
    cells, delay, change, success = CASES[case]
    o, w = Operations(success=success), core_wind(12, 72)
    w = change(w) if change else w
    if cells is None:
        rows = [o.run(s, [k], start(k), w, dispatch_from=delay, audit=True) for s in STRATEGIES for k in range(worlds)]
    else:
        rows = [o.run(s, list(range(worlds)), cells, w, dispatch_from=delay, audit=True) for s in STRATEGIES if s != "optimised"]
        rows += [o.run("optimised", [k], cells, w, dispatch_from=delay, audit=True) for k in range(worlds)]
    d = pd.concat(rows).assign(case=case)
    d.to_csv(REPORTS / f"compare_{case}.csv", index=False)
    g = d.groupby("strategy", sort=False)
    t = g.agg(burned=("burned_ha", "mean"), worst=("burned_ha", "max"), contained=("contained_min", "count"),
              km=("distance_km", "mean"), trips=("deployments", "mean"), treated=("cells_treated", "mean"), into_fire=("orders_into_fire", "sum"), orders=("deployments", "sum")).round(1)
    p = d.pivot(index="world", columns="strategy", values="burned_ha")
    x = (p.optimised - p.threat_rule).to_numpy(); b = x[np.random.default_rng(0).integers(0, len(x), (5000, len(x)))].mean(1)
    print(f"== {case} ({worlds} fires)\n{t.to_string()}\n   optimised minus threat_rule: {x.mean():.1f} ha, 95% CI {np.percentile(b, 2.5):.1f} to {np.percentile(b, 97.5):.1f}; better in {(x < 0).sum()}, worse in {(x > 0).sum()}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["add_rule"]:
        sys.exit([add_rule(c) for c in CASES] and None)
    if sys.argv[1:2] == ["intervals"]:
        sys.exit(print(pd.concat([intervals(c) for c in CASES]).round(1).to_string(index=False)))
    run_case(sys.argv[1] if len(sys.argv) > 1 else "prompt", int(sys.argv[2]) if len(sys.argv) > 2 else 12)
