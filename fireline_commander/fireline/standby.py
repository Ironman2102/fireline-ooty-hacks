"""Where should crews wait on a high-risk day?  Run: python -m fireline.standby
Chooses six waiting points so that the three fastest crews, on average, reach likely, damaging fire starts quickly.
minutes_before / minutes_after in the report are that average, not the time of the third crew.
This is advice before a fire. The official comparison keeps the crews at the bases the organisers gave.
Idea: published response-time studies (e.g. arXiv 2410.02765) find that arriving early matters more than arriving in force."""
import base64
import json
import numpy as np
import torch
from .compare import reversal
from .ops import Operations, core_wind, load_units
from .preprocess import REPORTS, ROOT, N


def choose(weight, speed, home, gen, rounds=6, rock=None):
    """Local search: move one crew at a time to the point that helps most.  Points on `rock` cells are never offered."""
    weight = np.nan_to_num(np.asarray(weight, float), nan=0.0).clip(0)
    if not weight.any(): raise ValueError("the risk map is empty, so no waiting point is better than another")
    g = np.stack(np.divmod(np.arange(N * N), N), 1); w = weight.ravel(); keep = np.argsort(-w)[:1200]; w = w[keep] / w[keep].sum()
    spots = np.array([r * N + c for r in range(4, N, 4) for c in range(4, N, 4)]); spots = spots if rock is None else spots[~np.asarray(rock, bool).ravel()[spots]]; time = lambda c, v: np.linalg.norm(g[keep] - g[c], axis=1) * 100 / v
    pos = list(home); T = np.array([time(c, v) for c, v in zip(pos, speed)])
    cost = lambda T: float((np.sort(T, 0)[:3].mean(0) * w).sum())
    for _ in range(rounds):
        before = cost(T)
        for u in gen.permutation(len(pos)):
            best = min((cost(np.vstack([T[:u], time(c, speed[u])[None], T[u + 1:]])), c) for c in spots if c not in pos or c == pos[u])
            pos[u] = int(best[1]); T[u] = time(pos[u], speed[u])
        if before - cost(T) < 1e-6: break
    return pos, cost(np.array([time(c, v) for c, v in zip(home, speed)])), cost(T)


def main():
    s = json.loads((ROOT / "web/data/static.json").read_text()); weight = np.frombuffer(base64.b64decode(s["vulnerable"]), np.uint8).reshape(N, N) / 200.
    u = load_units(); pos, before, after = choose(weight, u.speed_m_per_min.to_numpy(float), u.cell.tolist(), np.random.default_rng(0), rock=np.array(s["cover"]) == 3)
    o = Operations(success=.7); home = o.home.clone(); there = torch.tensor([[c // N, c % N] for c in pos], dtype=torch.float32, device=o.e.device)
    r = np.random.default_rng(42); p = np.frombuffer(base64.b64decode(s["ignition"]), np.uint8).astype(float) * (np.array(s["cover"]) != 3); p /= p.sum()
    w = core_wind(12, 72); w = reversal(w); rows = []
    pairs = [("supplied start", [2015, 1000])] + [(f"random {i}", [int(x) for x in r.choice(N * N, 2, p=p, replace=False)]) for i in range(24)]
    for d in (0, 3, 6):
        for name, cells in pairs:
            for label, h in (("bases", home), ("standby", there)):
                o.home = h; x = o.run("trained_rule", list(range(800, 832 if name == "supplied start" else 808)), cells, w, dispatch_from=d)
                rows.append(dict(delay_min=d * 10, start=name, crews_at=label, stopped=int(x.contained_min.notna().sum()), fires=len(x), burned_ha=float(x.burned_ha.sum())))
    out = {"positions": [{"unit": n, "cell": c} for n, c in zip(u.unit_id, pos)], "minutes_before": round(before, 1), "minutes_after": round(after, 1), "results": []}
    for d in (0, 30, 60):
        for kind in ("supplied start", "random"):
            for h in ("bases", "standby"):
                q = [x for x in rows if x["delay_min"] == d and x["start"].startswith(kind) and x["crews_at"] == h]; n = sum(x["fires"] for x in q)
                out["results"].append(dict(delay_min=d, starts=kind, crews_at=h, stopped=sum(x["stopped"] for x in q), fires=n, burned_ha=round(sum(x["burned_ha"] for x in q) / n)))
    (REPORTS / "standby.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
