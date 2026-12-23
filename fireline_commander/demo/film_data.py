"""Real results used by the film (demo/film).  Run: python -m demo.film_data   (from fireline_commander)
Nothing in the film is drawn by hand: the fires, crews, routes and possible fires all come from here."""
import json
import numpy as np
import torch
from fireline.belief import SensorModel, evidence, reconstruct, wind_history
from fireline.blackout import CONFIG, Blackout
from fireline.compare import reversal
from fireline.ops import MAX_RISK, Operations, core_wind, length, path
from fireline.preprocess import N, ROOT
from fireline.story import pack, replay

b = Blackout(); e = b.engine; w = core_wind(12, 72); out = {}
for name, strategy in (("burn", "no_action"), ("simple", "threat_rule"), ("ours", "optimised")):
    r = replay(Operations(e), strategy, 1, [2015], w, 6); out[name] = r; print(name, r["result"], flush=True)
out["wind"] = w.round(2).tolist()

# Possible fires for the hidden-fire scene: free runs, each with how badly it fits the readings that had arrived
q = 42; sen = SensorModel(exclude_cutoff=q); T, W = (d[d.scenario_id == "CAL01"] for d in (b.thermal, b.weather)); wind, _ = wind_history(W, q, q + 6)
L = evidence(T, q, sen); st = reconstruct(e, L, wind, q, int(b.start["CAL01"]), members=400, guide=0.0, **{k: v for k, v in (CONFIG | {"temper": 0.0, "wind_sd": 1.8, "bias_sd": .5}).items() if k != "members"})
a = st["arrival"].clamp(max=q + 1).long(); ev = torch.tensor(L, device=a.device).view(N, N, -1); fit = ev.expand(len(a), -1, -1, -1).gather(3, a[..., None])[..., 0].sum((1, 2)).cpu().numpy()
order = np.argsort(-fit); pick = np.r_[order[:6], order[np.linspace(12, 399, 34).astype(int)]]; np.random.default_rng(4).shuffle(pick); best = set(order[:6].tolist())
out["possible"] = [{"map": pack(((st["arrival"][i] <= q).float() * .35 + ((st["arrival"][i] <= q) & (q < st["arrival"][i] + st["burn"][i])).float() * .65).cpu()), "keep": int(i) in best} for i in pick]

# One crew's choices, as the planner tested them
o = Operations(e); o._treat = None; rec = []; o.run("optimised", [1], [2015], w, steps=9, record=rec, dispatch_from=99); s = rec[-1]; s.step = 8
gen = torch.Generator(e.device).manual_seed(1); fut = 24; life = torch.randint(4, 8, (fut, N, N), device=e.device, generator=gen).to(torch.int16)
lives = torch.maximum(life, (s.step - s.arrival[0].int() + 1).clamp(1, 20).to(torch.int16)); A = o.fire_clock(s.arrival.repeat(fut, 1, 1), lives, s.step, torch.tensor(w[8:9], dtype=torch.float32, device=e.device)[0], gen); B = lives.cpu().numpy()
for u in (1, 0, 2, 5):
    start = o.home[u].cpu().numpy().astype(float); c = o.candidates(s, u, torch.tensor(w[8:9], dtype=torch.float32, device=e.device), 12); rows = []
    for x in c:
        via, risk = o.safe_route(u, start, x, s.step * 10.0, A, B); p, _ = path(start, x, -1 if via is None else via)
        rows.append({"cell": int(x), "via": None if via is None else int(via), "risk": round(float(risk.max()), 2), "path": p[:: 2].tolist() + [p[-1].tolist()]})
    out.setdefault("choices", {})[o.names[u]] = rows; print(o.names[u], [(r["cell"], r["via"], r["risk"]) for r in rows], flush=True)
out["choice_step"] = 8; f = ROOT / "demo/film/data.json"; f.write_text(json.dumps(out)); print(round(f.stat().st_size / 1e6, 2), "MB")
