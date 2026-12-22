"""Trains the dispatch rule by trial and error on practice fires (cross-entropy method).
Run: python -m fireline.train_rule [generations]
Practice fires use random start cells, winds, delays and luck numbers from 5000 up.  Reported comparisons use
other luck numbers (below 1000), so the rule is never scored on a fire it practised on."""
import json
import sys
import time
import numpy as np
import torch
from .ops import MODELS, Operations, core_wind
from .preprocess import REPORTS

LOW, HIGH = np.array([1.5, 0, -2, 0, 0]), np.array([20, 4, 10, 3, 1.5])


def practice(rng, k):
    """A hard but varied situation: one or two fires, a late start, a wind turn, imperfect treatment."""
    w = core_wind(int(rng.integers(8, 18)), 72); turn, at = np.radians(rng.choice([0, 90, 180, -90])), int(rng.integers(3, 15))
    c, s = np.cos(turn), np.sin(turn); w[at:] = w[at:] @ np.array([[c, s], [-s, c]])
    cells = [int(rng.integers(12, 52) * 64 + rng.integers(12, 52)) for _ in range(rng.integers(1, 3))]
    return dict(cells=cells, wind=w, delay=int(rng.integers(0, 7)), success=float(rng.choice([.7, .85, 1.0])), luck=5000 + 100 * k)


def cost(o, x, sit, worlds):
    P = len(x); par = torch.tensor(np.repeat(x, worlds, 0), dtype=torch.float32, device=o.e.device); o.success = sit["success"]
    d = o.run("trained_rule", [sit["luck"] + i for i in range(worlds)] * P, sit["cells"], sit["wind"], dispatch_from=sit["delay"], par=par, steps=54)
    return np.log(d.burned_ha.to_numpy().reshape(P, worlds)).mean(1)


def main():
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 10; rng = np.random.default_rng(1); o = Operations(); t0 = time.time()
    mu, sd = np.array([6, 1, 2, .3, .4]), np.array([4, 1, 2.5, .6, .4]); plain = np.array([[6.0, 0, 0, 0, 0]]); hist = []
    for g in range(gens):
        x = np.clip(rng.normal(mu, sd, (22, 5)), LOW, HIGH); x = np.vstack([x, mu, plain]); c = np.zeros(len(x))
        for j in range(5):
            c += cost(o, x, practice(rng, g * 5 + j), 8) / 5
        e = x[c.argsort()[:6]]; mu, sd = .5 * mu + .5 * e.mean(0), .5 * sd + .5 * e.std(0) + .02
        hist.append([float(c[-2]), float(c[-1])]); print(g, "log burned: learned", c[-2].round(3), "plain", c[-1].round(3), "par", mu.round(2), f"{time.time()-t0:.0f}s", flush=True)
    chk = np.random.default_rng(99); val = np.mean([cost(o, np.vstack([mu, plain[0]]), practice(chk, 300 + j), 24) for j in range(12)], 0)
    print("fresh practice fires, typical burned ha: learned", np.exp(val[0]).round(1), "plain", np.exp(val[1]).round(1))
    (MODELS / "dispatch_rule.json").write_text(json.dumps({"names": list(o.PAR), "par": mu.round(4).tolist()}))
    (REPORTS / "dispatch_rule.json").write_text(json.dumps({"validation_geomean_ha": {"learned": float(np.exp(val[0])), "plain": float(np.exp(val[1]))}, "history_log_ha": hist}, indent=1))


if __name__ == "__main__":
    main()
