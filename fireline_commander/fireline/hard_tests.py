"""The exam: 18 kinds of trouble, 6 fires each, that were never used for training or tuning.  Run: python -m fireline.hard_tests

Needs the exam files (see corrector.py).  Compares the simulation alone with the simulation plus the trained correction.
"Unseen" kinds were left out of training completely.  A checkpoint counts as a FAILURE when guessing with
"every cell has the average chance" would have scored better than we did.
"""
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from .corrector import BIG, TARGETS, Corrector, four
from .belief import CHECKPOINTS
from .preprocess import REPORTS
from .synth import KINDS, SEEN


def simulated(x):
    e = np.exp(x[:, :5].astype(np.float32)); return e / e.sum(1, keepdims=True)


def rows(model, p, y, **info):
    out, t = [], four(np.eye(5)[y].transpose(2, 0, 1))
    for k, v in four(p).items():
        b, base = float(((v - t[k]) ** 2).mean()), float(t[k].mean()); q = np.clip(v, 1e-4, 1 - 1e-4)
        out.append(dict(info, model=model, target=k, brier=b, log_loss=float(-(t[k] * np.log(q) + (1 - t[k]) * np.log(1 - q)).mean()), failed=b > base * (1 - base),
                        average_precision=average_precision_score(t[k].ravel(), v.ravel()) if base else np.nan, predicted=float(v.sum()), actual=float(t[k].sum())))
    return out


def main():
    if not any(BIG.glob("exam_*.npz")): raise SystemExit("No exam files. Make them first: python -m fireline.corrector exam 80000 80108, then python -m fireline.corrector cal01")
    c, out = Corrector(), []
    for f in sorted(BIG.glob("exam_*.npz")):
        d = np.load(f); kind = str(d["kind"]); new = c(d["x"])
        for i, q in enumerate(CHECKPOINTS):
            for m, p in (("simulation", simulated(d["x"])[i]), ("corrected", new[i])): out += rows(m, p, d["y"][i], fire=f.stem[5:], kind=kind, seen=kind in SEEN, checkpoint=q)
    d = pd.DataFrame(out); d.to_csv(REPORTS / "hard_tests.csv", index=False); e = np.load(BIG / "cal01.npz"); cal = []
    for i, q in enumerate(CHECKPOINTS):
        for m, p in (("simulation", simulated(e["x"][i]).mean(0)), ("corrected", c(e["x"][i]).mean(0))): cal += rows(m, p, e["y"][i], checkpoint=q)
    cal = pd.DataFrame(cal); cal.to_csv(REPORTS / "corrector_cal01.csv", index=False)
    t = lambda x, by: x.groupby(by + ["model"]).brier.mean().unstack().assign(change_pct=lambda v: (v.corrected / v.simulation - 1) * 100)
    by = d.groupby(["fire", "target", "model"]).brier.mean().unstack(); fires = d.groupby(["fire", "model"]).brier.mean().unstack(); r = np.random.default_rng(0); g = fires.to_numpy()[r.integers(0, len(fires), (4000, len(fires)))].mean(1)
    kinds = t(d, ["kind"]).reindex(KINDS); kinds["failures_before"] = d[d.model == "simulation"].groupby("kind").failed.sum(); kinds["failures_after"] = d[d.model == "corrected"].groupby("kind").failed.sum(); kinds["forecasts"] = d[d.model == "corrected"].groupby("kind").size()
    rep = dict(fires=len(fires), all=t(d, ["target"]).round(4).to_dict("index"), never_seen_kinds=t(d[~d.seen], ["target"]).round(4).to_dict("index"), kinds=kinds.round(4).to_dict("index"), fires_improved={k: int(v) for k, v in (by.corrected < by.simulation).groupby("target").sum().items()},
               overall_change_pct=round(float(fires.corrected.mean() / fires.simulation.mean() - 1) * 100, 1), overall_change_pct_95=np.percentile((g[:, 0] / g[:, 1] - 1) * 100, [2.5, 97.5]).round(1).tolist(), cal01=t(cal, ["target"]).round(4).to_dict("index"),
               average_precision=d.groupby(["target", "model"]).average_precision.mean().unstack().round(3).to_dict("index"), log_loss=d.groupby(["target", "model"]).log_loss.mean().unstack().round(4).to_dict("index"))
    (REPORTS / "hard_tests.json").write_text(json.dumps(rep, indent=1))
    for k in ("all", "never_seen_kinds", "kinds", "cal01", "average_precision", "log_loss"): print(k); print(pd.DataFrame(rep[k]).T.to_string())
    print({k: rep[k] for k in ("fires", "fires_improved", "overall_change_pct", "overall_change_pct_95")}); print(t(cal, ["target", "checkpoint"]).round(4).to_string())


if __name__ == "__main__":
    main()
