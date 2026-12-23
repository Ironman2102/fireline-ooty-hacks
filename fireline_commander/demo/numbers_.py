"""Every number used in the video and the slides, read from the result files so that they cannot disagree."""
import json
import os
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"


def numbers():
    n, C = {}, ["prompt", "wind_reversal", "late_60min", "two_fires", "treatment_70pct", "everything_hard", "new_places"]
    if os.environ.get("FIRELINE_DRAFT"):                          # for a first draft while results are still being made
        C = [c for c in C if (R / f"compare_{c}.csv").exists() and "orders_into_fire" in pd.read_csv(R / f"compare_{c}.csv")]
    for c in C:
        d = pd.read_csv(R / f"compare_{c}.csv")
        for s, g in d.groupby("strategy"):
            k = f"{c}.{s}"; n[k + ".ha"] = f"{g.burned_ha.mean():,.0f}"; n[k + ".out"] = int(g.contained_min.notna().sum()); n[k + ".n"] = len(g)
            n[k + ".bad"] = int(g.orders_into_fire.sum()); n[k + ".orders"] = int(g.deployments.sum())
    al = pd.concat(pd.read_csv(R / f"compare_{c}.csv") for c in C).groupby("strategy")[["orders_into_fire", "deployments"]].sum()
    for s, x in al.iterrows():
        n[f"all.{s}.bad"], n[f"all.{s}.orders"] = int(x.orders_into_fire), int(x.deployments); n[f"all.{s}.pct"] = f"{100 * x.orders_into_fire / max(x.deployments, 1):.0f}"
    h = json.loads((R / "hard_tests.json").read_text()); n["hard.fires"] = h["fires"]; n["hard.change"] = f"{abs(h['overall_change_pct']):.0f}"
    s = pd.read_csv(R / "blackout_cal01_scores.csv").groupby(["model", "target"]).brier.mean(); g = 100 * (1 - s["fireline_blackout"] / s["free_run_no_sensors"])
    n["cal.low"], n["cal.high"] = f"{g.min():.0f}", f"{g.max():.0f}"
    t = json.loads((R / "stress.json").read_text()); n["faults.found"], n["faults.all"] = t["faults_found"]; n["faults.false"], n["faults.healthy"] = t["false_accusations"]
    f = json.loads((R / "field_reports.json").read_text()); n["msg.all"], n["msg.rejected"] = f"{f['rows_checked']:,}", f["rows_rejected"]
    b = json.loads((R / "standby.json").read_text())["results"]; q = lambda h_: next(x for x in b if x["delay_min"] == 0 and x["starts"] == "random" and x["crews_at"] == h_)
    n["stand.base"], n["stand.points"], n["stand.n"] = q("bases")["stopped"], q("standby")["stopped"], q("bases")["fires"]
    return n


if __name__ == "__main__":
    for k, v in numbers().items(): print(k, v)
