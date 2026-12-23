"""Score the Blackout model on CAL01 and write forecasts for the blind scenarios.
Run: python -m fireline.blackout

The sensor model used at a CAL01 checkpoint never sees that checkpoint's labels. The settings in
CONFIG were chosen on CAL01, and all CAL01 checkpoints come from one fire, so these scores are
optimistic. BLIND accuracy is unknown. Forecasts assume no firefighting.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from .belief import CHECKPOINTS, SensorModel, evidence, forecast, moisture_bias, put_on_trial, reconstruct, wind_history
from .corrector import TARGETS, WEIGHTS, Corrector, features, four
from .engine import FireEngine
from .preprocess import CLEAN, RAW, REPORTS, ROOT, N

CONFIG = dict(members=2048, bias=-0.15, bias_sd=0.3, wind_sd=0.6, radius=6, temper=0.3)
RUNS = 6                                      # averaging lowered error on CAL01 and on invented fires


class Blackout:
    def __init__(self):
        self.engine = FireEngine()
        self.thermal = pd.read_parquet(CLEAN / "thermal_packets.parquet")
        self.weather = pd.read_parquet(CLEAN / "weather_packets.parquet")
        cat = pd.read_csv(RAW / "scenario_catalog.csv").set_index("scenario_id")
        self.start = cat.initial_ignition_cell.str[1:].astype(int)

    def land(self):
        """Six fixed land maps for the correcting network: fuel, dampness, burnable, height, slope east, slope north."""
        if not hasattr(self, "_land"):
            t = pd.read_parquet(CLEAN / "terrain.parquet"); g = lambda c: t[c].to_numpy(float).reshape(N, N)
            h = g("elevation_m")
            self._land = [g("fuel_density"), g("fuel_moisture"), g("burnable"), (h - h.mean()) / h.std(), g("uphill_dx"), g("uphill_dy")]
        return self._land

    def run(self, scenario, cutoff, sensor, seed=0, trial=True, judges=512, turn_chance=0.02, use_moisture=True, **over):
        cfg = CONFIG | over
        T, W = (d[d.scenario_id == scenario] for d in (self.thermal, self.weather))
        wind, _ = wind_history(W, cutoff, cutoff + 6)
        start = int(self.start[scenario])
        moist = moisture_bias(W, cutoff, cutoff + 6, self.engine.coef) if use_moisture else None
        faults, verdict = put_on_trial(self.engine, T, wind, cutoff, sensor, start, seed=seed, moist=moist, members=judges,
                                       **{k: cfg[k] for k in ("bias", "bias_sd", "wind_sd", "radius", "temper")}) if trial else ({}, {})
        L = evidence(T, cutoff, sensor, faults)
        st = reconstruct(self.engine, L, wind, cutoff, start, seed=seed, moist=moist, **cfg)
        st.update(faults=faults, verdict=verdict, wind=wind)
        return forecast(self.engine, st, wind, cutoff, turn_chance=turn_chance, moist=moist), st, wind

    def correct(self, scenario, cutoff, sensor, f, st, wind):
        """Apply the trained correction (corrector.py) to one run's four maps.  Falls back to the simulation if there is no trained file."""
        if not WEIGHTS.exists():
            return f
        if not hasattr(self, "_net"):
            self._net = Corrector(device=self.engine.device)
        rock = ~self.engine.burnable.cpu().numpy(); new = four(self._net(features(self, scenario, cutoff, sensor, f, st, wind)[None])[0].astype(float))
        return {k: np.where(rock, 0, v) for k, v in new.items()}

    def average(self, scenario, cutoff, sensor, runs=RUNS, correct=True, **over):
        """Mean of several independent runs. A mean keeps burning <= affected and new30 <= new60."""
        out = [self.run(scenario, cutoff, sensor, seed=j, **over) for j in range(runs)]
        maps = [self.correct(scenario, cutoff, sensor, *o) if correct else o[0] for o in out]
        return {k: np.mean([f[k] for f in maps], 0) for k in TARGETS}, out[0][1]


def main():
    b = Blackout()
    truth = pd.read_csv(RAW / "calibration_truth.csv")
    rows = []
    for name, over in {"free_run_no_sensors": dict(guide=0.0, temper=0.0, correct=False), "simulation_only": dict(correct=False), "fireline_blackout": {}}.items():
        for q in CHECKPOINTS:
            f, st = b.average("CAL01", q, SensorModel(exclude_cutoff=q), **over)
            t = truth[truth.cutoff_step == q].sort_values("cell_id")
            for k in TARGETS:
                y, p = t[k].to_numpy(), np.clip(f[k].ravel(), 1e-4, 1 - 1e-4)
                rows.append(dict(model=name, checkpoint=q, target=k, brier=brier_score_loss(y, p), log_loss=log_loss(y, p),
                                 average_precision=average_precision_score(y, p), base_rate=y.mean(),
                                 predicted_cells=p.sum(), actual_cells=int(y.sum()), effective_fires=st["ess"]))
    s = pd.DataFrame(rows)
    s.to_csv(REPORTS / "blackout_cal01_scores.csv", index=False)
    print(s.groupby(["target", "model"], sort=False)[["brier", "log_loss", "average_precision", "base_rate"]].mean().round(4).to_string())

    sensor, out = SensorModel(), []
    for sc in ("BLIND01", "BLIND02"):
        for q in CHECKPOINTS:
            f, _ = b.average(sc, q, sensor)
            out.append(pd.DataFrame({"scenario_id": sc, "cutoff_step": q, "cell_id": [f"C{i:04d}" for i in range(N * N)],
                                     **{f"p_{k}": np.clip(f[k].ravel(), 0, 1).round(5) for k in TARGETS}}))
    o = pd.concat(out)
    assert len(o) == 40960 and o.notna().all().all()
    (ROOT / "outputs").mkdir(exist_ok=True)
    o.to_csv(ROOT / "outputs/blind_predictions.csv", index=False)
    (REPORTS / "blackout_config.json").write_text(json.dumps(CONFIG | {"runs_averaged": RUNS, "trained_correction": WEIGHTS.exists()}, indent=2))
    print("wrote", len(o), "blind rows")


if __name__ == "__main__":
    main()
