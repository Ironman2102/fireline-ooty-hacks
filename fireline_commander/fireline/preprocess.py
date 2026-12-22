"""Reproducible cleaning of the organisers' data.  Run: python -m fireline.preprocess

Principles
- Raw files are never modified.
- A faulty reading is flagged, not silently dropped: a fault is evidence about the sensor's health.
- Every rule acts on one row, or on static terrain, so cleaning cannot leak later packets into
  earlier checkpoints. The arrival-time rule is enforced in one place: `available_by`.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN, REPORTS = ROOT / "data/raw", ROOT / "data/clean", ROOT / "reports"
N, CELL_M, STEP_MIN, SENTINEL = 64, 100.0, 10, -999
LIMITS = {"wind_ms": (0, 60), "wind_from_deg": (0, 360), "temp_c": (-20, 60), "humidity_pct": (0, 100)}


def cell_index(cell_id):
    return cell_id.str[1:].astype(int)


def available_by(packets, cutoff_step):
    """The only permitted way to select packets for a checkpoint: by ARRIVAL time."""
    return packets[packets.available_step <= cutoff_step]


def _dedupe(df, key, name, log):
    out = df.drop_duplicates()
    assert not out.duplicated(key).any(), f"{name}: conflicting rows share {key}"
    log[name] = {"raw_rows": len(df), "exact_duplicates_removed": len(df) - len(out)}
    return out.copy()


def _neighbour_median(grid, radius):
    pad = np.pad(grid, radius, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (2 * radius + 1,) * 2).reshape(N, N, -1).copy()
    win[..., win.shape[-1] // 2] = np.nan          # a cell never predicts itself
    return np.nanmedian(win, axis=-1)


def _impute_grid(values, log):
    """Fill gaps with whichever of three simple rules best predicts the KNOWN cells."""
    g = values.to_numpy(float).reshape(N, N)
    known = ~np.isnan(g)
    options = {"global_median": np.full((N, N), np.nanmedian(g)),
               "neighbours_3x3": _neighbour_median(g, 1), "neighbours_5x5": _neighbour_median(g, 2)}
    mae = {k: float(np.nanmean(np.abs(v - g)[known])) for k, v in options.items()}
    best = min(mae, key=mae.get)
    log.update(missing=int((~known).sum()), method=best, leave_one_out_mae={k: round(v, 4) for k, v in mae.items()})
    return np.where(known, g, options[best]).ravel()


def clean_terrain(log):
    t = _dedupe(pd.read_csv(RAW / "core_reference/terrain.csv"), "cell_id", "terrain", log)
    t["cell"] = cell_index(t.cell_id)
    t = t.sort_values("cell").reset_index(drop=True)
    assert len(t) == N * N and (t.x_m == t.cell % N * 100).all() and (t.y_m == t.cell // N * 100).all()
    feet = t.elevation_unit == "ft"
    t["elevation_m"] = np.where(feet, t.elevation * 0.3048, t.elevation)
    log["terrain"]["feet_converted"] = int(feet.sum())
    for c in ("fuel_density", "fuel_moisture"):
        t[c] = t[c].mask(t[c] == SENTINEL)
        t[c + "_imputed"] = t[c].isna()
        log["terrain"][c] = {}
        t[c] = _impute_grid(t[c], log["terrain"][c])
    dy, dx = np.gradient(t.elevation_m.to_numpy().reshape(N, N), CELL_M)   # +y follows the row index
    t["slope_deg"] = np.degrees(np.arctan(np.hypot(dx, dy))).ravel()
    t["uphill_dx"], t["uphill_dy"] = dx.ravel(), dy.ravel()
    t["burnable"] = t.land_cover != "rock"
    return t.drop(columns=["elevation", "elevation_unit"])


def _speed_ms(df):
    s = df.wind_speed.mask(df.wind_speed == SENTINEL)
    assert set(df.speed_unit) <= {"km/h", "m/s"}
    return np.where(df.speed_unit == "km/h", s / 3.6, s)


def clean_weather(path, key, name, log):
    w = _dedupe(pd.read_csv(RAW / path), key, name, log)
    w["wind_ms"] = _speed_ms(w)
    for c, (lo, hi) in LIMITS.items():
        w[c] = w[c].mask(w[c] == SENTINEL)
        bad = w[c].notna() & ~w[c].between(lo, hi)
        w[c + "_status"] = np.select([w[c].isna(), bad], ["missing", "impossible"], "ok")
        w[c] = w[c].mask(bad)
        log[name][c] = {k: int(v) for k, v in w[c + "_status"].value_counts().items()}
    a = np.radians(w.wind_from_deg)               # blowing TOWARD; grid +y assumed north, tested in wind module
    w["wind_u"], w["wind_v"] = -w.wind_ms * np.sin(a), -w.wind_ms * np.cos(a)
    return w.drop(columns=["wind_speed", "speed_unit"])


def clean_thermal(log):
    t = _dedupe(pd.read_csv(RAW / "thermal_packets.csv"), "packet_id", "thermal", log)
    assert set(t.thermal_unit) == {"fraction", "pct"} and (t.available_step >= t.event_step).all()
    v = t.thermal_value.mask(t.thermal_value == SENTINEL)
    heat = np.where(t.thermal_unit == "pct", v / 100, v)
    t["heat_raw"] = heat
    t["status"] = np.select([t.thermal_value == SENTINEL, np.isnan(heat), (heat < 0) | (heat > 1)],
                            ["sentinel", "missing", "impossible"], "ok")
    t["heat"] = t.heat_raw.where(t.status == "ok")
    t["cell"] = cell_index(t.cell_id)
    t["delay_steps"] = t.available_step - t.event_step
    log["thermal"]["status"] = {k: int(n) for k, n in t.status.value_counts().items()}
    log["thermal"]["percent_converted"] = int((t.thermal_unit == "pct").sum())
    return t.drop(columns=["thermal_value", "thermal_unit"])


def clean_transitions(log):
    h = pd.read_csv(RAW / "core_reference/historical_transitions.csv")
    out = h.drop_duplicates().copy()
    out["moisture_missing"] = out.moisture.isna()
    log["transitions"] = {"raw_rows": len(h), "exact_duplicates_removed": len(h) - len(out),
                          "moisture_missing_left_for_model": int(out.moisture_missing.sum()),
                          "fires": int(out.scenario_id.nunique())}
    return out


def main():
    CLEAN.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(exist_ok=True)
    log = {}
    tables = {
        "terrain": clean_terrain(log),
        "weather_normal": clean_weather("core_reference/weather.csv", ["station_id", "hour"], "weather_normal", log),
        "weather_packets": clean_weather("weather_packets.csv", "packet_id", "weather_packets", log),
        "thermal_packets": clean_thermal(log),
        "transitions": clean_transitions(log),
    }
    for name, df in tables.items():
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        log[name if name in log else "thermal"]["clean_rows"] = len(df)
    (REPORTS / "data_quality.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
