"""Reproducible cleaning of the organisers' data.  Run: python -m fireline.preprocess

Principles
- Raw files are never modified.
- A faulty reading is flagged, not silently dropped: a fault is evidence about the sensor's health.
- Every rule acts on one row, or on static terrain, so cleaning cannot leak later packets into
  earlier checkpoints. The arrival-time rule is enforced in one place: `available_by`.
- An impossible MEASUREMENT becomes missing. Impossible STRUCTURE (columns, cell, time, sensor, unit
  label, scenario) stops the run with `DataError`, because we cannot know what the row was meant to say.
"""
import csv
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, CLEAN, REPORTS = ROOT / "data/raw", ROOT / "data/clean", ROOT / "reports"
N, CELL_M, STEP_MIN, SENTINEL = 64, 100.0, 10, -999
LIMITS = {"wind_ms": (0, 60), "wind_from_deg": (0, 360), "temp_c": (-20, 60), "humidity_pct": (0, 100)}
LAST_EVENT, CHECKPOINTS = 72, (18, 30, 42, 54, 66)
LAST_ARRIVAL = 2 * LAST_EVENT                   # real packets arrive by 84; a slower one is late, not impossible
CELLS = {f"C{i:04d}" for i in range(N * N)}
MAX_SPREAD = 2.5                                # 80th over 20th percentile of wind at one step
STATIONS = {f"S{i:02d}": (350 + 800 * (i % 8), 350 + 800 * (i // 8)) for i in range(64)}
SENSORS = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")
LAND = ("forest", "grass", "shrub", "rock")
ELEVATION_M, MAX_JUMP_M = (1000, 3000), 150     # real ground is 1482-2343 m; no cell is over 49 m from its neighbours' median
MAX_BAD_SHARE = 0.25                            # above this a reference map is wrong as a whole: do not guess it
MAX_FILE_MB = 200


class DataError(ValueError, AssertionError):
    """The file cannot be trusted. Raised explicitly, so it also works under `python -O`."""


def _stop(name, problem, df=None, bad=None):
    """Stop if any row is bad, and show the first one. Without `bad`, always stop."""
    if bad is None:
        raise DataError(f"{name}: {problem}")
    bad = np.asarray(bad, bool)
    if bad.any():
        row = df.iloc[int(bad.argmax())]
        raise DataError(f"{name}: {problem} ({int(bad.sum())} rows). Example, data row {row.name + 1}: {row.to_dict()}")


def _check_layout(path, name):
    """pandas silently pads short rows, renames repeated headers and shifts long rows, so look at the text first."""
    if not path.is_file():
        _stop(name, "file not found")
    if path.stat().st_size > MAX_FILE_MB * 1e6:
        _stop(name, f"file is larger than {MAX_FILE_MB} MB; the real one is under 4 MB")

    def lines(f):
        for line in f:
            if "\0" in line:
                _stop(name, "contains zero bytes; save it as plain UTF-8 CSV")
            yield line
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(lines(f), strict=True)
            header = next((x for x in rows if x), None)
            if header is None:
                _stop(name, "file is empty")
            twice = sorted({h for h in header if header.count(h) > 1})
            if twice:
                _stop(name, f"column names appear twice: {twice}")
            for x in rows:
                if x and len(x) != len(header):
                    _stop(name, f"line {rows.line_num} has {len(x)} fields, the header has {len(header)}. Example: {x[:12]}")
    except UnicodeDecodeError as e:
        raise DataError(f"{name}: not UTF-8 text ({e.reason} at byte {e.start}); save it as UTF-8 CSV") from e
    except csv.Error as e:
        raise DataError(f"{name}: broken CSV text ({e})") from e


def _load(path, text, numbers):
    """Read one raw file and guarantee: right columns, at least one row, no blank labels, numbers are numbers."""
    _check_layout(RAW / path, path)
    try:
        df = pd.read_csv(RAW / path, low_memory=False)
    except (ValueError, pd.errors.ParserError) as e:
        raise DataError(f"{path}: cannot be read as CSV ({e})") from e
    missing = [c for c in (*text, *numbers) if c not in df]
    if missing:
        _stop(path, f"missing columns {missing}; found {list(df.columns)}")
    if df.empty:
        _stop(path, "has a header but no rows")
    for c in text:
        _stop(path, f"blank {c}", df, df[c].isna())
    for c in numbers:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            _stop(path, f"{c} must be a plain number", df, pd.to_numeric(df[c].astype(str), errors="coerce").isna() & df[c].notna())
            _stop(path, f"{c} must be a plain number, found for example {df[c].iloc[0]!r}")
    df.attrs["used"] = [*text, *numbers]
    return df


def _whole(df, c, lo, hi, name):
    """A step, an hour or a position: never blank, never fractional, never outside its range."""
    _stop(name, f"{c} must be a whole number from {lo} to {hi}", df, ~(df[c].between(lo, hi) & (df[c] % 1 == 0)))
    df[c] = df[c].astype("int64")


def _one_of(df, c, allowed, name):
    shown = sorted(allowed) if len(allowed) <= 10 else f"{min(allowed)} to {max(allowed)}"
    _stop(name, f"unknown {c}; allowed: {shown}", df, ~df[c].isin(allowed))


def cell_index(cell_id, name="cell_id"):
    """C0000 to C4095, exactly as the organisers write them."""
    _one_of(cell_id.to_frame("cell_id"), "cell_id", CELLS, name)
    return cell_id.str[1:].astype(int)


def load_catalog():
    name = "scenario_catalog.csv"
    c = _load(name, ("scenario_id", "split", "initial_ignition_cell"), ("initial_step", "last_truth_step"))
    _stop(name, "scenario_id appears twice", c, c.scenario_id.duplicated())
    _one_of(c, "split", ("calibration", "blind"), name)
    _one_of(c, "initial_ignition_cell", CELLS, name)
    _whole(c, "initial_step", 0, 0, name); _whole(c, "last_truth_step", 0, LAST_EVENT, name)
    _stop(name, "last_truth_step is not after initial_step", c, c.last_truth_step <= c.initial_step)
    return c


def _check_packets(df, name):
    _whole(df, "event_step", 0, LAST_EVENT, name); _whole(df, "available_step", 0, LAST_ARRIVAL, name)
    _stop(name, "packet arrives before it was measured", df, df.available_step < df.event_step)
    _stop(name, "packet_id does not start with its scenario_id", df,
          [not str(p).startswith(f"{s}-") for p, s in zip(df.packet_id, df.scenario_id)])
    if (RAW / "scenario_catalog.csv").exists():      # main() always requires it; invented fires have none
        _one_of(df, "scenario_id", set(load_catalog().scenario_id), f"{name} against scenario_catalog.csv")


def available_by(packets, cutoff_step):
    """The only permitted way to select packets for a checkpoint: by ARRIVAL time."""
    return packets[packets.available_step <= cutoff_step]


def _dedupe(df, key, name, log, path):
    """Drop exact copies. Extra columns we do not use (a saved index, a note) do not make two rows different."""
    out = df.drop_duplicates(df.attrs["used"]).copy()
    out.attrs = {}                              # attrs would be written into the parquet file
    _stop(path, f"conflicting rows share {key}", out, out.duplicated(key))
    log[name] = {"raw_rows": len(df), "exact_duplicates_removed": len(df) - len(out)}
    return out


def _neighbour_median(grid, radius):
    pad = np.pad(grid, radius, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (2 * radius + 1,) * 2).reshape(N, N, -1).copy()
    win[..., win.shape[-1] // 2] = np.nan          # a cell never predicts itself
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # an all-missing neighbourhood gives NaN, handled by the caller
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
    guess = np.where(np.isnan(options[best]), options["global_median"], options[best])
    return np.where(known, g, guess).ravel()


def _mask_impossible(df, c, lo, hi, log, name, reference=True):
    """Out-of-range values become missing. The count is logged only when there are any."""
    v = df[c].mask(df[c] == SENTINEL)
    bad = v.notna() & ~v.between(lo, hi)
    if reference and (v.isna() | bad).mean() > MAX_BAD_SHARE:
        _stop(name, f"{(v.isna() | bad).mean():.0%} of {c} is missing or outside {lo} to {hi}; check its units", df, v.isna() | bad)
    if bad.any():
        log.setdefault("impossible_set_to_missing", {})[c] = int(bad.sum())
    return v.mask(bad)


def clean_terrain(log):
    name = "core_reference/terrain.csv"
    t = _load(name, ("cell_id", "elevation_unit", "land_cover"), ("x_m", "y_m", "elevation", "fuel_density", "fuel_moisture"))
    _one_of(t, "elevation_unit", ("m", "ft"), name); _one_of(t, "land_cover", LAND, name)
    t["cell"] = cell_index(t.cell_id, name)
    _stop(name, "x_m or y_m does not match the cell", t, (t.x_m != t.cell % N * 100) | (t.y_m != t.cell // N * 100))
    t[["x_m", "y_m"]] = t[["x_m", "y_m"]].astype("int64")
    t = _dedupe(t, "cell_id", "terrain", log, name).sort_values("cell").reset_index(drop=True)
    if len(t) != N * N:
        gone = sorted(CELLS - set(t.cell_id))
        _stop(name, f"{len(gone)} of {N * N} cells are missing, for example {gone[:3]}")
    feet = t.elevation_unit == "ft"
    t["elevation_m"] = np.where(feet, t.elevation * 0.3048, t.elevation)
    log["terrain"]["feet_converted"] = int(feet.sum())
    h = _mask_impossible(t, "elevation_m", *ELEVATION_M, log["terrain"], name)
    near = _neighbour_median(h.to_numpy().reshape(N, N), 1).ravel()
    h = h.mask((h - near).abs() > MAX_JUMP_M)
    if h.isna().mean() > MAX_BAD_SHARE or h.nunique() == 1:
        _stop(name, "heights do not form a ground surface: too many jumps between neighbours, or all the same", t, h.isna() | (h.nunique() == 1))
    if h.isna().any():
        log["terrain"]["elevation_imputed_cells"] = t.cell_id[h.isna()].tolist()
        t["elevation_m"] = _impute_grid(h, {})
    for c in ("fuel_density", "fuel_moisture"):
        t[c] = _mask_impossible(t, c, 0, 1, log["terrain"], name)
        t[c + "_imputed"] = t[c].isna()
        log["terrain"][c] = {}
        t[c] = _impute_grid(t[c], log["terrain"][c])
    dy, dx = np.gradient(t.elevation_m.to_numpy().reshape(N, N), CELL_M)   # +y follows the row index
    t["slope_deg"] = np.degrees(np.arctan(np.hypot(dx, dy))).ravel()
    t["uphill_dx"], t["uphill_dy"] = dx.ravel(), dy.ravel()
    t["burnable"] = t.land_cover != "rock"
    return t.drop(columns=["elevation", "elevation_unit"])


def _speed_ms(df, name):
    s = df.wind_speed.mask(df.wind_speed == SENTINEL)
    ms = s.where(df.speed_unit != "km/h", s / 3.6)
    for _, part in df.groupby("scenario_id") if "event_step" in df else [("", df)]:      # fire by fire: one may be calm and another windy
        ok = ms.where(ms.between(*LIMITS["wind_ms"]))[part.index].groupby(part.speed_unit).agg(["median", "count"])
        if len(ok) == 2 and ok["count"].min() >= 100 and ok["median"].max() > 2 * ok["median"].min():
            _stop(name, f"km/h and m/s rows disagree after conversion (medians {ok['median'].round(2).to_dict()} m/s); a speed_unit label is wrong")
    if "event_step" in df:                      # one unit label on a mix of both: stations at the same moment split 3.6 to 1
        q = ms.where(ms.between(*LIMITS["wind_ms"])).groupby([df.scenario_id, df.event_step]).quantile([.2, .5, .8]).unstack()
        for fire, x in q[q[.5] > 2].groupby(level=0):
            if len(x) >= 5 and (x[.8] / x[.2]).median() > MAX_SPREAD:
                _stop(name, f"in {fire}, stations at the same step differ {(x[.8] / x[.2]).median():.1f} times; km/h and m/s look mixed up")
    return ms


def clean_weather(path, key, name, log):
    hourly = "hour" in key
    w = _load(path, ("station_id", "speed_unit") + (() if hourly else ("scenario_id", "packet_id")),
              ("x_m", "y_m", "wind_speed", "wind_from_deg", "temp_c", "humidity_pct") + (("hour",) if hourly else ("event_step", "available_step")))
    _one_of(w, "speed_unit", ("km/h", "m/s"), path); _one_of(w, "station_id", STATIONS, path)
    _stop(path, "x_m or y_m is not where this station stands", w,
          (w.x_m != w.station_id.map(lambda k: STATIONS[k][0])) | (w.y_m != w.station_id.map(lambda k: STATIONS[k][1])))
    w[["x_m", "y_m"]] = w[["x_m", "y_m"]].astype("int64")
    if hourly:
        _whole(w, "hour", 0, 23, path)
    else:
        _check_packets(w, path)
    w = _dedupe(w, key, name, log, path)
    if hourly and len(w) != 24 * len(STATIONS):
        _stop(path, f"has {len(w)} station-hours, expected {24 * len(STATIONS)} (64 stations, 24 hours)")
    w["wind_ms"] = _speed_ms(w, path)
    for c, (lo, hi) in LIMITS.items():
        w[c] = w[c].mask(w[c] == SENTINEL)
        bad = w[c].notna() & ~w[c].between(lo, hi)
        w[c + "_status"] = np.select([w[c].isna(), bad], ["missing", "impossible"], "ok")
        w[c] = w[c].mask(bad)
        ok, small = w[c].dropna(), {"wind_from_deg": 7, "humidity_pct": 1}.get(c)
        if small and len(ok) >= 100 and ok.quantile(.9) <= small:
            _stop(path, f"nine in ten {c} values are between 0 and {small}; they look like {'radians' if small == 7 else 'a fraction'}")
        if not hourly and c != "wind_from_deg" and len(w) >= 100 and bad.mean() > MAX_BAD_SHARE:
            _stop(path, f"{bad.mean():.0%} of {c} is outside {lo} to {hi}; check its units", w, bad)
        if hourly and w[c].isna().mean() > MAX_BAD_SHARE:
            _stop(path, f"{w[c].isna().mean():.0%} of {c} is missing or outside {lo} to {hi}; check its units")
        log[name][c] = {k: int(v) for k, v in w[c + "_status"].value_counts().items()}
    a = np.radians(w.wind_from_deg)               # blowing TOWARD; grid +y assumed north, tested in wind module
    w["wind_u"], w["wind_v"] = -w.wind_ms * np.sin(a), -w.wind_ms * np.cos(a)
    return w.drop(columns=["wind_speed", "speed_unit"])


def _check_heat_units(t, name):
    """One wrong label cannot be proved. A sensor or a fire where many labels are wrong can: in real files
    about 1% of 'fraction' values are above 1, and about 1% of 'pct' values are between 0 and 1."""
    v = t.thermal_value.mask(t.thermal_value == SENTINEL).dropna()
    t = t.loc[v.index]; pct = t.thermal_unit == "pct"
    if (~pct).sum() >= 300 and v[~pct].between(0, .01, inclusive="right").mean() > .05:
        pct &= False                            # a very quiet fire: small percentages are then normal
    for by in ("source_id", "scenario_id"):
        for who, rows in v.groupby(t[by]):
            f, p = rows[t.thermal_unit[rows.index] == "fraction"], rows[pct[rows.index]]
            if len(f) >= 300 and (f > 1).mean() > MAX_BAD_SHARE:
                _stop(name, f"{(f > 1).mean():.0%} of the 'fraction' readings of {who} are above 1; they look like percentages")
            if len(p) >= 300 and p.between(0, 1, inclusive="right").mean() > MAX_BAD_SHARE:
                _stop(name, f"many 'pct' readings of {who} are below 1; they look like fractions")


def clean_thermal(log):
    name = "thermal_packets.csv"
    t = _load(name, ("scenario_id", "packet_id", "source_id", "cell_id", "thermal_unit"),
              ("event_step", "available_step", "thermal_value", "quality_hint"))
    _one_of(t, "source_id", SENSORS, name); _one_of(t, "thermal_unit", ("fraction", "pct"), name)
    cell = cell_index(t.cell_id, name)
    _stop(name, "GROUND_A is a fixed grid, but this cell has no ground node", t,
          (t.source_id == "GROUND_A") & ((cell % N % 4 != 1) | (cell // N % 4 != 1)))
    _check_packets(t, name)
    t = _dedupe(t, "packet_id", "thermal", log, name)
    v = t.thermal_value.mask(t.thermal_value == SENTINEL)
    heat = np.where(t.thermal_unit == "pct", v / 100, v)
    _check_heat_units(t, name)
    t["heat_raw"] = heat
    t["status"] = np.select([t.thermal_value == SENTINEL, np.isnan(heat), (heat < 0) | (heat > 1)],
                            ["sentinel", "missing", "impossible"], "ok")
    share = (t.status == "impossible").mean()
    if len(t) >= 300 and share > MAX_BAD_SHARE:
        _stop(name, f"{share:.0%} of all readings are below 0 or above 100%; the column is wrong", t, t.status == "impossible")
    t["heat"] = t.heat_raw.where(t.status == "ok")
    t["cell"] = cell_index(t.cell_id, name)
    t["quality_hint"] = _mask_impossible(t, "quality_hint", 0, 1, log["thermal"], name, reference=False)
    t["delay_steps"] = t.available_step - t.event_step
    log["thermal"]["status"] = {k: int(n) for k, n in t.status.value_counts().items()}
    log["thermal"]["percent_converted"] = int((t.thermal_unit == "pct").sum())
    return t.drop(columns=["thermal_value", "thermal_unit"])


def clean_transitions(log):
    name = "core_reference/historical_transitions.csv"
    limits = {"fuel_density": (0, 1), "moisture": (0, 1), "slope_deg": (-90, 90), "wind_toward_target_ms": (-60, 60)}
    h = _load(name, (), ("scenario_id", *limits, "distance_m", "ignited_next_step"))
    _whole(h, "scenario_id", 0, 10**6, name); _whole(h, "ignited_next_step", 0, 1, name)
    _stop(name, "distance_m must be 100 (side) or 141.42 (corner)", h, ~(np.isclose(h.distance_m, 100, atol=.01) | np.isclose(h.distance_m, 141.42, atol=.01)))
    out = h.drop_duplicates(h.attrs["used"]).copy()
    out.attrs = {}
    _stop(name, "the same situation is recorded with both outcomes", out,
          out.duplicated(["scenario_id", *limits, "distance_m"]) & out[list(limits)].notna().all(axis=1))
    if out.ignited_next_step.nunique() < 2:
        _stop(name, "ignited_next_step has only one outcome; nothing can be learned from it")
    if len(out) >= 1000 and out.slope_deg.abs().max() <= np.pi / 2:
        _stop(name, "every slope_deg is under 1.6; they look like radians")
    found = {}
    for c, (lo, hi) in limits.items():
        out[c] = _mask_impossible(out, c, lo, hi, found, name)       # the ignition model fills gaps itself
    out["moisture_missing"] = out.moisture.isna()
    log["transitions"] = {"raw_rows": len(h), "exact_duplicates_removed": len(h) - len(out),
                          "moisture_missing_left_for_model": int(out.moisture_missing.sum()),
                          "fires": int(out.scenario_id.nunique())} | found
    return out


def check_references(tables):
    """Files we pass on untouched, and agreement between files."""
    cat, land = load_catalog(), tables["terrain"].set_index("cell_id").burnable
    _stop("scenario_catalog.csv", "initial_ignition_cell is rock in terrain.csv, which cannot burn", cat, ~cat.initial_ignition_cell.map(land))
    for n in ("thermal_packets", "weather_packets"):
        silent = set(cat.scenario_id) - set(tables[n].scenario_id)
        if silent and n == "thermal_packets":
            _stop(f"{n}.csv", f"no packets at all for {sorted(silent)}, listed in scenario_catalog.csv")
        if silent:                                    # belief.wind_doubt is made for this: many different winds are tried
            print(f"WARNING {n}.csv: no packets at all for {sorted(silent)}; their wind will be treated as unknown")
    name, flags = "calibration_truth.csv", ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable")
    c = _load(name, ("scenario_id", "cell_id"), ("cutoff_step", *flags))
    _one_of(c, "scenario_id", set(cat.scenario_id[cat.split == "calibration"]), f"{name} against scenario_catalog.csv (calibration fires)")
    _one_of(c, "cell_id", CELLS, name); _one_of(c, "cutoff_step", CHECKPOINTS, name)
    for f in flags:
        _whole(c, f, 0, 1, name)
    _stop(name, "the same cell and checkpoint appears twice", c, c.duplicated(["scenario_id", "cutoff_step", "cell_id"]))
    if len(c) != c.scenario_id.nunique() * len(CHECKPOINTS) * N * N:
        _stop(name, f"has {len(c)} rows; every checkpoint needs all {N * N} cells")
    _stop(name, "burnable disagrees with terrain.csv", c, c.burnable.astype(bool) != c.cell_id.map(land))
    _stop(name, "labels contradict each other", c, (c.burning_now > c.affected_now) | (c.new_affected_3 > c.new_affected_6)
          | (c.new_affected_6 + c.affected_now > c.burnable))
    if not c.groupby(["scenario_id", "cutoff_step"]).affected_now.any().all():
        _stop(name, "a checkpoint has no affected cell, but every fire has started by then")
    c = c.sort_values(["scenario_id", "cell_id", "cutoff_step"])
    reached = (c.affected_now | c.new_affected_6).groupby([c.scenario_id, c.cell_id]).shift(fill_value=0)
    _stop(name, "a cell was affected at an earlier checkpoint but not at this one", c, reached > c.affected_now)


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
    check_references(tables)                          # nothing is written unless every file passed
    for name, df in tables.items():
        df.to_parquet(CLEAN / f"{name}.parquet", index=False)
        log[name if name in log else "thermal"]["clean_rows"] = len(df)
    (REPORTS / "data_quality.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
