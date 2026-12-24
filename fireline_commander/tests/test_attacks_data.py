"""Damaged organiser files: impossible structure must stop the run, impossible measurements must become missing."""
import os, subprocess, sys
import numpy as np, pandas as pd, pytest
from fireline import preprocess as P

FILES = {"thermal": "thermal_packets.csv", "weather": "weather_packets.csv", "terrain": "core_reference/terrain.csv",
         "normal": "core_reference/weather.csv", "transitions": "core_reference/historical_transitions.csv",
         "catalog": "scenario_catalog.csv", "truth": "calibration_truth.csv"}
CLEAN = {"thermal": lambda: P.clean_thermal({}), "terrain": lambda: P.clean_terrain({}), "transitions": lambda: P.clean_transitions({}),
         "weather": lambda: P.clean_weather("weather_packets.csv", "packet_id", "weather_packets", {}),
         "normal": lambda: P.clean_weather("core_reference/weather.csv", ["station_id", "hour"], "weather_normal", {}),
         "catalog": P.load_catalog}
REAL = P.RAW


@pytest.fixture(scope="module")
def raw():
    d = {k: pd.read_csv(REAL / f) for k, f in FILES.items()}
    d["thermal"] = d["thermal"].sample(4000, random_state=5).reset_index(drop=True)
    return d


@pytest.fixture
def folder(raw, tmp_path, monkeypatch):
    (tmp_path / "core_reference").mkdir(); monkeypatch.setattr(P, "RAW", tmp_path)
    raw["catalog"].to_csv(tmp_path / FILES["catalog"], index=False)
    return tmp_path


def damaged(folder, raw, kind, column, value, row=0):
    d = raw[kind].copy(); d[column] = d[column].astype(object); d.iloc[row, d.columns.get_loc(column)] = value
    d.to_csv(folder / FILES[kind], index=False)


BAD_STRUCTURE = [("thermal", "cell_id", v) for v in ("C4096", "C9999", "X0001", "C-001", "C1", "c0001", "C00001", "")] + \
    [("thermal", "source_id", v) for v in ("DRONE_C", "drone_a", " DRONE_A", "")] + \
    [("thermal", "event_step", v) for v in (-5, 3.5, 500, "2026-12-19", None, "inf")] + \
    [("thermal", "thermal_value", v) for v in ("abc", "1,5", "73%")] + [("thermal", "thermal_unit", "percent"), ("thermal", "scenario_id", "BLIND09")] + \
    [("weather", "event_step", -4), ("weather", "station_id", "S64"), ("weather", "x_m", 1), ("weather", "speed_unit", "mph")] + \
    [("normal", "hour", 24), ("normal", "hour", 1.5), ("terrain", "x_m", 9999), ("terrain", "land_cover", "Rock"), ("terrain", "elevation_unit", "yd")] + \
    [("transitions", "ignited_next_step", 2), ("transitions", "distance_m", 0), ("catalog", "initial_ignition_cell", "C9999"), ("catalog", "split", "train")]


@pytest.mark.parametrize("kind,column,value", BAD_STRUCTURE)
def test_impossible_structure_stops_and_names_the_file(folder, raw, kind, column, value):
    damaged(folder, raw, kind, column, value)
    with pytest.raises(P.DataError) as e: CLEAN[kind]()
    assert FILES[kind] in str(e.value) and column in str(e.value) and "Example" in str(e.value)


def test_packet_cannot_arrive_before_it_was_measured(folder, raw):
    raw["weather"].assign(event_step=30, available_step=1).to_csv(folder / FILES["weather"], index=False)
    with pytest.raises(P.DataError, match="before it was measured"): CLEAN["weather"]()


@pytest.mark.parametrize("kind", ["thermal", "weather", "terrain", "normal", "transitions", "catalog"])
def test_broken_layout_stops(folder, raw, kind):
    d = raw[kind]; text = d.to_csv(index=False, lineterminator="\n"); lines = text.split("\n")
    layouts = [d.drop(columns=d.columns[0]).to_csv(index=False), d.iloc[:0].to_csv(index=False), "", d.to_csv(index=False, sep=";"), pd.concat([d, d.iloc[:, [1]]], axis=1).to_csv(index=False),
               "\n".join([*lines[:2], lines[2].rsplit(",", 1)[0], *lines[3:]]), "\n".join([*lines[:2], lines[2] + ",9", *lines[3:]]), "\n".join([lines[0], *[x + ",9" for x in lines[1:] if x]])]
    for body in [x.encode() for x in layouts] + [text.encode("utf-16"), text.encode("utf-16-le")]:
        (folder / FILES[kind]).write_bytes(body)
        with pytest.raises(P.DataError, match=FILES[kind]): CLEAN[kind]()
    (folder / FILES[kind]).unlink()
    with pytest.raises(P.DataError, match="not found"): CLEAN[kind]()


@pytest.mark.parametrize("kind,column,out,value", [("thermal", "thermal_value", "heat", 1e9), ("thermal", "thermal_value", "heat", "n/a"), ("weather", "humidity_pct", "humidity_pct", 101),
                                                   ("weather", "wind_speed", "wind_ms", 500), ("transitions", "moisture", "moisture", 7), ("transitions", "slope_deg", "slope_deg", 200)])
def test_impossible_measurement_becomes_missing(folder, raw, kind, column, out, value):
    damaged(folder, raw, kind, column, value); r = CLEAN[kind]()
    if kind != "transitions": r = r[r.packet_id == raw[kind].packet_id[0]]
    assert pd.isna(r[out].iloc[0])


@pytest.mark.parametrize("column,value", [("fuel_density", 5), ("fuel_density", -9999), ("fuel_moisture", 7), ("fuel_moisture", -.5), ("elevation", -999), ("elevation", 99999), ("elevation", 2300), ("elevation", None)])
def test_impossible_ground_is_replaced_and_recorded(folder, raw, column, value):
    row = int(((raw["terrain"].elevation_unit == "m") & raw["terrain"].elevation.between(1600, 1900) & ~raw["terrain"].duplicated("cell_id", keep=False)).to_numpy().argmax()); cell = raw["terrain"].cell_id[row]
    damaged(folder, raw, "terrain", column, value, row); log = {}; r = P.clean_terrain(log).set_index("cell_id")
    if column == "elevation": assert log["terrain"]["elevation_imputed_cells"] == [cell] and abs(r.elevation_m[cell] - raw["terrain"].elevation[row]) < 120
    else: assert r[column + "_imputed"][cell] and 0 <= r[column][cell] <= 1
    assert r[["elevation_m", "slope_deg", "fuel_density", "fuel_moisture"]].notna().all().all()


def test_a_wrong_unit_on_a_whole_group_is_noticed(folder, raw):
    t = raw["thermal"]; t.assign(thermal_unit=t.thermal_unit.where(t.source_id != "SAT_A", "fraction")).to_csv(folder / FILES["thermal"], index=False)
    with pytest.raises(P.DataError, match="SAT_A.*percentages"): CLEAN["thermal"]()
    w = raw["weather"]; w.assign(speed_unit=w.speed_unit.where(w.scenario_id != "CAL01", "m/s")).to_csv(folder / FILES["weather"], index=False)
    with pytest.raises(P.DataError, match="km/h and m/s"): CLEAN["weather"]()


@pytest.mark.parametrize("change", [lambda d: d.assign(cutoff_step=19), lambda d: d.iloc[1:], lambda d: d.assign(burning_now=1 - d.burning_now), lambda d: d.assign(scenario_id="BLIND01"),
                                    lambda d: d.assign(cutoff_step=d.cutoff_step.replace({18: 66, 66: 18})), lambda d: d.assign(affected_now=0, burning_now=0, new_affected_3=0, new_affected_6=0)])
def test_bad_truth_stops_before_anything_is_written(folder, raw, tmp_path, monkeypatch, change):
    for k in FILES: raw[k].to_csv(folder / FILES[k], index=False)
    monkeypatch.setattr(P, "CLEAN", tmp_path / "clean"); monkeypatch.setattr(P, "REPORTS", tmp_path / "reports"); P.main(); before = {f.name: f.read_bytes() for f in P.CLEAN.iterdir()}
    change(raw["truth"]).to_csv(folder / FILES["truth"], index=False)
    with pytest.raises(P.DataError, match="calibration_truth.csv"): P.main()
    assert len(before) == 5 and before == {f.name: f.read_bytes() for f in P.CLEAN.iterdir()}


def test_checks_survive_optimised_python():
    code = "import pandas as pd; from fireline.preprocess import cell_index, DataError\ntry: cell_index(pd.Series(['C0001', 'C4096']))\nexcept DataError as e: print('stopped', e)"
    out = subprocess.run([sys.executable, "-O", "-c", code], cwd=P.ROOT, capture_output=True, text=True, env=os.environ).stdout
    assert out.startswith("stopped") and "C4096" in out and issubclass(P.DataError, AssertionError)


def test_real_files_need_no_repair_beyond_the_known_faults():
    log = {}; P.clean_terrain(log); P.clean_transitions(log); P.clean_thermal(log)
    assert not any(k in part for part in log.values() for k in ("impossible_set_to_missing", "elevation_imputed_cells"))
