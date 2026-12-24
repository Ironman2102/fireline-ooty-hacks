"""Sabotaged packets must never blank the forecast or make it far worse than having no sensors.  Healthy data must not trigger any safeguard."""
import numpy as np
import pandas as pd
import pytest
from fireline.belief import SOURCES, SensorModel, flat_sensors, usable, wind_doubt, wind_history
from fireline.blackout import Blackout
from fireline.preprocess import RAW

SMALL = dict(members=512, judges=192)


@pytest.fixture(scope="module")
def s():
    b = Blackout(); t = pd.read_csv(RAW / "calibration_truth.csv"); t = t[t.cutoff_step == 42].sort_values("cell_id")
    return b, SensorModel(exclude_cutoff=42), b.thermal[b.thermal.scenario_id == "CAL01"], b.weather[b.weather.scenario_id == "CAL01"], t.affected_now.to_numpy()


def go(s, T=None, W=None, start=None, q=42, scenario="CAL01", **over):
    b, m, T0, W0, y = s; keep = b.thermal, b.weather, b.start
    try:
        b.thermal, b.weather, b.start = keep[0] if T is None else T, keep[1] if W is None else W, keep[2].copy()
        if start is not None: b.start[scenario] = start
        f, st, wind = b.run(scenario, q, m, **SMALL | over)
        if not over: f = b.correct(scenario, q, m, f, st, wind)
    finally: b.thermal, b.weather, b.start = keep
    v = np.stack(list(f.values())); assert np.isfinite(v).all() and v.min() > -1e-5 and v.max() < 1 + 1e-5
    assert (f["burning_now"] <= f["affected_now"] + 1e-4).all() and (f["new_affected_3"] <= f["new_affected_6"] + 1e-4).all()
    return float(((f["affected_now"].ravel() - y) ** 2).mean()), st


@pytest.fixture(scope="module")
def alone(s): return go(s, trial=False, guide=0.0, temper=0.0)[0]


@pytest.mark.parametrize("scenario", ["CAL01", "BLIND01", "BLIND02"])
@pytest.mark.parametrize("q", [1, 12, 18, 42, 66, 72])
def test_healthy_data_triggers_no_safeguard(s, scenario, q):
    st = go(s, q=q, scenario=scenario)[1]; assert not st["broken"] and not st["warnings"] and st["starts"] == [int(s[0].start[scenario])]


r = np.random.default_rng(0)
LIES = {"all burning": lambda t: 1.0, "nothing burns": lambda t: 0.0, "random": lambda t: r.random(len(t)), "upside down": lambda t: 1 - t.heat,
        "shuffled": lambda t: r.permutation(np.array(t.heat)), "random from step 24": lambda t: np.where(t.event_step >= 24, r.random(len(t)), t.heat)}


@pytest.mark.parametrize("lie", LIES)
def test_when_all_sensors_lie_we_are_as_good_as_without_sensors(s, alone, lie):
    e, st = go(s, s[2].assign(heat=LIES[lie](s[2]))); assert e < 1.1 * alone and set(st["broken"]) == set(SOURCES) and st["warnings"]


@pytest.mark.parametrize("bias", [.3, -.3])
def test_biased_sensors_are_corrected_not_thrown_away(s, alone, bias):
    e, st = go(s, s[2].assign(heat=(s[2].heat + bias).clip(0, 1))); assert e < .8 * alone and not st["broken"]


def test_two_inverted_sources_are_found_and_the_others_used(s, alone):
    bad = s[2].source_id.isin(["DRONE_A", "SAT_A"]); e, st = go(s, s[2].assign(heat=np.where(bad, 1 - s[2].heat, s[2].heat)))
    assert set(st["broken"]) == {"DRONE_A", "SAT_A"} and e < alone


@pytest.mark.parametrize("wind", ["none", "one packet", "60 m/s", "blank"])
def test_no_or_impossible_wind_still_gives_a_forecast(s, wind):
    W = s[3]; W = {"none": W.iloc[:0], "one packet": W.dropna(subset=["wind_u"]).sort_values("available_step").iloc[:1], "60 m/s": W.assign(wind_u=60., wind_v=0.), "blank": W.assign(wind_u=np.nan)}[wind]
    w, _ = wind_history(W, 42, 48); assert np.isfinite(w).all() and np.hypot(*w.T).max() <= 25 and wind_doubt(W, 42) > 0
    e, st = go(s, W=W); assert e < .08 and any("Wind" in x for x in st["warnings"])


def test_no_readings_means_simulation_only(s, alone):
    e, st = go(s, s[2].iloc[:0]); assert abs(e - alone) < 1e-6 and st["warnings"]


def test_far_wrong_start_is_noticed(s, alone):
    e, st = go(s, start=3900 if s[0].engine.burnable[3900 // 64, 3900 % 64] else 3901); assert e < alone and st["warnings"]


def test_repeats_and_impossible_packets_change_nothing(s):
    T = s[2]; a = usable(T, 42); bad = T.head(50).assign(heat=7.0, packet_id="x"), T.head(50).assign(cell=9999), T.head(50).assign(event_step=60, available_step=5), T.head(50).assign(source_id="X")
    b = usable(pd.concat([T, T, T, *bad]), 42); cols = ["source_id", "cell", "event_step", "heat"]
    assert a[cols].reset_index(drop=True).equals(b[cols].reset_index(drop=True)) and not flat_sensors(a, 42)
