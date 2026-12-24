"""Attacks on the models and on the way we score them.  Light: reads saved files and small functions, no long simulations."""
import base64
import json
import numpy as np
import pandas as pd
import pytest
from fireline import compare, risk, standby
from fireline.preprocess import CLEAN, REPORTS, ROOT, N

COEF = json.loads((REPORTS / "ignition_model.json").read_text())["logistic_equation"]
LAND = pd.read_parquet(CLEAN / "terrain.parquet")
CASES = list(compare.CASES)
load = lambda f: json.loads((REPORTS / f).read_text())
table = lambda c: pd.read_csv(REPORTS / f"compare_{c}.csv")


def days(**change):
    return pd.DataFrame(dict(place=["a"] * 4 + ["b"] * 4, temp_c=[20., 25, 30, 35] * 2, humidity_pct=[50., 40, 30, 20] * 2, wind_ms=[1., 2, 3, 4] * 2)).assign(**change)


# ---- new-fire risk --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("temp", [-5, 0, 23, 35, 50])
def test_damper_air_never_gives_drier_fuel(temp):
    x = risk.equilibrium_moisture(temp, np.arange(101.)); assert (np.diff(x) >= 0).all() and (x >= 0).all() and (x <= 1).all()


@pytest.mark.parametrize("rh", [-3, 0, 5, 50, 100, 101, 130])
def test_hotter_air_never_gives_damper_fuel_and_odd_humidity_is_held(rh):
    t = np.arange(-5, 51.); x, v = risk.equilibrium_moisture(t, rh), risk.vapour_pressure_deficit(t, rh)
    assert np.isfinite(x).all() and (np.diff(x) <= 1e-12).all() and (v >= 0).all() and (np.diff(v) >= 0).all()


def test_missing_weather_stays_missing():
    assert np.isnan(risk.equilibrium_moisture(np.nan, 30)) and np.isnan(risk.equilibrium_moisture(30, np.nan)) and risk.add_anomalies(days(wind_ms=[np.nan, 2, 3, 4] * 2), "place").wind_z.isna().sum() == 2


def test_weather_that_never_changes_is_normal_and_unknown_places_are_refused():
    assert (risk.add_anomalies(days(wind_ms=3.), "place").wind_z == 0).all()
    with pytest.raises(ValueError, match="no reference"): risk.add_anomalies(days(), "place", pd.Series([True] * 4 + [False] * 4))


def test_test_season_cannot_change_what_normal_means():
    ref = pd.Series([True, True, True, False] * 2); a, b = (risk.add_anomalies(days(temp_c=[20., 25, 30, last] * 2), "place", ref) for last in (35, 60)); assert a[ref][risk.X].equals(b[ref][risk.X])


@pytest.mark.parametrize("level", [0, .0021, .3, 1])
def test_ignition_map(level):
    rock = ~LAND.burnable.to_numpy(); m = risk.ignition_map(LAND, level, COEF); c = risk.ignition_map(LAND, level, COEF, as_chance=True)
    assert (m.ravel()[rock] == 0).all() and np.isclose(m.ravel()[~rock].mean(), level) and (c >= 0).all() and (c <= 1).all()


def test_ignition_map_with_nothing_to_burn():
    assert (risk.ignition_map(LAND.assign(burnable=False), 1.0, COEF) == 0).all()


# ---- stand-by points ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def place():
    s = json.loads((ROOT / "web/data/static.json").read_text()); u = standby.load_units()
    return np.frombuffer(base64.b64decode(s["vulnerable"]), np.uint8).reshape(N, N) / 200., u.speed_m_per_min.to_numpy(float), u.cell.tolist(), np.array(s["cover"]) == 3


@pytest.mark.parametrize("seed", range(4))
def test_waiting_points_are_not_rock_or_shared_and_never_worse(place, seed):
    w, v, home, rock = place; pos, before, after = standby.choose(w, v, home, np.random.default_rng(seed), rock=rock)
    assert not rock[pos].any() and len(set(pos)) == len(home) and after <= before


def test_published_waiting_points_are_reproduced(place):
    w, v, home, rock = place; pos, before, after = standby.choose(w, v, home, np.random.default_rng(0), rock=rock); r = load("standby.json")
    assert pos == [x["cell"] for x in r["positions"]] and [round(before, 1), round(after, 1)] == [r["minutes_before"], r["minutes_after"]]


def test_empty_risk_map_is_refused(place):
    with pytest.raises(ValueError, match="empty"): standby.choose(place[0] * 0, *place[1:3], np.random.default_rng(0))


# ---- fair comparison ------------------------------------------------------------------------------------------
def test_wrong_requests_are_explained():
    for args, word in ((("nope", 1), "unknown"), (("prompt", 0), "at least 1")):
        with pytest.raises(SystemExit, match=word): compare.run_case(*args)
    for k in (-1, 5000):
        with pytest.raises(ValueError, match="fire number"): compare.start(k)


@pytest.mark.parametrize("case", CASES)
def test_every_strategy_met_the_same_fires_and_the_readme_agrees(case):
    d = table(case); g = d.groupby("strategy"); assert not d.duplicated(["world", "strategy"]).any() and not d.pivot(index="world", columns="strategy", values="burned_ha").isna().any().any()
    order = ["no_action", "nearest_fire", "threat_rule", "trained_rule", "optimised"]; mean = [f"{x:,.0f}" for x in g.burned_ha.mean()[order]]
    rows = [[c.strip(" *") for c in l.split("|")[2:-1]] for l in (ROOT / "README.md").read_text(encoding="utf8").splitlines() if l.startswith("| ")]
    assert mean + [f"{g.contained_min.count()['optimised']} of {g.size()['optimised']}"] in rows


def test_headline_gain_is_larger_than_luck():
    r = compare.intervals("late_60min").set_index("against"); assert r.high["threat_rule"] < 0 and r.high["trained_rule"] < 0 and r.better["threat_rule"] == 8


def test_practice_fires_never_use_the_luck_of_reported_fires():
    from fireline.train_rule import practice
    r = np.random.default_rng(1); luck = {practice(r, k)["luck"] + i for k in range(360) for i in range(24)}; assert min(luck) >= 5000
    assert max(table(c).world.max() for c in CASES) < 1000


# ---- saved results --------------------------------------------------------------------------------------------
def test_dashboard_uses_the_saved_results():
    s = json.loads((ROOT / "web/data/static.json").read_text())
    for k, f in dict(standby="standby", hard="hard_tests", stress="stress", limits="limits", ignition_model="ignition_model", risk_model="ignition_risk").items(): assert s[k] == load(f + ".json"), k
    for c in CASES: assert np.array_equal(pd.DataFrame(s["compare"][c]).burned_ha, table(c).burned_ha), c


@pytest.mark.parametrize("scenario", ["BLIND01", "BLIND02"])
def test_dashboard_shows_the_submitted_blind_forecasts(scenario):
    b = pd.read_csv(ROOT / "outputs/blind_predictions.csv"); b = b[b.scenario_id == scenario]; d = json.loads((ROOT / f"web/data/{scenario}.json").read_text()); seen = 0
    assert "truth" not in d
    for f in d["frames"]:
        x = b[b.cutoff_step == f["step"]].sort_values("cell_id")
        for k, m in f["maps"].items():
            if len(x): seen += 1; assert np.abs(np.frombuffer(base64.b64decode(m), np.uint8) / 200 - x["p_" + k].to_numpy()).max() <= .00251
    assert seen == 20


def test_blind_file_is_valid():
    b = pd.read_csv(ROOT / "outputs/blind_predictions.csv"); p = b.filter(like="p_"); rock = ~LAND.burnable.to_numpy()[b.cell_id.str[1:].astype(int)]
    assert len(b) == 40960 and not b.duplicated(["scenario_id", "cutoff_step", "cell_id"]).any() and (b.groupby(["scenario_id", "cutoff_step"]).cell_id.nunique() == N * N).all() and set(b.cutoff_step) == {18, 30, 42, 54, 66}
    assert p.notna().all().all() and p.min().min() >= 0 and p.max().max() <= 1 and (b.p_burning_now <= b.p_affected_now).all() and (b.p_new_affected_3 <= b.p_new_affected_6).all() and (p[rock] == 0).all().all()


def test_exam_table_supports_its_summary():
    d, r = pd.read_csv(REPORTS / "hard_tests.csv"), load("hard_tests.json"); f = d.groupby(["fire", "model"]).brier.mean().unstack()
    assert d.fire.min() >= 80000 and (d.groupby("kind").fire.nunique() == 6).all() and round((f.corrected.mean() / f.simulation.mean() - 1) * 100, 1) == r["overall_change_pct"]


def test_whole_fires_are_held_out():
    from sklearn.model_selection import GroupKFold
    d = pd.read_parquet(CLEAN / "transitions.parquet"); assert not d.duplicated().any()
    for a, b in GroupKFold(5).split(d, groups=d.scenario_id): assert not set(d.scenario_id.iloc[a]) & set(d.scenario_id.iloc[b])
