import numpy as np
import pandas as pd
import pytest
import torch
from fireline.belief import SensorModel
from fireline.blackout import TARGETS, Blackout
from fireline.corrector import PAIRS, Corrector, WEIGHTS, add, five, four, turn, unturn
from fireline.synth import KINDS, SEEN, UNSEEN, make, raw_tables, truth


@pytest.fixture(scope="module")
def made():
    b, s = Blackout(), SensorModel(); f = make(b, 70_001, "everything", s); add(b, f); return b, s, f


def test_correction_cannot_see_packets_that_have_not_arrived(made):
    b, s, f = made; go = lambda: b.average(f["name"], 30, s, runs=1, members=64, judges=64)[0]
    a = go(); T, W = b.thermal, b.weather; b.thermal, b.weather = T.copy(), W.copy()
    b.thermal.loc[b.thermal.available_step > 30, "heat"] = 1.0; b.weather.loc[b.weather.available_step > 30, ["wind_u", "wind_v"]] = 50.0
    c = go(); b.thermal, b.weather = T, W; assert all(np.array_equal(a[k], c[k]) for k in TARGETS)


def test_corrected_chances_make_sense(made):
    b, s, f = made; p, _ = b.average(f["name"], 42, s, runs=2, members=64, judges=64); raw, _ = b.average(f["name"], 42, s, runs=2, members=64, judges=64, correct=False); t = 1e-6
    assert WEIGHTS.exists() and any(np.abs(p[k] - raw[k]).max() > .01 for k in TARGETS)
    assert all((v >= -t).all() and (v <= 1 + t).all() for v in p.values()) and (p["burning_now"] <= p["affected_now"] + t).all()
    assert (p["new_affected_3"] <= p["new_affected_6"] + t).all() and (p["affected_now"] + p["new_affected_6"] <= 1 + t).all()
    assert all((v[~b.engine.burnable.cpu().numpy()] == 0).all() for v in p.values())


def test_turning_a_map_and_back_changes_nothing():
    x = torch.randn(2, 42, 64, 64)
    for k in range(8):
        y = turn(x, k)[0]; flat = [i for i in range(40) if i not in sum(PAIRS, ())]
        assert torch.equal(unturn(y[:, flat], k), x[:, flat])
    e, n = turn(x, 4)[0][:, 5], turn(x, 4)[0][:, 6]; assert torch.equal(e, x[:, 6].transpose(-1, -2)) and torch.equal(n, x[:, 5].transpose(-1, -2))


def test_five_chances_and_four_answers_agree():
    r = np.random.default_rng(0); p = r.dirichlet(np.ones(5), (64, 64)).transpose(2, 0, 1); q = four(five(four(p))); assert all(np.allclose(q[k], four(p)[k], atol=1e-3) for k in TARGETS)


def test_exam_kinds_are_kept_out_of_training():
    assert not set(SEEN) & set(UNSEEN) and set(SEEN) | set(UNSEEN) == set(KINDS)


def test_invented_fire_in_the_organisers_format_survives_our_cleaning(made, tmp_path, monkeypatch):
    from fireline import preprocess as p
    f = made[2]; T, W, Y = raw_tables(f, np.random.default_rng(0)); assert list(T) == list(pd.read_csv(p.RAW / "thermal_packets.csv", nrows=1)) and list(W) == list(pd.read_csv(p.RAW / "weather_packets.csv", nrows=1))
    T.to_csv(tmp_path / "thermal_packets.csv", index=False); W.to_csv(tmp_path / "weather_packets.csv", index=False); monkeypatch.setattr(p, "RAW", tmp_path); log = {}
    t = p.clean_thermal(log).sort_values("packet_id"); w = p.clean_weather("weather_packets.csv", "packet_id", "w", log).sort_values("packet_id")
    assert len(t) == len(f["thermal"]) and np.allclose(t.heat, f["thermal"].heat, atol=1e-4, equal_nan=True)
    assert np.allclose(w.wind_u, f["weather"].wind_u, atol=1e-2, equal_nan=True) and Y.burning_now.sum() == sum(truth(f, q)["burning_now"].sum() for q in (18, 30, 42, 54, 66))
