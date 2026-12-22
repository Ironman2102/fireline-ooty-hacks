import json
import urllib.error
import numpy as np
import pytest
from fireline.ops import Operations, core_wind
from fireline.reports_text import make, parse, to_adaption, verify

W = core_wind(12, 72)


@pytest.fixture(scope="module")
def engine():
    return Operations().e


def test_surprises_only_ever_make_a_fire_bigger_on_average(engine):
    o = Operations(engine, success=.7); w = list(range(700, 716))
    calm = o.run("trained_rule", w, [2015], W, steps=36).burned_ha.mean()
    assert o.run("trained_rule", w, [2015], W, steps=36, embers=.02).burned_ha.mean() > calm


def test_no_surprises_means_same_answer(engine):
    o = Operations(engine, success=.7)
    a, b = (o.run("trained_rule", [700, 701], [2015], W, steps=30, embers=0.0, flare=0.0) for _ in range(2))
    assert a.equals(b)


def test_more_crews_help(engine):
    run = lambda m: Operations(engine, success=.7).with_crews(m).run("trained_rule", list(range(700, 716)), [2015, 1000], W, dispatch_from=6).burned_ha.mean()
    assert run(3) < run(1)


def test_extra_crews_copy_the_supplied_units(engine):
    o, p = Operations(engine), Operations(engine).with_crews(2)
    assert p.U == 12 and p.speed[6:].equal(o.speed) and p.capacity[6:].equal(o.capacity) and len(set(p.names)) == 12


def test_messages_are_read_correctly():
    assert parse("lots of smoke 1.2 km north of U5 base, 10 mins ago, not sure") == {"cell": "C0800", "minutes_ago": 10, "observation": "smoke", "confidence": "low"}
    assert parse("hello there") is None and parse("fire at C9999") is None


def test_changed_facts_are_rejected():
    d = to_adaption(make(60, 3)); assert (verify(d.assign(new=d.completion)).rejected_because == "").mean() > .9
    moved = d.assign(new=d.completion.str.replace(r"C\d{4}", "C0001", regex=True).str.replace(r"U[1-6]", "U9", regex=True))
    assert (verify(moved).rejected_because == "place changed").all()


def test_dashboard_reads_a_message_and_rejects_nonsense():
    """Goes through the server's own function, so a model that cannot be loaded there fails here."""
    from fireline.server import report
    r = report({"message": "grid C3318 pe 15 mins ago fire burning dikha, par not sure at all"})["record"]
    assert (r["cell"], r["minutes_ago"], r["observation"], r["confidence"]) == ("C3318", 15, "flames", "low")
    assert report({"message": "good morning"})["record"] is None


def test_invented_fire_has_known_truth_and_keeps_packet_timing():
    from fireline.belief import SensorModel
    from fireline.blackout import Blackout
    from fireline.stress import invent
    b = Blackout(); T, W, start, A, L, faults = invent(b, 3, SensorModel()); c = b.thermal[b.thermal.scenario_id == "CAL01"]
    assert A.ravel()[start] == 0 and len(faults) == 2
    assert np.array_equal(T.available_step, c.available_step) and np.array_equal(T.heat.isna(), c.heat.isna())


def test_standby_points_are_only_used_when_asked():
    from fireline.server import simulate
    q = dict(cells=[2015], strategy="trained_rule", wind_ms=6, wind_from=90, turn=0, success=1, world=3, delay=0)
    a, b = simulate(q), simulate(q | {"standby": True}); home = [[0, 0], [0, 63], [63, 0], [63, 63], [0, 32], [32, 0]]
    assert [u[:2] for u in a["units"][0]] == home and [u[:2] for u in b["units"][0]] != home
