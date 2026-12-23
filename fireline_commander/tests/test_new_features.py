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


@pytest.mark.parametrize("text,want", [("no smoke but big flames at C2015", ("flames", 0)), ("fire is not out at C2015", ("flames", 0)), ("There is NO fire at C2015", ("clear", 0)),
    ("Fire at C2015 1 hour ago", ("flames", 60)), ("Smoke 1.2 km north of U5 base two hours ago", ("smoke", 120)), ("smoke at C2015 half an hour ago", ("smoke", 30)), ("Fire at C2015 at 14:30", ("flames", None)),
    ("My cat is at C2015", None), ("fire at C2015 and C1000", None), ("Fire at C9999", None), ("C2015", None)])
def test_awkward_messages(text, want):
    from fireline.message_model import read
    r = read(text); assert r is None if want is None else (r["observation"], r["minutes_ago"]) == want

def test_dashboard_refuses_numbers_that_are_not_numbers():
    from fireline.server import setup
    q = dict(strategy="threat_rule", cells=[2015], wind_from=90, wind_ms=6, turn=0, delay=0, success=1, world=3)
    for bad in (dict(wind_ms=float("nan")), dict(wind_from=float("inf")), dict(world="abc")):
        with pytest.raises(AssertionError): setup(q | bad)


def test_film_can_be_skipped_and_nothing_outside_web_is_served(tmp_path):
    import threading, urllib.error, urllib.request
    from functools import partial
    from http.server import ThreadingHTTPServer
    from fireline.server import Handler
    (tmp_path / "web").mkdir(); (tmp_path / "web/a.mp4").write_bytes(bytes(range(200))); (tmp_path / "secret.mp4").write_bytes(b"x" * 50)
    s = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(tmp_path / "web"))); threading.Thread(target=s.serve_forever, daemon=True).start()
    get = lambda path, r: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.server_port}{path}", headers={"Range": r}))
    x = get("/a.mp4", "bytes=150-"); assert x.status == 206 and x.read() == bytes(range(150, 200)); assert get("/a.mp4", "bytes=3-5").read() == bytes([3, 4, 5])
    for path, r, code in (("/a.mp4", "bytes=500-", 416), ("/../secret.mp4", "bytes=0-", 404)):
        try: get(path, r); assert False
        except urllib.error.HTTPError as e: assert e.code == code
    s.shutdown()
