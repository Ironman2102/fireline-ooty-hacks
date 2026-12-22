"""Audit the units from recorded history only, without trusting the simulator's own bookkeeping."""
import numpy as np, pytest, torch
from fireline.ops import *

@pytest.fixture(scope="module")
def ops(): return Operations()

@pytest.mark.parametrize("strategy", ["nearest_fire", "threat_rule", "optimised"])
def test_units_obey_limits(ops, strategy):
    rec, U = [], load_units(); W = core_wind(12, 40)
    ops.run(strategy, [3], 2015, W, steps=40, record=rec, **({"futures": 6, "horizon": 10} if strategy == "optimised" else {}))
    for u in range(6):
        jobs, prev = [], None
        for s in rec:
            tgt = int(s.target[0, u])
            if tgt >= 0 and (prev is None or tgt != prev[0] or int(s.trips[0, u]) != prev[1]):
                jobs.append((s.step * 10, tgt, float(s.done[0, u])))
            prev = (tgt, int(s.trips[0, u]))
        at, free = int(U.cell[u]), 0.0
        for start, tgt, done in jobs:
            d = np.hypot(tgt // 64 - at // 64, tgt % 64 - at % 64) * 100
            assert start >= free - 1e-3, "left before cooldown ended"
            assert done - start >= d / U.speed_m_per_min[u] - 1e-2, "faster than allowed"
            free, at = done + U.cooldown_min[u], tgt
        s = rec[-1]; assert s.treated[0, u] <= s.trips[0, u] * U.capacity_cells[u]

def test_same_luck_same_fire(ops):
    W = core_wind(12, 30)
    a = ops.run("no_action", [0, 1], 2015, W, steps=30).burned_ha.tolist(); b = ops.run("no_action", [1], 2015, W, steps=30).burned_ha.tolist()
    assert a[1] == b[0]

def test_planner_cannot_see_true_wind(ops):
    """Changing FUTURE wind must not change the first orders."""
    W = core_wind(12, 6); W2 = W.copy(); W2[1:] *= -3; logs = [[], []]
    for w, l in zip((W, W2), logs): ops.run("optimised", [5], 2015, w, steps=1, log=l, futures=6, horizon=10)
    assert [x["cell"] for x in logs[0]] == [x["cell"] for x in logs[1]] and len(logs[0]) == 6

def test_line_and_put_out_cells_stay_out(ops):
    rec = []; ops.run("threat_rule", [2], 2015, core_wind(12, 40), steps=40, record=rec)
    for a, b in zip(rec, rec[1:]):
        assert (b.blocked | ~a.blocked).all() and (b.arrival[a.blocked] == NEVER).all()
        dead = (a.arrival <= a.step) & ~ops.burning(a); assert not (ops.burning(b) & dead).any()
