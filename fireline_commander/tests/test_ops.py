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
                jobs.append((s.step * 10, tgt, float(s.done[0, u]), s.pos[0, u].cpu().numpy()))
            prev = (tgt, int(s.trips[0, u]))
        at, free = None, 0.0
        for start, tgt, done, pos in jobs:
            home = [U.cell[u] // 64, U.cell[u] % 64] if at is None else [at // 64, at % 64]
            assert np.hypot(*(pos - home)) <= (0 if at is None else REACH + 1), "moved without an order"
            d = np.hypot(tgt // 64 - pos[0], tgt % 64 - pos[1]) * 100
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


def ring(lit_from, lit_for, r0, r1, c0, c1):
    A, B = np.full((1, 1, 64, 64), NEVER), np.full((1, 64, 64), lit_for); A[0, 0, r0:r1, c0:c1] = lit_from; return A, B

def test_danger_needs_fire_at_the_right_place_and_time():
    go = lambda A, B, now=0: bool(in_danger(A, B, np.array([10., 0.]), 10 * 64 + 40, -1, now, 100.0, 6.0)[0, 0])     # 4 km walk along row 10
    assert not go(*ring(NEVER, 5, 0, 1, 0, 1))
    assert go(*ring(0, 5, 8, 13, 18, 22))                          # a burning wall across the route
    assert not go(*ring(0, 5, 8, 13, 18, 22), now=60)              # the same wall, burnt out by then
    assert go(*ring(4, 5, 10, 11, 37, 38))                         # fire reaches the work spot while they work
    assert not go(*ring(9, 5, 10, 11, 37, 38))                     # fire comes long after they left

def test_a_blocked_route_goes_round(ops):
    A, B = ring(0, 6, 7, 14, 18, 22); start, cell = np.array([10., 0.]), 10 * 64 + 40
    via, risk = ops.safe_route(3, start, cell, 0.0, A, B)
    assert via >= 0 and risk.max() == 0 and length(start, cell, via) > length(start, cell)
    assert ops.safe_route(3, start, cell, 0.0, *ring(0, 6, 0, 64, 18, 22))[0] is None         # no way round: refused

def test_main_planner_is_safer_than_without_the_check(ops):
    W, bad = core_wind(12, 40), []
    for safe in (True, False):
        r = [ops.run("optimised", [k], 2015, W, steps=30, dispatch_from=6, audit=True, safe=safe, futures=12, horizon=12) for k in (0, 1)]
        bad.append(sum(int(x.orders_into_fire.iloc[0]) for x in r) / sum(float(x.deployments.iloc[0]) for x in r))
    assert bad[0] < bad[1] and bad[0] < .1
