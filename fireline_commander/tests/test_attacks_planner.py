"""Attacks on the planner and the fire simulator that once failed, or that guard the crews' physical limits."""
import json
import numpy as np, pytest, torch
from fireline.command import Commander, draw_fires
from fireline.ops import *

FAST = dict(futures=6, horizon=8)
W = lambda n, x=-6., y=0.: np.repeat([[x, y]], n, 0)

@pytest.fixture(scope="module")
def ops(): return Operations()

@pytest.fixture(scope="module")
def commander(ops): return Commander(ops.e)

def belief(cells, M=24, burn=5):
    a = torch.full((M, 64, 64), NEVER, dtype=torch.int16)
    for c in cells: a[:, c // 64, c % 64] = 0
    return dict(arrival=a, burn=torch.full((M, 64, 64), burn, dtype=torch.int16), weight=torch.full((M, 64, 64), 1 / M))

def on(st, e): return {k: v.to(e.device) for k, v in st.items()}

def spoil(kind):
    st = belief([2015]); w = st["weight"]
    if kind == "some NaN": w[3] = float("nan")
    if kind == "all NaN": w[:] = float("nan")
    if kind == "all zero": w[:] = 0
    if kind == "one negative": w[0] = -.1
    return st

@pytest.mark.parametrize("kind", ["some NaN", "all NaN", "all zero", "one negative"])
def test_bad_weights_still_give_a_safe_plan(commander, kind):
    p = commander.plan(on(spoil(kind), commander.e), 2, [-6., 0.], fires=24, horizon=6); json.dumps(p, allow_nan=False)
    assert len(p["orders"]) == 6 and all(o["cell"] < 0 or o["safety"]["safe"] for o in p["orders"])

def test_a_fire_without_weight_is_never_drawn(commander):
    st = belief([2015], M=4); st["weight"][:] = 0; st["weight"][2] = 1; st["burn"][2] = 7
    a, b = draw_fires(on(st, commander.e), 1, 100, torch.Generator(commander.e.device).manual_seed(0)); assert (b == 7).all()

@pytest.mark.parametrize("cells, step", [([], 6), (range(4096), 2), ([2015, 2016], 30)], ids=["nothing burning", "everything burning", "all burnt out"])
def test_nobody_is_sent_when_it_cannot_help(commander, cells, step):
    assert all(o["cell"] == -1 for o in commander.plan(on(belief(cells), commander.e), step, [-6., 0.], fires=24, horizon=6)["orders"])

def test_plan_works_when_treatment_can_fail(ops):
    c = Commander(ops.e, success=.5); c.run("threat_rule", [1], 2015, W(4), steps=4)
    assert len(c.plan(on(belief([2015]), c.e), 9, [-6., 0.], fires=24, horizon=6)["orders"]) == 6

def test_plan_refuses_missing_wind(commander):
    with pytest.raises(ValueError): commander.plan(on(belief([2015]), commander.e), 2, [float("nan"), 0.])

@pytest.mark.parametrize("bad", [dict(start_cell=[4096]), dict(start_cell=[-1]), dict(worlds=[]), dict(strategy="optimised", worlds=[1, 2]), dict(strategy="run"),
                                 dict(wind=np.zeros((0, 2))), dict(wind=np.full((4, 2), np.nan))], ids=str)
def test_requests_without_an_answer_are_refused(ops, bad):
    with pytest.raises(ValueError): ops.run(**dict(strategy="threat_rule", worlds=[1], start_cell=[2015], wind=W(4), steps=4) | bad)

@pytest.mark.parametrize("x", [float("nan"), -.1, 1.1])
def test_success_must_be_a_chance(ops, x):
    with pytest.raises(ValueError): Operations(ops.e, success=x)

@pytest.mark.parametrize("strategy", ["threat_rule", "optimised"])
def test_rock_and_an_empty_start_do_not_burn(ops, strategy):
    rock = int(torch.nonzero(~ops.e.burnable.flatten())[9])
    for start in ([rock], []):
        r = ops.run(strategy, [1], start, W(6), steps=6, **(FAST if strategy == "optimised" else {})).iloc[0]; assert r.burned_ha == 0 and r.deployments == 0

@pytest.mark.filterwarnings("ignore:wind covers")
def test_short_wind_list_keeps_the_last_wind(ops):
    a, b = (ops.run("threat_rule", [1], 2015, w, steps=20).to_json() for w in (W(5), W(20))); assert a == b

def test_safety_check_lasts_as_long_as_the_longest_job(ops):
    """Slowest crew, corner to corner by the widest way round: about 200 minutes."""
    seen, a, real = [], torch.full((1, 64, 64), NEVER, dtype=torch.int16, device=ops.e.device), ops.e.step
    ops.e.step = lambda x, step, *q, **k: seen.append(step + 1) or x
    try: ops.fire_clock(a, a, 0, torch.tensor([-6., 0.], device=ops.e.device), torch.Generator(ops.e.device))
    finally: del ops.e.step
    worst = 0
    for s, c in ((0, 4095), (63, 4032)):
        mid, d = (rc(s) + rc(c)) / 2, rc(c) - rc(s); side = np.array([-d[1], d[0]]) / np.hypot(*d); v = np.round(mid + side * max(DETOURS))
        worst = max(worst, length(rc(s), c, int(v[0] * 64 + v[1])) / float(ops.speed.min()) + float(ops.capacity.max()) + LEAVE_MIN)
    assert ops.e.step == real and max(seen) * 10 >= worst > CLOCK * 10

def test_audit_sees_two_spells_when_a_cell_flares_up(ops):
    s = ops.initial(1, [2015], torch.full((1, 64, 64), 1, dtype=torch.int16, device=ops.e.device)); m = s.arrival == 0; old = s.burn.clone()
    s.burn[m] = 20; A, B = ops.spells(s, [(14, m, old)]); r, c = 2015 // 64, 2015 % 64
    assert A[0, :, r, c].tolist() == [0, 14] and B[0, :, r, c].tolist() == [1, 6]

def test_a_flare_up_is_not_expected_to_die_at_once(ops):
    """A cell older than any fire can be has flared up: the planner must give it a full spell, not one more step."""
    s = ops.initial(1, [2015], torch.full((1, 64, 64), 5, dtype=torch.int16, device=ops.e.device)); s.step = 20; s.burn[:, 2015 // 64, 2015 % 64] = 25; seen, real = [], ops.fire_clock
    ops.fire_clock = lambda a, b, *q, **k: seen.append(b) or real(a, b, *q, **k)
    try: ops.optimise(s, torch.tensor([[-6., 0.]], device=ops.e.device), torch.Generator(ops.e.device).manual_seed(0), **FAST)
    finally: del ops.fire_clock
    assert (seen[0][:, 2015 // 64, 2015 % 64] >= 20 + 4).all()

def test_the_run_remembers_which_cells_flared_up(ops):
    """Young cells too: they are not older than a normal fire, so age alone cannot show it."""
    seen, real = [], ops.optimise
    ops.optimise = lambda s, *q, **k: seen.append((ops._flared & ops.burning(s)).any().item()) or real(s, *q, **k)
    try: ops.run("optimised", [1], [2015], W(16), steps=16, flare=.5, **FAST)
    finally: del ops.optimise
    assert any(seen) and ops._flared is None

def test_crew_inside_a_ring_of_fire_is_not_sent_through_it(ops):
    A, B = np.full((1, 1, 64, 64), NEVER), np.full((1, 64, 64), 5); A[0, 0, 15:26, 15:26] = 0; A[0, 0, 16:25, 16:25] = NEVER
    for cell in (0, 63, 20 * 64 + 40, 45 * 64 + 20, 4095): assert ops.safe_route(0, np.array([20., 20.]), cell, 0., A, B)[0] is None

def test_embers_keep_off_rock_and_fire_line_and_follow_the_wind(ops):
    d = ops.e.device; s = ops.initial(1, [], torch.full((1, 64, 64), 5, dtype=torch.int16, device=d)); s.arrival[0, :, 40][ops.e.burnable[:, 40]] = 0; s.blocked[0, :, 35] = True
    for i in range(20): ops.surprises(s, torch.tensor([[-9., 0.]], device=d), 1.0, 0, [torch.Generator(d).manual_seed(i)])
    new = s.arrival[0] == 1; assert new.any() and not new[~ops.e.burnable].any() and not new[:, 35].any() and not new[:, 38:].any()

@pytest.mark.parametrize("strategy", ["threat_rule", "trained_rule", "optimised"])
def test_eighteen_crews_do_one_job_at_a_time(ops, strategy):
    o, rec = Operations(ops.e).with_crews(3), []; assert len(set(o.names)) == 18
    n = 14 if strategy == "optimised" else 40; o.run(strategy, [3], [2015], W(n), steps=n, record=rec, **(FAST if strategy == "optimised" else {}))
    for u in range(18):
        free, before = 0., None
        for s in rec:
            trips, target = int(s.trips[0, u]), int(s.target[0, u])
            if trips > (before[0] if before else 0):
                assert trips == (before[0] if before else 0) + 1 and s.step * 10 >= free - 1e-3; free = float(s.done[0, u] + o.cooldown[u])
            elif before and target >= 0: assert target == before[1], "redirected on the way"
            before = (trips, target); assert s.treated[0, u] <= trips * o.capacity[u]
