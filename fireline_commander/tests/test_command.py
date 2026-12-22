import pytest, torch
from fireline.command import *
from fireline.blackout import Blackout, SensorModel

@pytest.fixture(scope="module")
def plan():
    b = Blackout(); f, st, w = b.run("CAL01", 18, SensorModel(exclude_cutoff=18), members=512)
    c = Commander(b.engine); return c, c.plan(st, 18, w[18]), st, w

def test_no_unsafe_order_is_issued(plan):
    for o in plan[1]["orders"]:
        if o["cell"] >= 0:
            assert o["safety"]["safe"] and all(v["risk"] < MAX_RISK for v in o["safety"]["checks"].values())

def test_critical_cells_really_flip_the_order(plan):
    for o in plan[1]["orders"]:
        for x in o["critical"]: assert {x["if_burning"], x["if_clear"]} != {o["cell"]} and x["worth_ha"] > 0

def test_plan_is_repeatable(plan):
    c, a, st, w = plan; assert c.plan(st, 18, w[18]) == a

def test_rotation(): assert torch.allclose(rotate(torch.tensor([1., 0.]), 90), torch.tensor([0., 1.]), atol=1e-6)
