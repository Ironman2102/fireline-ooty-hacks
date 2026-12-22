import numpy as np, pandas as pd, pytest, torch
from fireline.belief import *
from fireline.engine import shift

@pytest.fixture(scope="module")
def s():
    T = pd.read_parquet(CLEAN / "thermal_packets.parquet"); W = pd.read_parquet(CLEAN / "weather_packets.parquet")
    return FireEngine(), T[T.scenario_id == "CAL01"], W[W.scenario_id == "CAL01"], SensorModel()

def run(s, T, W, q=30, members=64):
    e, _, _, m = s; w, _ = wind_history(W, q, q + 6)
    st = reconstruct(e, evidence(T, q, m), w, q, 2015, members=members)
    return st, forecast(e, st, w, q)

def test_future_packets_cannot_change_answer(s):
    """Corrupt every packet that has not arrived yet: the prediction must be bit-identical."""
    _, T, W, _ = s; T2, W2 = T.copy(), W.copy()
    T2.loc[T2.available_step > 30, "heat"] = 1.0
    W2.loc[W2.available_step > 30, ["wind_u", "wind_v"]] = 50.0
    a, b = run(s, T, W)[1], run(s, T2, W2)[1]
    assert all(np.array_equal(a[k], b[k]) for k in a)

def test_probabilities_coherent(s):
    st, f = run(s, s[1], s[2]); tol = 1e-5
    assert all((v >= -tol).all() and (v <= 1 + tol).all() for v in f.values())
    assert (f["burning_now"] <= f["affected_now"] + tol).all()
    assert (f["new_affected_3"] <= f["new_affected_6"] + tol).all()
    assert (f["affected_now"] + f["new_affected_6"] <= 1 + tol).all()

def test_rock_never_burns(s):
    st, _ = run(s, s[1], s[2]); assert (st["future"][:, ~s[0].burnable] == NEVER).all()

def test_every_fire_is_connected(s):
    """Each ignited cell must have had a burning neighbour one step earlier (no teleporting fire)."""
    a = run(s, s[1], s[2])[0]["future"].cpu().numpy()
    for m in a[:16]:
        for r, c in zip(*np.where((m > 0) & (m < NEVER))):
            n = m[max(r-1, 0):r+2, max(c-1, 0):c+2]
            assert ((n < m[r, c]) & (n + 7 >= m[r, c])).any()

def test_no_wraparound():
    x = torch.zeros(1, 64, 64); x[0, 0, 0] = 1
    assert all(shift(x, dr, dc)[0, 63].sum() == 0 and shift(x, dr, dc)[0, :, 63].sum() == 0 for dr in (-1, 0, 1) for dc in (-1, 0, 1))
