import numpy as np, pandas as pd, pytest
from fireline import preprocess as P

@pytest.fixture(scope="module")
def d():
    return {n: pd.read_parquet(P.CLEAN / f"{n}.parquet") for n in
            ("terrain", "weather_normal", "weather_packets", "thermal_packets", "transitions")}

def test_terrain_complete(d):
    t = d["terrain"]
    assert (t.cell.to_numpy() == np.arange(4096)).all()
    assert t[["elevation_m", "fuel_density", "fuel_moisture", "slope_deg"]].notna().all().all()
    assert t.elevation_m.between(1400, 2400).all() and t.fuel_density.between(0, 1).all()

def test_burnable_matches_labels(d):
    c = pd.read_csv(P.RAW / "calibration_truth.csv").query("cutoff_step==18")
    assert (d["terrain"].burnable.astype(int).to_numpy() == c.sort_values("cell_id").burnable.to_numpy()).all()

def test_units_agree(d):
    """Same quantity reported in either unit must have the same typical value after conversion."""
    raw = pd.read_csv(P.RAW / "thermal_packets.csv").drop_duplicates().set_index("packet_id").thermal_unit
    h = d["thermal_packets"].set_index("packet_id"); m = h.heat.groupby(raw.reindex(h.index)).median()
    assert abs(m["pct"] - m["fraction"]) < 0.02
    rw = pd.read_csv(P.RAW / "weather_packets.csv").drop_duplicates().set_index("packet_id").speed_unit
    w = d["weather_packets"].set_index("packet_id"); m = w.wind_ms.groupby(rw.reindex(w.index)).median()
    assert abs(m["km/h"] - m["m/s"]) < 0.5

def test_no_future_packets(d):
    for q in (18, 30, 42, 54, 66):
        for n in ("thermal_packets", "weather_packets"):
            assert P.available_by(d[n], q).available_step.max() <= q

def test_faults_kept_as_evidence(d):
    t = d["thermal_packets"]; assert len(t) == 59179 and t.loc[t.status != "ok", "heat"].isna().all()

def test_wind_vector(d):
    w = d["weather_packets"].dropna(subset=["wind_u", "wind_v"])
    assert np.allclose(np.hypot(w.wind_u, w.wind_v), w.wind_ms)
