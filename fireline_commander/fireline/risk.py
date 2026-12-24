"""Where could a NEW fire start, and how does the weather change the ground?
Run: python -m fireline.risk

1. Fire-weather model: chance of a satellite-detected fire near a Nilgiris weather point on a day,
   from how dry and windy it is compared with what is normal THERE (raw temperature made the
   model learn cool, high places rather than weather).  Trained on earlier seasons, tested on the last season,
   then tested unchanged on Algeria (different country, sensor and label).
2. Ignition map: weather risk spread over cells by how easily each cell's fuel takes fire, using
   the fuel and moisture terms of the organisers' spread model.  The RELATIVE map is what matters:
   the organisers give no ignition records, so the absolute level is not calibrated for this grid.
3. Weather -> fuel moisture: supplied moisture is shifted by the change in equilibrium moisture
   content (Van Wagner and Pickett) between now and the average day.  Published physics, not fitted here.
"""
import glob
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .preprocess import CLEAN, REPORTS, ROOT, N

DATA = ROOT.parent / "datasets"
X = ["dryness_z", "wind_z"]                     # each place compared with its OWN normal weather


def vapour_pressure_deficit(temp_c, rh):
    """Drying power of the air in kPa (Tetens), combining temperature and humidity.  Humidity is held to 0-100%."""
    rh = np.clip(rh, 0, 100)
    return .6108 * np.exp(17.27 * temp_c / (temp_c + 237.3)) * (1 - rh / 100)


def add_anomalies(d, place, reference=None):
    """z-scores within each place.  `reference` rows define 'normal', so a test season cannot leak in.
    A place whose weather never changes in `ref` is at its normal (0).  A place with no reference rows is refused."""
    d = d.assign(dryness=vapour_pressure_deficit(d.temp_c, d.humidity_pct))
    ref = d if reference is None else d[reference]
    unknown = set(d[place].unique()) - set(ref[place].unique())
    if unknown: raise ValueError(f"no reference weather for these places, so 'normal' is unknown: {sorted(map(str, unknown))}")
    for c, z in (("dryness", "dryness_z"), ("wind_ms", "wind_z")):
        g = ref.groupby(place)[c]
        gap, sd = d[c] - d[place].map(g.mean()), d[place].map(g.std())
        d[z] = (gap / sd).where((sd > 1e-9) | gap.isna(), 0.0)
    return d


def equilibrium_moisture(temp_c, rh):
    """Drying equilibrium moisture content as a fraction (Van Wagner and Pickett, via Viney 1991).  Humidity is held to 0-100%."""
    t, h = np.asarray(temp_c, float), np.clip(np.asarray(rh, float), 0, 100)
    return (.942 * h**.679 + .0004994 * np.exp(.1 * h) + .18 * (21.1 - t) * (1 - np.exp(-.115 * h))) / 100


def moisture_now(moisture, temp_c, rh, ref_temp, ref_rh, gain=1.0):
    return np.clip(moisture + gain * (equilibrium_moisture(temp_c, rh) - equilibrium_moisture(ref_temp, ref_rh)), .02, .6)


def ignition_map(terrain, weather_risk, coef, as_chance=False):
    """RELATIVE map whose average over burnable cells is `weather_risk`, so single cells can pass 1.
    as_chance=True turns it into chances between 0 and 1 (exact for small risks)."""
    if not terrain.burnable.any(): return np.zeros((N, N))
    s = coef["fuel_density"] * terrain.fuel_density + coef["moisture"] * terrain.fuel_moisture
    rel = np.exp(s - s[terrain.burnable].mean()) * terrain.burnable
    out = (weather_risk * rel / rel[terrain.burnable].mean()).to_numpy().reshape(N, N)
    return -np.expm1(-out) if as_chance else out


def nilgiris_days():
    """One row per weather point and day; fire = satellite vegetation-fire detection within ~11 km."""
    w = pd.read_csv(DATA / "17_nilgiris_weather/weather_daily.csv")
    w = w.rename(columns={"temperature_2m_max": "temp_c", "relative_humidity_2m_min": "humidity_pct"})
    w["wind_ms"] = w.wind_speed_10m_max / 3.6
    f = pd.concat(pd.read_csv(p) for p in glob.glob(str(DATA / "02_nasa_firms/modis_*_India.csv")))
    f = f[(f.type == 0) & (f.confidence >= 50) & f.latitude.between(w.lat.min() - .2, w.lat.max() + .2)
          & f.longitude.between(w.lon.min() - .2, w.lon.max() + .2)]
    hit = {(la, lo, d) for la, lo in w[["lat", "lon"]].drop_duplicates().itertuples(index=False)
           for d in f.acq_date[np.hypot(f.latitude - la, (f.longitude - lo) * np.cos(np.radians(11.4))) < .1]}
    w["fire"] = [int(k in hit) for k in zip(w.lat, w.lon, w.time)]
    d = pd.to_datetime(w.time); w["season"] = d.dt.year + (d.dt.month == 12)
    w = w.dropna(subset=["temp_c", "humidity_pct", "wind_ms"])
    w["place"] = w.lat.astype(str) + "," + w.lon.astype(str)
    return add_anomalies(w, "place", w.season < w.season.max())


def algeria():
    rows = [l.split(",") for l in (DATA / "04_uci_algeria/Algerian_forest_fires_dataset_UPDATE.csv").read_text().splitlines()]
    rows = [r for r in rows if len(r) >= 14 and r[0].strip().isdigit()]
    d = pd.DataFrame({"temp_c": [float(r[3]) for r in rows], "humidity_pct": [float(r[4]) for r in rows],
                         "wind_ms": [float(r[5]) / 3.6 for r in rows], "fire": [int(r[13].strip() == "fire") for r in rows]})
    d["place"] = np.where(np.arange(len(d)) < 122, "Bejaia", "Sidi Bel-abbes")
    return add_anomalies(d, "place")


def main():
    w = nilgiris_days(); last = w.season.max(); tr, te = w[w.season < last], w[w.season == last]
    m = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[X], tr.fire)
    al = algeria(); rep = {"train_rows": len(tr), "train_fire_days": int(tr.fire.sum()), "test_season": int(last)}
    for n, d in (("nilgiris_last_season", te), ("algeria_unseen_country", al)):
        p = m.predict_proba(d[X])[:, 1]
        rep[n] = dict(rows=len(d), fires=int(d.fire.sum()), roc_auc=roc_auc_score(d.fire, p), average_precision=average_precision_score(d.fire, p),
                      base_rate=float(d.fire.mean()), mean_predicted=float(p.mean()), brier=brier_score_loss(d.fire, p),
                      brier_of_base_rate=brier_score_loss(d.fire, np.full(len(d), tr.fire.mean())))
    rep["effect_per_sd"] = dict(zip(X, m[-1].coef_[0].round(3).tolist()))
    joblib.dump(m, ROOT / "models/fire_weather.joblib")
    (REPORTS / "ignition_risk.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=1))
    print("moisture shift, 35C/15% vs 23C/45%:", round(float(equilibrium_moisture(35, 15) - equilibrium_moisture(23, 45)), 4))


if __name__ == "__main__":
    main()
