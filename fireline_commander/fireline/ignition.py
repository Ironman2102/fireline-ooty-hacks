"""Cell-to-cell ignition model learned from the organisers' historical transitions.
Run: python -m fireline.ignition

All scores are out-of-fold with whole fires held out (GroupKFold on scenario_id), so no fire
appears in both training and test data.
"""
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from .preprocess import CLEAN, REPORTS, ROOT

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
MODELS = ROOT / "models"


def candidates():
    base = lambda: (SimpleImputer(strategy="median"), StandardScaler())
    return {
        "logistic": make_pipeline(*base(), LogisticRegression(C=10, max_iter=2000)),
        "logistic_interactions": make_pipeline(*base(), PolynomialFeatures(2, include_bias=False),
                                               LogisticRegression(C=0.1, max_iter=5000)),
        "boosted_trees_monotone": LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=80, subsample=0.8,
            subsample_freq=1, reg_lambda=5, monotone_constraints=[1, -1, 1, 1, -1], random_state=0, verbose=-1),
    }


def scores(y, p):
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p)}


def main():
    d = pd.read_parquet(CLEAN / "transitions.parquet")
    X, y, groups = d[FEATURES], d.ignited_next_step.to_numpy(), d.scenario_id
    cv = GroupKFold(5)
    oof = {k: cross_val_predict(m, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
           for k, m in candidates().items()}
    oof["blend_logistic_trees"] = (oof["logistic"] + oof["boosted_trees_monotone"]) / 2
    result = {"base_rate": scores(y, np.full(len(y), y.mean()))} | {k: scores(y, p) for k, p in oof.items()}

    # Is the gap to plain logistic real?  Bootstrap over whole fires, not rows.
    ll = {k: -(y * np.log(p) + (1 - y) * np.log(1 - p)) for k, p in oof.items()}
    ids = groups.unique(); rng = np.random.default_rng(0)
    for k in ll:
        per_fire = pd.Series(ll[k] - ll["logistic"]).groupby(groups.to_numpy()).mean().loc[ids].to_numpy()
        boot = per_fire[rng.integers(0, len(ids), (4000, len(ids)))].mean(1)
        result[k]["log_loss_vs_logistic_95ci"] = np.percentile(boot, [2.5, 97.5]).tolist()

    p = oof["logistic"]; bins = pd.qcut(p, 10)
    rel = pd.DataFrame({"p": p, "y": y}).groupby(bins, observed=True).mean()
    fitted = {k: m.fit(X, y) for k, m in candidates().items()}
    lr, sc = fitted["logistic"][-1], fitted["logistic"][1]
    coef = lr.coef_[0] / sc.scale_
    report = {"rows": len(d), "fires": len(ids), "ignition_rate": float(y.mean()), "cv_scores": result,
              "logistic_equation": {"intercept": float(lr.intercept_[0] - (coef * sc.mean_).sum()),
                                    **dict(zip(FEATURES, map(float, coef)))},
              "reliability_deciles_logistic": rel.round(3).to_numpy().tolist()}
    MODELS.mkdir(exist_ok=True); joblib.dump(fitted, MODELS / "ignition.joblib")
    (REPORTS / "ignition_model.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(result).T.to_string()); print(json.dumps(report["logistic_equation"], indent=1)); print(rel.round(3).to_string())


if __name__ == "__main__":
    main()
