"""Reads messy field messages offline.  Run: python -m fireline.message_model FILE.csv [FILE.csv ...]
Place and time come from rules. What was seen and how sure the person is come from a small text model trained on
messages worded by Adaption, whose facts we wrote first. Compares three versions on tests none of them trained on."""
import json
import re
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from .preprocess import REPORTS, ROOT
from .reports_text import FIELDS, OUT, W_ASH, W_FIRE, W_NONE, W_SMOKE, make, parse, says_fire, tidy, to_adaption, verify

FILE = ROOT / "models/messages.joblib"
SEEN = "|".join((W_FIRE, W_ASH, W_SMOKE, W_NONE, r"spark|quiet|ember|glow|blaze|\blit\b|\bhot\b|orange|\bout\b|आग|धुआ|தீ|புகை"))
_model = None


def clean(m):
    """Leave out place and time, so the model learns wording and not cell numbers."""
    return re.sub(r"\bc ?\d{4}\b|\bu[1-6]\b|[\d.]+", " ", str(m).lower())


def place_time(m):
    r = parse(tidy(m) + " smoke") or {}                                    # any sighting word lets the rules return place and time
    return {"cell": r.get("cell"), "minutes_ago": r.get("minutes_ago")}


def fit(d):
    out = {}
    for f in ("observation", "confidence"):
        out[f] = make_pipeline(TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), LogisticRegression(alpha=.05, max_iter=2000, class_weight="balanced")).fit(d.message, d[f])
    return out


def read(m, model=None):
    global _model
    if model is None:
        if _model is None and FILE.exists():
            _model = joblib.load(FILE)
        model = _model
    r = place_time(m)
    if r["cell"] is None or not re.search(SEEN, str(m).lower()):           # no place, two places, or nothing about a fire
        return None
    if model is None:
        return parse(m)
    p = {f: model[f].predict_proba([str(m)])[0] for f in model}
    out = r | {f: str(model[f].classes_[p[f].argmax()]) for f in model} | {"model_certainty": round(float(min(q.max() for q in p.values())), 2)}
    if says_fire(tidy(m)) and out["observation"] != "flames":              # never let a "no" hide a fire
        out.update(observation="flames", model_certainty=min(out["model_certainty"], .5))
    return out


def score(d, reader):
    p = [reader(m) or {} for m in d.message]; ok = {f: np.array([str(q.get(f)) == str(t) for q, t in zip(p, d[f])]) for f in FIELDS}
    return {"messages": len(d)} | {f: round(float(v.mean()), 3) for f, v in ok.items()} | {"all_correct": round(float(np.all(list(ok.values()), 0).mean()), 3)}


def main():
    d = []
    for f in sys.argv[1:]:
        up = pd.read_csv(OUT / f"{f}_upload.csv"); ad = pd.read_csv(OUT / f"{f}_adapted.csv")
        d.append(up.merge(ad[["row_id", "enhanced_completion"]].rename(columns={"enhanced_completion": "new"}), on="row_id"))
    v = verify(pd.concat(d)); good = v[v.rejected_because == ""].assign(message=lambda x: x.new)
    v.assign(accepted=v.rejected_because == "")[["row_id", "voice", *FIELDS, "where", "new", "accepted", "rejected_because"]].to_csv(OUT / "checked_messages.csv", index=False)
    hold = good.sample(frac=.2, random_state=0); train = good.drop(hold.index) if good.index.is_unique else good[~good.row_id.isin(hold.row_id)]
    ours = to_adaption(make(2000, 1)).rename(columns={"completion": "message"}); ours = ours[~ours.row_id.isin(hold.row_id)]
    versions = {"rules only": parse, "model, our own wording": (lambda q: lambda m: read(m, q))(fit(ours)), "model, Adaption wording": (lambda q: lambda m: read(m, q))(fit(train))}
    tests = {"Adaption messages kept back": hold, "written outside Adaption": pd.read_csv(OUT / "outside_test.csv")}
    h = pd.read_csv(OUT / "handwritten_test.csv")
    if len(h): tests["written by the team"] = h
    r = {"rows_checked": len(v), "rows_rejected": int((v.rejected_because != "").sum()), "reject_reasons": v[v.rejected_because != ""].rejected_because.value_counts().to_dict(),
         "trained_on": len(train), "scores": {t: {n: score(x, f) for n, f in versions.items()} for t, x in tests.items()}}
    joblib.dump(fit(good), FILE); (REPORTS / "field_reports.json").write_text(json.dumps(r, indent=2)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    from fireline.message_model import main as run        # saved models must name this module, not __main__
    run()
