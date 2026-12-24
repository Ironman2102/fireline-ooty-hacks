"""Reads messy field messages offline.  Run: python -m fireline.message_model FILE.csv [FILE.csv ...]
Place, time and any clear statement of what was seen come from the rules in reports_text. A small text model, trained on messages
worded by Adaption whose facts we wrote first, fills in what the rules do not know. It can raise a fire or smoke but never rule one out.
Compares three versions on tests the models did not train on."""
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
from .reports_text import FIELDS, OUT, SURE, W_FIRE, W_SMOKE, make, minutes, parse, place, sense, sure, tidy, to_adaption, verify

FILE = ROOT / "models/messages.joblib"
SEEN = "|".join((W_FIRE, W_SMOKE, r"\b(?:sky|hill|horizon|slope|forest|mountain|ridge)\b.{0,20}\b(?:orange|red|lit)\b"))
_model = None


def clean(m):
    """Leave out place and time, so the model learns wording and not cell numbers."""
    return re.sub(r"\bc ?\d{4}\b|\bu[1-6]\b|[\d.]+", " ", str(m).lower())


def fit(d):
    out = {}
    for f in ("observation", "confidence"):
        out[f] = make_pipeline(TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), LogisticRegression(alpha=.05, max_iter=2000, class_weight="balanced")).fit(d.message, d[f])
    return out


def read(m, model=None):
    """None means a person must handle it. The rules decide place and time, and overrule the model when they are certain what was seen."""
    global _model
    if model is None:
        if _model is None and FILE.exists():
            _model = joblib.load(FILE)
        model = _model
    t = tidy(m); cell, rest = place(t)
    if cell is None:                                                       # no place, a broken one, or two
        return None
    rule = sense(rest)
    if rule in ("none", "ask") or (rule is None and not re.search(SEEN, rest)):
        return None                                                        # no sighting, or the words contradict each other
    out = {"cell": f"C{cell:04d}", "minutes_ago": minutes(rest)}
    if model is None:
        return parse(m)
    p = {f: dict(zip(map(str, model[f].classes_), model[f].predict_proba([str(m)])[0])) for f in model}
    best = {f: max(q, key=q.get) for f, q in p.items()}; certain = min(max(q.values()) for q in p.values())
    if rule is None:                                                       # the rules do not know: the model may raise a fire or smoke, never rule one out
        if best["observation"] not in ("flames", "smoke"): return None
        rule = best["observation"]
    if rule != best["observation"]: certain = min(certain, .5)
    conf = sure(t) or (best["confidence"] if best["confidence"] in SURE else "medium")
    return out | {"observation": rule, "confidence": conf, "model_certainty": round(float(certain), 2)}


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
         "trained_on": len(train), "note": "The reading rules were rewritten and corrected after looking at these same messages, and the sure/not sure words are the ones used to accept them. "
         "So these scores show that nothing broke. They do not show how well new messages are read, and no longer compare the three versions fairly.", "scores": {t: {n: score(x, f) for n, f in versions.items()} for t, x in tests.items()}}
    joblib.dump(fit(good), FILE); (REPORTS / "field_reports.json").write_text(json.dumps(r, indent=2)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    from fireline.message_model import main as run        # saved models must name this module, not __main__
    run()
