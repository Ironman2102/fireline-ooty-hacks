"""Send fact sheets to Adaption.  Needs internet and ADAPTION_API_KEY (read from the environment, never printed or stored).
Run: python -m fireline.adaption_hard_run NAME FILE.csv [--set KEY ...] [--go]     without --go it only asks for the price
Every estimate and every run is written to adaption/credit_log.csv. Hard stops: 60 credits a run, 300 in total."""
import datetime
import json
import re
import sys
import time
import pandas as pd
from adaption import Adaption, RateLimitError
from .reports_text import OUT

LOG, PER_RUN, TOTAL = OUT / "credit_log.csv", 60, 300
BLUE1 = ("The completion is only the text message itself, as a real person would type it in the given voice, language and size. State every given fact and change none: "
         "copy the place exactly, keep the time as given, and never turn a fire into no fire or the other way round. No advice, no labels, no quotes, no explanation.")
BLUE2 = BLUE1 + (" Copy cell codes such as C0123 in English letters and digits. Use only 0-9 for numbers of minutes. If a time is vague or is a day or clock time, keep it vague or as the clock time; never work out minutes. "
                 "Describe the situation in the person's own words, not the words of the instruction, and vary sentence order and openings a lot. Never name another place, distance, number of minutes or clock time. "
                 "If the instruction says not to mention how sure they are, use no word such as sure, definitely, confirmed, maybe, might, I think, looks like, don't know. If they are not sure, say so plainly in one phrase. "
                 "If they are sure, say so plainly in one phrase. A side fact is about something else and must stay separate from the fire. "
                 "If the message is not a report of a fire, it must be plain to the reader that nothing is burning now.")
BLUE3 = BLUE2.replace("it must be plain to the reader that nothing is burning now.", "write only about that matter; do not add a remark that nothing is burning.")
SETS = {"blue3": dict(brand_controls={"blueprint": BLUE3}), "blue1": dict(brand_controls={"blueprint": BLUE1}), "blue2": dict(brand_controls={"blueprint": BLUE2}),
        "rephrase": dict(recipes={"prompt_rephrase": True}, brand_controls={"length": "concise"}), "reasoning": dict(recipes={"reasoning_traces": True}), "dedup": dict(recipes={"deduplication": True}),
        "pairs": dict(training_type="preference_pairs"), "nodraft": dict(column_mapping={"prompt": "prompt"}), "safety": dict(brand_controls={"safety_categories": ["violence"]}),
        "web": dict(brand_controls={"hallucination_mitigation": True}), "similar": dict(expand={"similar_rows": 50}),
        "to_kn_ml": dict(translate={"languages": ["kn", "ml"], "sample_rate": 1.0}), "to_hi_ta": dict(translate={"languages": ["hi", "ta"], "sample_rate": 1.0}), "to_en": dict(translate={"languages": ["en"], "sample_rate": 1.0}),
        "local": dict(localize={"pairs": [{"country": "IN", "language": "hi"}, {"country": "IN", "language": "ta"}], "sample_rate": 1.0})}


def config(names):
    c = dict(column_mapping={"prompt": "prompt", "completion": "completion"}, brand_controls={}, recipe_specification={"recipes": {"deduplication": False, "prompt_rephrase": False, "reasoning_traces": False}})
    for n in names:
        s = dict(SETS[n]); c["recipe_specification"]["recipes"].update(s.pop("recipes", {})); c["brand_controls"].update(s.pop("brand_controls", {})); c.update(s)
    return c


def log(**k):
    row = pd.DataFrame([dict(time=datetime.datetime.now().isoformat(timespec="seconds")) | k]); old = pd.read_csv(LOG) if LOG.exists() else None
    (row if old is None else pd.concat([old, row])).to_csv(LOG, index=False)


def spent():
    d = pd.read_csv(LOG) if LOG.exists() else None
    return 0.0 if d is None else float(d[d.event == "started"].credits.sum())


def launch(f, name):
    """Adaption allows only a few launch or estimate calls per quarter hour, so wait when told to."""
    for _ in range(6):
        try: return f()
        except RateLimitError as e:
            w = int((re.search(r"after (\d+) sec", str(e)) or [0, 60])[1]) + 5; print(name, "rate limit, waiting", w, "s", flush=True); time.sleep(w)
    raise SystemExit(name + ": still rate limited, stopped")


def main():
    a = sys.argv[1:]; go = "--go" in a; a = [x for x in a if x not in ("--go", "--upload", "--same")]; name, file, sets = a[0], a[1], a[a.index("--set") + 1:] if "--set" in a else ["blue2"]
    c, D = Adaption(max_retries=1), OUT / "hard"; D.mkdir(exist_ok=True); state = D / f"{name}_state.json"; s = json.loads(state.read_text()) if state.exists() else {}; cfg = config(sets)
    save = lambda: state.write_text(json.dumps(s, indent=1))
    if "dataset_id" not in s:
        rows = len(pd.read_csv(file)); s.update(dataset_id=c.datasets.upload_file(str(file), name=f"fireline_hard_{name}").dataset_id, rows=rows, sets=sets); save()
        for _ in range(60):
            st = c.datasets.get_status(s["dataset_id"])
            if st.row_count or st.status == "failed": break
            time.sleep(3)
    if "--upload" in sys.argv: print(name, "uploaded", s["rows"]); return
    if "run_id" not in s:
        old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["event", "rows", "sets", "credits"]); old = old[(old.event == "estimate") & (old.rows >= s["rows"])]
        if "--same" in sys.argv and len(old): s["estimate"] = float(old.credits.max())                      # a run at least this large was already priced; estimates share the limit of 5 launch calls an hour
        else:
            e = launch(lambda: c.datasets.adapt(s["dataset_id"], estimate=True, **cfg), name); s["estimate"] = e.estimated_credits_consumed; log(name=name, event="estimate", rows=s["rows"], credits=s["estimate"], sets="+".join(sets))
        save(); print(name, "estimate", s["estimate"], "credits; spent so far", spent(), flush=True)
        if not go: return
        if s["estimate"] > PER_RUN or spent() + s["estimate"] > TOTAL: raise SystemExit("Over the credit limit. Stopped before spending.")
        r = launch(lambda: c.datasets.adapt(s["dataset_id"], **cfg), name); s["run_id"] = r.run_id; s["started_credits"] = r.estimated_credits_consumed; save(); log(name=name, event="started", rows=s["rows"], credits=r.estimated_credits_consumed, sets="+".join(sets))
    st = c.datasets.wait_for_completion(s["dataset_id"], timeout=5000); print(name, "finished:", st.status, st.row_count, st.error_data, flush=True); log(name=name, event=st.status, rows=st.row_count, credits=0, sets="+".join(sets))
    c.datasets.download(s["dataset_id"], file_format="csv").write_to_file(str(D / f"{name}_adapted.csv"))
    try:
        for _ in range(12):
            ev = c.datasets.get_evaluation(s["dataset_id"])
            if ev.status in ("succeeded", "failed", "skipped"): break
            time.sleep(10)
        (D / f"{name}_evaluation.json").write_text(ev.to_json()); print(name, ev.status, ev.quality.to_json() if ev.quality else "")
    except Exception as e: print("no evaluation:", type(e).__name__)


if __name__ == "__main__":
    main()
