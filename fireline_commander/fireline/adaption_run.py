"""Adaption step: vary the wording of field reports.  Needs internet and ADAPTION_API_KEY.
Run: python -m fireline.adaption_run NAME ROWS [--go]     (without --go it only asks for the price)
The key is read from the environment and is never printed or stored.
"""
import json
import sys
import time
import pandas as pd
from adaption import Adaption
from .reports_text import OUT, make, to_adaption

CFG = dict(
    column_mapping={"prompt": "prompt", "completion": "completion"},
    recipe_specification={"recipes": {"deduplication": False, "prompt_rephrase": False}},
    brand_controls={"length": "minimal", "blueprint":
        "The completion is only the text message itself: one or two short lines, under 35 words, as a real person would type it in a hurry in the "
        "given voice. Vary the wording and order a lot between rows. Copy the place exactly as given (cell code, unit name, distance, compass direction) "
        "and give the time as the same number of minutes in digits. Say what was seen and nothing else that was not given: no advice, no greeting to a "
        "chatbot, no quotes, no labels, no explanation. If the person is not sure, the message says so; if there is no comment on how sure they are, say nothing about it."})


def main():
    name, rows, go = sys.argv[1], int(sys.argv[2]), "--go" in sys.argv
    c, state = Adaption(), OUT / f"{name}_state.json"
    s = json.loads(state.read_text()) if state.exists() else {}
    if "dataset_id" not in s:
        f = OUT / f"{name}_upload.csv"
        d = to_adaption(make(2000, 1)).head(rows)
        d.to_csv(f, index=False)
        s["dataset_id"] = c.datasets.upload_file(str(f)).dataset_id; state.write_text(json.dumps(s))
        for _ in range(60):
            st = c.datasets.get_status(s["dataset_id"])
            if getattr(st, "row_count", None) or st.status == "failed": break
            time.sleep(3)
        print("uploaded:", st.status, "rows", getattr(st, "row_count", None), flush=True)
    if not go:
        e = c.datasets.adapt(s["dataset_id"], estimate=True, **CFG)
        s["estimate"] = e.estimated_credits_consumed; state.write_text(json.dumps(s)); print("estimated credits:", s["estimate"]); return
    if s.get("estimate", 1e9) > 40:
        raise SystemExit("Estimate is missing or above 40 credits. Stopped before spending.")
    r = c.datasets.adapt(s["dataset_id"], **CFG); print("started", r.to_json()[:300], flush=True)
    st = c.datasets.wait_for_completion(s["dataset_id"], timeout=3000); print("finished:", st.status, getattr(st, "error_data", None))
    c.datasets.download(s["dataset_id"], file_format="csv").write_to_file(str(OUT / f"{name}_adapted.csv"))
    try:
        ev = c.datasets.get_evaluation(s["dataset_id"]).to_json(); (OUT / f"{name}_evaluation.json").write_text(ev); print(ev[:700])
    except Exception as e: print("no evaluation:", type(e).__name__)


if __name__ == "__main__":
    main()
