"""Round trip: Adaption's Translate feature turns accepted Hindi, Tamil, Kannada and Malayalam messages back into English,
and our English checker reads that copy.  Needs internet and ADAPTION_API_KEY.
Run: python -m fireline.adaption_round_trip NAME[,NAME] PER_LANGUAGE [--go]"""
import json
import sys
import time
import pandas as pd
from adaption import Adaption
from .adaption_hard import check, join, round_trip
from .adaption_hard_run import PER_RUN, TOTAL, launch, log, spent
from .reports_text import OUT


def main():
    names, per, go, D = sys.argv[1].split(","), int(sys.argv[2]), "--go" in sys.argv, OUT / "hard"; f, state = D / "round_trip_upload.csv", D / "round_trip_state.json"
    d = check(pd.concat([join(n) for n in names])); d = d[(d.rejected_because == "") & (d.lang != "en")].groupby("lang").sample(per, random_state=0, replace=False) if not f.exists() else None
    if d is not None: pd.DataFrame({"prompt": "Row " + d.row_id, "completion": d.new}).to_csv(f, index=False)
    c = Adaption(max_retries=1); s = json.loads(state.read_text()) if state.exists() else {}; save = lambda: state.write_text(json.dumps(s, indent=1))
    if "source" not in s:
        s["source"] = c.datasets.upload_file(str(f), name="fireline_hard_round_trip", processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"}).dataset_id; save()
        for _ in range(60):
            st = c.datasets.get_status(s["source"])
            if st.status in ("succeeded", "failed"): break
            time.sleep(3)
        print("uploaded", st.status, st.row_count, flush=True)
    if "dataset_id" not in s:
        e = launch(lambda: c.datasets.translate(s["source"], languages=["en"], sample_rate=1, estimate=True), "round_trip"); n = e.estimated_credits_consumed; log(name="round_trip", event="estimate", rows=e.estimated_new_rows, credits=n, sets="translate to en")
        print("estimate", n, "credits for", e.estimated_new_rows, "rows", flush=True)
        if not go: return
        if n > PER_RUN or spent() + n > TOTAL: raise SystemExit("Over the credit limit.")
        r = launch(lambda: c.datasets.translate(s["source"], languages=["en"], sample_rate=1), "round_trip"); s["dataset_id"] = r.dataset_id; save(); log(name="round_trip", event="started", rows=r.estimated_new_rows, credits=r.estimated_credits_consumed, sets="translate to en")
    st = c.datasets.wait_for_completion(s["dataset_id"], timeout=3000); print("finished", st.status, st.row_count, st.error_data); log(name="round_trip", event=st.status, rows=st.row_count, credits=0, sets="translate to en")
    c.datasets.download(s["dataset_id"], file_format="csv").write_to_file(str(D / "round_trip_adapted.csv"))


if __name__ == "__main__":
    main()
