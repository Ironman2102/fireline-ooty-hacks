"""What would it take to win the hardest case?  Run: python -m fireline.limits
Two fires, wind reversal and treatment that works 70% of the time; crews and leaving time are varied.
Uses the trained dispatch rule (fast enough for 64 fires per box), so the full planner may do somewhat better."""
import json
from .compare import reversal
from .ops import Operations, core_wind
from .preprocess import REPORTS

DELAYS, CREWS, WORLDS = (0, 10, 20, 30, 40, 60), (1, 2, 3), 64


def main():
    w, rows = reversal(core_wind(12, 72)), []
    for m in CREWS:
        o = Operations(success=.7).with_crews(m)
        for d in DELAYS:
            r = o.run("trained_rule", list(range(300, 300 + WORLDS)), [2015, 1000], w, dispatch_from=round(d / 10))
            rows.append(dict(crews=6 * m, delay_min=round(d / 10) * 10, stopped=int(r.contained_min.notna().sum()), fires=WORLDS, burned_ha=round(float(r.burned_ha.mean())), median_ha=round(float(r.burned_ha.median()))))
            print(rows[-1], flush=True)
    (REPORTS / "limits.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
