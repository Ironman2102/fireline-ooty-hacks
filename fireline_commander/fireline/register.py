"""Marks the feature register with what is really in the product.  Run: python -m fireline.register
built = in the product; simpler = the idea is there in a simpler form; not built = everything else that our data could support."""
import pandas as pd
from .preprocess import REPORTS

BUILT = {
 "fireline/preprocess.py": "US-01 US-07 OS-12 DA-01 DA-02 DA-03 DA-04 DP-122 OS-02 US-130 EU-087 OS-01",
 "fireline/engine.py": "EU-044 OS-43 OS-44 OS-45 EU-067 EU-049 US-128 CA-77 DA-05 OS-52 EU-013 US-155 OS-112 US-172 OS-162 US-163 CA-65 OS-79 US-68 EU-098 OS-06",
 "fireline/ignition.py": "EU-103 OS-157",
 "fireline/risk.py": "EU-143 EU-153 US-85 GAP-07 US-213",
 "fireline/faults.py": "DA-26 DA-27 DA-33 DA-20 EU-114",
 "fireline/belief.py": "EU-023 CA-02 DA-06 DA-09 DA-10 DA-13 DA-23 DA-28 DA-29 DA-42 DA-43 DA-44 DA-51 DA-52 DA-79 DA-80 DA-86 DA-90 OS-116 OS-117 EU-106 EU-129 US-157 DA-25",
 "fireline/blackout.py": "DA-99 US-229",
 "fireline/ops.py": "OS-87 OS-88 OS-100 OS-101 OS-103 EU-097 DP-01 DP-14 DP-18 DP-73 DP-76 DP-77 DP-93 DP-102 DP-104 DP-105 DP-114 DP-127 DP-139 OS-106 OS-152 US-112 US-116 OS-161 EU-095 DP-124 EU-091 US-133 EU-076",
 "fireline/train_rule.py": "DP-103 OS-134",
 "fireline/compare.py": "US-152 US-202 EU-151 DP-134 DP-135 DP-136 DP-138 GAP-15 GAP-12 OS-159",
 "fireline/limits.py and Simulate": "EU-142 EU-157 DP-100",
 "fireline/command.py": "DP-55 DP-58 DP-113 DP-115 DP-116 DP-118 DA-103 DP-112",
 "fireline/reports_text.py": "EU-145 WN-159",
 "web/": "US-215 US-216 US-217 US-218 US-219 EU-161 EU-162 EU-163 EU-164 EU-167 EU-168 OS-142 OS-144 OS-145 OS-146 OS-160 US-223 DP-147 DA-100 OS-143 GAP-29 EU-132 US-207 CA-58",
 "web/ (next best orders)": "WN-51",
 "fireline/server.py": "OS-166 EU-171 US-80",
 "tests/": "GAP-05 US-228 OS-158 EU-177",
}
SIMPLER = {
 "fireline/ops.py": "DP-19 DP-24 DP-34 DP-82 DP-110 DP-133 OS-66 US-144 US-147 CA-46 OS-104 AU-60 AU-63",
 "fireline/belief.py": "DA-07 DA-12 DA-15 DA-30 DA-74 DA-98 EU-107 EU-123",
 "fireline/faults.py": "DA-31 DA-41 DA-34",
 "fireline/command.py": "DP-54 DP-60 DP-67 DP-117 DP-144",
 "fireline/risk.py": "US-192 AU-76 CA-84 CA-71",
 "web/": "DP-108 US-186 DP-146 US-208",
}
# Kept out of BUILT on reflection: these need something the product does not do.
WITHDRAW = {"US-229", "CA-58", "OS-157", "US-80", "OS-160", "DP-139"}


def main():
    f = REPORTS / "feature_register.csv"; d = pd.read_csv(f, dtype=str); d["where_built"] = d.where_built.astype(object)
    known = set(d.id); d.loc[d.status != "not possible", ["status", "where_built"]] = ["not built", None]
    for label, m in (("built", BUILT), ("simpler", SIMPLER)):
        for where, ids in m.items():
            for i in set(ids.split()) - WITHDRAW:
                assert i in known, i
                hit = (d.id == i) & (d.status != "not possible"); d.loc[hit, ["status", "where_built"]] = [label, where]
    d.to_csv(f, index=False); print(d.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
