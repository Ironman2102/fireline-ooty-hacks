"""Fills demo/slides.html with the real numbers and prints the earlier, plain slides to slides_plain.pdf (the final slides are Fireline_Team245.pptx and slides.pdf).  Run: python demo/make_slides.py FOLDER_WITH_SCREENSHOTS"""
import re
import subprocess
import sys
from pathlib import Path
from numbers_ import numbers

HERE, S, n = Path(__file__).resolve().parent, Path(sys.argv[1]).resolve(), numbers()
N = {"threat_rule": "Simple threat rule", "nearest_fire": "Nearest fire", "trained_rule": "Trained rule", "optimised": "Our planner"}
C = {"prompt": "As supplied", "wind_reversal": "Wind reverses", "late_60min": "Crews leave 1 hour late", "two_fires": "Two fires", "treatment_70pct": "Treatment works 70% of the time", "new_places": "New random places, 30 min late", "everything_hard": "All hard things together"}
top = max(float(n[f"all.{s}.pct"]) for s in N)
n["safebars"] = "".join(f'<div class="bar{" us" if s == "optimised" else ""}"><span>{t}</span><i style="width:{max(.4, 100 * float(n[f"all.{s}.pct"]) / top)}%"></i><span>{n[f"all.{s}.pct"]}% <span class="dim sm">({n[f"all.{s}.bad"]} of {n[f"all.{s}.orders"]:,})</span></span></div>' for s, t in N.items())
n["rows"] = "".join(f'<tr><td>{t}<td class="r">{n[c + ".threat_rule.ha"]}<td class="r">{n[c + ".trained_rule.ha"]}<td class="r"><b>{n[c + ".optimised.ha"]}</b><td class="r">{n[c + ".optimised.out"]} of {n[c + ".optimised.n"]}</tr>' for c, t in C.items())
n["shots"] = S.as_uri(); h = re.sub(r"\{([a-z0-9_.]+)\}", lambda x: str(n[x[1]]), (HERE / "slides.html").read_text(encoding="utf8").split("</style>")[1]); css = (HERE / "slides.html").read_text(encoding="utf8").split("</style>")[0] + "</style>"
f = S / "slides_filled.html"; f.write_text(css + h, encoding="utf8")
exe = next(p for p in ("C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe") if Path(p).exists())
subprocess.run([exe, "--headless=new", "--disable-gpu", f"--user-data-dir={S / 'pdfprof'}", "--no-pdf-header-footer", f"--print-to-pdf={HERE / 'slides_plain.pdf'}", f.as_uri()], check=True)
print("made", HERE / "slides_plain.pdf")
