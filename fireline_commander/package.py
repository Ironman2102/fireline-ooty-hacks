"""Builds the submission zip.  Run: python package.py
Takes only the folders and file types listed here, so personal files are never included. Stops if it finds a key, an e-mail address or a
home path in any of them (the secret itself is never printed), or if a file that a judge needs is missing."""
import gzip
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent; TOP = ROOT.parent; OUT = TOP / "submission" / "Team245_Fireline.zip"
FOLDERS = ("adaption", "data", "demo", "fireline", "models", "outputs", "reports", "tests", "web")
ALONE = ("README.md", "package.py", "requirements.txt", "run_all.bat", "run_fireline.bat")
TYPES = {".py", ".md", ".json", ".jsonl", ".csv", ".js", ".mjs", ".html", ".css", ".txt", ".parquet", ".joblib", ".pt", ".pdf", ".pptx", ".mp4", ".jpg", ".png", ".svg", ".webp", ".ico", ".woff2"}
PICTURES = (".mp4", ".jpg", ".png", ".webp", ".ico", ".woff2")
DATASETS = ("README.md", "17_nilgiris_weather/weather_daily.csv", *(f"02_nasa_firms/modis_{y}_India.csv" for y in range(2021, 2025)), "04_uci_algeria/Algerian_forest_fires_dataset_UPDATE.csv", "18_blackout_synthetic/*")   # what risk.py reads, and our invented fires
NEEDED = [*ALONE, "outputs/blind_predictions.csv", "adaption/DATA_CARD.md", "demo/slides.pdf", "fireline/server.py", "data/raw/calibration_truth.csv", "data/raw/core_reference/resources.csv", "reports/ignition_model.json", "reports/standby.json", "models/dispatch_rule.json",
          *(f"data/clean/{x}.parquet" for x in ("terrain", "thermal_packets", "transitions", "weather_normal", "weather_packets")), *(f"models/{x}" for x in ("corrector.pt", "pretrained.pt", "messages.joblib", "fire_weather.joblib", "ignition.joblib")),
          *(f"web/data/{x}.json" for x in ("static", "CAL01", "BLIND01", "BLIND02")), *(f"web/{x}" for x in ("index.html", "app.js", "home.js", "scene.js", "style.css", "film.mp4", "film.jpg"))]
KEY = re.compile(rb"pt_live_[0-9a-f]{8}|\bsk-[\w-]{20}|\bgh[pousr]_\w{30}|github_pat_\w{20}|\bAIza[\w-]{30}|\bAKIA[0-9A-Z]{16}|\bhf_[A-Za-z]\w{29}|-----BEGIN [A-Z ]*PRIVATE KEY"
                 rb"|(?i:(?:api_?key|secret|token|password)[\"']?\s*[:=]\s*(?:[\"'][^\"'\s]{12,}[\"']|[\w-]{24,})|\bbearer\s+[\w.-]{24,})")
HOME = re.compile(rb"(?i)[\\/]{1,4}(?:users|home)[\\/]{1,4}(?!public\b)[a-z0-9_%\x80-\xff]")
MAIL = re.compile(rb"(?i)(?<![a-z0-9._%+-])[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}")
START = "Fireline, Team 245, Ooty Hacks 2026\n\n1. Extract the whole zip first.\n2. Open the folder fireline_commander.\n3. Double-click run_fireline.bat. If Python or a package is missing, it says what to do.\n\nThe film is fireline_commander/web/film.mp4. Everything else is explained in fireline_commander/README.md.\n"


def private(p):
    """What kind of private text a file holds, if any. Text saved as UTF-16 has a zero after each letter, so zeros are ignored."""
    b = p.read_bytes()
    if b[:2] == b"\x1f\x8b":
        try: b = gzip.decompress(b)
        except (OSError, EOFError): return ["damaged packed data"]
    b = (b if p.suffix in PICTURES else b.replace(b"\0", b"")) + b"\n" + p.name.encode()
    binary = p.suffix in (*PICTURES, ".pdf", ".pptx", ".parquet", ".pt")            # packed bytes look like short addresses by chance
    return [n for n, r in (("a key", KEY), ("a home path", HOME), ("an e-mail address", MAIL)) if (len(max(r.findall(b), key=len, default=b"")) > 14 if binary and r is MAIL else r.search(b))]


def main():
    files, left = [ROOT / f for f in ALONE], []
    for d in FOLDERS:
        for p in sorted((ROOT / d).rglob("*")):
            parts = p.relative_to(ROOT).parts
            if p.is_dir() or "__pycache__" in parts: continue
            ok = p.suffix.lower() in TYPES and not any(x.startswith(".") for x in parts) and not p.name.lower().startswith("pitch") and not p.is_symlink()
            (files if ok else left).append(p)
    found = {d: sorted(p for p in (TOP / "datasets").glob(d) if p.is_file()) for d in DATASETS}
    missing = [f for f in NEEDED if not (ROOT / f).is_file() or not (ROOT / f).stat().st_size] + ["datasets/" + d for d, x in found.items() if not x]
    old = f"\nNo new zip was made. The {OUT.name} in the submission folder is an OLD one." if OUT.exists() else "\nNo zip was made."
    if missing:
        raise SystemExit("Stopped. Missing or empty, but needed by a judge:\n" + "\n".join(missing) + old)
    files += [p for x in found.values() for p in x]
    bad = [f"{p.relative_to(TOP).as_posix()}: {' and '.join(w)}" for p in files if (w := private(p))]
    if bad:
        raise SystemExit("Stopped. Private text (not shown here) or a damaged file:\n" + "\n".join(ascii(b) for b in bad) + old)
    OUT.parent.mkdir(exist_ok=True); new = OUT.with_suffix(".new")                              # a half-written zip never replaces a good one
    with zipfile.ZipFile(new, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Team245_Fireline/START_HERE.txt", START)
        for p in files:
            z.write(p, "Team245_Fireline/" + (p.relative_to(TOP) if TOP / "datasets" in p.parents else Path("fireline_commander") / p.relative_to(ROOT)).as_posix())
    try:
        new.replace(OUT)
    except OSError as e:
        raise SystemExit(f"Stopped. {OUT.name} could not be replaced ({e.strerror}). Close the program that has it open. The new zip is ready as {new.name} in the same folder.")
    if left:
        print("Left out:", *(ascii(p.relative_to(ROOT).as_posix()) for p in left))
    print(OUT.name, len(files), "files", round(OUT.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
