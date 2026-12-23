"""Builds the submission zip.  Run: python package.py
Takes only the folders listed here, so personal files in the parent folder are never included, and stops if it finds a key or a home path."""
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent; TOP = ROOT.parent; OUT = TOP / "submission" / "Team245_Fireline.zip"
SKIP = {"__pycache__", ".pytest_cache", "experiments"}; TEXT = {".py", ".md", ".json", ".csv", ".js", ".html", ".css", ".bat", ".txt", ".jsonl", ".mjs"}
BAD = re.compile(r"pt_live_[0-9a-f]{8}|[A-Za-z0-9._%+-]+@gmail\.com|[\\/]Users[\\/](?!Public)[A-Za-z0-9]+[\\/]")


def main():
    files = [p for p in ROOT.rglob("*") if p.is_file() and p.name != "PITCH.md" and not SKIP & set(p.parts) and not (p.parent.name == "raw" and p.suffix == ".zip")]
    files += [TOP / "datasets/README.md", TOP / "datasets/17_nilgiris_weather/weather_daily.csv", *TOP.glob("datasets/02_nasa_firms/modis_*_India.csv"), *TOP.glob("datasets/04_uci_algeria/*.csv"), *TOP.glob("datasets/18_blackout_synthetic/*")]   # what risk.py reads
    bad = [str(p) for p in files if p.suffix in TEXT and p.stat().st_size < 3e7 and BAD.search(p.read_text(encoding="utf8", errors="ignore"))]
    if bad:
        raise SystemExit("Stopped. A key, address or home path is in:\n" + "\n".join(bad))
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, "Team245_Fireline/" + p.relative_to(TOP).as_posix())
    print(OUT.name, len(files), "files", round(OUT.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
