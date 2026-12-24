"""Hard field messages. adaption/attack_messages_ai_written.csv was written by an AI assistant, with the expected answers written before the first run.
In that file '-' means the message must go to a person, '?' means that is also fine, and '/' separates accepted answers. Rows marked known_miss are still read wrongly and are only checked for safety.
The rules were fixed until these passed, so passing here is a safety net and not a measure of how well new messages are read. Never train on that file."""
import csv
import numpy as np
import pytest
from fireline.message_model import read
from fireline.preprocess import ROOT

ROWS = list(csv.DictReader(open(ROOT / "adaption/attack_messages_ai_written.csv", encoding="utf8")))
HARMLESS = ["no one is hurt", "the road is clear", "nothing is left", "no signal", "the power is out", "they said no fire", "everything is gone", "no fire at the school", "over", "paani nahi hai", "thanni illa", "it is out of control", "we are out", "पानी नहीं है", "कोई नहीं है", "யாரும் இல்லை", "gaadi nahi hai", "who is there?", "what if nobody comes?"]
LIVE = ["fire at C2015", "there is a fire at C2015", "C2015 is burning", "C2015 mein aag lagi hai", "C2015 la thee eriyudhu", "C2015 में आग लगी है", "C2015 இல் தீ எரிகிறது"]


@pytest.mark.parametrize("n", sorted({r["round"] for r in ROWS}))
def test_attack_round(n):
    wrong = []
    for x in (r for r in ROWS if r["round"] == n and not r["known_miss"]):
        r, c = read(x["message"]), x["cell"]
        ok = r is None if c == "-" else c.endswith("?") if r is None else r["cell"] == c.strip("?") and r["observation"] in x["observation"].split("/") and str(r["minutes_ago"]) in x["minutes_ago"].split("/")
        if not ok: wrong.append((x["message"], r))
    assert not wrong


def test_known_misses_never_hide_a_live_fire():
    for x in (r for r in ROWS if r["known_miss"] and "flames" in r["observation"]):
        r = read(x["message"]); assert r is None or r["observation"] in ("flames", "smoke")


def test_a_harmless_no_never_hides_a_live_fire():
    for a in HARMLESS:
        for f in LIVE:
            for m in (f"{a}. {f}", f"{f}. {a}", f"{a}, {f}", f"{f}, {a}", f"{a} but {f}", f"{a} {f}"):
                r = read(m); assert r and r["observation"] == "flames", (m, r)


@pytest.mark.parametrize("text", ["fire 1.2.3 km north of U5", "fire . km north of U5", "", "\x00", "no " * 130, "fire " * 80, "C2015 " * 60, "9" * 400, None, "fire 1..5 km north of U5"])
def test_broken_messages_go_to_a_person_and_never_crash(text):
    assert read(text) is None


class Odd:
    """A stand-in for a retrained model that has learnt a class the program does not know."""
    def __init__(self, names, top): self.classes_, self.top = np.array(names), top
    def predict_proba(self, x): p = np.full(len(self.classes_), .02); p[self.top] = .9; return [p]


def test_an_unknown_model_class_cannot_hide_a_fire():
    m = {"observation": Odd(["burnt", "clear", "flames", "not a report", "smoke"], 3), "confidence": Odd(["high", "low", "medium", "other"], 3)}
    r = read("no animals hurt, fire at C2015", m); assert (r["observation"], r["confidence"]) == ("flames", "medium") and r["model_certainty"] <= .5
    assert read("smoke at C2015", m)["observation"] == "smoke" and read("the sky is red over C2015", m) is None
