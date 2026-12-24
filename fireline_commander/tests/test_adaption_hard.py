"""The checker must accept a faithful message and reject every kind of changed fact. No internet needed."""
import unittest
import joblib
import pandas as pd
from fireline.preprocess import ROOT
from fireline.adaption_hard import EXTRA, MODEL, read, settle, ASIDES, STATES, TIMES, check, prompts, sheets, times_in


def row(state, msg, where="at C0123", when="just now", ago=0, sure="medium", aside="", lang="en", words=""):
    s = next(x for x in STATES if x[0] == state)
    return dict(row_id=msg, state=state, kind=s[2], observation=s[3], cell="C0123", minutes_ago=ago, confidence=sure, where=where, when=when, time_words=words, aside=aside, voice="", lang=lang, size="short", held=False, fact=s[4], new=msg)


def why(*a, **k):
    return check(pd.DataFrame([row(*a, **k)]).astype({"minutes_ago": "Int64"})).rejected_because[0]


class Hard(unittest.TestCase):
    def test_faithful_messages_pass(self):
        self.assertEqual(why("live_trees", "Trees burning at C0123, flames high. Nobody got injured", aside="nobody is injured"), "")
        self.assertEqual(why("still_again", "Fire near C0123 was put out but it started again 30 min ago", when="half an hour ago", ago=30), "")
        self.assertEqual(why("no_looked", "We searched C0123, no fire found"), "")
        self.assertEqual(why("nr_drill", "Practice drill going on at C0123 today"), "")

    def test_changed_facts_are_rejected(self):
        self.assertEqual(why("live_trees", "Trees burning at C0124"), "place changed")
        self.assertEqual(why("live_trees", "No fire at C0123, the trees are fine"), "sighting changed")
        self.assertEqual(why("no_looked", "Fire at C0123, it is still burning, no help"), "sighting changed")
        self.assertEqual(why("live_trees", "Trees burning at C0123 20 min ago"), "time changed")
        self.assertEqual(why("live_trees", "Trees burning at C0123", when="half an hour ago", ago=30), "time changed")
        self.assertEqual(why("live_trees", "Maybe trees burning at C0123, not sure"), "certainty changed")
        self.assertEqual(why("live_trees", "Trees on fire at C0123", aside="nobody is injured"), "side fact missing")
        self.assertEqual(why("live_trees", "Trees on fire at C0123", lang="hi"), "wrong script")

    def test_unclear_time_must_stay_unclear(self):
        t = next(x for x in TIMES if x[0] == "yesterday")
        self.assertEqual(why("live_trees", "Trees were burning at C0123 yesterday", when="yesterday", ago=None, words=t[3]), "")
        self.assertEqual(why("live_trees", "Trees burning at C0123", when="yesterday", ago=None, words=t[3]), "time changed")

    def test_spoken_times(self):
        for m, v in {"half an hour ago": 30, "one and a half hours ago": 90, "aadha ghanta pehle": 30, "ஒரு மணி நேரம் முன்": 60, "बीस मिनट पहले": 20}.items(): self.assertEqual(times_in(m), {v}, m)

    def test_held_back_sheets_share_nothing_with_training_sheets(self):
        a, b = sheets(400, 1), sheets(400, 2, held=True)
        self.assertFalse(set(a.state) & set(b.state)); self.assertFalse((set(a.aside) & set(b.aside)) - {""})
        self.assertTrue({x for x, h in ASIDES if h} >= set(b.aside) - {""}); self.assertEqual(len(prompts(a)), 400)

    def test_a_live_fire_is_never_argued_away(self):
        """Whatever the trained parts think, they may refuse or raise an alarm, but never turn the rules' flames into clear or burnt."""
        r = dict(cell="C0123", minutes_ago=0, observation="flames", confidence="medium", model_certainty=.9)
        o = dict(seen={"clear": .99, "flames": .01}, sure={"medium": 1.0}, no_report=0.0, unclear=0.0)
        out = settle("fire at C0123", dict(r), o); self.assertEqual(out["observation"], "flames"); self.assertLessEqual(out["model_certainty"], .5)
        o = dict(seen={"flames": .95, "clear": .05}, sure={"medium": 1.0}, no_report=0.0, unclear=0.0)
        self.assertEqual(settle("x C0123", r | dict(observation="clear"), o)["observation"], "flames")

    @unittest.skipUnless((ROOT / MODEL).exists(), "the trained file is not here")
    def test_saved_files_load_and_have_the_expected_parts(self):
        a, b = joblib.load(ROOT / MODEL), joblib.load(ROOT / EXTRA)
        self.assertEqual(set(a), {"observation", "confidence"}); self.assertEqual(set(b), {"report", "time"}); self.assertEqual(set(a["observation"].classes_), {"flames", "smoke", "burnt", "clear"})
        self.assertEqual(read("Trees burning at C0123, big flames, nobody is hurt")["observation"], "flames"); self.assertIsNone(read("good morning"))


if __name__ == "__main__":
    unittest.main()
