"""What the film says.  Numbers come from the result files.  Run: python demo/film/script.py  (writes lines.json)"""
import json
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from numbers_ import numbers

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(n):
    n = int(n)
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000: return ONES[n // 100] + " hundred" + (" and " + words(n % 100) if n % 100 else "")
    return words(n // 1000) + " thousand" + ((" " if n % 1000 >= 100 else " and ") + words(n % 1000) if n % 1000 else "")


n = numbers(); v = lambda k: float(str(n[k]).replace(",", "")); near = lambda x, s: int(round(x / s) * s)
simple, ours, none = v("late_60min.threat_rule.ha"), v("late_60min.optimised.ha"), v("late_60min.no_action.ha"); share = 100 * n["all.optimised.bad"] / n["all.optimised.orders"]
assert none > 3000 and .5 < share < 1.5 and simple > 4 * ours, (none, share, simple, ours)          # the film says these things, so stop if they are not true
L = [["spark", "It starts with one spark. Twelve hours later, more than three thousand hectares are gone."],
     ["blind", "You have six crews. And you cannot trust what you see. Readings arrive late. Some never arrive. Some sensors are simply wrong."],
     ["title", "This is Fireline."],
     ["possible", "First, it finds the hidden fire. It imagines two thousand possible fires, and keeps the ones that fit the readings that have really arrived."],
     ["truth", "Orange is Fireline's answer. The white line is the real fire."],
     ["trial", "Every sensor goes on trial, judged by the other three. This drone reads too hot. The ground sensors read too cold. Fireline corrects them, and tells you which."],
     ["routes", "Then, it plans. Every order is tested on imagined futures, with the wind turned four ways. If fire could catch the crew, on the road or at work, the order is refused, and Fireline looks for a way round."],
     ["run", "A person approves, and the crews move in. They put out the edge, cut lines ahead of it, and the fire runs out of ground."],
     ["bars", f"On the same fires, with crews an hour late, a simple rule lost about {words(near(simple, 50))} hectares. Fireline lost about {words(near(ours, 10))}. And fire met a crew in about one of every hundred orders."],
     ["message", "People can report too, even in mixed Hindi or Tamil. Adaption wrote two thousand practice messages, and a small offline model learned to read them."],
     ["break", "We also invented a hundred and eight fires to break it. When six crews cannot win, Fireline says so. And it shows what would: more crews, or an earlier start."],
     ["end", "Fireline. Find the hidden fire. Keep the crews out of it."]]
keep = {k: n[k] for k in n if k.startswith(("late_60min", "all.", "hard", "msg"))}
(HERE / "lines.json").write_text(json.dumps({"lines": L, "numbers": keep}, indent=1)); print(sum(len(x[1].split()) for x in L), "words", simple, ours, round(share, 2))
