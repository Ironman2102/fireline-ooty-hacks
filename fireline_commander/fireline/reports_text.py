"""Human sensor: turn messy field messages into packets.  Run: python -m fireline.reports_text

The correct record is created FIRST and the message is written from it, so every label is known.
Adaption is used to vary the wording of messages only; `verify` rejects any returned row whose
label changed.  Messages never feed the BLIND forecasts, because the organisers supplied none.
"""
import json
import re
import numpy as np
import pandas as pd
from .ops import load_units
from .preprocess import REPORTS, ROOT, N

OUT = ROOT / "adaption"
WHAT = {"flames": ["flames", "open fire", "active fire", "trees burning", "fire burning"], "smoke": ["smoke", "thick smoke", "a smoke column", "haze and smoke"],
        "burnt": ["burnt ground, no flames", "only ash left", "blackened ground, fire is out", "already burnt out"], "clear": ["nothing burning", "no fire here", "all clear", "no smoke and no flames"]}
SURE = {"high": ["Confirmed.", "I can see it clearly.", "Definitely."], "medium": ["", "", "Over."], "low": ["Not sure.", "Hard to see from here.", "Could be wrong."]}
DIRS8 = {"north": (1, 0), "south": (-1, 0), "east": (0, 1), "west": (0, -1), "north-east": (1, 1), "north-west": (1, -1), "south-east": (-1, 1), "south-west": (-1, -1)}
FIELDS = ["cell", "minutes_ago", "observation", "confidence"]
INSTRUCTION = 'Turn this field report into JSON with keys cell, minutes_ago, observation (flames, smoke, burnt, clear) and confidence (high, medium, low). Unit bases: '


def bases():
    return dict(zip(load_units().unit_id, load_units().cell))


def make(n, seed):
    r, B, rows = np.random.default_rng(seed), bases(), []
    pick = lambda x: x[r.integers(len(x))]
    while len(rows) < n:
        if r.random() < .5:
            cell = int(r.integers(N * N)); where = pick([f"at C{cell:04d}", f"near cell C{cell:04d}", f"C{cell:04d}", f"grid C{cell:04d}"])
        else:
            u, d, km = pick(list(B)), pick(list(DIRS8)), int(r.integers(3, 31)); k = km / (np.sqrt(2) if "-" in d else 1)
            a, b = B[u] // N + round(DIRS8[d][0] * k), B[u] % N + round(DIRS8[d][1] * k)
            if not (0 <= a < N and 0 <= b < N): continue
            cell = int(a * N + b); where = pick([f"{km/10:g} km {d} of {u} base", f"{km*100} m {d} from {u} base"])
        ago = int(pick([0, 0, 5, 10, 15, 20, 30, 45, 60])); when = pick(["just now", "right now"]) if ago == 0 else pick([f"{ago} min ago", f"about {ago} minutes back", f"{ago} mins ago"])
        o, c = pick(list(WHAT)), pick(list(SURE)); w = pick(WHAT[o])
        msg = pick([f"{w} {where}, {when}. {SURE[c][r.integers(3)]}", f"{when} - {where} - {w}. {pick(SURE[c])}", f"Control, {where}: {w}, seen {when}. {pick(SURE[c])}"]).strip()
        rows.append({"message": msg[0].upper() + msg[1:], "cell": f"C{cell:04d}", "minutes_ago": ago, "observation": o, "confidence": c, "where": where, "when": when, "seen": w})
    return pd.DataFrame(rows).drop_duplicates("message")


SHORT = {"ne": "north-east", "nw": "north-west", "se": "south-east", "sw": "south-west", "n": "north", "s": "south", "e": "east", "w": "west"}
NUM = {"one": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def tidy(msg):
    """Lower case, with directions, distances and spoken times written in one standard way."""
    m = re.sub(r"\b(north|south)[ -]?(east|west)\b", r"\1-\2", str(msg).lower())
    m = re.sub(r"(\d\s*(?:km|m|metres|meters)\s+)(ne|nw|se|sw|n|s|e|w)\b", lambda x: x[1] + SHORT[x[2]], m)
    m = re.sub(r"\bhalf (?:an )?hour\b", "30 min", m); m = re.sub(r"\b(?:an|one|1) and a half hours?\b|\b(?:an|one|1) hour and a half\b", "90 min", m)
    m = re.sub(r"\b(" + "|".join(NUM) + r")\b(?=\s*(?:-\s*)?(?:hours?|hrs?|min|mins|minutes?)\b)", lambda x: str(NUM[x[1]]), m)
    return re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|ghante|ghanta)\b(?:\s*(?:and\s*)?(\d+)\s*(?:mins?|minutes?))?", lambda x: f"{round(float(x[1]) * 60) + int(x[2] or 0)} min", m)


def minutes(m):
    """Minutes ago; 0 when no time is given, None when the time cannot be used (a clock time, or minutes in the future)."""
    if re.search(r"(?<!\d)-\s?\d+\s*min|\bin \d+\s*min|\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:am|pm)\b", m): return None
    t = re.search(r"(\d+)\s*(?:min|minute)", m); return int(t[1]) if t else 0


def says_fire(m):
    """True for 'no smoke but big flames' and 'fire is not out', where a 'no' does not belong to the fire."""
    fire = r"(?:flames?|fire|aag|thee|neruppu)"
    if re.search(r"\b(?:fire|flames?|it)(?: is| are|'s)? (?:still )?not (?:yet )?(?:out|over|finished|under control)|\bnot out yet|still burning", m): return True
    kept = re.sub(rf"\bno (?:more |sign of |signs of |visible |active )*(?:smoke|{fire})(?:(?:,| or| and| nor)? (?:no )?(?:smoke|{fire}))*|\bnot (?:burning|on fire)|nothing burning", " ", m)
    return bool(re.search(r"\bno\b", m) and re.search(rf"\bbut\b.*\b{fire}|\b{fire}.*\bbut no\b", kept if "but no" not in m else m))


def parse(msg):
    """Offline rule parser, the default. Returns None for anything it cannot place on the map."""
    m, B = tidy(msg), bases()
    if len(set(re.findall(r"\bc\s?(\d{4})\b", m))) > 1: return None                    # two places: a person must decide which
    x = re.search(r"\bc\s?(\d{4})\b", m); cell = int(x[1]) if x else None
    if cell is None:
        x = re.search(r"([\d.]+)\s*(km|m|metres|meters)\s+(north-east|north-west|south-east|south-west|north|south|east|west)\s+(?:of|from)\s+(u[1-6])", m)
        if x:
            k = float(x[1]) * (10 if x[2] == "km" else .01) / (np.sqrt(2) if "-" in x[3] else 1); b, d = B[x[4].upper()], DIRS8[x[3]]
            r, c = b // N + round(d[0] * k), b % N + round(d[1] * k); cell = r * N + c if 0 <= r < N and 0 <= c < N else None
    if cell is None or cell >= N * N: return None
    ago = minutes(m)
    o = ("burnt" if re.search(r"ash|burnt|blackened|fire is out", m) else "flames" if says_fire(m) else "clear" if re.search(r"\bno (fire|smoke|flames)|nothing|all clear", m)
         else "flames" if re.search(r"flame|fire|burning", m) else "smoke" if re.search(r"smoke|haze", m) else None)
    if o is None: return None
    c = "low" if re.search(r"not sure|hard to see|wrong|maybe|might", m) else "high" if re.search(r"confirmed|clearly|definitely", m) else "medium"
    return {"cell": f"C{cell:04d}", "minutes_ago": ago, "observation": o, "confidence": c}


def score(d):
    p = [parse(m) or {} for m in d.message]
    return {f: round(float(np.mean([str(q.get(f)) == str(t) for q, t in zip(p, d[f])])), 3) for f in FIELDS} | {"all_correct": round(float(np.mean([all(str(q.get(f)) == str(t[f]) for f in FIELDS) for q, t in zip(p, d.to_dict("records"))])), 3)}


VOICES = ["calm and brief", "in a panic", "tired, with typos", "a villager who is not trained", "mixing in a few Hindi words", "mixing in a few Tamil words",
          "shouting over noise, in fragments", "chatty, texting a friend", "a forest guard using short forms", "out of breath, repeating themselves"]
SURE_TEXT = {"high": "completely sure", "medium": "no comment on how sure they are", "low": "not sure at all"}


def to_adaption(d, seed=5):
    """The facts are the prompt and the messy message is the answer, so Adaption writes messages and never touches our labels."""
    r = np.random.default_rng(seed); v = [VOICES[i] for i in r.integers(len(VOICES), size=len(d))]
    p = [f"Write the one text message this person sends to forest fire control. Place: {x.where}. Time seen: {x.when}. What they saw: {x.seen}. "
         f"How sure: {SURE_TEXT[x.confidence]}. Voice: {y}." for x, y in zip(d.itertuples(), v)]
    return pd.DataFrame({"row_id": range(len(d)), "prompt": p, "completion": d.message.to_numpy(), "voice": v}).join(
        d[FIELDS + ["where", "when", "seen"]].reset_index(drop=True))


def place_facts(text):
    """Numbers, cells, units and directions: the parts of a message that must survive rewriting exactly."""
    m = re.sub(r"(\d)\s*(?:km|kms|kilomet\w+)\b", r"\1km", text.lower()).replace("northeast", "north-east").replace("northwest", "north-west").replace("southeast", "south-east").replace("southwest", "south-west")
    m = re.sub(r"(north|south) (east|west)", r"\1-\2", m)
    return {k: set(re.findall(q, m)) for k, q in dict(cell=r"\bc ?\d{4}\b", unit=r"\bu[1-6]\b", side=r"\b(?:north-east|north-west|south-east|south-west|north|south|east|west)\b", dist=r"[\d.]+ ?(?:km|m)\b").items()}


# Words for each sighting, with common typos and the Hindi and Tamil words Adaption was asked to mix in
W_FIRE = r"flam|\bfir\b|fire|burnin|\baag\b|jal rah|\bthee\b|\bthi\b|neruppu|nerupu|eriyu|erinj"
W_ASH = r"\bash|burnt|burned|blacken|charred|raakh|\brakh\b|jal gaya|jal chuk|saambal|sambal|erinju pochu|fire is out|burn(?:t)? ?out"
W_SMOKE = r"smok|smoke|haze|hazy|dhu+a|dhuan|dhuw|pugai|puga\b|pukai"
W_NONE = r"\bno\b|\bnot (?:burning|on fire)|nothin|nuthin|nuffin|all clear|\bclear\b|kuch nahi|kuch bhi nahi|nahi|illa|onnum|onnume"
W_DOUBT = r"not (?:too |very |fully |totally |completely |really |100 ?% ?)?(?:at all )?sure|n[o0]?t sur|unsure|maybe|might|could be wrong|hard to|not certain|do ?n.?t know|dunno|pakka nahi|sure nahi|can.?t (?:tell|say|be sure)|cant tell|theriyala|theriyadhu|theriyale|no idea|shayad|pata nahi|sure illa|not confirm"
W_SURE = r"\bsure\b|surely|definit|defin|confirm|certain|pakka|100 ?%|clearly|no doubt|positive|for real|guarantee|nichayam|kandip+a|bilkul|swear"


def verify(d):
    """d: our rows with column `new` (Adaption's message). Adds a reason for every rejected row."""
    why = []
    for x in d.itertuples():
        m, ref = str(x.new), place_facts(x.where); got = place_facts(m); low = m.lower(); has = lambda q: bool(re.search(q, low))
        t = [int(v) for v in re.findall(r"(\d+) ?(?:min|mins|minute|minutes|mnts|mts|mint|nimisham|nimidam)", low)]
        ash, none = has(W_ASH), has(W_NONE)
        seen = {"flames": has(W_FIRE) and not ash and not has(r"\bno (?:fire|flame)"), "smoke": has(W_SMOKE) and not has(r"no smoke"), "burnt": ash, "clear": none and not ash}[x.observation]
        says = "low" if has(W_DOUBT) else "high" if has(W_SURE) else "medium"
        why.append("empty or long" if not 8 < len(m) < 400 else "place changed" if any({v.replace(" ", "") for v in got[k]} != {v.replace(" ", "") for v in ref[k]} for k in ref) else
                   "time changed" if (t and set(t) != {x.minutes_ago}) or (not t and x.minutes_ago) else "sighting changed" if not seen else
                   "certainty changed" if says != x.confidence else "")
    return d.assign(rejected_because=why)


def main():
    OUT.mkdir(exist_ok=True); tr, te = make(2000, 1), make(300, 2); te = te[~te.message.isin(tr.message)]
    to_adaption(tr).to_json(OUT / "field_reports_train.jsonl", orient="records", lines=True); te.to_csv(OUT / "template_test.csv", index=False)
    if not (OUT / "handwritten_test.csv").exists():
        pd.DataFrame(columns=["message"] + FIELDS).to_csv(OUT / "handwritten_test.csv", index=False)
    s = {"train_rows": len(tr), "rule_parser_on_template_messages": score(te), "note": "Template messages share wording with the rules, so this is an easy test. The real test is handwritten_test.csv."}
    (REPORTS / "field_rules.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=1)); print(tr.message.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
