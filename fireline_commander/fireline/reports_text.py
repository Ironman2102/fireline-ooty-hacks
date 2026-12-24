"""Human sensor: turn messy field messages into packets.  Run: python -m fireline.reports_text

Reading rules, in order: `tidy` writes a message in one standard way, `place` finds the one cell (two places means a person decides),
`minutes` finds how long ago, `sense` finds what was seen. In `sense` every mention of fire counts as live until its own words deny it,
say it is out, or only talk about it, so a "no" about something else can never hide a fire.

The correct record is created FIRST and the message is written from it, so every label is known.
Adaption is used to vary the wording of messages only; `verify` rejects any returned row whose
label changed.  Messages never feed the BLIND forecasts, because the organisers supplied none.
"""
import json
import re
from functools import lru_cache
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


@lru_cache(1)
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
ONES = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(1, 20)))
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))) | {"fourty": 40}
# Hindi and Tamil numbers, used only right before a time or a distance ("do min", "anju nimisham")
LOCAL_NUM = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "das": 10, "pandrah": 15, "bees": 20, "pachees": 25, "tees": 30, "chalis": 40, "paintalis": 45, "pachas": 50,
             "oru": 1, "rendu": 2, "moonu": 3, "naalu": 4, "anju": 5, "ainthu": 5, "aaru": 6, "pathu": 10, "padhinanju": 15, "irubadhu": 20, "iruvathu": 20, "muppadhu": 30, "a": 1, "an": 1, "one": 1}
# Hindi and Tamil script, written in the Latin words the rules know. Hindi words must match whole; "*" and all Tamil words match by their beginning, because endings change.
HINDI = {w: b for b, ws in {"nahi": "नहीं नही नहि", "aag": "आग आगें", "dhuan": "धुआं धुआँ धुंआ धुँआ धुआ धुएं", "bujh ": "बुझ बुझी", "gayi": "गई गयी गए", "gaya": "गया", "raakh": "राख", "jal": "जल", "rahi": "रही", "raha": "रहा रहे", "jala": "जला जली जले", "hua": "हुआ हुई हुए", "hai": "है हैं",
         "tha": "था थी थे", "lagi": "लगी लगा", "lag": "लग", "lage": "लगे", "koi": "कोई", "kuch": "कुछ", "mein": "में मे", "pe": "पर पे", "min": "मिनट मिनटों मिनिट", "ghante": "घंटे घंटा घण्टे घण्टा घंटों", "pehle": "पहले", "abhi": "अभी", "ab": "अब", "kal": "कल", "parso": "परसों", "subah": "सुबह सवेरे",
         "shaam": "शाम", "raat": "रात", "dopahar": "दोपहर", "din": "दिन दिनों", "aadhe": "आधा आधे", "dedh": "डेढ़ डेढ", "ek": "एक", "do": "दो", "teen": "तीन", "char": "चार", "paanch": "पांच पाँच", "das": "दस", "pandrah": "पंद्रह पन्द्रह", "bees": "बीस", "pachees": "पच्चीस", "tees": "तीस",
         "chalis": "चालीस", "paintalis": "पैंतालीस", "pachas": "पचास", "kya": "क्या", "dekha": "देखा देखी", "saaf": "साफ साफ़", "kaala": "काला काली", "sab": "सब", "pata": "पता", "kab": "कब", "na": "न ना", "aur": "और", "ya": "या", "uttar": "उत्तर", "dakshin": "दक्षिण", "purab": "पूरब पूर्व",
         "paschim": "पश्चिम", "km": "किमी किलोमीटर", "m": "मीटर", "se": "से", "shayad": "शायद", "pakka": "पक्का", "agar": "अगर", "ruk": "रुक", "tham": "थम", "kam": "कम", "fail": "फैल", "bilkul": "बिल्कुल बिलकुल", "mausam": "मौसम", "yahan": "यहां यहाँ", "wahan": "वहां वहाँ", "sirf": "सिर्फ सिर्फ़ बस", "dikhi": "दिखी दिखा दिखे", "dikh": "दिख", "aaj": "आज", "kahin": "कहीं", "bhi": "भी", "madad": "मदद", "mili": "मिली मिला", "bujhane": "बुझाने", "gaadi": "गाड़ी गाडी", "khatra": "खतरा ख़तरा", "lagne": "लगने", "ki": "की", "ka": "का", "fire brigade": "दमकल", "bhejo": "भेजो", "jaldi": "जल्दी", "chahiye": "चाहिए"}.items() for w in ws.split()}
TAMIL = {"பயிற்சி": "drill", "தீயணைப்பு": "fire brigade", "அணையவில்லை": "anaiyala", "அணையல": "anaiyala", "அணைக்க": "anaikka", "அணைந்": "anaindhu", "அணைஞ்ச": "anaindhu", "அணைத்த": "anaindhu", "அணைச்ச": "anaindhu", "எரியவில்லை": "eriyala", "எரியல": "eriyala", "எரிந்துவிட்ட": "erinju pochu", "எரிஞ்சுபோ": "erinju pochu",
         "எரிந்து": "eriyudhu", "எரிஞ்சு": "eriyudhu", "எரி": "eriyudhu", "நெருப்பு": "neruppu", "தீப்பி": "thee", "தீய": "thee", "புகை": "pugai", "இல்லை": "illa", "இல்ல": "illa", "சாம்பல்": "sambal", "கருகி": "charred", "நிமிட": "min", "நிமிஷ": "min", "மணி": "mani", "நேர": "neram", "அரை": "arai",
         "ஒரு": "oru", "இரண்டு": "rendu", "ரெண்டு": "rendu", "மூன்று": "moonu", "மூணு": "moonu", "நான்கு": "naalu", "நாலு": "naalu", "ஐந்து": "anju", "அஞ்சு": "anju", "பத்து": "pathu", "பதினைந்து": "padhinanju", "இருபது": "irubadhu", "முப்பது": "muppadhu", "முன்": "munnadi", "காலை": "kaalaila", "மாலை": "maalai",
         "இரவு": "raathiri", "ராத்திரி": "raathiri", "நேற்று": "nethu", "நேத்து": "nethu", "மதிய": "noon", "இப்ப": "ippo", "இருந்த": "irundhuchu", "இருக்க": "irukku", "இருக்கி": "irukku", "தெரியவில்லை": "theriyala", "தெரியல": "theriyala", "தெரிகி": "theriyudhu", "கொஞ்ச": "konjam", "ஒன்றும்": "onnum",
         "ஒண்ணும்": "onnum", "எதுவும்": "ethuvum", "வடக்கு": "north", "தெற்கு": "south", "கிழக்கு": "east", "மேற்கு": "west", "கிமீ": "km", "எல்லாம்": "ellam", "பகுதியில்": "la", "இல்": "la"}


def native(m):
    """Hindi and Tamil script to Latin, word by word; a Tamil verb ending in a long "a" before "?" is a question."""
    m = re.sub(r"[\u0B80-\u0BFF]+ா\s*\?", " irukka ?", m).replace("🔥", " fire ").replace("💨", " smoke ")
    m = re.sub(r"(?:தீ|நெருப்பு|புகை)[\u0B80-\u0BFF]*\s+[\u0B80-\u0BFF]*(?:ந்தால்|த்தால்|ட்டால்|ஞ்சா)(?![\u0B80-\u0BFF])", " thing ", m)          # "if a fire comes"
    m = re.sub(r"எரிந்து\s*(?:போன|போய்|விட்ட|சாம்பல)[\u0B80-\u0BFF]*|எரிஞ்சு\s*(?:போ|போ)[\u0B80-\u0BFF]*", " erinju pochu ", m)
    m = re.sub(r"[\u0900-\u0963\u0970-\u097F]+", lambda x: f" {HINDI[x[0]]} " if x[0] in HINDI else x[0], m)
    keys = sorted(TAMIL, key=len, reverse=True)
    m = re.sub(r"[\u0B80-\u0BE5]+", lambda x: " thee " if x[0] == "தீ" else next((f" {TAMIL[k]} " for k in keys if x[0].startswith(k)), x[0]), m)
    return re.sub(r" {2,}", " ", m)


SPELL = {"fire": "fine five file firm hire wire tire dire sire mire fare fore fires fired fie fir ire fibre", "flames": "frames lames blames claims", "flame": "frame blame lame flake", "smoke": "spoke stoke smote smokey smoked smokes", "burning": "turning burying buying burping",
         "burnt": "burn burst bunt brunt burns turnt", "blaze": "glaze blade blame laze blazer blazes", "blackened": "", "nothing": "noting", "minutes": "minute minutest", "minute": "minutes", "north": "forth worth", "south": "youth sooth mouth", "clear": "clean cleat lear clears cleared"}
MINUTE = r"(?:min|minat|mins|minutes?|minits?|minuts?|mints?|mnts?|mnits?|nimisham|nimidam|nimishangal)"
HOUR = r"(?:hours?|hrs?|ghant[ae]|mani ?ner\w+)"
AGO = r"(?:ago|back|before|earlier|pehle|pahle|munnadi|munnaadi|munadi|munaadi|munaadiye|munbu|prior|old|aaguthu)"


def near(a, b):
    """True when one missing, extra, wrong or swapped letter separates two words."""
    if abs(len(a) - len(b)) > 1: return False
    while a and b and a[0] == b[0]: a, b = a[1:], b[1:]
    while a and b and a[-1] == b[-1]: a, b = a[:-1], b[:-1]
    return max(len(a), len(b)) <= 1 or (len(a) == 2 and a == b[::-1])


@lru_cache(4096)
def spell(w):
    return w if len(w) < 4 or w in SPELL else next((t for t, real in SPELL.items() if w not in real.split() and near(w, t)), w)


def tidy(msg):
    """Lower case, with spelling, directions, distances, cells and spoken times written in one standard way."""
    m = native(str(msg))
    m = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufe0f\x00-\x08\x0b-\x1f]", "", re.sub(r"[\r\n]+", " . ", m)).lower().replace("’", "'").replace("‘", "'")
    m = re.sub(r"([a-z])\1{2,}", r"\1", re.sub(r"\bf[ .*_-]i[ .*_-]r[ .*_-]e\b", "fire", m)); m = re.sub(r"[a-z]+", lambda x: spell(x[0]), m)
    m = re.sub(r"\b(?:can ?not|can'?t|cudn'?t)\b", "can not", m); m = re.sub(r"\bwon't\b|\bwont\b", "will not", m); m = re.sub(r"\b(is|are|was|were|has|have|had|do|does|did|could|would|should|ai)n'?t\b", r"\1 not", m)
    m = re.sub(r"\b(fire|it|that|there|what|here)'?s\b(?! (?:a )?(?:are|were|have)\b)", r"\1 is", m) if re.search(r"\b(?:it|that|there|what|here)s\b|'s\b", m) else m
    m = re.sub(r"\ba{1,2}g{1,2}\b", "aag", m); m = re.sub(r"\blagg(?= |i\b)", "lag", m)
    m = re.sub(r"\bjh?oo?th?[ai]a? (?:alarm|khabar|news)\b", "false alarm", m)
    # cells
    m = re.sub(r"\b(?:cells?|grids?)\s*(?:no\b\.?|number|num|id)?\s*[:#-]?\s*(\d{4})\b(?!\.?\d)", r"c\1", m); m = re.sub(r"\bc[\s_.#:-]*(\d{4})\b", r"c\1", m)
    # numbers in words
    m = re.sub(rf"\b({'|'.join(TENS)})(?:[ -]({'|'.join(list(ONES)[:9])}))?\b", lambda x: str(TENS[x[1]] + ONES.get(x[2], 0)), m)
    m = re.sub(rf"\b({'|'.join(list(ONES)[1:])})\b", lambda x: str(ONES[x[1]]), m)
    m = re.sub(r"\b(\d+|one|a) hundred\b", lambda x: str(100 * int(x[1] if x[1].isdigit() else 1)), m)
    m = re.sub(r"\b(\d+|one|zero) point (\d|one)\b", lambda x: f"{dict(one=1, zero=0).get(x[1], x[1])}.{dict(one=1).get(x[2], x[2])}", m)
    m = re.sub(rf"(?<![\w./])(?:(\d+) )?([13])/([24])(?: (?:of )?an?)?(?= {HOUR}\b)", lambda x: str(int(x[1] or 0) + int(x[2]) / int(x[3])), m)
    # distances
    m = re.sub(r"\b(?:kms|k\.m\.?|kilo ?met\w+|klms?)(?![a-z])|(?<=\d)(?:kms|kilo ?met\w+|klms?)\b", "km", m); m = re.sub(r"(?<=\d)(\s*)(?:mtrs?|met(?:er|re)s?)\b", r"\1m", m)
    m = re.sub(r"(?<![\d.])(\d{1,3}),(\d{3})(?=\s*(?:m|km)\b)", r"\1\2", m)
    m = re.sub(r"(?<![\w./])(\d+)\s*(?:and (?:a )?half|1/2|½)(?=\s*(?:km|hours?|hrs?)\b)|\bone and a half(?=\s*km\b)", lambda x: f"{x[1] or 1}.5", m)
    m = re.sub(r"(?<![\w./])(?:1/2|½|half)(?: an?| of an?)?(?=\s*km\b)|\baadha(?=\s*km)", "0.5", m); m = re.sub(r"(?<![\w./])(?:1/4|¼|(?:a )?quarter)(?: an?| of an?)?(?=\s*km\b)", "0.25", m); m = re.sub(r"(?<![\w./])(?:3/4|¾)(?: of an?)?(?=\s*km\b)", "0.75", m)
    m = re.sub(r"\b(?:one|a|ek)(?=\s+km\b)", "1", m)
    # directions
    for a, b in {"uttar": "north", "dakshin": "south", "purab": "east", "poorab": "east", "paschim": "west", "pashchim": "west", "vadakk\\w+": "north", "therk\\w+": "south", "kizhakk\\w+": "east", "merk[ku]\\w*": "west"}.items(): m = re.sub(rf"\b{a}\b", b, m)
    m = re.sub(r"\b(north|south)\s?[ /-]?\s?(east|west)(?:ern)?\b", r"\1-\2", m); m = re.sub(r"\b(n|s)[.-](e|w)\b\.?", r"\1\2", m)
    m = re.sub(r"\b(north|south|east|west)(?:wards?|erly|ern)\b", r"\1", m)
    m = re.sub(r"(\d\s*(?:km|m)\s+(?:(?:to|the|due|towards?)\s+)*)(ne|nw|se|sw|n|s|e|w)\b", lambda x: x[1] + SHORT[x[2]], m)
    m = re.sub(r"\b(ne|nw|se|sw|n|s|e|w)(?= (?:of|from) (?:the )?(?:base |unit )?u ?[1-6]\b)", lambda x: SHORT[x[1]], m)
    # times: everything becomes "N min"; a clock such as 1430 hrs is marked
    m = re.sub(r"\b\d{1,2}[:.]\d{2}\s*(?:hrs?|hours?|h)\b(?! (?:ago|back))", " clocktime ", m); m = re.sub(r"\b([01]\d|2[0-3])[0-5]\d\s*(?:hrs?|hours?|h)\b", " clocktime ", m)
    m = re.sub(rf"\b(?:3|three) quarters? of an? {HOUR}\b", "45 min", m); m = re.sub(rf"\b(?:a )?quarter (?:of )?(?:an? )?{HOUR}\b", "15 min", m)
    m = re.sub(rf"\b(?:an|one|1) and (?:a )?half {HOUR}\b|\b(?:an|one|1) {HOUR} and (?:a )?half\b|\bdedh {HOUR}", "90 min", m); m = re.sub(rf"\b(\d) {HOUR} and (?:a )?half\b", lambda x: f"{int(x[1]) * 60 + 30} min", m)
    m = re.sub(rf"\b(?:half(?: an?)?|aadh[ae]|arai) {HOUR}\b", "30 min", m); m = re.sub(rf"\b(?:a )?couple (?:of )?(?={HOUR}|{MINUTE})", "2 ", m)
    m = re.sub(rf"\b({'|'.join(LOCAL_NUM)})\b(?=\s*-?\s*(?:{HOUR}|{MINUTE})\b)", lambda x: str(LOCAL_NUM[x[1]]), m); m = re.sub(r"(?<!\w)\bhour (?=ago|back\b)", lambda x: "60 min " if not re.search(r"\d\s*$", m[:x.start()]) else x[0], m)
    m = re.sub(rf"(?<![\w.])(\d+(?:\.\d+)?)\s*-?\s*(?:{HOUR}|h)\b\s*(?:and\s*)?(?:(\d+)\s*(?:{MINUTE}|m)\b)?|(?<![\w.])(\d+)h(\d+)m?\b", lambda x: f"{round(float(x[1] or x[3]) * 60) + int(x[2] or x[4] or 0)} min ", m)
    m = re.sub(r"(?<![\w.])(\d+)\s*(?:m|mts)(?=\s+(?:ago|pehle|munnadi)\b)|(?<![\w.])(\d{1,2})m(?= back\b(?! from))", lambda x: f"{x[1] or x[2]} min", m)
    return re.sub(rf"(\d)\s*-?\s*{MINUTE}\b", r"\1 min", m)


OLD = (r"\bclocktime\b|\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:am|pm|a\.m|p\.m|baje)\b|\bat \d{1,2}\.\d{2}\b(?!\s*k?m\b)|\b(?:at|by|around|about|since|from) (?:[01]\d|2[0-3])[0-5]\d\b(?!\s*(?:k?m|min)\b)|o'? ?clock|\b(?:half|quarter) (?:past|to)\b|\bat half \d|"
       r"\b\d+ (?:days|weeks|nights) (?:now|already|running)\b|\b(?:day ?break|night ?fall|first light|twilight|sun ?up|after dark|before dark|weekend|month end)\b|\b(?:all|whole|entire) (?:day|night|week|morning|evening)\b|\b(?:the other|one|some) (?:week|time|day|night)\b|\b(?:no idea|not sure|not know|forgot|god knows|not remember|who knows) (?:when|what time|since when|how long)|\b(?:prayer|lunch|dinner|tea|milking|bed) ?time\b|"
       r"\b(?:noon|midnight|sunset|sunrise|sundown|dawn|dusk|morning|afternoon|evening|night|tonight|today|yesterday|yday|yest|earlier|recently|sometime|kal|parso|subah|raat|shaam|sham|dopahar|nethu|netru|kaala\w+|raathiri|maalai)\b|\b(?:before|after|at|around|during|since) (?:lunch|dinner|breakfast|tea)|"
       r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(?:last|past|previous) (?:week|month|year|hour|few|\d+ (?:days|nights|weeks))|\b(?:days?|weeks?|months?|years?|din|naal|nights?) (?:ago|back|before|pehle|munnadi)|\b(?:a|some|long|quite a|short) (?:while|time|long time) (?:ago|back)|\blong ago\b|\b(?:early|small|wee) hours\b|\bother (?:day|night)\b|\b(?:few|some|several|many) (?:min\w*|hours?|hrs?)|"
       r"(?<!\d )(?<!\d)\b(?:hours|hrs|minutes|mins?|ages) (?:ago|back)|\bfor (?:hours|days|ages)|\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{1,2}(?:st|nd|rd|th)? (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|(?<!\S)\d+ (?:ago|back)\b|\b(?:around|about|at|by) \d{1,2}(?=\s*(?:$|[.,;!](?!\d)))|\b(?:since|for) \d+ (?:days?|weeks?|din|naal)\b")


# Vague unless a number of minutes is also given
WHEN = (r"\bbefore (?:my|our|the|his|her) \w+|\bon (?:my|our) (?:\w+ )?(?:trip|round|patrol|walk|shift|visit|way)\b|\b(?:timestamp|time) (?:is |was )?(?:corrupt\w*|missing|unknown|lost|not known|unclear|error|wrong)|\bbefore (?:i|we|he|she) (?:slept|left|ate|went|came|woke|started|reached)\b|\bpata nahi kab|\b(?:not know|no idea|not sure|unsure) (?:when|how long|since when)|\bkonjam ner\w+|\bthodi der|\bkuch (?:der|time|samay)|"
        r"\b(?:dekh[ai]|dikh[ai]|lag[ai]|raha|rahi|hu[ai]|jala|aag|dhuan) th?[aei]\b(?! kya)|\birundh?u?(?:chu|chi|dhu|dhadhu|thathu|tha)\w*|(?<!told us )(?<!told me )\bthere (?:was|were) (?:a |some |big |small )*(?:fire|smoke|flames)|"
        r"\b(?:when|before|after) (?:the )?(?:sun|moon|stars?|rooster|cock|bus|train|school|market|shops?|temple|church|power|current|rain)\b(?: \w+){1,2}|\bwhen (?:i|we|he|she|they) (?:woke|got up|were|was|went|left|had|started|finished|crossed|passed)\b|"
        r"\bsince (?:forever|ages|long|ever|then|before|dark|when|(?:i|we|he|she) (?:left|woke|got up)|the (?:sun|rain|storm|lightning|festival|weekend|start|beginning))\b|\bfor (?:a (?:long|while|very)|so long|too long|long|quite)")


def minutes(m):
    """Minutes since it was seen; 0 when no time is given, None when the time is old, unclear, or a clock time."""
    m = re.sub(r"\bc\d{4}\b", " plc ", m); m = re.sub(r" +", " ", m); m = re.sub(r"\b\d{1,2} ?(?:am|pm) (?:bus|train|shift|flight|show)\b|\bno (?:fire|smoke|flames?)(?: at plc| here)? today\b", " ", m); m = re.sub(rf"\bthere (?:was|were) none (?:here )?\d+ min {AGO}", " ", m); m = re.sub(r"\bfire (?:was|had been) (?:here|there) (?:earlier|before)\b", " ", m); m = re.sub(r"\bgood ?(?:morning|afternoon|evening|night)\b", " ", m); m = re.sub(r"\b(\d+|a few|few) (?:sec|secs|seconds) (?:ago|back)|\b(?:a )?(?:moments?|seconds) ago", " now ", m)
    m = re.sub(r"(\d+) ?(?:min )?(?:-|–|to|or) ?(\d+) min", lambda x: f"{max(int(x[1]), int(x[2]))} min", m); fresh = re.search(r"\b(?:it|fire|flames?|that|this)\b[^.,;]{0,40} (?:is|are|has come|have come|came) back\b|\bthis time\b|\bbut \w+ is (?:still |again )?burning\b|\bjust (?:started|began|broke|caught)\b|\bstill [^.,;]{0,25}\bnow\b|\b(?:started|burning|start) again|(?:\bbut|\band|[,.;!]) *(?:its? |it is )?(?:right |just )?now\b(?! (?:i|we) (?:am|are|have) (?:on|at|in|back|home|going|leaving|safe))|\b(?:and|but) (?:\w+ ){1,4}now\b", m)
    if re.search(r"(?:^|\s)-\d+ min", m): return None
    m = re.sub(r"\b(?:just|only|was|is) (?:the |a )?(?:sunset|sunrise)\b|\b(?:like|than|unlike|as) (?:the )?last (?:year|month|week|time|summer|night)\b|\b(?:worst|biggest|first|largest)\b[^.,;]{0,20}\bsince \w+ \w+|\bmorning (?:mist|fog|dew|haze|walk)\b|\b(?:quiet|calm|normal|peaceful|lovely|good|nice) (?:night|day|morning|evening|afternoon)\b", " ", m); old = re.search(OLD, re.sub(rf"\b(?:reported|said|told)[^.,;]{{0,20}} earlier\b|(?<![\d.])\d+ min\s*{AGO}\b", " ", m))
    seen, bare, ahead = set(), set(), False
    for x in re.finditer(r"(?<![\d.])(\d+) min\b", m):
        after, before = m[x.end():], m[:x.start()]
        if re.match(rf"\s*{AGO}\b", after) or x[1] == "0": seen.add(int(x[1]))
        elif re.search(r"\b(?:in|within|after|next|every|under|another|last|than|by|reach\w*|arriv\w*|lasts?|takes?|took|need\w*|wait|hold on|give|have|only|every)(?: the| about| around| next| last| another| at least| me| us)*\s*$", before) or \
                re.match(r"\s*(?:away|walk|drive|ride|trek|hike|jog|run|max|maximum|left|more|later|on foot|from|by|to|till|until|distance|battery|tops|mein|kulla|kku|ki|downhill|uphill|below|above|ahead|inside|up|down|along|north|south|east|west|door|delay|late|wait|response|eta)\b", after): ahead = True
        elif not re.search(r"\bfor(?: the)?(?: last| past| about)?\s*$", before): bare.add(int(x[1]))
    t = seen or bare
    if fresh and (seen or old or re.search(WHEN, m)): return 0
    if len(seen) == 1 and old and not re.search(rf"\b(?:left|came|called|arrived|ate|reached|slept|woke|returned|went (?:home|away|back|out))\b[^.,;]{{0,20}}?\d+ min {AGO}|\d+ min {AGO}[^.,;]{{0,20}}\b(?:left|came|called|arrived|ate|returned)\b", m): old = None
    if old or (not t and re.search(WHEN, m) and not re.search(r"\b(?:abhi|ab bhi|ab|still|now|ippo|innum)\b(?! (?:i|we) (?:am|are|have))", m)) or len(t) > 1 or (ahead and not t): return None
    t = t.pop() if t else 0
    return t if t < 1440 else None


SIDE = r"(north-east|north-west|south-east|south-west|north|south|east|west)"
KM = r"(\d+(?:\.\d+)?)\s*(km|m)\b"
DIST = r"(?<![\w.,/+–-])" + KM
UNIT = r"(?:the )?(?:base |unit |station |camp )?u[ -]?([1-6])\b(?![.-]?\d)(?:'s)?(?: (?:base|camp|station))?"
TO = r"(?:(?:up|straight|further|mein|to|the|due|towards?|in|on|direction|side|and|,)\s*)*"
WHERE = [(rf"{DIST}\s*{TO}{SIDE}(?:\s*(?:side|direction))?\s*(?:of|from|off)\s+{UNIT}", (1, 2, 3, 4)), (rf"{DIST}\s*(?:away )?(?:from|of|off)\s+{UNIT}\s*{TO}{SIDE}\b(?! (?:road|gate|route|trail|ridge|highway|path))", (1, 2, 4, 3)),
         (rf"\b{SIDE}\s+(?:of|from)\s+{UNIT}\s*(?:,|by|at|about|around)*\s*{DIST}\b", (3, 4, 1, 2)), (rf"\b{UNIT}[\s,:-]*(?:(?:se|from|la irundhu|irundhu|go|about|around) )*{DIST}\s*{TO}{SIDE}\b(?!\s*of)", (2, 3, 4, 1)), (rf"\b{UNIT}[\s,:-]*(?:(?:se|from|ku|irundhu) )?{SIDE}(?: side| mein| la)?[\s,:-]*{DIST}\b(?!\s*{SIDE})", (3, 4, 2, 1))]


def corrected(m):
    """Drops a cell the sender takes back: "C1960 nahi, C1961 mein aag", "not at C1960, it is at C1961", "Not C2868." Anything less clear keeps both, and a person decides."""
    if len(set(re.findall(r"\bc\d{4}\b", m))) != 2: return m
    n = r"c\d{4}"
    for q in (rf"\b{n}\s+(?:nahi|illa|no|wrong)\s*[,.;-]+(?=[^?]*\b{n})", rf"\bnot (?:at |in |near |on )?{n}\s*(?:,|\.|;|but|it is)+(?=[^?]*\b{n})", rf"(?:(?<=[.;!])|^) *not {n}\s*(?=[.!;]|$)",
              rf"\b(?:earlier|previous|last|first|old)\b[^.;!?]*\b(?:said|gave|sent|wrote|was|message|report|cell)\b[^.;!?]*?{n}[^.;!?]*\b(?:wrong|mistake|incorrect|typo|ignore)\b", rf"\b{n} (?:was|is) (?:wrong|a mistake|a typo|incorrect)\b[^.;!?]*", rf"\binstead of {n}|\b(?:wrongly|mistakenly) (?:said|sent|wrote|typed|reported) {n}"):
        k = re.sub(q, " , ", m, count=1)
        if len(set(re.findall(r"\bc\d{4}\b", k))) == 1: return k
    return m


def place(m):
    """(cell or None, the text with the place taken out). None when it is missing, broken, off the map, or when there are two."""
    m = corrected(m)
    neg = re.search(rf"\b(?:minus|negative) {KM}", m); cells = {int(x) for x in re.findall(r"\bc(\d{4})\b", m)}; rest = re.sub(r"\bc\d{4}\b", " plc ", m); spots = set()
    if re.search(r"\bc\d{4}\s*(?:,|and|or|to|till|until|aur|&|/|\+|-|–|\.\.+)\s*\d{4}\b(?!\s*(?:k?m|min|ha|hectares?|people|trees|litres?|\d)\b)|\bc\d{4}(?:-|/)\d{1,3}\b(?!\s*(?:k?m|min)\b)", m) or re.search(r"\bc(?:\d{1,3}|\d{5,})\b", m): return None, rest
    if neg and not cells: return None, rest
    if re.search(rf"\b{SIDE}\s*(?:side )?of (?:the )?c\d{{4}}|\b(?:km|m) (?:away )?(?:from|of|off|past|beyond) c\d{{4}}|\bkm\s+{SIDE} (?:from|of) c\d{{4}}|\b(?:throw|distance|walk|drive|hours?|min) (?:away )?from c\d{{4}}", m): return None, rest      # beside a cell is not in it
    if re.search(rf"\b(?:less|more|greater|further|farther) than {KM}|\b(?:within|at least|at most|up ?to|beyond|under) {KM}\s*{TO}{SIDE}|\d\s*(?:-|–|to|or)\s*\d+(?:\.\d+)?\s*k?m\b\s*{TO}{SIDE}", m) and not cells: return None, rest
    if re.search(rf"\d\s+(?:point |and )?{KM}\s*{TO}{SIDE}", m) and not cells: return None, rest              # a number we only half understand
    for q, (n, u, s, b) in WHERE:
        for x in re.finditer(q, m):
            k = float(x[n]) * (10 if x[u] == "km" else .01) / (np.sqrt(2) if "-" in x[s] else 1); at, d = bases()[f"U{x[b]}"], DIRS8[x[s]]
            r, c = at // N + round(d[0] * k), at % N + round(d[1] * k); spots.add(int(r * N + c) if 0 <= r < N and 0 <= c < N else -1)
            if re.match(r"\s*(?:and|or|&|/|,)\s*(?:also )?(?:at |near |in )?(?:base |unit )?u[1-6]\b(?!\s*(?:is|are|please|pls|come|team|crew|has|on|will|should|send|here|go))", m[x.end():]): return None, rest
            rest = rest.replace(re.sub(r"\bc\d{4}\b", " plc ", x[0]), " plc ")
    if cells and re.search(r"\bu[1-6](?: base)? (?:or|and|to) (?:near |at |in )?plc|plc (?:or|and|to) (?:near |at |in )?(?:base |unit )?u[1-6]\b(?!\s*(?:is|are|please|pls|come|team|crew|has|on|will|should|send|here|go|can))", re.sub(" +", " ", rest)): return None, rest
    if spots and re.search(rf"plc\s*(?:base )?\s*[,.]?\s*(?:no|sorry|or|actually|i mean|make that)\b[ ,]*{KM}", rest): return None, rest
    if spots and re.search(rf"(?:\band|\bthen|[,&+])\s*{DIST}\s*{TO}{SIDE}\b|{DIST}\s*{TO}{SIDE}\s*(?:and|then|[,&+])", rest): return None, rest     # "1 km north and 2 km east of U5"
    at = cells | spots
    return (at.pop() if len(at) == 1 and 0 <= min(at) < N * N else None), rest


# --- What was seen.  Each mention of fire or smoke is marked as real, denied, put out, or only talked about.  A mention nothing cancels stays live.
FIRE = r"(?:fires?|hot ?spots?|crowning|torching|engulfed|wildfires?|flames?|flaming|flams|burning|burnin|blaz(?:e|es|ing)|ablaze|inferno|alight|embers?|sparks?|glow(?:ing)?|aag|jal rah\w+|thee|theeyum|nerup\w*|eriy(?:u|i|a ?r)\w*|eriu\w*)"
SMOKE = r"(?:smok(?:e|es|ey|y|ing|in|ed)|smoulder\w*|smolder\w*|haze|hazy|fumes|dhu+[aw]\w*|dhua|pug[ae]i?\w*|pukai\w*|pogai\w*)"
ASH = r"(?:ash|ashes|burnt|burned|blacken\w*|charred|raakh|rakh|jal (?:gay|chuk)\w*|jala hua|sab kaala|kaala aur|jal ke (?:khatam|raakh|khaak)|s[ae]a?mbal\w*|erinju po\w*|(?:all|is|ground|turned|everything) black|black patch|black ground|soot|cinders)"
ANY = rf"(?:{FIRE}|{SMOKE})"
SOFT = r"(?:(?:any|anything|something|thermal|a|an|one|single|visible|active|open|live|more|new|real|actual|other|further|forest|bush|thick|wild|obvious|raging|kind of|type of|on|(?:signs?|traces?|hints?|evidence|sight|smell) of(?: the| any)?)\s+)*"
MASK = [
    r"\bfire alarms? (?:test|check|install|repair|batter)\w*|\b(?:cigar\w*|beed[iy]s?|burning (?:desire|question|issue|calories|ambition|topic))\b|\bsparks? (?:from|of) (?:the |a )?(?:weld|grind|machine|engine|electric)\w*|\b(?:smoke|fumes)\b[^.,;!]{0,25} from (?:a |the |my |our |their )?(?:factory|kitchen|chimney|kiln|barbecue|bbq|stove|vehicle|car|bus|truck|hotel|house kitchen|temple)\b",  # words that contain "fire" or "smoke" and are not a sighting
    r"(?<!on )\bfire[ -]?(?:stations?|engines?|crews?|trucks?|tenders?|brigades?|departments?|dept|services?|officers?|chiefs?|teams?|fight\w*|m[ae]n|guards?|wardens?|watch\w*|posts?|hoses?|hydrants?|buckets?|blankets?|breaks?|lines?|belts?|trails?|pits?|works|crackers?|proof|retardant|resistan\w+|precautions?|noc|clearance|certificates?|licen[cs]es?|measures|protection|code|norms|assembly|extinguishers?|wood|fl(?:y|ies)|risk|hazards?|danger|warnings?|season|weather|safety|permits?|insurance|exits?|drills?|towers?|lookouts?|control|marshals?|volunteers?|equipment|pumps?|beaters?|prone|bans?|sale|ants?|places?|department|training|camp|van|jeep|vehicles?|responders?|squad|unit|index|rating|exercise|prevention|awareness|education|policy|rules|inspection|audit|sirens?|danc\w+)\b",
    r"\b(?:will|to|can|would|should|must|might|gonna|and) fire (?:me|him|her|them|us|you|someone|somebody|the (?:gun|manager|coach))\b|\b(?:got|get|getting|was|be) fired\b|\b(?:gun|cease|cross|camp|bon|cooking|kitchen|tandoor|stove)[ -]?fires?\b|\bfir (?:trees?|cones?)\b|\b(?:eyes?|throat|skin|legs?|feet|lungs?|chest)(?: is| are)? (?:\w+ )?burning|\b(?:team|bowlers?|batsm[ae]n|players?|we|playlist|song)(?: is| are) on fire\b",
    r"\b(?:planned|prescribed|scheduled|proposed|controlled)(?: \w+)? (?:burn\w*|fires?)|\bsmoke (?:detectors?|alarms?|grenades?|breaks?|machines?)|\bsmoke[ -]free (?:zone|area|board|campus|policy|sign)|\b(?:soup|tea|coffee|water|sun|sand|food|milk|engine|phone|metal|chai)(?: (?:is|was|very))* burning\b(?: hot)?|\b(?:sunset|sunrise|view|sky)\b(?: (?:over|at|in|from|here|today|plc|the))* is fire\b|\bno smoking\b|\b(?:he|she|who|people|boys|men|father|uncle|someone|somebody|guys?|man|driver|workers?|tourists?)(?: \w+)? smok(?:e|es|ing)\b|\bflames? (?:of the forest|lil\w+|trees?|flowers?|throwers?)\b|\bsmoke test|\bburn(?:t|ed) (?:the |my |his |her |our )?(?:rice|sugar|caramel|coffee|oil|chapati|roti|food|toast|milk|curry|dosa|hands?|fingers?|tongue|leaves|paper|garbage|rubbish|smell)\b|\bsmoking (?:a )?(?:cigar\w*|beed\w*|area|zone|is|ban)|\b(?:barbecue|bbq|barbeque|kitchen|stove|cooking|chimney|exhaust|incense|cigar\w*|factory|vehicle|engine|tea stall|brick kiln)(?:'s)? (?:smoke|fumes|haze|fire|flames)|\b(?:ash|ashes)(?: trees?| wednesday)|\bnail glow|\bspark plugs?|\bburning (?:my|his|her|our|the) (?:skin|eyes?|hands?|legs?|throat|mouth|tongue|stomach)"]
# A kept fire (hearth, lamp, food) and ways of speaking. Not a sighting unless the message says it got away.
KEPT = (r"\bfire in the hole\b|\baag lagne k[ai] (?:khatra|dar)\b|\baag bujhane (?:ki|ka|wal[ai]) (?:gaadi|yantra|saman)\b(?![^.!]*(?:bhejo|chahiye|jaldi))|\bfire(?:fox|wall|stick|arms?|base|power)\b|\bfire at will\b|\b(?:send|submit|file|write|read|sign)(?: me| us| in)? (?:the |a |your |that )?fire (?:reports?|forms?|registers?|records?|bulletin|plans?|maps?|data)\b|\b(?:car|song|outfit|phone|bike|food|video|dress|shirt|shoes|pics?|reel|music) (?:is|was) (?:so |pure |straight )?fire\b|"
        r"\b(?:warm |cosy |cozy |nice |small )*(?:fires?|flames?|embers?) (?:in|inside|of) (?:the |a |an |our |my |his |her |their )?(?:fire ?place|hearth|grate|oven|tandoor|chulha|chulah|furnace|lamps?|lantern|candles?|diyas?|heart|belly|angeethi|brazier)\b(?! (?:shop|store|factory|room|house|godown))|\bfire ?places?\b|"
        r"\b(?:candles?|lamps?|lanterns?|diyas?|incense|agarbatti|camphor|gas stove|stove|chulha)(?: \w+)?(?: (?:is|are|was|were))? (?:burning|glowing|alight|smoking)\b|\b(?:smoky|smokey|smoked|smoke|fiery|flame|fire)[ -](?:flavou?r\w*|tast\w+|grilled|roasted|chicken|fish|meat|mutton|prawns?|sauce|biryani|kebabs?|barbecue|cheese|tea|chilli\w*|eyes?|makeup|glass|voice|colou?r\w*|sapphire|opal)\b|"
        r"\bburning (?:sensation|fever|love|incense|candles?|lamps?|fuel|diesel|petrol|money|cds?|passion|midnight|rubber|plastic|camphor)\b|\bsmoke signals?\b|\bburn(?:t|ed) out (?:bulbs?|fuses?|motors?|wires?|from|at work|teachers?|staff)\b|\b(?:he|she|i|we|they) (?:is|am|are|feel|feels) (?:totally |completely |so )?burn(?:t|ed) out\b|\b(?:incense|agarbatti|hookah|pipe|cigar\w*|beed\w+|tobacco) smoke\b|\bglow(?:ing)? (?:skin|reviews?|worms?|sticks?)\b|\b(?:his|her|my|your) (?:speech|words|jokes?|dance|batting|bowling|mood|temper)(?: \w+){0,2} (?:on fire|fire|blazing)\b")
ESCAPED = r"out of control|escap\w+|spread\w*|caught|got away|jumped|unattended"
MID = (r"(?:\s+(?:at|near|in|on|around|by|here|there|plc|area|the|is|are|was|were|has|have|had|been|being|got|now|ab|abhi|already|completely|fully|totally|finally|all|just|seems?(?: to)?|looks?(?: to)?|appears?(?: to)?|be|pakka|definitely|(?:that |which )?(?:we|you|i|they) (?:saw|reported|mentioned|called about|told you about)|that|"
       r"seen|reported|earlier|went|gone|burn(?:ed|t)|died|cell|grid|hai|pe|la|mein|me|lagi|thi|to|toh|itself|by itself|successfully|safely|long|dead|\d+ ?(?:percent|per cent|%)|puri|poori|tarah|bilkul|(?:brought |got )?under control and|for good|properly|thankfully|luckily|fire|ella+m|sab))*?")
END = r"(?=\s*(?:$|[.,;!?)]|now\b|from\b|at\b|here\b|plc\b|and\b|but\b|hai\b|thanks|so\b|sir\b|no\b|only\b|just\b|shayad\b|not\b|\d))"
DONE = rf"(?:extinguished|killed(?= (?:by|off)\b|\s*$)|gone cold|sha+nt ho \w+|doused|quenched|put out|snuffed out|dead{END}|gone(?<!all gone){END}|(?:finished|no more|ended|khatam){END}|bujh (?:ga|chu)\w+|bujhi hui|bujha di\w*|ana(?:i?ndh|i?nth|i?nj|ich|ch|indu)\w*|mudi(?:n|chu)\w+|po(?:a|yi|i)?(?:ch+u|d+uchu)\w*)"
WENT_OUT = r"out\b(?!\s*(?:of|there|near|by|past|towards?|again|in|on)\b(?! (?:its|their|it is) own))"
VERB = r"(?:is|are|was|were|has|have|been|went|gone|now|completely|fully|totally|finally|already|burn(?:ed|t)|died|seems?|looks?|appears?|pakka|definitely|be|all)"
HEARD = r"\b(?:report\w*|told|heard|thought|said|says?|saying|call\w* about|rumou?r|suspected|supposed|alert|claimed|there was|there were|was|were|had|earlier|yesterday)\b"


def sense(m):
    """flames, smoke, burnt or clear; 'none' when nobody reports a sighting; 'ask' when the words contradict; None when the rules do not know."""
    s = " " + re.sub(r"\s+", " ", re.sub(r"[\"“”()\[\]{}<>|*]", " ", m)).strip()
    s = re.sub(r"\b(?:oh|omg|god|ayyo|aiyo|aiyyo|please|god oh)[ ,]*no\b", " ", s)                                # a cry, not a denial
    if re.search(rf"\bno no {FIRE}", s): return "flames" if re.search(r"\bhelp|please|come|hurry|fast\b", s) else "ask"
    s = re.sub(rf"\b(?:if|how is|why is|tell me) (?:that|this|it)(?: is)? not (?:a |an )?(?:real |big )?{FIRE}|\bis (?:that|this|it) not (?:a )?{FIRE}(?=[^.]*\?)", " fire ", s)          # "if that is not a fire, what is"
    s = re.sub(r"\bnot (?:\w+ )?(fire|smoke|flame)[ -]free\b", r"\1", s)
    test = re.search(r"\b(?:mock|dummy|practi[cs]e (?:run|message|call|session)|drill(?:s|ing)?(?! (?:sergeant|machine|bit|master|instructor|hall|ground))|rehearsal|simulat\w+|(?:an|training|fire|only an?|just an?) exercise|exercise(?: only|[:,.! ]*exercise|:)|(?:this is|just|only) (?:a )?test\w*|(?:is|was) (?:only |just )?a test|test (?:message|report|only|msg|run|call)|testing)\b", s)
    if test and not re.search(r"\b(?:not|no|nt|isn't)(?: just| only)? (?:a |an |any )?(?:fire )?(?:mock|drill|rehearsal|simulation|exercise|test)|\b(?:real|actual|genuine|serious(?:ly)?)\b|(?:drill|exercise|test) (?:is |was )?(?:over|finished|cancel\w+|done|ended)|(?:during|after|before) (?:the |a |our )?(?:fire )?(?:drill|exercise|test)", s): return "none"
    if re.search(rf"\b(?:need|send|want|rush|call|get|require)\b[^.,;]{{0,25}}\bfire ?(?:engine|truck|tender|brigade|crew|service|fighters|men|team)s?\b", s) and not re.search(r"\bnot? (?:need|send|call)|no need", s): s += " . fire"
    s = re.sub(r"\b(?:trees?|forest|hill\w*|slope|grass|bush\w*|houses?|huts?|roof|everything|jungle|shola|estate|leaves|branches|bamboo|eucalyptus|pines?|plants?|field|barn|shed)(?: \w+){0,2}? (?:goes|go|went|gone|going|shot|shooting) up (?:like|in|as if)\b", " fire ", s)
    s = re.sub(r"\b(?:wi-?fi|mobile|tourist|internet|photo|malaria|covid) hot ?spots?\b", " ", s)
    kinder = re.search(ESCAPED, s)
    if not kinder: s = re.sub(KEPT, " thing ", s)
    for q in MASK: s = re.sub(q, lambda x: " fire " if kinder and re.search(r"camp|bon|controlled|planned|prescribed|cooking|kitchen|stove|barbe|bbq", x[0]) and "crew" not in x[0] and not re.search("engine|truck|exting", x[0]) and re.search(r"fire|burn", x[0]) and x[0].strip() != "fire camp" else " thing ", s)
    s = re.sub(rf"\b(?:not|no longer) (?:just|only|merely) (?:a |some )?{SMOKE}", " fire ", s)                      # more than smoke
    s = re.sub(r"\bburning smell\b|\bsmell of (?:something )?burning\b", " smoke ", s)
    if re.search(SMOKE, s): s = re.sub(rf"{FIRE} (?:\w+ )?theriya(?:la|dhu|le)\b|{FIRE}(?: is)? not (?:yet )?(?:seen|visible)\b", " denied ", s)
    # only talked about: questions, conditions, forecasts, rules, history
    s = re.sub(rf"\b(?:nobody|no ?one|not|none)(?: \w+){{0,2}}? (?:know|knows|say|tell|sure) (?:if|whether) (?:it is |there is |that is |this is )?(?:a |any |real )?{FIRE}", " maybefire ", s)
    s = re.sub(rf"\b(?:no idea|do not know|not know|unsure) (?:if|whether) (?:it is |there is |that is |this is )?(?:a |any |real )?{FIRE}", " maybefire ", s)
    s = re.sub(rf"{FIRE}(?: at)? plc out(?=[ .,;]+(?:the )?(?:crew|team|we|all|everyone)(?: is| are)? (?:pack\w*|return\w*|leav\w*|going|coming back|heading|back))", " ended ", s)
    if re.search(SMOKE, s): s = re.sub(rf"{FIRE} (?:is )?(?:unlikely|not likely|doubtful|unconfirmed|not confirmed)\b", " maybefire ", s); s = re.sub(rf"\bis (?:it|that|this) (?:a |any |real )*{FIRE}(?=\s*\?)", " maybefire ", s)
    whose = r"(?![^.,;!?]*\b(?:we|us|my|our|help|coming|comes?|send|sending|stop|save|put out|nobody|no one)\b)"       # "why is no one coming to the fire" is a call for help
    s = re.sub(rf"(?:^|(?<=[.,;!?])) *(?:and |so |sir |ok |hello |please )?(?:who (?:reported|saw|started|lit|called|told|sent|made|is|was|has)|when (?:was|did|is|were|will)|how (?:big|far|old|bad|large|long|close|did|is|was|many|much|serious)|what (?:is(?! that| this)|was(?! that)|time|caused|started|about|happened|kind|type)|where (?:is|was|did|exactly)|whose)\b{whose}[^.,;!?]*{ANY}[^.,;!?]*\?", " talk ", s)
    s = re.sub(rf"\bwhat\b(?: \w+){{0,3}} if (?:plc|it|there (?:is|was|were)|we (?:had|have|get|got)|(?:the |a |this |that )?(?:\w+ )?(?:forest|hill|village|jungle|house|place|area))?(?: at plc)?(?: \w+)? ?{SOFT}(?:{ANY}|{ASH}|burns?|catches|caught)[^.,;!?]*", " talk ", s)
    s = re.sub(rf"(?<!as )\b(?:if|when|suppose|imagine) (?:plc|it) (?:ever |also )?(?:burns?|burned|burnt)\b|\b(?:would|could|might) have (?:been )?(?:{ASH}|{ANY})", " talk ", s)
    s = re.sub(rf"\b(?:teach(?:ing|es)?|educat\w+|explain\w*|lecture\w*|tell (?:us|me)|read\w*|stud(?:y|ied|ying)|essay|quiz|project|drawing|poem|song|joke|dream\w*)(?: (?:us|me|them|him|her|kids|children|students|people|the \w+))?(?: at plc)?(?: more)? (?:about|on|of) (?:how )?{SOFT}{ANY}", " talk ", s)
    s = re.sub(rf"\b(?:stud(?:y|ied|ying)|teach(?:ing|es)?) {SOFT}{ANY}|\bexplain\w* {SOFT}{ANY} (?:to|for)\b|\bis it (?:only |just )?{SOFT}{ANY} or {SOFT}{ANY}[^.,;!?]*\?", " talk ", s)
    if not re.search(r"\?[^?]*\b(?:help|come|hurry|send|please)\b", s): s = re.sub(rf"{ANY}(?: (?:at|near|in) plc| plc)? *\? *(?:no|nope|none|not at all|nothing|nahi|illa)(?=\s*(?:$|[.,;!]|nothing\b))", " denied ", s)
    s = re.sub(rf"\b{SMOKE[:-1]}\w*il+a\b)[ ,]*(?:and )?(?:thee|neruppu?)y?um il+a\w*", " denied ", s)                    # Tamil: "no smoke, no fire either"
    s = re.sub(rf"\b(?:not|no idea)(?: \w+)? (?:say|sure|tell|know|certain|idea) (?:if|whether) (?:it is |there is |that is |this is )?(?:a |any |real )?{FIRE}", " maybefire ", s)
    for q in (rf"\b(?:should|must|shall|do|does) (?:i|we)(?: (?:need|have) to)? (?:report|call|worry|inform)\w*(?: \w+)? {SOFT}{ANY}|\bcan {SOFT}{ANY} (?:start|happen|break|occur)", rf"\b(?:suppose|imagine|assume|assuming|pretend)(?: that)?(?: there is)? {SOFT}{ANY}", rf"\b(?:check|confirm|verify|find out|let me know|let us know|need to know|want to know|tell me|tell us|ask\w*|wonder\w*) (?:if|whether) [^.,;!?]{{0,25}}?{ANY}", rf"\bwhat is (?:the )?(?:\w+ )?(?:status|situation|condition|update)\b[^.,;!?]*{ANY}", rf"\bcan (?:we|i)\b[^.,;!?]*\b(?:light|make|start|have) {SOFT}{ANY}", rf"\b(?:which|what) (?:cell|place|area|grid) (?:has|is|have) (?:on )?{SOFT}{ANY}[^.;!]*\?", rf"\b(?:has|have|did) (?:you|any ?one|any ?body|some ?one) (?:called|complained|told|asked|heard|informed)(?: \w+)? about {SOFT}{ANY}", rf"(?<!as )\b(?:if|when|in case) plc (?:ever )?(?:catches|gets|is on|starts) {ANY}", rf"\b(?:hop(?:e|ing)|pray\w*|wish)\b(?: \w+){{0,3}}? (?:no|never|not) (?:a )?{SOFT}{ANY}", rf"{ANY} (?:can|could|may|might) (?:easily |always )?(?:start|happen|break out|occur)", rf"\b(?:a|any) {ANY}(?: (?:at|near|in) plc)? would\b", rf"\b(?:can|could|will) (?:you|u|someone|anyone) (?:please )?(?:confirm|verify)\b[^.,;!?]*{ANY}[^.,;!?]*\?", rf"\bare you the (?:one|person|man|guard) who\b[^.,;!?]*{ANY}", rf"\bwhich (?:cell|place|area|grid|side) (?:is|has) (?:on )?{SOFT}{ANY}", rf"\bis (?:it|plc|this)(?: \w+)? (?:safe|free) (?:from|of) {SOFT}{ANY}[^.!]*\?", rf"\bhow (?:do|does|can) (?:\w+ )?(?:fires|{SMOKE}) (?:start|spread|begin|happen)", rf"{ANY} (?:update|news|status|details|info)\b[^.!]*(?:\?|please)", rf"{ANY}[^.,;!]{{0,20}}\b(?:true or false|real or (?:fake|not)|fake or real|true or not)\b", rf"\bwhat (?:do|does|would) {SOFT}{ANY}[^.,;!?]*\blook like\b", rf"\b(?:avoid|stop|quit|ban\w*) (?:light|mak|start|burn|sett)ing {SOFT}{ANY}", rf"\bthe (?:19|20)\d\d (?:forest |bush )?{ANY}", rf"\bagar\b[^.,;!?]{{0,30}}{ANY} (?:lage|lagi|lag|ho|dikhe|dikhi|aaye|aa jaye|fail\w*)\b", rf"\bjust asking\b[^.;!]*{ANY}|{ANY}(?: at plc)? or not\b", rf"\b(?:could|might|can|will) there be {SOFT}{ANY}", rf"(?:^|[.,;!?]) *(?:did|has|have|is|was) (?:the |that |this )?(?:fires?|flames?|smoke)\b(?! (?:department|control))[^.,;!?]*\?", rf"\bwill (?:the |that |this )?{ANY} (?:reach|come|spread)[^.,;!?]*\?", rf"\breport (?:any |all )?{ANY}[^.,;]* if\b", rf"(?<!why )(?<!how )\b(?:is|are|was|were) there (?:still |really |actually |ever )?{SOFT}(?:some )?{ANY}(?: (?:or|and) {ANY})?", rf"\b(?:is|are) (?:plc|it|anything|something)(?: \w+)? (?:on fire|burning)(?=[^.!]*\?)", rf"(?:^|[.,;!?]|\bhi|\bhello|\bsir|\bguys) *any(?: ?one| ?body|thing)?(?: (?:see\w*|saw|seen|notic\w+|spot\w*|smell\w*|report\w*|got|there|know\w*|about|of))* {SOFT}{ANY}(?: (?:or|and) {ANY})?",
              rf"\b(?:do|does|did|can|could|has|have) (?:you|u|we|any ?one|any ?body|some ?one|some ?body|they)(?: guys| all| people)? (?:see|seen|saw|spot\w*|smell\w*|notic\w+|report\w*|find|found|have|know (?:of|about)|check\w* for) {SOFT}{ANY}", rf"\bkya [^.,;!]*{ANY}[^.,;!]*\?|{ANY}(?: lagi)?(?: hai)? kya\b|{ANY}[^.,;!?]{{0,30}} irukk?(?:a+|iradha|iratha)\b",
              rf"(?<!sure )(?<!know )(?<!tell )(?<!as )(?<!see )(?<!certain )(?<!say )\b(?:if|in case|when(?:ever)?|unless|agar) (?:(?:there is|there are|there was|of|you|u|we|they|i|he|any ?one|any ?body|some ?one|see|sees|spot|spots|smell|notice|find|finds|get|have) )+{SOFT}{ANY}",
              rf"(?<!as )\b(?:if|in case|when|unless|once|agar) (?:the |that |this |any |a )?{ANY} (?:reach|spread|come|get|cross|jump|start|break|broke|grow|mov|hit|enter|is seen|is spotted|lag)\w*", rf"{ANY}(?! (?:at|near|in) plc)(?: \w+){{0,3}}? (?:may|might|could|will|would|can|going to|expected to|likely to|about to|shall)(?: \w+)? (?:reach|spread|arrive|hit|cross|come|get|enter|touch|burn|destroy|go)\w*(?: \w+){{0,2}}? plc",
              rf"\b(?:check|look|watch|search|scan|monitor|inspect|patrol|lookout|alert)\w*(?: \w+){{0,4}}? for {SOFT}{ANY}(?: (?:or|and) {ANY})?", rf"\b(?:risk|danger|chances?|threat|possibility|prevent\w*|avoid\w*|protect\w* (?:it |us )?(?:from|against)) (?:of )?{SOFT}{ANY}", rf"\bis it true (?:that )?(?:there is |of )?{SOFT}{ANY}", rf"\b(?:how (?:do|can|should) (?:i|we|you|one)|how to|what to do|what (?:should|do|can) (?:i|we) do)\b(?![^.,;!]*\b(?:put|stop|control|fight|kill)\b)(?:(?!\b(?:and|but|there)\b)[^.,;!]){{0,25}}\b(?:a|any|in|of|during) {ANY}",
              rf"\b(?:practi[cs]\w*(?= for)|learn\w*|prepar\w*|teach(?:ing|es)?|lesson|class|lecture|talk|train\w*|speech|poster|film|book|story)(?: (?:competition|contest|book|class))? (?:for|about|on) (?:possible |potential )?{SOFT}{ANY}", rf"\bpracti[cs](?:e|es|ing) {SOFT}{ANY}", rf"\breport (?:any|all) {ANY}", rf"\bwill be {SOFT}{ANY}",
              rf"\b(?:do not|never|please do not|not allowed to) (?:light|start|make|lit|set)(?: up)? {SOFT}{ANY}|{ANY} (?:is |are )?(?:strictly |not )*(?:allowed|prohibited|banned|permitted)|\bno {ANY} (?:is |are )?(?:allowed|permitted)|\b(?:light|lit|start|started|make|made|making|lighting) (?:a |the |some )?(?:small )?fire (?:to|for) (?:cook|tea|food|chai|warm)\w*",
              rf"\b(?:old|last year is|last year's|historic\w*|previous|past) (?:forest |bush )?(?:fires?|flames|{SMOKE})", rf"(?:{ANY}|{ASH})(?:(?! like| since| than| as| worse| bigger| and| but| so| because| my| our)[^.,;!?]){{0,40}}\b(?:last (?:year|month|summer|season)|\d+ (?:years?|months?) (?:ago|back)|(?:years|months) ago|tomorrow|next (?:week|month|year|summer|winter|season)|(?:in|from|of) (?:19|20)\d\d|in (?:the )?(?:summer|winter|dry season|hot season))\b", rf"\b(?:movie|film|cinema|drama) (?:\w+ )?{ANY}|{ANY}(?:(?! as | like )[^.,;]){{0,20}}\b(?:movie|film|drama) (?:scene|set|shoot\w*)"):
        s = re.sub(q, " talk ", s)
    # denied: "no fire", "do not see any smoke", "nothing burning", "aag nahi hai", "thee illa"
    big = r"(?!\s*(?:is |was )?(?:like|so|spread\w*|moving|growing|coming|such|this|(?:bigger|higher|taller|worse|larger|hotter|stronger) than|has ever|except|other than|apart from|but at|anywhere but|anywhere except|outside|out|down|but (?:\d|many|several))\b)"
    look = r"(?:see|seen|seeing|saw|find|found|notic\w+|spot\w*|smell\w*|observ\w+|detect\w*|have|got|get)(?: (?:or|and) (?:see|smell|hear|find))?"
    plain = r"(?=\s*(?:$|[.,;!?:/&]|(?:at|near|in|on|around|here|there|from|any|now|since|or|and|nor|today|so|yet|plc|but|for|inside|over|this|till|until|while|when|after|by|sir|only|just|only|no|\d)\b))"; away = r"(?: any ?more| now| anywhere)"
    for q in (rf"(?<!not )\b(?:free (?:of|from)|clear of|safe from) {SOFT}{ANY}(?: (?:and|or) {ANY})?", rf"\bnothing(?: (?:is|was|here|there|(?:at|in|near) plc|currently|seen|found|now|left|visible))* (?:on fire|burning|burnt|burned|{SMOKE})|\bnone(?: \w+)? (?:burning|on fire)", rf"\bno (?:trees?|grass|bush(?:es)?|forest|leaves|vegetation|plants?|houses?|huts?|buildings?|branches)(?: (?:is|are|was|seen|here))* (?:on fire|burning|burnt)",
              rf"\b(?:not|never)(?: (?:really|even|actually|currently|yet|ever|to|been|able|able to|could|properly))* {look} {SOFT}{ANY}{plain}{big}", rf"\b(?:not|never)(?: \w+)? {look} (?:the |that |this ){ANY}(?: at plc| here| there)?{away}", rf"\b(?:nobody|no ?one|none of us)(?: \w+)? {look} {SOFT}{ANY}{plain}{big}",
              rf"\b(?:not|never|no longer)(?: (?:really|even|yet|currently|actually|any|a|an))* {SOFT}{ANY}{big}", rf"\b(?:no|zero|without|nil|neither|negative(?: on| for)?|free (?:of|from)|(?<!not )clear of|safe from|absence of) (?:such )?{SOFT}{ANY}(?!-?free){big}", rf"(?<!not )\b(?:fire|smoke|flame)[ -]free\b", rf"{ANY} *[:=-]? *(?:none|nil|negative|zero|no)(?=\s*(?:$|[.,;!]))",
              rf"\bna (?:to |hi )?{ANY}(?: hai| dikh\w*)?,? (?:aur )?na (?:hi )?{ANY}", rf"\bnot (?:think|believe|feel)(?: that)? there (?:is|was|are) {SOFT}{ANY}{plain}", rf"{ANY}{MID} no longer (?:visible|seen|burning)", rf"\bkoi (?:bhi )?{ANY}(?: \w+)? nahi\b(?=\s*(?:$|[.,;!?]|\d|(?:hai|hain|tha|thi|dikh\w*|dekh\w*|lag(?:i|a)?|mil[aei]|plc|pe|mein|yahan|bhai|sir)\b))", rf"\bkuch? (?:bhi )?nahi (?:jal|dikh)\w*(?: rah\w+)?|\bab (?:to |toh )?nahi jal rah\w+|\bjal nahi rah\w+|\beriya(?:la|ve illa|dhu)\w*", rf"{ANY}(?: (?:bhi|bilkul|abhi|ab|to|toh|kahin|yahan|wahan|yaha|waha|idhar|udhar|pe|par|mein|me|plc|la|at|ippo|inga|inge|anga|ange|ethum|onnum|ethuvum|edhuvum|hi|dikhi?|dikha|rahi|raha|lagi|laga|near))* (?:(?:nahi|nahin|nhi|nai)\b(?=\s*(?:$|[.,;!?:]|\d|(?:hai|hain|tha|thi|dikh\w*|dekh\w*|lag(?:i|a|e)?|mil[aei]|jal\w*|plc|abhi|ab|pe|par|mein|aur|na|koi|kuch|sirf|only|just|bas|lekin|magar|but|and|or|min|bhai|sir|saab|ji|hi|bhi|kahin|yahan|wahan|yaha|anywhere|here|there|now|pakka|shayad|sure|not|no|bilkul|confirm\w*|definit\w*|raha|visible|seen|smok\w*|dhu\w*|aag|fire|flames?|denied|talk|the|at|near|i|we)\b))|(?:illa\w*|ilai|ilaa|kidaiya\w*)\b)"):
        s = re.sub(q, lambda x: " denied " + " ".join(re.findall(r"\b(?:plc)\b", x[0])) + " ", s)
    link = rf"denied(?: (?:at|near|in|plc|here|there|seen|visible|anywhere))*\s*(?:,?\s*(?:or|nor|and no|&|/)(?: even| any)?|\s+(?=no\b))\s*(?:no )?{SOFT}{ANY}{big}"
    s = re.sub(rf"denied\s*,\s*{ANY}(?=\s*,?\s*(?:or|nor)\b)", "denied ", s)
    for _ in range(3): s = re.sub(link, " denied ", s)
    s = re.sub(rf"\b(?:not|never|nothing|no)(?: \w+)? {ASH}", " denied ", s)
    s = re.sub(rf"{ANY}(?: (?:at|near|in) plc)?(?: (?:we|i|you|they) (?:saw|reported))? (?:turned out(?: to be)?|was|were|is|are)(?: only| just| some| a| the| actually)*(?: morning| evening| thick| low)? (?:mist|fog|dust|clouds?|steam|sunset|sunlight|(?:\w+ )?(?:flowers?|leaves|lights?|flags?|cloth|saree|bulbs?|reflections?|paint|kites?|balloons?|lanterns?))(?=\s*(?:$|[.,;!]))|(?<!not a )(?<!no )\bfalse alarm(?: \w+)?[ ,]+(?:the|that|this) {ANY}(?![^.;!]*\b(?:real|now|still|big)\b)", " denied ", s)
    if "denied" in s: s = re.sub(rf"{ANY} no(?= (?:uncle|sir|madam|bro|anna|bhai|brother|aunty|amma|boss|da|ya|yaar|guys)\b)", " denied ", s)
    if re.search(rf"{SMOKE}|{ASH}", s): s = re.sub(r"\bafter (?:the |that |a |last )?fire\b(?! (?:start|broke|spread|jump|cross|reach|came|got|is|was))", " ", s)
    s = re.sub(rf"\bnot (?:\w+ )?(?:find|locate) (?:the|that|this) {ANY}", " denied ", s)
    # put out, unless the same clause doubts it: "nobody can say the fire is out", "wait until the fire is out"
    s = re.sub(rf"{ANY}{MID} (?:does not exist|do not exist|did not exist|no longer exists?)|{ANY}{MID} (?:never happened|never existed|is not real)", " denied ", s)
    s = re.sub(r" +", " ", s); ground = re.search(ASH, s); unsure = r"\b(?:not|never|nobody|no ?one|none|until|till|before|unless|if|hope|hoping|wish|pray\w*|when|once|wait\w*|doubt|pretend\w*|cannot|far from|make sure|ensure|unsure)\b(?!,)"
    ended = lambda x: x[0] if re.search(unsure, re.split(r"[.,;!?]|\bbut\b|\band\b", x.string[:x.start()])[-1]) else " ended "
    s = re.sub(rf"{FIRE}{MID}\s+{DONE}(?! of)|{FIRE}(?=(?:\s+\w+){{0,9}}?\s+{VERB}\b){MID}\s+{WENT_OUT}|{FIRE}(?<!burning)(?<!blazing)(?<!on fire) out(?=\s*(?:$|[.,;!]|now\b|completely\b|hai\b|aagi|lagta|shayad|pola|ho ga))|{FIRE}{MID} (?:is|was|are|were)(?: \w+)? over(?=\s*(?:$|[.,;!]|now\b|at\b))(?<!all over)|{FIRE}{MID} (?:not|no longer) (?:there|here|active|alive|present|at plc)\b", ended, s)
    s = re.sub(rf"{FIRE}(?: (?:at|near|in) plc)? (?:is|are|was|were) (?:now )?denied", " ended ", s); s = re.sub(rf"{SMOKE}{MID}\s+(?:cleared|gone{END}|stopped)", " denied ", s)
    s = re.sub(rf"(?<!not )(?<!never )\b(?:stopped|finished|quit) burning|burning has (?:now |finally )?(?:stopped|ended)|{FIRE} over now", " ended ", s)
    if ground and not re.search(r"\b(?:still|moving|spreading|again|now burning|coming|help)\b", s): s = re.sub(rf"(?:\ba |\bthe )?{FIRE} (?:was|were|had been|has been|must have been)(?: \w+)? (?:here |there )?(?:before|earlier|once|already)|(?:have been|had been|was) (?:a |some )?{FIRE} (?:here |there )?(?:before|earlier|once)|{FIRE} (?:has |had )?(?:ate|eaten|took|taken|destroyed|consumed|swept|finished|swallowed) (?:everything|it all|all|the whole)", " ended ", s)
    if ground: s = re.sub(rf"{FIRE} out\b(?! of| there| near)|{FIRE} over(?=\s*(?:$|[.,;!]))|{FIRE} (?:has |had )?(?:already )?(?:passed|moved on|went through|gone through)", " ended ", s)
    held = r"(?!\s*(?:not|never|can|could|must|should|need|will|to|please|help|cannot|would|may|might)\b)"
    s = re.sub(rf"\b(?:we|i|they|he|she|crew|team|guards?|rain|villagers?|men|boys|have|has|just|already|finally|locals|people|thing){held}(?: managed to)?(?: (?!not|never|can|could|must|should|need|will|to|would|may|might)\w+)?? (?:put|stamped|beat|got|get)(?:(?<!got)(?<!get) out (?:the |that |this |all )?(?:small |whole )?{FIRE}| (?:the |that |this |all )?(?:small |whole )?{FIRE}(?: (?:at|near|in) plc| here)? out)(?! of)", " ended ", s)
    s = re.sub(rf"(?<!not )(?<!never )(?<!be )(?<!to )\b(?:extinguished|doused|quenched|controlled and doused) (?:the |that |this |all )?(?:\w+ )?{FIRE}", " ended ", s)
    s = re.sub(rf"{ANY}{MID}(?: a| just a| only a)* (?:false alarm|mistake|rumou?r|hoax|fake)|(?<!not a )(?<!no )\bfalse alarm(?: (?:about|of|for|on|regarding))? (?:the |a |that )?{ANY}", " denied ", s)
    # "it is out now", "it was only dust" cancel what came before; "it is back" brings it to life again
    x = None
    for x in re.finditer(rf"(?:[.,;!?]|\b(?:but|and|now|then|par|lekin|so|aana)\b)\s*(?:(?:it|this|now|ab)\b{MID}\s+(?:{DONE}|(?:is|was|are|were|been|now|went|completely|fully|all|burn(?:ed|t)|already|finally) {WENT_OUT})|(?:it |that |this )?(?:is |was |were )?not true|(?:it|that|this) (?:is|was|were)(?: only| just| actually)?(?: some| the| a)? (?:mist|fog|dust|clouds?|steam|sunset|sunlight)\b|(?<=but) (?:only|just)(?: some)? (?:mist|fog|dust|clouds?|steam)(?=\s*(?:$|[.,;!]))|(?:it |that |this )?(?:is |was )?(?:(?:turned out (?:to be )?)?(?:a )?false alarm)|(?:we|i|they|crew|villagers?|rain|guards?|he|she)(?: (?:have|has|had|already|finally|quickly|managed to))* (?:put|stamped|got|beat|snuffed) it out\b(?! of)|(?:already )?bujh ga\w+|(?:already|fully|completely) burn(?:t|ed) out|(?:completely |fully |now |already |totally |finally )?(?:extinguished|doused){END})", s): pass
    if x:
        how = " denied " if re.search(r"dust|mist|fog|cloud|steam|sun|true|alarm", x[0]) else " ended "; s = re.sub(ANY, how, s[:x.start()]) + how + s[x.end():]
    y = re.search(rf"{HEARD}[^.;]*{ANY}|{ANY}[^.,;]*{HEARD}", s); z = y and re.search(r"(?:[.,;!?]|\bbut|\band|\bnow)\s*(?:it is |its |there is |there was |found |i found |we found |saw |now |all |absolutely |i see |we see |i saw |we saw |i can see |could find )*(?:none|nothing(?: there| here| found| now| at all| at plc| denied)?|all clear|clear(?: now)?|denied)\s*(?:there|here|now|at all|at plc|plc)?\s*(?=$|[.,;!])", s[y.end():])
    gap = z and s[y.end():y.end() + z.start()]
    if z and not re.search(r"\b(?:no|not|without|need\w*|help|send|come|hurry|please|water)\b", gap) and (re.search(r"there|found|denied|clear|none", z[0]) or re.search(r"went|check|look|reach|but", gap + z[0])): s = re.sub(ANY, " denied ", s[:y.end() + z.start()]) + " denied " + s[y.end() + z.end():]
    if "ended" in s and re.search(r"\b(?:is|are) (?:still )?not (?:yet |fully |completely )*out\b|\b(?:it|they|this|that) (?:is|are|has|have) (?:still |really )?not(?=\s*(?:$|[.,;!]|plc))|\b(?:it|ended|they|this)(?: \w+){0,3} (?:is|are|has|have|came|come)(?: come| now)* back\b|\b(?:but|and|now|is|are)(?: \w+)? back\b|(?<!not )\b(?:re-?ignit\w+|re-?start\w*|re-?kindl\w+|flar(?:ed|ing) up|(?:start\w*|lit|up|broke out|alive|going) again|still (?:going|alive|active|spreading|on|there))\b|\bagain (?:started|start|up)", s): return "flames"
    if re.search(rf"\b{FIRE}\b", s): return "ask" if re.fullmatch(rf"[^a-z]*(?:the )?{FIRE} (?:at |near )?(?:plc )?out(?: at plc)?[^a-z]*", s) else "flames"
    if re.search(rf"\b{SMOKE}\b", s): return "smoke"
    if "maybefire" in s: return "flames"
    if re.search(rf"\b{ASH}\b", s): return "burnt"
    s = re.sub(r"\b(?:mausam|aasman|rasta|sadak|road|sky|weather)(?: \w+)? saaf\b", " ", s)
    t = re.sub(r"\b(?:road|path|way|sky|view|route|track|trail|weather|air|signal|visibility|line|area map)(?: \w+)?(?: (?:is|are|looks?|all|now|seems))* clear|\bclear (?:view|sk\w+|path|road|picture|day|signal|weather|air|water|idea)|\bnot (?:\w+ )?clear", " ", s)
    quiet = re.search(r"\bdenied\b|\b(?:all|everything|sab|ella+m) (?:is )?(?:clear|quiet|fine|normal|ok|okay|safe|good)\b|\bplc(?: (?:is|was|were|looks?|looked|seems|now|area|pe|la|all|abhi|ab|ippo|bilkul|mein|totally|completely))* (?:clear|quiet|normal|safe|fine|saaf)\b|\bsaaf (?:hai|tha|hi)\b|\bno heat\b|\bvegetation (?:is )?(?:healthy|green|fine)|\b(?:clear|quiet) (?:at|in|near|on|here|now|plc)\b|\bfalse alarm|\b(?:found|saw|seen) none\b|\bnone (?:found|seen)\b|(?:^|[.,;!]) *clear(?=\s*(?:$|[.,;!]))|\bnothing(?=\s*(?:$|[.,;!]|here|there|at|seen|found|to report|visible|unusual|happening|in|around|plc))|\bkuch? (?:bhi )?nahi\b(?! bach)|\bonnum\w* ill\w*|\bethuvum ill\w*", t)
    if "ended" in s: return "ask" if re.search(r"\b(?:is|are|(?<!\bi )was) (?:false|wrong|a lie|lies|not true|not correct|untrue)\b|\blying\b|jhoot", s) else "burnt"
    if quiet: return "ask" if re.search(r"\b(?:is|are|(?<!\bi )was) (?:false|wrong|a lie|lies|not true|not correct|untrue)\b|\blying\b|jhoot", s) else "clear"
    if "talk" in s and re.search(r"\b(?:it|they|flames?) (?:is|are) (?:getting|growing|spreading|still|bigger|huge|coming|very)\b", s): return "flames"
    return "none" if re.search(r"\btalk\b|\bthing\b", s) else None


DOUBT = (r"\bnot (?:\w+ ){0,3}?(?:sure|certain|confirmed|positive|clear (?:if|whether|what))|\bn[o0]?t sur|\bunsure|\b(?:maybe|perhaps|possibly|probably|shayad|dunno|unconfirmed|doubtful)\b|\bmight\b(?! (?:\w+ )?(?:reach|spread|cross|come|get|hit|burn))|\b(?:could|may|might) be\b|\bhard to (?:see|tell|say|make|judge|know)|\b(?:can|could|do|did) not (?:\w+ )?(?:tell|say|be sure|see (?:well|clearly|properly|much)|know|make out)|"
         r"\bpakka nahi|sure (?:nahi|illa|ila)|\btheriya(?:la|dhu|le)|\bno idea|\bpata nahi|sandeham|\bi think\b.*\bmight|galat")
CERTAIN = r"\bsure\b|\bsurely|definit|\bdefin|(?<!please )(?<!to )\bconfirm(?:ed|ing)?\b|\bcertain\b|\bpakk[ai]\b|100 ?%|\bclearly\b|\bno doubt|\bwithout (?:a |any )?doubt|\bpositive\b|\bfor real\b|guarantee|nichaya|kandip+a|\bbilkul\b|\bswear\b"


def sure(m):
    m = re.sub(r"\bmake sure\b", " ", m)
    return "low" if re.search(DOUBT, m) else "high" if re.search(CERTAIN, m) else None


def says_fire(m):
    """True when some fire in the message is left after every 'no', 'out', question and drill is accounted for."""
    return sense(place(tidy(m))[1]) == "flames"


def parse(msg):
    """Offline rule parser, the default. Returns None for anything it cannot place on the map, or that is not a sighting."""
    m = tidy(msg); cell, rest = place(m)
    if cell is None: return None
    o = sense(rest)
    return {"cell": f"C{cell:04d}", "minutes_ago": minutes(rest), "observation": o, "confidence": sure(m) or "medium"} if o in WHAT else None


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
