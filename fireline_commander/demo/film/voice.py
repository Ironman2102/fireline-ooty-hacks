"""Speaks lines.json with Kokoro, a free offline voice (Apache 2.0).  Run with a Python that has kokoro-onnx:  python voice.py MODEL VOICES OUT"""
import json
import re
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE, OUT = Path(__file__).resolve().parent, Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True); k = Kokoro(sys.argv[1], sys.argv[2]); T, t, PRE, POST = [], 0.0, .55, .75
EXTRA = {"spark": 1.6, "title": 2.6, "truth": 1.5, "run": 2.0, "bars": 1.0, "end": 4.0}
track = []
for name, text in json.loads((HERE / "lines.json").read_text())["lines"]:
    parts, a, rate = [], [], 24000
    for s in re.split(r"(?<=[.])\s+", text):                       # sentence by sentence, so that captions and pictures can follow the words
        x, rate = k.create(s.replace("Fireline", "Fire-line").replace("Adaption", "Adaption"), voice="af_heart", speed=.97, lang="en-us"); e = np.flatnonzero(np.abs(x) > .006); x = x[max(e[0] - 400, 0):e[-1] + 1600]
        parts.append([round(sum(map(len, a)) / rate, 3), round(len(x) / rate, 3), s]); a += [x, np.zeros(int(.26 * rate), np.float32)]
    x = np.concatenate(a); d = PRE + len(x) / rate + POST + EXTRA.get(name, 0); T.append({"name": name, "start": round(t, 3), "length": round(d, 3), "say": [[round(PRE + p[0], 3), p[1], p[2]] for p in parts]})
    track += [np.zeros(int(PRE * rate), np.float32), x]; track.append(np.zeros(int(round((t + d) * rate)) - sum(map(len, track)), np.float32)); t += d
sf.write(OUT / "voice.wav", np.concatenate(track), rate); (HERE / "timeline.json").write_text(json.dumps({"scenes": T, "length": round(t, 3)}, indent=1)); print(round(t, 1), "seconds")
for x in T: print(x["name"], x["start"], x["length"])
