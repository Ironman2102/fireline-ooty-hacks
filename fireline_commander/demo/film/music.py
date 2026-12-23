"""Original background music and sound effects for the film, made from plain waves with NumPy (no samples, no licence needed).
Run: python demo/film/music.py OUT   Follows timeline.json, dips under the voice, and mixes everything into OUT/sound.wav"""
import json
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

SR, HERE, OUT = 48000, Path(__file__).resolve().parent, Path(sys.argv[1]); TL = json.loads((HERE / "timeline.json").read_text()); S = {z["name"]: z["start"] for z in TL["scenes"]}; END = TL["length"]
n, rng = int(END * SR) + SR, np.random.default_rng(7); L, wet = np.zeros((2, n)), np.zeros((2, n)); BEAT = 60 / 92; f = lambda m: 440 * 2 ** ((m - 69) / 12)
lp = lambda x, c, o=2: sosfilt(butter(o, c, "low", fs=SR, output="sos"), x); hp = lambda x, c: sosfilt(butter(2, c, "high", fs=SR, output="sos"), x)


def put(x, t, g=1., pan=0., send=.3):
    i = int(t * SR)
    if i >= n or i < 0: return
    x = x[:n - i] * g; a = np.array([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)])[:, None] * x; L[:, i:i + len(x)] += a; wet[:, i:i + len(x)] += a * send


def pad(m, d, bright=900):
    t = np.arange(int((d + 1.6) * SR)) / SR; x = sum(2 * ((f(m) * c * t + rng.random()) % 1) - 1 for c in (.996, 1, 1.004)) / 3 + .5 * np.sin(2 * np.pi * f(m - 12) * t)
    return lp(x, bright) * np.clip(t / 1.3, 0, 1) * np.clip((d + 1.6 - t) / 1.6, 0, 1)


def pluck(m, d=1.1):
    t = np.arange(int(d * SR)) / SR; return (np.sin(2 * np.pi * f(m) * t) + .35 * np.sin(4 * np.pi * f(m) * t) * np.exp(-t * 9) + .12 * np.sin(6 * np.pi * f(m) * t) * np.exp(-t * 16)) * np.exp(-t * 4.2) * np.clip(t / .004, 0, 1)


def piano(m, d=3.2):
    t = np.arange(int(d * SR)) / SR; return sum(np.sin(2 * np.pi * f(m) * k * (1 + .0004 * k * k) * t) * np.exp(-t * (1.1 + .75 * k)) / k ** 1.35 for k in range(1, 8)) * np.clip(t / .003, 0, 1)


def bass(m, d):
    t = np.arange(int(d * SR)) / SR; return np.tanh(1.7 * np.sin(2 * np.pi * f(m) * t)) * np.clip(t / .01, 0, 1) * np.clip((d - t) / .08, 0, 1)


def kick():
    t = np.arange(int(.42 * SR)) / SR; return np.sin(2 * np.pi * (46 * t + 6.5 * (1 - np.exp(-t * 28)))) * np.exp(-t * 8.5)


def noise(d, lo, hi, a, r):
    t = np.arange(int(d * SR)) / SR; return hp(lp(rng.standard_normal(len(t)), hi), lo) * np.clip(t / a, 0, 1) * np.exp(-np.clip(t - a, 0, None) * r)


def boom():
    t = np.arange(int(3.4 * SR)) / SR; return np.sin(2 * np.pi * (34 * t + 9 * (1 - np.exp(-t * 7)))) * np.exp(-t * 1.5) + .35 * lp(rng.standard_normal(len(t)), 260) * np.exp(-t * 4)


def rise(d):
    t = np.arange(int(d * SR)) / SR; x = rng.standard_normal(len(t)); y = np.zeros_like(x); k = len(t) // 24 + 1                  # noise that opens up
    for i in range(24): y[i * k:(i + 1) * k] = hp(lp(x, 400 + 300 * i), 200)[i * k:(i + 1) * k]
    return y * (t / d) ** 2.4


# D minor: Dm, Bb, F, C; two bars each
CH = [(38, (62, 65, 69)), (34, (58, 62, 65)), (41, (60, 65, 69)), (36, (60, 64, 67))]; BAR = 4 * BEAT; t0 = S["title"] + .45
def level(t):                                       # 0 sparse, 1 pulse, 2 driving, 3 full
    return 0 if t < t0 else 1 if t < S["routes"] else 2 if t < S["run"] else 3 if t < S["message"] else 1.5 if t < S["break"] else 2 if t < S["end"] else .5
drone = pad(38, t0 - .3, 330) + .6 * pad(45, t0 - .3, 420); put(drone, 0, .16, 0, .5)
for t, m in ((.6, 74), (2.7, 69), (5.0, 70), (7.2, 65), (S["blind"] + .4, 74), (S["blind"] + 2.6, 72), (S["blind"] + 4.8, 69), (S["blind"] + 7.0, 64)): put(piano(m), t, .17, rng.uniform(-.3, .3), .9)
k, t = 0, t0
while t < END - 1.0:
    root, tri = CH[(k // 2) % 4]; v = level(t + .01); last = t > S["end"] + 5
    if last: root, tri = 38, (62, 65, 69)
    for j, m in enumerate(tri): put(pad(m, BAR, 700 + 420 * v), t, .040 + .008 * v, (j - 1) * .5, .5)
    if v >= 1:
        for b in range(8): put(bass(root, BEAT * .46), t + b * BEAT / 2, .075 + .022 * v, 0, .02)
        seq = [tri[0], tri[1], tri[2], tri[0] + 12, tri[2], tri[1], tri[2], tri[1] + 12]
        for b in range(8 if v < 2 else 16): put(pluck(seq[(b * (3 if v >= 3 else 1)) % 8] + 12), t + b * BAR / (8 if v < 2 else 16), .050 + .012 * v, .55 * np.sin(b * 1.7), .55)
    if v >= 2:
        for b in range(4): put(kick(), t + b * BEAT, .30 if v < 3 else .40, 0, .02)
        for b in range(8): put(noise(.09, 6000, 14000, .001, 60), t + (b + .5) * BEAT / 2, .040, .3, .1)
    if v >= 3:
        for b in (1, 3): put(noise(.28, 900, 7000, .001, 17), t + b * BEAT, .13, 0, .35)
        for b, q in ((0, tri[2] + 12), (1.5, tri[1] + 12), (3, tri[0] + 12)): put(piano(q), t + b * BEAT, .10, -.2, .7)
    if v <= .5: put(piano(tri[0] + 12), t, .16, -.2, .9); put(piano(tri[2] + 12), t + BEAT * 2, .13, .2, .9)
    t += BAR; k += 1
put(rise(2.6), t0 - 2.6, .16, 0, .4); put(boom(), t0, .62, 0, .5); put(rise(1.8), S["run"] - 1.8, .13, 0, .4); put(boom(), S["run"], .36, 0, .4); put(boom(), S["end"] + .3, .42, 0, .5)
for z in ("possible", "trial", "routes", "bars", "message", "break"): put(noise(1.1, 250, 3200, .5, 6), S[z] - .45, .085, rng.uniform(-.4, .4), .5)
tick = lambda m: pluck(m, .5)
for i in range(40): put(tick(86 + [0, 3, 7, 10][i % 4]), S["possible"] + .5 + i * .045, .018, (i % 8 - 3.5) / 5, .5)
Z = {z["name"]: z for z in TL["scenes"]}; tr = Z["trial"]
for q, m in ((1.8, 81), (tr["say"][1][0] + .55, 63), (tr["say"][1][0] + tr["say"][1][1] + .7, 81), (tr["say"][2][0] + .65, 62)): put(pluck(m, .9), S["trial"] + q, .10, 0, .7)
for i in range(12): put(pluck(57, .35), S["routes"] + Z["routes"]["say"][2][0] + .15 + i * .16, .035, rng.uniform(-.5, .5), .3)
put(pluck(81, 1.4), S["routes"] + Z["routes"]["say"][2][0] + Z["routes"]["say"][2][1] * .78, .10, .2, .8); put(noise(.05, 1500, 8000, .001, 90), S["run"] + 1.0, .25, 0, .1)
put(boom()[:SR], S["message"] + Z["message"]["say"][1][0] + 2.65, .16, .5, .3)
crack = np.zeros(n); at = rng.integers(0, n, 5200); crack[at] = rng.standard_normal(len(at)) * rng.random(len(at)) ** 3; fire = hp(lp(crack, 5200), 900) * 1.5 + .010 * lp(rng.standard_normal(n), 480)      # quiet crackle where fire is on screen
env = np.zeros(n)
for z in ("spark", "title", "routes", "run", "message"): env[int(S[z] * SR):int((S[z] + Z[z]["length"]) * SR)] = 1
env = lp(env, 1.2, 1); L += fire * env * .42
r = np.arange(int(2.8 * SR)) / SR; ir = [hp(lp(rng.standard_normal(len(r)), 5200), 180) * np.exp(-r * 2.3) for _ in range(2)]; L += np.stack([fftconvolve(wet[c], ir[c])[:n] for c in range(2)]) * .020
voice, vr = sf.read(OUT / "voice.wav"); g = np.gcd(SR, vr); voice = resample_poly(voice, SR // g, vr // g); voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]; voice = hp(voice, 75); voice *= .125 / np.sqrt(np.mean(voice[np.abs(voice) > .02] ** 2))
talk = lp(np.repeat(np.abs(voice[:n // 480 * 480]).reshape(-1, 480).max(1) > .03, 480).astype(float), 2.2, 1); talk = np.pad(talk, (0, n - len(talk)), mode="edge"); duck = 1 - .72 * np.clip(np.roll(talk, -int(.10 * SR)) * 1.3, 0, 1)
music = L * .62 / np.abs(L).max(); music *= np.clip(np.arange(n) / SR / 1.2, 0, 1) * np.clip((END - np.arange(n) / SR) / 2.6, 0, 1); out = music * duck + voice; out = np.tanh(out * 1.15) / np.tanh(1.15); out *= .89 / np.abs(out).max()
sf.write(OUT / "sound.wav", out[:, :int(END * SR)].T, SR); on, m = talk > .6, (music * duck).mean(0); db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
print("voice", round(db(voice[on]), 1), "dB, music under voice", round(db(m[on]), 1), "dB, music alone", round(db(m[~on]), 1), "dB")
