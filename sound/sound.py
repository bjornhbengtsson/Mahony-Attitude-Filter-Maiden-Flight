"""Soundtrack for the film, cut from CC0 recordings (SFX Kit by Wyzowl, via the npm package sfx-brain-kit).
Same vocabulary as the reference: tight metallic clicks, deep soft impacts, air for camera moves. No drones, no tones.
  python sound.py labels.json top.pos.csv launch.mp4 out.wav [--no-sfx]"""
import sys, os, json, subprocess, numpy as np, pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, sosfiltfilt, iirnotch, filtfilt, fftconvolve, resample_poly
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "labels")); import labels as LB
SR = 48000; J = json.load(open(sys.argv[1])); TAKE, O = J["end"], J["end"] - 35.0; CLIP0, CLIP1, IGN = 1.8, 28.4, 3.86
N = int((TAKE + CLIP1 - CLIP0)*SR); dry, wet = np.zeros((N, 2)), np.zeros((N, 2)); rng = np.random.default_rng(3); used = set()
def flt(x, f, kind, o=3): return sosfilt(butter(o, f, kind, fs=SR, output="sos"), x, axis=0)
def load(n):
    used.add(n); r, x = wavfile.read(os.path.join(HERE, "sfx", n + ".wav")); x = x.astype(float)/(np.iinfo(x.dtype).max if x.dtype.kind == "i" else 1)
    if x.ndim == 1: x = np.stack([x, x], 1)
    return x if r == SR else resample_poly(x, SR, r, axis=0)
def play(n, at, db, rate=1., pan=0., lo=None, hi=None, rev=.0, peak=False, cut=None, fade=.0):
    """at = when it starts, or when its loudest moment lands if peak=True. rate < 1 = slower and deeper."""
    if "--no-sfx" in sys.argv: return              # repo version: launch audio only, no recordings needed
    x = load(n); x = x/np.abs(x).max()
    if rate != 1: i = np.arange(0, len(x)-1, rate); x = np.stack([np.interp(i, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1)
    if hi: x = flt(x, hi, "low")
    if lo: x = flt(x, lo, "high")
    if cut: x = x[:int(cut*SR)].copy(); m = min(len(x), int(.03*SR)); x[-m:] *= np.linspace(1, 0, m)[:, None]
    if fade: m = min(len(x), int(fade*SR)); x[:m] *= np.linspace(0, 1, m)[:, None]**2
    if peak: at -= np.abs(x).max(1).argmax()/SR
    i = int(at*SR)
    if i < 0: x, i = x[-i:], 0
    x = x[:max(N-i, 0)]*10**(db/20)*np.array([np.sqrt((1-pan)/2), np.sqrt((1+pan)/2)])*1.414; dry[i:i+len(x)] += x; wet[i:i+len(x)] += x*rev
# ---- opening: light across the logo
play("boom-hit-soft", .15, -14, .8, rev=.5); play("whoosh-slow-soft", 1.6, -25, .42, hi=2500, peak=True, rev=.4, fade=.3)
play("reverse-whoosh-long-soft", 3.45, -21, .8, peak=True, hi=5000); play("whoosh-slow-soft", 4.5, -20, .55, peak=True, hi=3500, rev=.3)
# ---- parts seating, on the same left-to-right wave the animation uses
pos = pd.read_csv(sys.argv[2]); px = pos["PosX"]; u = ((px - px.min())/(px.max() - px.min())).values
SMALL = ["click-latch-soft", "click-latch-medium", "click-clip-soft", "click-snap-soft", "foley-card-touch", "mechanical-switch-light"]
for ref, q in zip(pos["Ref"], u):
    at = 3.6 + 5.8*(1 - (q*.35 + .10)/1.35) + rng.normal(0, .05); pan = 1.4*q - .7
    if ref[0] in "RCLDQ":
        if rng.random() < .62: play(SMALL[rng.integers(6)], at, rng.uniform(-24, -16), rng.uniform(.95, 1.45), pan, lo=500, hi=13000, rev=.25)
    else: play("mechanical-latch-heavy" if ref[0] in "PB" else "mechanical-switch-light", at, -15 if ref[0] in "PB" else -17, rng.uniform(.8, 1.), pan, hi=11000, rev=.35, peak=True); play("impact-light-soft", at, -25, rng.uniform(.7, .9), pan, rev=.3)
play("impact-deep-soft", 8.85, -11, .85, rev=.45)
# ---- sensors: camera glide, contact closes, soft thump per pulse, typed ticks
for n, (ref, a) in enumerate(J["beats"]):
    play("whoosh-medium-soft" if n else "whoosh-slow-soft", a - .55, -21, .6, peak=True, hi=4500, rev=.3)
    p0 = a - .45; play("mechanical-switch-light", p0, -11, .9, .25, hi=11000, rev=.4); play("digital-static", p0, -30, 1.1, .3, lo=700, hi=6000, cut=.16)
    for m in range(3):
        if p0 + m*1.15 < a + J["hold"] - .2: play("bass-808-short", p0 + m*1.15 + (1.1 if ref == "U1" else 0), -16 - 3*(m > 0), 1. if ref != "U1" else .8, hi=900, rev=.25); play("foley-plastic-slide", p0 + m*1.15 + .02, -36, 1.6, .2, lo=1500, hi=7000)
for i, (at, k) in enumerate(LB.ticks(J["beats"])):
    if k == 0 or i % 3 == 0: play("data-tick" if k else "click-latch-soft", at, (-15 if k == 0 else -21) + rng.uniform(-2, 1), rng.uniform(.95, 1.25), -.35, lo=900, hi=11000, rev=.15)
play("impact-deep-firm", J["beats"][-1][1] - .4, -13, .8, rev=.4)
# ---- board turns upright, sled and bay
play("whoosh-slow-medium", 19.4+O, -15, .42, peak=True, hi=3500, rev=.35); play("bass-rumble-medium", 18.2+O, -20, 1., hi=200); play("mechanical-ratchet-light", 19.2+O, -30, .7, hi=5000, rev=.3)
play("mechanical-lock-light", 20.35+O, -17, .85, hi=7000, rev=.4, peak=True); play("impact-medium-soft", 20.36+O, -16, .7, rev=.4)
play("mechanical-slider-heavy", 22.95+O, -20, .30, hi=3800, peak=True, rev=.3, fade=.5); play("mechanical-lock-heavy", 23.0+O, -12, .8, hi=7000, rev=.5, peak=True); play("impact-deep-firm", 23.02+O, -8, .8, rev=.5)
# ---- airframe closes: each joint gets an inhale, a lock and a floor
play("whoosh-slow-hard", 25.0+O, -18, .4, peak=True, hi=3000, rev=.3)
for at, g, r in ((26.75, -6, .85), (27.35, -7.5, .95), (28.05, -6.5, .75)):
    play("reverse-whoosh-short-soft", at-.03+O, -20, .8, peak=True, hi=5000); play("mechanical-lock-heavy", at+O, -13, r, hi=6500, peak=True, rev=.5); play("impact-deep-hard", at+O, g, r, hi=5000, rev=.5); play("boom-hit-soft", at+O, g-5, r, rev=.3)
# ---- over the nose, then the dive down the body
play("whoosh-slow-hard", 31.2+O, -14, .36, peak=True, hi=3000, rev=.4); play("riser-4s-soft", 34.93+O, -13, 1.2, peak=True, hi=6500); play("whoosh-slow-hard", 34.2+O, -13, .5, peak=True, hi=4000, rev=.2); play("bass-sub-drop-medium", TAKE, -17, 1.)
play("mechanical-shutter-heavy", TAKE, -18, .8, hi=6000, rev=.2)
# room: short, dark plate
t = np.arange(int(1.4*SR))/SR; ir = np.stack([flt(rng.standard_normal(len(t))*np.exp(-t*5.2), 4200, "low") for _ in (0, 1)], 1); ir /= np.sqrt((ir**2).sum(0))
rv = np.stack([fftconvolve(wet[:, c], ir[:, c])[:N] for c in (0, 1)], 1); sfx = dry + flt(rv, 120, "high")*.55
if "--no-sfx" in sys.argv: sfx[:] = 0
sfx = np.tanh(sfx*1.9*1.2)/1.2
# ---- real launch audio. The pad beeper sits at 2,110 Hz plus harmonics: notch it, then muffle everything until ignition
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[3], "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout; v = np.frombuffer(raw, "<f4").reshape(-1, 2).astype(float); full = v.copy()
pad = sosfiltfilt(butter(6, 700, "low", fs=SR, output="sos"), v, axis=0)
for h in range(1, 4): b, a = iirnotch(2110*h, 12, SR); full = filtfilt(b, a, full, axis=0)
x = np.clip((np.arange(len(v))/SR - (IGN - .06))/.12, 0, 1)[:, None]; v = pad*(1-x)*.5 + full*x*.5
v = v[int((CLIP0-.5)*SR):int(CLIP1*SR)]*np.clip(np.arange(int(CLIP1*SR) - int((CLIP0-.5)*SR))/(.5*SR), 0, 1)[:, None]; i = int((TAKE-.5)*SR); m = min(len(v), N-i); sfx[i:i+m] += v[:m]
sfx[-int(.6*SR):] *= np.linspace(1, 0, int(.6*SR))[:, None]; out = np.tanh(sfx)
wavfile.write(sys.argv[4], SR, (out*32767).astype(np.int16)); json.dump(sorted(used), open("/tmp/used.json", "w"))
db = lambda q: round(20*np.log10(np.sqrt((q**2).mean())+1e-9), 1); print("take rms", db(out[:int(TAKE*SR)]), "peak", np.abs(out[:int(TAKE*SR)]).max().round(2), "pad", db(out[int((TAKE+.3)*SR):int((TAKE+1.9)*SR)]), "flight", db(out[int((TAKE+4)*SR):int((TAKE+14)*SR)]))
