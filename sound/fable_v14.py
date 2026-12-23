"""fable_v14: v13 with the intro theme ringing out instead of stopping (its last note and chord fade slowly
from 4 s to about 7 s), and a quicker resolve at the parachute (the horn reaches the home note at 68.55 s,
1.1 s sooner).

fable_v13 notes: v12 with a shorter overture. The theme plays once over the logo (0.6 to 4.0 s) and fades out
by 5 s. The parts then land and seat over the drone alone, as before v11.

fable_v12 notes: v11 with a 3, 2, 1 count before launch: three ticks in the quiet after the cut, evenly spaced
(44.60, 45.29, 45.97 s), so that ignition at 46.66 s is the fourth beat.

fable_v11 notes: v10 with a new opening and a new ending. The intro (0.6 to 10.8 s) now plays the 28-38 s music as a
quiet overture: the same three chords and the same phrases, far away, without drums. The ending resolves:
the last chord is D major, not D minor, and the horn steps down F sharp, E, D and stays on D to the last frame.

fable_v10 notes: v9 with more of the 28-32 s feeling (Bjorn's favourite stretch). The full groove and the melody
now run on through the rocket assembly to 38 s, and after burnout the flight gets the same chord change
and the same falling phrase, with a soft pad under it and the pulse following the chords.

fable_v9 notes: v8 with a signature. One three-note call (A, D, E) on a low horn is the film's sound logo:
far away on the logo, full when the MCU starts the filter, and once more under the parachute.
The same horn swells into the cut so the silence hits harder, and gives one low blast with the motor.

fable_v8 notes: v6 without the high synth sounds near apogee (about 1:03): the last melody note at 62.2 s and the
small bell on each flight pulse are removed. The recorded "error" sound on the apogee warning (65.2 s) is removed too.

v6 notes: a darker test of v5. The key is D minor instead of D major (every F sharp is now F, every B is
now B flat), and the pings are removed. Read "F sharp" and "B" below as "F" and "B flat".

v5 notes: v4 with no bells. Each chip now gets a low, dark synth hit instead of a chime, the tonal
shimmer on the traces is gone, the pings are rounder and quieter, and the last chord holds to the final frame.

v4 notes: v3 with a calmer flight ending. After burnout the melody is quieter and its notes fade
instead of holding, the pulse steps back, and the chimes at the parachute are gone.

v3 notes: v2 plus depth. The board's mechanical and electrical sound design is taken from
sound_design_v1.py (Bjorn liked it), the rocket assembly and nose pass are gentle, and the music
sits in a recorded drone bed with a deeper room, moving filters, looser playing and softer drums.

fable_v14: soundtrack for media/film.mp4  ->  media/film_fable_v14.mp4

Idea: "Five voices, then one."
  Each sensor on the board brings one note and one instrument:
    IMU  = D, the bass pulse      MAG  = A, a held pad
    BARO = E, tuned air           GPS  = F sharp, satellite pings
    MCU  = B, plus the melody that ties them together
  At the match cut everything stops and the real pad is heard alone.
  In flight only the IMU pulse and one melody line remain, because the filter
  flew on the gyro alone. The pulse is driven by the flight log: one beat for
  every 50 m climbed, panned by the logged roll. It races in boost, slows in
  coast and stops at apogee. The melody is left hanging on E when the computer
  misses apogee, and only comes home to D when the parachute opens.

Music is synthesised here in numpy. Sound effects come from the licensed
Sonniss GDC recordings, which stay outside the repo (FABLE_AUDIO).

Run:  python -I sound/fable_v14.py          build wav + mp4, then check
      python -I sound/fable_v14.py check    check the existing mp4 only
"""
import csv
import hashlib
import os
import subprocess
import sys

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AUDIO = os.environ.get("FABLE_AUDIO", "C:/Users/bjorn/AppData/Local/Temp/claude/s/952886665657/scratchpad/audio")
FFMPEG = os.environ.get("FABLE_FFMPEG", "C:/Users/bjorn/AppData/Local/Temp/claude/s/952886665657/scratchpad/venv/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe")
TMP = os.environ.get("FABLE_TMP", os.path.join(os.environ.get("TEMP", "."), "fable_v14"))
FILM = os.path.join(ROOT, "media", "film.mp4")
OUT = os.path.join(ROOT, "media", "film_fable_v14.mp4")
LOG = os.path.join(ROOT, "data", "joseph_squared_flight_data.csv")

SR = 48000
DUR = 71.2
N = int(round(DUR * SR))
rng = np.random.default_rng(7)

# ---- picture events (seconds, measured from the film) ----------------------
BEAT, BAR, T0 = 0.85, 3.4, 0.6        # the chip stops are 3.4 s apart: one bar
S16 = BEAT / 4
CHIPS = [10.8, 14.2, 17.6, 21.0, 24.4]          # IMU MAG BARO GPS MCU = bars 3..7
ROWS = [11.8, 14.87, 18.33, 21.87, 25.07]       # data rows appear
SEAT_END, SLED, BAY = 8.98, 29.85, 32.45
JOINTS = [36.45, 37.10, 37.88]
NOSE, CUT, IGN, BURNOUT, APOGEE, MISS, CHUTE = 40.9, 44.6, 46.66, 49.7, 64.9, 65.2, 67.5
LIFTOFF_FILM, LIFTOFF_LOG = 46.63, 0.655        # HUD clock reads T+0 here
M_PER_PULSE = 50.0


def bar(k, beat=0.0):
    return T0 + BAR * k + BEAT * beat


def mtof(m):
    return 440.0 * 2 ** ((np.asarray(m, float) - 69) / 12)


# ---- small tools -----------------------------------------------------------
def buf():
    return np.zeros((N, 2))


def pan2(x, p=0.0):
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1)


def add(b, x, t, g=1.0, p=0.0):
    if x.ndim == 1:
        x = pan2(x, p)
    elif p:
        x = x * np.array([min(1.0, 1 - p), min(1.0, 1 + p)])
    i = int(round(t * SR))
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), N - i)
    if n > 0:
        b[i:i + n] += g * x[:n]


def fades(x, a=0.003, r=0.02):
    x = x.copy()
    na, nr = min(len(x) // 2, int(a * SR)), min(len(x) // 2, int(r * SR))
    if na > 1:
        w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, na))
        x[:na] = (x[:na].T * w).T
    if nr > 1:
        w = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nr))
        x[-nr:] = (x[-nr:].T * w).T
    return x


def filt(x, kind, f, order=2):
    return signal.sosfilt(signal.butter(order, f, kind, fs=SR, output="sos"), x, axis=0)


def ramp(points):
    """piecewise-linear automation curve over the whole film"""
    t = np.arange(N) / SR
    return np.interp(t, [p[0] for p in points], [p[1] for p in points])


def env_ar(n, a, r, hold=None):
    e = np.ones(n)
    na, nr = min(n // 2, int(a * SR)), min(n // 2, int(r * SR))
    e[:na] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, na))
    e[n - nr:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, nr))
    return e


def make_ir(t60, bright, seed, pre=0.015):
    r = np.random.default_rng(seed)
    n = int(t60 * 1.3 * SR)
    ir = r.standard_normal((n, 2)) * (10 ** (-3 * np.arange(n) / SR / t60))[:, None]
    ir = filt(filt(ir, "low", bright), "high", 200)
    ir[:480] *= np.linspace(0, 1, 480)[:, None]
    ir = np.concatenate([np.zeros((int(pre * SR), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(0).mean())


def reverb(x, ir):
    return np.stack([signal.fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in (0, 1)], 1)


def pingpong(x, d, fb=0.45, n=6):
    out = x.copy()
    k = int(d * SR)
    cur = x
    for i in range(1, n + 1):
        cur = np.concatenate([np.zeros((k, 2)), cur[:-k]])[:, ::-1] * fb
        out += cur
    return out


# ---- recordings ------------------------------------------------------------
def _env(x, ms=2.0):
    m = x.mean(1) if x.ndim > 1 else x
    return np.sqrt(ndimage.uniform_filter1d(m ** 2, max(1, int(ms * SR / 1000))))


def smp(i, dur=None, start=None, trim=True, a=0.001, r=0.03):
    sr, x = wavfile.read(os.path.join(AUDIO, "wav", "%03d.wav" % i))
    assert sr == SR
    x = x.astype(np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    if start is not None:
        x = x[int(start * SR):]
    elif trim:
        e = _env(x)
        x = x[max(0, int(np.argmax(e > 0.05 * e.max())) - 96):]
    if dur:
        x = x[:int(dur * SR)]
    return fades(x / np.abs(x).max(), a, r)


def att(x):
    """time of the attack: first moment the level reaches half its maximum"""
    e = _env(x)
    return np.argmax(e >= 0.5 * e.max()) / SR


def pkt(x):
    return np.argmax(_env(x, 5.0)) / SR


def hit(b, x, t, g=1.0, p=0.0, at=att):
    add(b, x, t - at(x), g, p)


def repitch(x, ratio):
    n = int(len(x) / ratio)
    idx = np.arange(n) * ratio
    return np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1)


# ---- synth voices ----------------------------------------------------------
def pluck(m, dur, fc_hi, fc_lo=120.0, tdec=0.12, adec=0.25, nh=28):
    """bass / stab: harmonics with a falling filter"""
    f = float(mtof(m))
    n = int(dur * SR)
    t = np.arange(n) / SR
    fc = fc_lo + (fc_hi - fc_lo) * np.exp(-t / tdec)
    y = np.zeros(n)
    for k in range(1, nh + 1):
        if k * f > 16000:
            break
        y += np.sin(2 * np.pi * k * f * t) / k / np.sqrt(1 + (k * f / fc) ** 4)
    return y * np.exp(-t / adec) * env_ar(n, 0.004, min(0.05, dur / 3))


def bell(m, dur=2.2, idx=2.2, ratio=3.0, dec=0.6):
    f = float(mtof(m))
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t + idx * np.exp(-t / 0.09) * np.sin(2 * np.pi * ratio * f * t))
    y += 0.3 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / (dec * 0.5))
    return y * np.exp(-t / dec) * env_ar(n, 0.003, 0.05)


def saw(f, n, ph):
    dt = f / SR
    p = (ph + dt * np.arange(n)) % 1.0
    y = 2 * p - 1
    m = p < dt
    q = p[m] / dt
    y[m] -= q + q - q * q - 1
    m = p > 1 - dt
    q = (p[m] - 1) / dt
    y[m] -= q * q + q + q + 1
    return y


def pad(chord, dur, fc=900.0, a=0.6, r=1.0):
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for m in chord:
        for det, p in ((-9, -0.8), (-3, -0.3), (4, 0.3), (8, 0.8)):
            f = float(mtof(m)) * 2 ** (det / 1200)
            out += pan2(saw(f, n, rng.random()), p + rng.uniform(-0.15, 0.15)) / (len(chord) * 2.0)
    # the filter never stands still: slow drift between a dark and a brighter copy
    tt = np.arange(n) / SR
    w = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.05, 0.10) * tt + rng.uniform(0, 6.28))
    out = filt(out, "low", fc * 0.7) * (1 - w)[:, None] + filt(out, "low", fc * 1.7) * (0.8 * w)[:, None]
    return out * env_ar(n, a, r)[:, None]


def make_room(scale=1.0, seed=7, early=True):
    """room from sound_design_v1: each band decays at its own speed, plus a few early reflections"""
    r = np.random.default_rng(seed)
    n = int(2.4 * scale * SR)
    tt = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for lo, hi, t60 in ((120, 400, 2.1), (400, 1500, 1.7), (1500, 4500, 1.1), (4500, 11000, .6)):
        ir += filt(filt(r.standard_normal((n, 2)), "high", lo), "low", hi) * np.exp(-6.9 * tt / (t60 * scale))[:, None] * (1 if lo < 1500 else .7)
    ir *= np.clip(tt / (.012 * scale), 0, 1)[:, None]
    if early:
        for d, g in ((.011, 9), (.019, 7), (.029, 6), (.041, 4)):
            for c in (0, 1):
                ir[int((d + c * .0017) * SR), c] += g * r.choice([-1, 1])
    ir /= np.sqrt((ir ** 2).sum(0))
    return np.concatenate([np.zeros((int(.018 * SR), 2)), ir])


def air(notes, dur, a=1.2, r=1.5):
    n = int(dur * SR)
    out = np.zeros((n, 2))
    for c in (0, 1):
        w = rng.standard_normal(n)
        for m in notes:
            bq = signal.iirpeak(float(mtof(m)), 45, fs=SR)
            out[:, c] += signal.lfilter(*bq, w)
    t = np.arange(n) / SR
    out *= (0.8 + 0.2 * np.sin(2 * np.pi * 0.23 * t))[:, None]
    return out / np.abs(out).max() * env_ar(n, a, r)[:, None]


def horn(m, dur, fc=900.0, a=0.15, r=0.8):
    """low brass-like voice: three detuned saws whose filter opens as the note speaks"""
    n = int(dur * SR)
    f0 = float(mtof(m))
    out = np.zeros((n, 2))
    for det, p in ((-8, -0.5), (0, 0.0), (7, 0.5)):
        out += pan2(saw(f0 * 2 ** (det / 1200), n, rng.random()), p) / 3
    tt = np.arange(n) / SR
    w = np.clip(tt / max(a, 1e-3), 0, 1) ** 1.5
    w = w * (0.75 + 0.25 * np.exp(-np.clip(tt - a, 0, None) / 0.6))
    out = filt(out, "low", 220) * (1 - w)[:, None] + filt(out, "low", fc) * w[:, None]
    return out * env_ar(n, a, r)[:, None]


def kick(g=1.0):
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    f = 46 + 110 * np.exp(-t / 0.03)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.2)
    y += 0.07 * filt(rng.standard_normal(n), "high", 2000) * np.exp(-t / 0.004)
    return np.tanh(1.6 * y * g) * env_ar(n, 0.001, 0.05)


def lead(notes, vib=0.25, porta=0.07, det=1.0, dec=None):
    """one singing line. notes = (time, midi, length, level)"""
    f = np.zeros(N)
    amp = np.zeros(N)
    dep = np.zeros(N)
    for t, m, d, g in notes:
        i, n = int(t * SR), int(d * SR)
        n = min(n, N - i)
        f[i:] = mtof(m)
        e = env_ar(n, min(0.12, d / 3), min(0.45, d / 2)) * g
        if dec:
            e = e * np.exp(-np.arange(n) / SR / dec)      # each note fades like a struck string, it does not hold
        amp[i:i + n] = np.maximum(amp[i:i + n], e)
        dep[i:i + n] = np.clip((np.arange(n) / SR - 0.35) / 0.8, 0, 1)
    f[f == 0] = f[f > 0][0]
    k = np.exp(-1 / (porta * SR))
    f = signal.lfilter([1 - k], [1, -k], f, zi=[f[0] * k])[0]
    tt = np.arange(N) / SR
    f = f * det * 2 ** (vib * dep * np.sin(2 * np.pi * 5.1 * tt * (2 - det)) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum(np.sin(k * ph) / k ** 1.7 for k in range(1, 9))
    return y * amp


# ---- flight log: speed gives the pulse, roll gives the pan --------------------
def flight_pulses():
    t, v, roll = [], [], []
    with open(LOG, newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        it, iv, ir = head.index("Time"), head.index("Velocity"), head.index("Roll Body Rate")
        for row in rd:
            try:
                t.append(float(row[it])); v.append(float(row[iv])); roll.append(float(row[ir]))
            except (ValueError, IndexError):
                pass
    t, v, roll = map(np.array, (t, v, roll))
    order = np.argsort(t, kind="stable")
    t, v, roll = t[order], v[order], roll[order]
    film = t - LIFTOFF_LOG + LIFTOFF_FILM
    m = (film >= LIFTOFF_FILM) & (film <= APOGEE)
    film, v, roll = film[m], v[m], roll[m]
    dt = np.diff(film, prepend=film[0])
    climbed = np.cumsum(v * dt)
    angle = np.deg2rad(np.cumsum(roll * dt))
    marks = np.arange(M_PER_PULSE, climbed[-1], M_PER_PULSE)
    pt = np.interp(marks, climbed, film)
    return pt, np.interp(pt, film, v), np.interp(pt, film, angle), climbed[-1]


# ============================================================================
def build():
    os.makedirs(TMP, exist_ok=True)
    big = filt(make_room(1.8, 3, early=False), "low", 5000)
    room = make_room()

    tick = filt(smp(147, dur=0.07, r=0.02), "high", 2500)
    tick2 = filt(smp(16, dur=0.08, r=0.03), "high", 3000)

    # ------------------------------------------------------------------ MUSIC
    bass, pads, airs, pings, ld, drums, bells, sub, stabs = (buf() for _ in range(9))

    # drone under everything up to the cut: D, then A for the build
    t = np.arange(N) / SR
    dr = np.sin(2 * np.pi * 73.42 * t) + 0.6 * np.sin(2 * np.pi * 36.71 * t) + 0.25 * filt(saw(146.83, N, 0), "low", 320)
    dr_a = np.sin(2 * np.pi * 55.0 * t) + 0.3 * filt(saw(110.0, N, 0), "low", 400)
    sub += pan2(dr * ramp([(0, 0), (1.6, .04), (10.8, .045), (11.2, .03), (27.8, .03), (28.2, 0), (N, 0)]))
    sub += pan2(dr_a * ramp([(0, 0), (34.5, 0), (35.2, .05), (38, .07), (44.2, .11), (CUT - .01, .11), (CUT, 0), (N, 0)]))

    # the sound logo: the three-note motif, far away
    add(bass, pluck(34, 6.0, 420, 120, 0.6, 2.6) * env_ar(int(6.0 * SR), 0.05, 2.5), bar(0), 0.15)   # overture: one long soft bass note
    add(pads, pad([46, 53, 62, 65, 69], 7.2, 800, 1.3, 3.2), -0.1, 0.36)                             # its chord rings out to about 7 s
    add(sub, pan2(pluck(34, 2.0, 420, 90, 0.3, 0.7)), bar(0), 0.16)

    # each chip: its own note as a low, dark hit with weight under it. No bells
    for tc, m in zip(CHIPS, (62, 69, 64, 65, 70)):
        add(stabs, pluck(m - 24, 2.0, 750, 90, 0.22, 0.7), tc, 0.24)
        add(stabs, pluck(m - 12, 1.2, 900, 120, 0.15, 0.4), tc, 0.07)
        add(stabs, pan2(pluck(26, 1.3, 220, 50, 0.2, 0.45)), tc, 0.26)

    # the signature: a three-note call on a low horn
    for b0_, m, b_ in ((0, 53, 1.5), (1.5, 52, .5), (2, 50, 1), (3, 46, 2.8)):   # far away, on the logo: the phrase from 28 s
        add(stabs, horn(m, b_ * BEAT + 0.5, 520, 0.25, 0.9 if b_ < 2 else 2.2), bar(0, b0_), 0.16)
    for tt, m, b_ in ((bar(7, 0), 45, 1.5), (bar(7, 1.5), 50, .5), (bar(7, 2), 52, 2)):   # full, as the MCU starts the filter
        add(stabs, horn(m, b_ * BEAT + 0.35, 950, 0.10, 0.6), tt, 0.34)
        add(stabs, horn(m - 12, b_ * BEAT + 0.35, 600, 0.10, 0.6), tt, 0.22)
    d_ = CUT - bar(12)                                                     # one long swell into the cut, then nothing
    add(stabs, horn(45, d_, 1200, d_, 0.012), bar(12), 0.36)
    add(stabs, horn(52, d_, 1200, d_, 0.012), bar(12), 0.22)
    add(stabs, horn(33, d_, 500, d_, 0.012), bar(12), 0.28)
    for m, g_ in ((38, 0.55), (45, 0.30), (50, 0.24), (26, 0.36)):         # one low blast with the motor
        add(stabs, horn(m, 4.2, 800, 0.07, 3.2), IGN, g_)

    # IMU: the bass pulse on eighth notes
    roots = {3: 38, 4: 38, 5: 38, 6: 38, 7: 38, 8: 34, 9: 31, 10: 33}
    bright = {3: 420, 4: 560, 5: 720, 6: 950, 7: 1500, 8: 1700, 9: 1700, 10: 1600}
    for k in range(3, 11):
        for s in range(8):
            tt = bar(k, s / 2)
            m = roots[k] + (12 if (s == 7 and k >= 6) else 0)
            g = (0.26 if k < 7 else 0.30) * (1.0 if s % 2 == 0 else 0.8)
            add(bass, pluck(m, 0.40, 0.8 * bright[k] * rng.uniform(.8, 1.15), 110, 0.10, rng.uniform(.19, .25)), tt + rng.uniform(-.006, .006), g * rng.uniform(.82, 1.08))
    # after the bay closes: long held notes, then the build on A
    steps = np.arange(bar(11), CUT - 0.05, S16)
    for i, tt in enumerate(steps):
        x = (tt - bar(11)) / (CUT - bar(11))
        add(bass, pluck(33 if i % 8 != 6 else 45, 0.2, 450 + 1300 * x ** 1.5, 120, 0.07, 0.12), tt + rng.uniform(-.005, .005),
            (0.14 + 0.12 * x) * (1.0 if i % 4 == 0 else 0.7) * rng.uniform(.85, 1.1))

    # MAG / BARO / GPS / MCU: the pad gains one note per chip
    chords = [(bar(4), bar(5), [50, 57], 700), (bar(5), bar(6), [50, 57, 64], 800),
              (bar(6), bar(7), [50, 57, 64, 65], 950), (bar(7), bar(8), [50, 57, 64, 65, 72], 1400),
              (bar(8), bar(9), [46, 53, 62, 65, 69], 1400), (bar(9), bar(10), [43, 55, 62, 65, 69, 70], 1200),
              (bar(10), bar(11), [45, 57, 62, 64, 69], 1100), (bar(11), CUT, [45, 57, 62, 64, 70, 76], 2200)]
    for a, b, ch, fc in chords:
        last = b == CUT
        add(pads, pad(ch, b - a + 0.7 + (0 if last else 1.0), fc, 1.3, 0.012 if last else 1.6), a - 0.7, 0.36)
    pads *= ramp([(0, .55), (bar(7), .8), (bar(9), 1), (BAY, 1), (BAY + .3, .9), (bar(11), .85), (CUT, 1.25), (N, 1)])[:, None]

    # BARO: tuned air
    add(airs, air([64, 69, 76], CUT - CHIPS[2], 1.5, 0.012), CHIPS[2], 1.0)
    airs *= ramp([(0, .05), (bar(7), .07), (BAY, .07), (BAY + .4, .06), (bar(11), .06), (CUT, .12), (N, 0)])[:, None]

    # GPS: pings
    pat = [66, None, 69, None, 74, None, 69, 64, None, 69, None, 71, None, 69, 66, None]
    for k in ():                                                   # v6: no pings
        for s, m in enumerate(pat):
            tt = bar(k, s / 4)
            if m is None or (k == 9 and tt > BAY - 0.3) or tt > CUT - 0.3:
                continue
            if rng.random() < 0.18 and s not in (0, 4):
                continue
            g = (0.085 if k < 11 else 0.05 + 0.05 * (tt - bar(11)) / 6.6) * rng.uniform(.55, 1.0)
            add(pings, bell(m, 0.9, 0.6, 1.0, 0.18), tt + rng.uniform(-.008, .008), g * 0.6, 0.45 if s % 2 else -0.45)
    pings = pingpong(pings, 3 * S16, 0.42, 5)

    # MCU: the melody. A - D - E is the motif
    theme = [(bar(0, 0), 77, 1.5), (bar(0, 1.5), 76, .5), (bar(0, 2), 74, 1), (bar(0, 3), 70, 3.2),
             (bar(7, 0), 69, 1.5), (bar(7, 1.5), 74, .5), (bar(7, 2), 76, 2),
             (bar(8, 0), 77, 1.5), (bar(8, 1.5), 76, .5), (bar(8, 2), 74, 1), (bar(8, 3), 70, 1),
             (bar(9, 0), 74, 1.5), (bar(9, 1.5), 79, .5), (bar(9, 2), 81, 2),
             (bar(10, 0), 82, 1), (bar(10, 1), 81, 1), (bar(10, 2), 77, 1), (bar(10, 3), 74, 1),
             (bar(11, 0), 76, 2), (bar(11, 2), 77, 2), (bar(12, 0), 81, 2)]
    notes = [(tt, m - 12, b * BEAT + 0.04, 1.0) for tt, m, b in theme]
    notes.append((bar(12, 2), 70, CUT - bar(12, 2), 1.0))
    for det, p in ((0.9975, -0.5), (1.0025, 0.5)):                  # two slightly detuned players, left and right
        ld_board = lead(notes, det=det)
        ld_board[int(CUT * SR) - 480:int(CUT * SR)] *= np.linspace(1, 0, 480)
        ld_board[int(CUT * SR):] = 0
        ld += pan2(filt(ld_board, "low", 3000), p) * 0.075
    ld *= ramp([(0, .6), (4.0, .6), (6.6, 0), (7.0, .6), (bar(7) - .3, .6), (bar(7), 1), (N, 1)])[:, None]         # the overture is quieter than the real thing

    # drums: half-time groove from the MCU to the bay closing, then the build
    kicks = []
    for k in (7, 8, 9, 10):
        for s in range(16):
            tt = bar(k, s / 4)
            if s in (0, 7, 10):
                kicks.append(tt)
                add(drums, kick(), tt + rng.uniform(-.004, .004), 0.30 if s == 0 else 0.21)
            add(drums, tick, tt + rng.uniform(-.006, .006), (0.05, 0.015, 0.03, 0.015)[s % 4] * rng.uniform(.6, 1.1), 0.25 if s % 2 else -0.25)
    for tt in np.arange(bar(2), bar(7) - 0.01, BEAT / 2):          # the clock, before the groove
        g = 0.015 + 0.045 * (tt - bar(2)) / (bar(7) - bar(2))
        add(drums, tick, tt, g * (1.0 if round((tt - T0) / (BEAT / 2)) % 2 == 0 else 0.6), 0.2)
    tt = bar(11)
    while tt < CUT - 0.04:                                         # the build
        x = (tt - bar(11)) / (CUT - bar(11))
        kicks.append(tt)
        add(drums, kick(), tt, 0.20 + 0.08 * x)
        tt += BEAT
    for tt in np.arange(bar(11), CUT - 0.03, S16):
        x = (tt - bar(11)) / (CUT - bar(11))
        add(drums, tick if int(round((tt - bar(11)) / S16)) % 2 == 0 else tick2, tt + rng.uniform(-.005, .005), (0.012 + 0.035 * x) * rng.uniform(.6, 1.1), rng.uniform(-.5, .5))

    # joints: three rising stabs
    for tj, ch in zip(JOINTS, ([57, 64], [58, 65], [62, 69, 76])):
        for m in ch:
            add(bells, pluck(m, 1.4, 1800, 300, 0.15, 0.4), tj, 0.05, rng.uniform(-.4, .4))

    # the kick makes the sustained parts breathe
    duck = np.ones(N)
    for tk in kicks:
        i = int(tk * SR)
        n = min(N - i, int(0.4 * SR))
        duck[i:i + n] = np.minimum(duck[i:i + n], 1 - 0.25 * np.exp(-np.arange(n) / SR / 0.11))
    duck = ndimage.uniform_filter1d(duck, 480)
    for b in (pads, airs, sub):
        b *= duck[:, None]

    # ---- flight: one pulse, one line ----
    fl_bass, fl_lead, fl_tick, fl_pad = buf(), buf(), buf(), buf()
    T_G, T_D = 54.0, 58.2                                          # flight chords: B flat from burnout, G minor, home to D
    froot = lambda q: 34 if BURNOUT <= q < T_G else (31 if T_G <= q < T_D else 38)
    pt, pv, pa, climbed = flight_pulses()
    for i, (tt, v, ang) in enumerate(zip(pt, pv, pa)):
        x = np.clip(v / 277.0, 0, 1)
        p = 0.75 * np.sin(ang)
        add(fl_bass, pluck(froot(tt), 0.18 + 0.5 * (1 - x), 350 + 2400 * x, 110, 0.08, 0.10 + 0.3 * (1 - x)), tt, 0.30 + 0.06 * (1 - x), 0.3 * p)
        add(fl_tick, tick, tt, 0.06, p)
        if i % 4 == 0 and tt < 57.0:
            add(fl_bass, kick(), tt, 0.26)
    # the call (A D E) during the burn; at burnout the phrase from 28 s (F E D B flat), then its answer (D G A), then home
    b0 = BURNOUT
    fnotes = [(47.45, 69, .95, .8), (48.3, 74, .8, .9), (49.0, 76, .74, .9),
              (b0, 77, 1.5 * BEAT + .04, 1), (b0 + 1.5 * BEAT, 76, .5 * BEAT + .04, 1), (b0 + 2 * BEAT, 74, BEAT + .04, 1), (b0 + 3 * BEAT, 70, 1.75, 1),
              (T_G, 74, 1.5 * BEAT + .04, 1), (T_G + 1.5 * BEAT, 79, .5 * BEAT + .04, 1), (T_G + 2 * BEAT, 81, 2.4, 1),
              (T_D, 86, 2.8, .9)]
    for a_, b_, ch in ((b0, T_G, [46, 53, 62, 65, 69]), (T_G, T_D, [43, 55, 62, 65, 69, 70]), (T_D, 64.4, [38, 50, 57, 62, 65])):
        add(fl_pad, pad(ch, b_ - a_ + 1.7, 1100, 1.0, 1.8), a_ - 0.5, 0.22)
    fl_pad *= ramp([(0, 1), (56, 1), (60, .7), (64.4, 0), (N, 0)])[:, None]
    for det, p in ((0.9975, -0.45), (1.0025, 0.45)):
        fl = lead([(a, m - 12, d, g) for a, m, d, g in fnotes], vib=0.18, det=det, dec=1.3)
        i = int(MISS * SR)
        fl[i - 960:i] *= np.linspace(1, 0, 960)
        fl[i:] = 0
        fl = filt(fl, "low", 2800)
        fl_lead += pan2(fl * ramp([(0, .26), (BURNOUT, .26), (BURNOUT + .5, .15), (56, .12), (60, .10), (MISS, .08), (N, .08)]), p) * 0.62
    after = ramp([(0, 1), (BURNOUT, 1), (BURNOUT + 1.0, .7), (N, .7)])[:, None]     # the pulse steps back once the motor is out
    fl_bass *= after
    fl_tick *= after
    lead_send = ramp([(0, .5), (47, .35), (56, .7), (APOGEE, 1.2), (N, 1.2)])

    # apogee missed: two dull notes that do not belong to the key
    miss = buf()
    for k, tt in enumerate((MISS, MISS + 0.36)):
        for m in (46, 52):
            add(miss, pluck(m, 0.5, 520, 150, 0.08, 0.16), tt, 0.20 - 0.04 * k)
        add(miss, pluck(65 - k, 0.22, 1000, 300, 0.05, 0.07), tt, 0.030)

    # parachute: the line comes home, E then D, over the full chord
    fin = buf()
    add(fin, pad([38, 50, 57, 62, 66, 69], DUR - CHUTE - 0.02, 1100, 1.2, 0.3), CHUTE + 0.02, 0.24)
    add(fin, air([62, 69, 74], DUR - CHUTE - 0.02, 1.0, 0.3), CHUTE + 0.02, 0.035)
    add(fin, pan2(pluck(38, 2.4, 380, 90, 0.3, 0.9)), CHUTE + 0.02, 0.30)
    # relief: D major. The horn steps down F sharp, E, D and stays home on D to the last frame
    add(fin, horn(50, DUR - CHUTE - 0.1, 700, 0.5, 0.3), CHUTE + 0.1, 0.14)
    add(fin, horn(45, DUR - CHUTE - 0.1, 600, 0.5, 0.3), CHUTE + 0.1, 0.10)
    t0_ = CHUTE + 0.2
    add(fin, horn(66, BEAT / 2 + 0.25, 900, 0.10, 0.3), t0_, 0.22)
    add(fin, horn(64, BEAT / 2 + 0.25, 900, 0.10, 0.3), t0_ + BEAT / 2, 0.20)
    add(fin, horn(62, DUR - t0_ - BEAT, 900, 0.12, 0.3), t0_ + BEAT, 0.22)

    # ------------------------------------------------------------------ SOUND DESIGN
    # Sections 1-3 are the cue sheet of sound_design_v1.py. Section 4 is the same sounds, softer. 5-6 are new and gentle.
    BUS = {b: buf() for b in ("bed", "elec", "mech", "hit")}
    WET = buf()
    cache = {}
    SNAP = {52, 50, 57, 172, 106, 135, 17, 145, 16, 136, 144, 139, 15, 147, 18, 146, 128, 42, 97, 174, 99, 122, 48, 98, 43, 140, 105, 23, 87, 88, 24, 142, 195, 185, 181, 186}

    def raw(n):
        if n not in cache:
            x = wavfile.read(os.path.join(AUDIO, "wav", "%03d.wav" % n))[1].astype(np.float64)
            cache[n] = x if x.ndim == 2 else np.stack([x, x], 1)
        return cache[n]

    def attack(n, src):
        """true attack: the 2 ms window with the steepest rise near the marked spot"""
        x = np.abs(raw(n)).max(1)
        h = 48
        e = np.sqrt((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1))
        e = np.concatenate([np.zeros(200), e])
        c = int(src * 1000) + 200
        lo = max(c - 90, 130)
        w = e[lo:c + 45]
        k = np.array([w[q] - e[lo + q - 8:lo + q - 1].mean() for q in range(len(w))])
        q = int(k.argmax())
        th = .3 * w[q]
        while q > 0 and w[q - 1] > th:
            q -= 1
        return max(0, (lo + q - 200) / 1000)

    def C(bus, n, at, db, src=0., a=0., b=None, rate=1., pan=0., pan2_=None, lo=None, hi=None, rev=.12, fi=.003, fo=.03, mono=False):
        """Source second `src` lands on film second `at`. db = level of the loudest 50 ms."""
        raw(n)
        if n in SNAP:
            src = attack(n, src)
            a = min(a, max(0, src - .004)) if a else 0
        x = cache[n][int(a * SR):int(b * SR) if b else None].copy()
        src -= a
        if rate != 1:
            idx = np.arange(0, len(x) - 1, rate)
            x = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1)
            src /= rate
        if mono:
            x[:] = x.mean(1, keepdims=True)
        x = filt(x, "high", lo or 22)
        if hi:
            x = filt(x, "low", hi)
        w = int(.05 * SR)
        r = np.sqrt(max(ndimage.uniform_filter1d((x ** 2).mean(1), w, mode="constant").max(), 0)) + 1e-9
        x *= 10 ** (db / 20) / r
        m = min(len(x), int(fi * SR))
        x[:m] *= (np.sin(np.linspace(0, np.pi / 2, m)) ** 2)[:, None]
        m = min(len(x), int(fo * SR))
        x[-m:] *= (np.cos(np.linspace(0, np.pi / 2, m)) ** 2)[:, None]
        p = np.linspace(pan, pan if pan2_ is None else pan2_, len(x))
        x *= np.stack([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], 1) * 1.414
        q = int(round((at - src) * SR))
        if q < 0:
            x, q = x[-q:], 0
        x = x[:max(0, N - q)]
        BUS[bus][q:q + len(x)] += x
        WET[q:q + len(x)] += x * rev

    # 1. power on, light crosses the logo. A recorded drone in D is the floor the music stands on
    C("bed", 162, 0, -36, a=5, b=27.5, rate=.883, fi=2, fo=5, hi=900)
    C("bed", 162, 21.0, -36, a=5, b=25.6, rate=.883, fi=4.5, fo=.3, hi=900)
    C("bed", 199, 0, -41, a=2, b=32, rate=.98, fi=1.5, fo=5, hi=400)
    C("bed", 199, 27.0, -41, a=2, b=19, rate=.98, fi=3.5, fo=.3, hi=400)
    C("bed", 163, bar(10), -31, a=2, b=2 + CUT - bar(10), fi=5.5, fo=.05, hi=1200)       # drone in A under the build
    C("mech", 172, .30, -23, src=.63, a=.5, b=1.6, rev=.35, fo=.3)
    C("hit", 106, .30, -22, src=.05, rev=.3, fo=1.5, hi=1500)
    C("hit", 135, .32, -24, src=.01, fo=2, hi=120)
    C("elec", 189, .42, -30, src=.17, rate=.98, pan=-.6, pan2_=.4, rev=.3, fo=.8)
    C("elec", 201, .8, -41, a=17, b=20, pan=-.8, pan2_=.7, lo=900, fi=.8, fo=1, rev=.3)
    # 2. pull back, parts come down and seat
    C("mech", 92, 4.35, -21, src=.75, rate=.7, rev=.3, fo=.5)
    C("mech", 45, 3.7, -34, a=1.2, b=4.9, pan=.5, pan2_=-.4, fi=.5, fo=1.2, lo=150, hi=7000, rev=.25)
    for tt, n, sr_, p in ((4.95, 185, .54, .45), (5.75, 186, .22, -.35), (6.45, 181, .31, .2)):
        C("mech", n, tt, -34, src=sr_, pan=p, rev=.35)
    seat_t = [7.30, 7.60, 7.84, 8.03, 8.18, 8.30, 8.41, 8.51, 8.60, 8.68]
    seat_s = [(17, .1), (145, .26), (16, .02), (136, 0), (144, .08), (139, 0), (15, .06), (147, 0), (18, .06), (146, .01)]
    for q, (tt, (n, sr_)) in enumerate(zip(seat_t, seat_s)):
        C("mech", n, tt, -32 + .45 * q, src=sr_, pan=.7 - 1.4 * q / 9, hi=12000, rev=.2, mono=True)
    C("mech", 128, SEAT_END, -18, src=.26, a=.2, rev=.35, fo=.3)
    C("mech", 42, SEAT_END, -29, src=.54, a=.48, rev=.4, fo=.3, hi=11000)
    C("hit", 97, SEAT_END, -16, src=.08, rev=.3, fo=1.2)
    # 3. five chips wake up. Quiet, precise, one idea each. The current pulses follow the measured trace glow
    glow = np.load(os.path.join(HERE, "glow.npy")) if os.path.exists(os.path.join(HERE, "glow.npy")) else np.load(os.path.join(AUDIO, "glow.npy"))
    g30 = glow / glow.max()
    peaks = signal.find_peaks(g30, height=0.25, distance=18)[0] / 30.0
    VOICE = {"U3": (130, 0, 1.85, -35), "U12": (196, 2.1, 4.3, -39), "U5": (175, 1.0, 3.2, -37), "U4": (198, 2.2, 4.4, -39), "U1": (0, 1.1, 3.2, -37)}
    n_pulses = 0
    for k, (ref, a_) in enumerate(zip(("U3", "U12", "U5", "U4", "U1"), CHIPS)):
        p0 = a_ - .45
        mcu = ref == "U1"
        n, sr_ = ((77, .6), (126, .28), (127, .68), (125, .37), (78, .57))[k]
        C("mech", n, p0 - .18, -35, src=sr_, hi=9000, rev=.35)
        C("mech", 92, p0 - .1, -31, src=.75, rate=.8, hi=500, rev=.2)
        C("mech", 174, p0, -22, src=1.9, a=1.86, b=2.35, rate=(1, .94, 1.05, .9, .82)[k], pan=.2, rev=.3, fo=.15)
        C("mech", 145, p0, -29, src=.26, a=.24, rate=(1, 1.08, .95, 1.03, .88)[k], pan=.2, rev=.25)
        C("elec", 208, p0 + .06, -34, src=.03, a=.02 + .5 * (k % 3), b=.42 + .5 * (k % 3), pan=.3, rev=.25, fo=.12)
        C("elec", 189, p0 + .1, -31, src=.17, rate=(.98, 1.165, .873, .734, .49)[k], pan=.15, rev=.2, fi=.02, fo=1.2)
        for m, tp in enumerate([x for x in peaks if a_ <= x < a_ + BAR][:4]):
            tt = tp - .12
            g_ = 0 if m == 0 else -3
            n_pulses += 1
            C("hit", 99, tt, (-20 if m == 0 else -24) + (3 if mcu else 0), src=.12, rate=.9 if mcu else 1., hi=700, rev=.2, fo=.4)
            C("elec", 122, tt, -29 + g_, src=.02, rate=(1, 1.04, .97, .92, .84)[k], pan=.25, hi=9000, rev=.35, fo=.3)
            q = 17 + .9 * (m % 3) + .4 * k
            C("elec", 201, tt - (.9 if mcu else 0), -39 + g_ / 2, a=q, b=q + 1.0, pan=-.6 if mcu else .2, pan2_=.2 if mcu else .75, lo=1400,
              fi=.6 if mcu else .04, fo=.08 if mcu else .8, rev=.25)
        n, x0, x1, g_ = VOICE[ref]
        C("elec", n, a_ + .5, g_, src=x0, a=x0, b=x1, pan=.35, rev=.3, fi=.12, fo=.5, hi=8000)
        o = (.45, 1.05, .45, 1.05, .45)[k]
        C("elec", 3, a_ - .30, -39, a=o, b=o + 1.55, src=o, pan=-.45, hi=9000, rev=.1, fo=.2)
        C("mech", 147, a_ + 2.56, -33, src=0, pan=.2, rev=.3)
    print("current pulses placed on measured glow peaks:", n_pulses, np.round(peaks, 2))
    # the chip's own note glows with the copper
    sfx_wet = buf()
    g = np.interp(t, np.arange(len(glow)) / 30.0, g30, right=0.0)
    g = np.clip(ndimage.uniform_filter1d(g, int(0.05 * SR)), 0, None) ** 0.8
    for (a_, b_), m in zip(zip(CHIPS, CHIPS[1:] + [bar(8)]), (74, 69, 76, 78, 71)):
        w = ndimage.uniform_filter1d(np.where((t >= a_) & (t < b_), g, 0.0), int(0.05 * SR))
        sfx_wet += 0 * pan2(np.sin(2 * np.pi * mtof(m) * t) * w * 0.022 + np.sin(2 * np.pi * mtof(m + 7) * t) * w * 0.008)
    # 4. board stands up, sled and bay: v1's sounds, 7 to 10 dB softer, without the big metal hits
    C("mech", 25, 28.25, -29, src=2.98, a=1.7, b=6, rev=.25, fi=.8, fo=1.8, hi=5000)
    C("mech", 45, 27.5, -33, a=1.2, b=3.7, rate=.85, pan=-.3, pan2_=.3, fi=.5, fo=.7, lo=120, hi=6000, rev=.3)
    C("mech", 58, 29.72, -38, src=3.6, a=2.3, b=3.65, fi=.6, fo=.05, hi=5000, rev=.3, pan=.2)
    C("mech", 48, SLED, -26, src=2.55, a=2.42, b=3.9, rev=.35, fo=.4, hi=6000)
    C("hit", 98, SLED, -27, src=.1, rev=.25, fo=1, hi=300)
    C("mech", 42, SLED + .01, -33, src=.54, a=.5, rev=.35, hi=10000)
    C("mech", 43, 30.35, -35, src=.16, rev=.4, fo=.6, hi=9000, pan=-.2)
    C("mech", 26, 31.65, -30, src=4.74, a=3.3, b=6.6, fi=.9, fo=.8, rev=.25, hi=4000)
    C("mech", 59, 31.65, -37, src=.45, rate=.7, rev=.3, fo=.5)
    C("mech", 53, BAY - .01, -32, src=.71, a=.45, b=2.2, rev=.3, fo=.9, hi=5000)
    C("mech", 52, BAY, -28, src=.08, rev=.25, fo=.3, hi=5000)
    C("hit", 98, BAY, -25, src=.1, rev=.25, fo=1, hi=300)
    # 5. airframe closes: three small latches, each a little lower. No metal hits, no booms
    for q, tj in enumerate(JOINTS):
        C("mech", 128, tj, -31 + 1.5 * q, src=.26, a=.13, b=.6, rate=(1.1, 1.0, .9)[q], hi=3500, rev=.4, fo=.2, pan=(-.25, 0, .25)[q])
        C("mech", 42, tj, -37, src=.54, a=.5, hi=8000, rev=.5)
        C("hit", 98, tj, -31 + q, src=.1, b=.5, hi=250, rev=.15, fo=.3)
    # 6. over the nose and down the body: air only
    C("mech", 30, 41.05, -34, src=1.45, a=0, rate=.6, hi=2200, rev=.4, fo=.6)
    n = int((CUT - bar(12)) * SR)
    x = np.linspace(0, 1, n)
    nz = rng.standard_normal((n, 2))
    rise = sum(filt(nz, "band", [f * 0.75, f * 1.3]) * np.exp(-0.5 * ((np.geomspace(300, 3000, n) - f) / (0.35 * f)) ** 2)[:, None] for f in np.geomspace(300, 3000, 8))
    add(BUS["mech"], fades(rise * (x ** 2)[:, None], 0.01, 0.010), bar(12), 0.022)
    for q in range(3):                                                     # 3, 2, 1: camera click, a tick and a short low note
        tq = CUT + q * (IGN - CUT) / 3
        C("mech", 195, tq, -27 + 1.5 * q, src=26.28, a=26.2, b=26.7, rev=0, fo=.1)
        hit(BUS["mech"], tick, tq, 0.22 + 0.04 * q)
        add(BUS["mech"], pluck(50, 0.14, 900, 200, 0.03, 0.05), tq, 0.10 + 0.03 * q)
    # after the cut: T-1, the motor, the missed apogee, the parachute
    hit(BUS["hit"], filt(smp(100), "low", 160), IGN, 0.42)
    hit(BUS["hit"], filt(smp(135), "low", 120), IGN + 0.05, 0.26)
    hit(BUS["hit"], filt(smp(99), "low", 180), CHUTE, 0.36)
    C("bed", 162, CHUTE, -36, a=5, b=8.35, rate=.883, fi=1.2, fo=.3, hi=900)
    # loud hits push the bed and the electricity down for a moment (as in v1)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d((BUS["hit"] ** 2).mean(1), int(.03 * SR)), 0))
    k_ = np.exp(-1 / (.35 * SR))
    sm = signal.lfilter([1 - k_], [1, -k_], ndimage.maximum_filter1d(env, int(.05 * SR)))
    dk = (10 ** (-9 * np.clip(np.maximum(sm, env) / .18, 0, 1) / 20))[:, None]
    sfx = BUS["bed"] * dk + BUS["elec"] * (.4 + .6 * dk) + BUS["mech"] + BUS["hit"]
    sfx_rev = WET

    # ------------------------------------------------------------------ MIX
    sr, real = wavfile.read(os.path.join(AUDIO, "film.wav"))
    real = real.astype(np.float64) / 32768.0
    real = np.pad(real, ((0, max(0, N - len(real))), (0, 0)))[:N] * 0.75

    if os.environ.get("FABLE_DEBUG"):
        secs = ((0, 4), (4, 10.8), (10.8, 24.4), (24.4, 32.45), (32.45, 38), (38, 44.6), (46.7, 57), (57, 64.9), (64.9, 71.2))
        print("layer levels above 150 Hz, dB RMS per section", secs)
        for nm, b in (("bass", bass), ("pads", pads), ("air", airs), ("pings", pings), ("lead", ld), ("drums", drums), ("bells", bells), ("sub", sub),
                      ("fl_bass", fl_bass), ("fl_tick", fl_tick), ("fl_lead", fl_lead), ("miss", miss), ("fin", fin), ("sfx", sfx), ("sfx_wet", sfx_wet)):
            h = filt(b, "high", 150)
            print("  %-8s" % nm, " ".join("%6.1f" % (20 * np.log10(np.sqrt((h[int(a * SR):int(c * SR)] ** 2).mean()) + 1e-9)) for a, c in secs))
    gate = ramp([(0, 1), (CUT - 0.004, 1), (CUT + 0.004, 0), (N, 0)])[:, None]   # nothing dry crosses the cut
    board = (bass + pads + airs + pings + ld + sub) * gate + drums
    dry = board + bells + stabs + fl_pad + fl_bass + fl_tick + fl_lead + miss + fin
    send_big = (pads * 0.5 + airs * 0.8 + pings * 0.9 + ld * 0.9 + bass * 0.06) * gate + bells * 1.1 + stabs * 0.3 + drums * 0.10 \
        + fl_lead * lead_send[:, None] + fl_pad * 0.5 + fl_tick * 0.8 + fl_bass * 0.12 + miss * 0.35 + fin * 0.6 + sfx_wet * 1.6
    send_room = sfx_rev + drums * 0.25
    send_room[int(IGN * SR) - 2400:] = 0
    wet = reverb(send_big, big) * 0.50
    wet *= ramp([(0, 1), (CUT, 1), (CUT + 0.25, 0.6), (IGN, 0.12), (IGN + 0.4, 1), (N, 1)])[:, None]   # the tail clears before ignition
    music = np.tanh((dry + wet) * 1.3) / 1.3 * 0.63     # a little warmth, then 4 dB down
    music *= ramp([(0, .62), (9.5, .62), (10.8, .8), (33, .8), (36, 1), (N, 1)])[:, None]     # leave room for the board sounds
    fx = sfx + sfx_wet * 0.6 + reverb(send_room, room) * 0.8
    mix = music + fx + real
    mix = filt(mix, "high", 25)
    mix *= ramp([(0, 0), (0.05, 1), (DUR - 0.25, 1), (DUR - 0.01, 0), (DUR, 0)])[:, None]

    # look-ahead limiter, ceiling -1.5 dBFS
    ceil = 10 ** (-1.5 / 20)
    need = np.minimum(1.0, ceil / np.maximum(np.abs(mix).max(1), 1e-9))
    gain = ndimage.uniform_filter1d(ndimage.minimum_filter1d(need, 481), 481)
    mix = mix * gain[:, None]
    print("limiter: max reduction %.1f dB at %.2f s, active %.2f%% of the time" % (-20 * np.log10(gain.min()), np.argmin(gain) / SR, 100 * (gain < 0.999).mean()))
    print("flight: %d pulses, %.0f m climbed by the log's own speed" % (len(pt), climbed))

    wav = os.path.join(TMP, "fable_v14.wav")
    wavfile.write(wav, SR, (mix * 32767).round().astype(np.int16))
    for name, b in (("music", music), ("fx", fx), ("real", real)):
        np.save(os.path.join(TMP, "stem_%s.npy" % name), b.astype(np.float32))
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", FILM, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", OUT], check=True)
    print("wrote", OUT)


# ============================================================================
def onset(x, t, win=0.07, lo=None, hi=None):
    """attack time near t: first moment the level reaches half of its peak inside the window"""
    m = x.mean(1)
    a, b = int((t - win) * SR), int((t + win) * SR)
    seg = m[a - 9600:b + 9600]
    if lo or hi:
        seg = filt(seg, "band" if lo and hi else ("high" if lo else "low"), [lo, hi] if lo and hi else (lo or hi), 2)
    e = np.sqrt(ndimage.uniform_filter1d(seg ** 2, 96))[9600:-9600]
    return (a + int(np.argmax(e >= 0.5 * e.max()))) / SR


def check():
    def md5(path, sel):
        p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-map", sel, "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True)
        return p.stdout.strip()
    a, b = md5(FILM, "0:v:0"), md5(OUT, "0:v:0")
    print("video stream", a, b, "IDENTICAL" if a == b else "DIFFERENT")
    info = subprocess.run([FFMPEG, "-i", OUT], capture_output=True, text=True).stderr
    print("\n".join(l.strip() for l in info.splitlines() if "Duration" in l or "Stream" in l))
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", OUT, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    print("decoded audio %.3f s, peak %.3f (%.2f dBFS), samples at or over full scale: %d" % (len(x) / SR, np.abs(x).max(), 20 * np.log10(np.abs(x).max()), int((np.abs(x) >= 0.999).sum())))
    sr, w = wavfile.read(os.path.join(TMP, "fable_v14.wav"))
    w = w.astype(np.float64) / 32768
    print("wav peak %.3f, DC %.5f, L/R correlation %.2f" % (np.abs(w).max(), w.mean(), np.corrcoef(w[:, 0], w[:, 1])[0, 1]))
    # digital clicks: a step far larger than the audio around it can produce
    d = np.abs(np.diff(w, axis=0)).max(1)
    top = np.argsort(d)[-5:][::-1]
    print("largest sample-to-sample steps:", ", ".join("%.3f at %.3fs" % (d[i], i / SR) for i in top))
    music = np.load(os.path.join(TMP, "stem_music.npy")).astype(np.float64)
    fx = np.load(os.path.join(TMP, "stem_fx.npy")).astype(np.float64)
    real = np.load(os.path.join(TMP, "stem_real.npy")).astype(np.float64)
    dr = np.abs(np.diff(real, axis=0)).max(1)
    print("  largest step in the film's own launch audio alone: %.3f at %.3fs" % (dr.max(), np.argmax(dr) / SR))
    for name, s in (("music", music), ("fx", fx)):
        ds = np.abs(np.diff(s, axis=0)).max(1)
        # a digital click is one lone step: far above every step in the 2 ms around it
        near = np.maximum(ndimage.maximum_filter1d(np.roll(ds, 3), 96, origin=47), ndimage.maximum_filter1d(np.roll(ds, -3), 96, origin=-48))
        lone = np.where((ds > 0.02) & (ds > 8 * near))[0]
        i = int(np.argmax(ds))
        print("  %s stem: largest step %.3f at %.3fs; lone steps (clicks): %d %s" % (name, ds[i], i / SR, len(lone), [round(j / SR, 3) for j in lone[:8]]))
    print("sync (target -> measured, ms late):")
    ev = [("logo note", music, bar(0), None, 300), ("parts seated", fx, SEAT_END, 1500, None)]
    ev += [("chip %d hit" % (i + 1), music, tc, None, 300) for i, tc in enumerate(CHIPS)]
    ev += [("chip %d relay" % (i + 1), fx, tc - 0.45, 1500, None) for i, tc in enumerate(CHIPS)]
    ev += [("sled", fx, SLED, 1500, None), ("bay closes", fx, BAY, None, 400)]
    ev += [("joint %d" % (i + 1), fx, tj, 1000, None) for i, tj in enumerate(JOINTS)]
    ev += [("count 3 (the cut)", fx, CUT, 1500, None), ("count 2", fx, CUT + (IGN - CUT) / 3, 1500, None), ("count 1", fx, CUT + 2 * (IGN - CUT) / 3, 1500, None), ("ignition boom", fx, IGN, None, 160), ("apogee-missed notes", music, MISS, 100, 1000),
           ("parachute boom", fx, CHUTE, None, 200)]
    worst = 0
    for name, s, tt, lo, hi in ev:
        m = onset(s, tt, 0.07, lo, hi)
        worst = max(worst, abs(m - tt))
        print("  %-20s %6.2f -> %7.3f  %+5.0f" % (name, tt, m, 1000 * (m - tt)))
    print("  worst %.0f ms (one film frame is 33 ms)" % (1000 * worst))
    i = int(CUT * SR)
    r = lambda s, a, b: 20 * np.log10(np.sqrt((s[int(a * SR):int(b * SR)] ** 2).mean()) + 1e-9)
    print("music level just before / after the cut: %.1f / %.1f dB; in the last 0.5 s before ignition: %.1f dB" % (r(music, CUT - .5, CUT), r(music, CUT + .3, CUT + .8), r(music, IGN - .5, IGN)))
    print("levels dB RMS    mix  music   fx   real")
    for a_, b_, lab in ((0, 4, "logo"), (4, 10.8, "parts"), (10.8, 24.4, "sensors"), (24.4, 32.45, "MCU groove"), (32.45, 38, "bay, rocket"), (38, 44.6, "build"),
                        (44.6, 46.6, "pad"), (46.7, 49.7, "boost"), (49.7, 57, "coast 1"), (57, 64.9, "coast 2"), (64.9, 67.5, "apogee"), (67.5, 71.2, "parachute")):
        print("  %-12s %6.1f %6.1f %6.1f %6.1f" % (lab, r(w, a_, b_), r(music, a_, b_), r(fx, a_, b_), r(real, a_, b_)))
    # loudness, BS.1770 K-weighting, ungated
    k = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], w, axis=0)
    k = signal.lfilter([1.0, -2.0, 1.0], [1, -1.99004745483398, 0.99007225036621], k, axis=0)
    print("integrated loudness about %.1f LUFS (ungated)" % (-0.691 + 10 * np.log10((k ** 2).mean(0).sum())))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        build()
    check()
