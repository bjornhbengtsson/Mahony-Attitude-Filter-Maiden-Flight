"""Draws the README figures in media/: flight, roll_video, height, accel_off, mag_roll and apogee."""
from evidence import *
import mag_roll as M, apogee_mekf as A
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BG, FG, DIM, GRID, BL, OR = "#0d1117", "#e6edf3", "#8b949e", "#21262d", "#4c9bf5", "#f0803c"
plt.rcParams.update({"font.family": ["Inter", "Segoe UI", "DejaVu Sans"], "font.size": 13, "axes.facecolor": BG, "figure.facecolor": BG, "text.color": FG, "axes.labelcolor": DIM,
                     "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": "#30363d", "axes.unicode_minus": True, "legend.frameon": False, "legend.labelcolor": FG, "legend.fontsize": 12})
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
L = .655; t = d.t.values - L

def style(a, title=None, unit="", x=None, y=None):
    if title: a.set_title(title, loc="left", fontsize=14.5, fontweight="semibold", pad=12)
    a.set_ylabel(unit); a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
    if x: a.set_xlim(*x)
    if y: a.set_ylim(*y)

def save(f, name): f.get_layout_engine().set(w_pad=.12, h_pad=.12, wspace=.03, hspace=.03); f.savefig("../media/%s.png" % name, dpi=150); plt.close(f)

# ---- one figure per claim
h = np.cumsum(np.r_[0, -(d.vz.values[1:] + d.vz.values[:-1])/2*np.diff(d.t.values)])
def panel(title, sub, unit, x, y):
    f, a = plt.subplots(figsize=(10, 5), layout="constrained"); style(a, None, unit, x, y)
    a.set_title(title, loc="left", fontsize=18, fontweight="bold", pad=32); a.text(0, 1.04, sub, transform=a.transAxes, color=DIM, fontsize=13); a.set_xlabel("Seconds after liftoff"); return f, a

c = np.load("camroll.npy"); ok = (c[:, 2] > 12) & np.isfinite(c[:, 1])
vt = c[ok, 0] - 1/60 - 3.35 - L; vs = pd.Series(c[ok, 1]).rolling(5, center=True, min_periods=1).median().values; u = (vt > .3) & (vt < 16.4)
f, a = panel("The camera confirms the gyroscope's roll rate", "From 3.8 to 16.3 s: correlation 0.999, RMS difference 3.3°/s", "°/s", (0, 17.2), (-480, 60))
a.plot(t, d.gx, color=BL, lw=2.6, label="Gyro in the flight log"); a.scatter(vt[u][::8], vs[u][::8], s=36, color=OR, edgecolor=BG, lw=1, zorder=3, label="Measured from the onboard video"); a.legend(loc="lower right"); save(f, "roll_video")

f, a = panel("Inertial apogee lands within 5% of the barometer", "Height above the pad. Acceleration integrated twice, using the filter's attitude", "m", (0, 20.6), (0, 2400))
a.plot(t, A.baro, color=BL, lw=2.4); a.plot(t, h, color=OR, lw=2.4); w = (t > 0) & (t < 20.6)
a.text(12, 2130, "Barometer, peak {:,.0f} m".format(A.baro.max()), ha="right"); a.text(11.4, 1540, "Inertial, peak {:,.0f} m".format(h[w].max()))
a.annotate("600 m gap at burnout: likely airflow\nover the pressure port", (2.95, 1069), (4.6, 480), color=DIM, fontsize=12.5, arrowprops=dict(arrowstyle="-", color=DIM, lw=1)); save(f, "height")
bp = t[np.argmax(np.where(t < 30, A.baro, 0))]; ip = t[w][h[w].argmax()]; print("inertial apogee %.2f s, barometer peak %.2f s: %.2f s or %.1f%% later, %.2f s before deployment" % (ip, bp, ip - bp, 100*(ip - bp)/bp, A.DEPLOY - ip))

sep = lambda q: np.degrees(np.arccos(np.clip((nose(Q)*nose(q)).sum(1), -1, 1))); on, off, fine = sep(replay(True)), sep(replay()), sep(expm(1))
f, a = panel("Why the accelerometer is switched off in flight", "Nose direction, difference from the logged flight attitude. PC replay of the log", "degrees", (0, 20.6), (0, 28))
a.plot(t, on, color=OR, lw=2.4); a.plot(t, fine, color=BL, lw=2.4); a.text(10.5, 24.4, "Accelerometer left on: up to %.0f° off" % on[w].max()); a.text(12.2, 5.1, "Off: within %.1f°" % fine[w].max()); save(f, "accel_off")
print("nose error: accelerometer on %.1f, off %.1f, off with the flight C code at the log rate %.1f" % (on[w].max(), fine[w].max(), off[w].max()))

turns = lambda x: np.degrees(x)/360
f, a = panel("Magnetometer roll correlation with Gyroscope roll", "Total roll. The filter never uses the magnetometer, so this is independent", "turns", (0, 17), (-7.8, .4))
a.plot(t, turns(M.r), color=BL, lw=2.6, label="Gyro, integrated"); a.scatter(M.m.t.values[::6] - L, turns(M.ph)[::6], s=36, color=OR, edgecolor=BG, lw=1, zorder=3, label="Magnetometer direction"); a.legend(loc="upper right"); save(f, "mag_roll")

# ---- apogee: height sources, and the detector
s = A.fuse(A.mekf())[:, :, 0]; hit = A.apogee(s[:, 1]); peak = t[np.argmax(np.where(t < 30, A.baro, 0))]
f, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
a = ax[0]; k = t < 20.6; a.plot(t, A.baro, color=BL, lw=2, label="Barometer"); a.plot(t[k], h[k], color=DIM, lw=1.6, ls=(0, (4, 2)), label="Inertial, Mahony attitude"); a.plot(t, s[:, 0], color=OR, lw=2.2, label="Fused, MEKF attitude"); a.legend(loc="lower right"); style(a, "Height above pad", "m", (0, 22), (0, 2350)); a.set_xlabel("Time after liftoff, s")
a = ax[1]; a.axhline(0, color=DIM, lw=.8); a.plot(t, s[:, 1], color=OR, lw=2.2); style(a, "Fused vertical velocity", "m/s", (14, 22), (-26, 60)); a.set_xlabel("Time after liftoff, s")
for T, n, y, ha in ((peak, "barometer peak\n%.2f s" % peak, 50, "right"), (hit, "declared\n%.2f s" % hit, 34, "left"), (A.DEPLOY, "deployment\n%.1f s" % A.DEPLOY, 50, "left")):
    a.axvline(T, color=DIM, lw=1, ls=":"); a.text(T + (.1 if ha == "left" else -.1), y, n, ha=ha, va="center", fontsize=12)
a.scatter([hit], [s[np.abs(t - hit).argmin(), 1]], s=55, color=OR, edgecolor=BG, lw=1.2, zorder=3); save(f, "apogee")

# ---- flight: height and speed, with the events
sp = np.sqrt((d[["vx", "vy", "vz"]].values**2).sum(1)); peak = t[np.argmax(np.where(t < 30, A.baro, 0))]
print("peak speed %.0f m/s at %.1f s | peak height: barometer %.0f, inertial %.0f m" % (sp[k & (t > 0)].max(), t[k & (t > 0)][sp[k & (t > 0)].argmax()], A.baro.max(), h[k].max()))
f, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
a = ax[0]; a.plot(t[k], A.baro[k], color=BL, lw=2.2, label="Barometer"); a.plot(t[k], h[k], color=OR, lw=2.2, label="Inertial, on the filter's attitude"); a.legend(loc="lower right"); style(a, "Height above pad", "m", (0, 20.7), (0, 2550))
a = ax[1]; a.plot(t[k], sp[k], color=OR, lw=2.2); style(a, "Inertial speed", "m/s", (0, 20.7), (0, 325))
for a in ax:
    a.set_xlabel("Time after liftoff, s"); top = a.get_ylim()[1]
    for T, n in ((2.9, "burnout"), (peak, "apogee")): a.axvline(T, color=DIM, lw=1, ls=":"); a.text(T + (.15 if T < 10 else -.15), top*.97, "%s  %.1f s" % (n, T), ha="left" if T < 10 else "right", va="top", fontsize=12, color=DIM)
save(f, "flight")
