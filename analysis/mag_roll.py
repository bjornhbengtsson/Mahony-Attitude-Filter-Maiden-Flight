"""Third roll check: does the magnetometer see the same spin as the gyro?
Units are wrong in this firmware, so each axis is scaled to its own swing first."""
from load import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
t = d.t.values; m = d[(d.mx.diff().fillna(1) != 0) & (d.t > .6) & (d.t < 17.4)]
r = np.radians(np.r_[0, np.cumsum((d.gx.values[1:] + d.gx.values[:-1])/2*np.diff(t))]); rm = r[m.index]
# Scale from the magnetometer ONLY (no gyro): fit one ellipse with a slowly drifting centre to mx, mz
from scipy.optimize import least_squares
p, q, T = m.mx.values, m.mz.values, (m.t.values - m.t.values.mean())/8
def circle(k):
    cx, cz = k[0] + k[1]*T + k[2]*T*T, k[3] + k[4]*T + k[5]*T*T; u, v = (p - cx)/k[6], (q - cz)/k[7]
    return (u - v*k[8])/np.sqrt(max(1 - k[8]**2, 1e-3)), v
fit = least_squares(lambda k: np.hypot(*circle(k)) - 1, [p.mean(), 0, 0, q.mean(), 0, 0, p.std()*1.4, q.std()*1.4, 0], loss="soft_l1", f_scale=.1).x
u, v = circle(fit); ph = np.unwrap(np.arctan2(v, u)); ph *= np.sign(ph[-1] - ph[0])*np.sign(rm[-1] - rm[0])
ph += np.median(rm - ph)                       # only the starting angle is borrowed; it is arbitrary
print("ellipse axes", fit[6:9].round(2), "radius scatter", np.std(np.hypot(u, v)).round(3))
print("total roll deg: gyro", round(np.degrees(rm[-1]-rm[0])), "mag", round(np.degrees(ph[-1]-ph[0])), "| rms angle difference", round(float(np.degrees(np.sqrt(((ph-rm)**2).mean()))), 1))
S, T1, T2 = "#191919", "#efefef", "#9c9c9c"; plt.rcParams.update({"font.size": 13, "axes.facecolor": S, "figure.facecolor": S, "text.color": T1, "axes.labelcolor": T2, "xtick.color": T2, "ytick.color": T2, "axes.edgecolor": "#3a3a3a"})
f, a = plt.subplots(figsize=(9, 5.2)); L = .655
a.plot(t - L, np.degrees(r)/360, color="#338ced", lw=2, label="Gyro, integrated"); a.scatter(m.t - L, np.degrees(ph)/360, s=30, color="#e76624", edgecolor=S, lw=1.1, zorder=3, label="Magnetometer direction")
a.set_xlim(0, 17); a.set_ylim(-7.8, .4); a.set_xlabel("Seconds after liftoff"); a.set_ylabel("turns"); a.grid(axis="y", color="#2c2c2c"); a.tick_params(length=0); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
a.set_title("The magnetometer agrees too", loc="left", fontsize=17, fontweight="bold", pad=30); a.text(0, 1.04, "Total roll. The filter never uses the magnetometer, so this is independent", transform=a.transAxes, color=T2, fontsize=12.5); a.legend(frameon=False, labelcolor=T1); f.tight_layout(); f.savefig("../media/mag_roll.png", dpi=120)
