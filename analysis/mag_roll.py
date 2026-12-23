"""Third roll check: does the magnetometer see the same spin as the gyro?
Units are wrong in this firmware, so each axis is scaled to its own swing first."""
from load import *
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
if __name__ == "__main__":
    print("ellipse axes", fit[6:9].round(2), "radius scatter", np.std(np.hypot(u, v)).round(3))
    print("total roll deg: gyro", round(np.degrees(rm[-1]-rm[0])), "mag", round(np.degrees(ph[-1]-ph[0])), "| rms angle difference", round(float(np.degrees(np.sqrt(((ph-rm)**2).mean()))), 1))
