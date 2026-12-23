"""Would a Kalman filter have caught apogee on this flight?
1. The MEKF (../mekf, C code) gives attitude from the gyro, levelled on the pad by the accelerometer.
2. A two-state Kalman filter (this file) fuses vertical acceleration and barometer into height and velocity.
Both run forward through the log one row at a time, so they never see the future.
The attitude logged in flight is not used, except to compare against."""
from load import *
import subprocess, os

L, G, DEPLOY, COAST = .655, 9.80665, 20.7, 5       # liftoff in log time, gravity, deployment shock, FC state number
t = d.t.values - L
baro = (d.alt - d.alt[:16].median()).values        # height above the pad
acc = d[["ax", "ay", "az"]].values
ROWS = d[["t", "st", "ax", "ay", "az", "gx", "gy", "gz"]].to_csv(sep=" ", header=False, index=False)

def mekf(accel_std=.05, gyro_noise=.005, gyro_offset=0.):
    """Runs the C filter. Returns world up, seen in the body frame, for every row."""
    r = subprocess.run([os.path.abspath("replay/mekf_replay"), str(accel_std), str(gyro_noise), str(gyro_offset)], input=ROWS, capture_output=True, text=True, check=True).stdout
    m = np.array([l.split() for l in r.splitlines()], float); assert len(m) == len(d)
    return m[:, :3]

def logged_up():
    w, x, y, z = d[["qw", "qx", "qy", "qz"]].values.T      # flight firmware: world z points down
    return -np.stack([2*(x*z - w*y), 2*(y*z + w*x), w*w - x*x - y*y + z*z], 1)

def fuse(up, sig_a=2., sig_b=3., k=600/277**2, bias=0.):
    """sig_a: accel noise, m/s^2. sig_b: barometer noise at rest, m. bias: accel error added, m/s^2.
    k: extra barometer doubt per (m/s)^2. Airflow error grows with speed squared; 600 m at 277 m/s.
    Settings may be arrays, to run many at once."""
    a = (up*acc).sum(1) - G
    sig_a, sig_b, k, bias = np.broadcast_arrays(*np.atleast_1d(sig_a, sig_b, k, bias))
    n = len(sig_a); h, v = np.zeros(n), np.zeros(n); P, X, V = np.ones(n), np.zeros(n), np.full(n, .01); out = np.empty((len(t), 2, n))
    for i in range(len(t)):
        T = t[i] - t[i-1] if i else 0.
        u, q = a[i] + bias, sig_a**2
        h, v = h + v*T + u*T*T/2, v + u*T                                       # predict
        P, X, V = P + 2*T*X + T*T*V + q*T**4/4, X + T*V + q*T**3/2, V + q*T*T
        S = P + sig_b**2 + (k*v*v)**2; Kh, Kv, e = P/S, X/S, baro[i] - h        # correct
        h, v = h + Kh*e, v + Kv*e
        P, X, V = P - Kh*P, X - Kh*X, V - Kv*X
        out[i] = h, v
    return out

def declare(hit, n):
    """First time that a condition has held for n rows in a row, in COAST."""
    c = 0
    for i in range(len(t)):
        c = c + 1 if hit[i] else 0
        if c >= n and d.st[i] == COAST: return t[i]
    return np.nan

apogee = lambda v: declare((v < 0) & (d.st.values == COAST), 5)                 # the proposed rule
falling = lambda n: declare(np.r_[False, np.diff(d.alt.values) < 0], n)         # the rule that flew, once per log row

if __name__ == "__main__":
    up = mekf(); print("MEKF ran all %d rows" % len(up)); s = fuse(up)[:, :, 0]; hit = apogee(s[:, 1]); peak = t[np.argmax(np.where(t < 30, baro, 0))]
    f = (t > 0) & (t < DEPLOY)
    e = np.degrees(np.arccos(np.clip((up*logged_up()).sum(1), -1, 1)))
    print("MEKF up direction against the logged attitude, liftoff to deployment: within %.1f deg" % e[f].max())
    print("barometer peak %.2f s, height %.0f m | fused peak height %.0f m" % (peak, baro.max(), s[f, 0].max()))
    print("apogee declared %.2f s: %.2f s after the barometer peak, %.2f s before deployment" % (hit, hit-peak, DEPLOY-hit))
    print("same rule with the logged Mahony attitude: %.2f s" % apogee(fuse(logged_up())[:, 1, 0]))
    A, B, K, E = [g.ravel() for g in np.meshgrid([.5, 1, 2, 4], [1, 3, 10], [.5, 1, 2], [-.5, 0, .5], indexing="ij")]
    T = []
    for std in (.02, .05, .1):
        for off in (-.5, 0, .5):
            r = fuse(mekf(accel_std=std, gyro_offset=off), A, B, K*600/277**2, E)
            T += [(apogee(r[:, 1, j]), std, off, A[j], B[j], K[j], E[j]) for j in range(len(A))]
    x = np.array([q[0] for q in T]); print("sweep: %d settings, declared from %.2f to %.2f s, %d after deployment, %d never" % (len(x), np.nanmin(x), np.nanmax(x), (x > DEPLOY).sum(), np.isnan(x).sum()))
    T.sort(); print("  earliest", [float(q) for q in T[0]], "latest", [float(q) for q in T[-1]], "(accel std, gyro offset, sig_a, sig_b, k factor, accel error)")
    print("flown rule at the log rate:", ", ".join("%d samples %.2f s" % (n, falling(n)) for n in (2, 3, 5, 10, 16)))
