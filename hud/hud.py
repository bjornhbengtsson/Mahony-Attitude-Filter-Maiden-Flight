"""Launch HUD: real onboard video + real flight log. 2D only, no Blender.
  python hud.py flight.csv launch.mp4 out.mp4 [--still 12.0 out.png]
Every value is read from the CSV. Before the log starts, fields show dashes."""
import sys, math, subprocess, os
import numpy as np, pandas as pd, cv2, cairocffi as cairo
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1280, 720, 30
OFFSET = 3.35       # clip time - log time. Fitted: roll rate from the video vs the gyro, corr 0.9994
T0 = 0.655          # log time of liftoff (accel X leaves 1 g)
BURNOUT, APOGEE, SEP = 3.60, 18.72, 21.38   # log time: state change, baro peak, deployment shock
START, STOP = 1.8, 28.4                     # clip time
AMB, WHT = (1, .60, .18), (1, 1, 1)
d = pd.read_csv(sys.argv[1]); c = d.columns
t = d["Time"].values; col = lambda n: d[n].values
A = np.stack([col(f"Pre-converted Accel {k}") for k in "XYZ"], 1); G = np.stack([col(f"Pre-converted Gyro {k}") for k in "XYZ"], 1)
Q = np.stack([col(f"Unit Quaternion {k}") for k in "WXYZ"], 1); V = np.stack([col(f"Velo {k}") for k in "XYZ"], 1)
for i in range(1, len(Q)):
    if Q[i] @ Q[i-1] < 0: Q[i] *= -1
P, ALT, ST = col("Barometric Pressure"), col("Barometric Altitude"), col("FC State")
MAG = np.stack([col(f"Pre-converted Magnetometer {k}") for k in "XYZ"], 1); TMP = col("Barometric Temperature"); RED = (1, .42, .32)
# GPS: keep the last real fix. Rows with zeroed position or an invalid flag are skipped; FIX_T is when the fix last CHANGED time stamp.
lat, lon, gs, utc = (col(n) for n in ("GPS Latitude (deg)", "GPS Longitude (deg)", "GPS Speed (KmH)", "GPS UTC Time")); okg = (lat != 0) & (d["GPS RMC Status"].values == "b'A'")
FIX, FIX_T = np.zeros((len(t), 3)), np.zeros(len(t)); cur, ct_, cu = np.array([lat[0], lon[0], gs[0]]), t[0], utc[0]
for i in range(len(t)):
    if okg[i]:
        cur = np.array([lat[i], lon[i], gs[i]])
        if utc[i] > cu: cu, ct_ = utc[i], t[i]
    FIX[i], FIX_T[i] = cur, ct_
PAD = np.median(ALT[:16]); VZ = -V[:, 2]; SPD = np.linalg.norm(V, axis=1)
HI = np.r_[0, np.cumsum((VZ[1:] + VZ[:-1]) / 2 * np.diff(t))]          # inertial height above pad
ROLL = np.r_[0, np.cumsum((G[1:, 0] + G[:-1, 0]) / 2 * np.diff(t))]
cam = np.load(os.path.join(HERE, "camera_roll.npy")); good = (cam[:, 2] > 12) & np.isfinite(cam[:, 1])
CT, CR = cam[good, 0] - 1/60 - OFFSET, pd.Series(cam[good, 1]).rolling(5, center=True, min_periods=1).median().values
def ip(x, a): return np.interp(x, t, a)
def quat(x):
    q = np.array([ip(x, Q[:, i]) for i in range(4)]); return q / np.linalg.norm(q)
def R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
FLIP = np.diag([1., -1., -1.])          # log world is Z-down; draw Z-up
NOSE = np.array([FLIP @ R(q)[:, 0] for q in Q])

# ---- drawing helpers
def txt(k, x, y, s, size=14, rgb=WHT, a=1., bold=False, al="l", mono=True):
    k.select_font_face("B612 Mono" if mono else "B612", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    k.set_font_size(size); k.set_source_rgba(*rgb, a)
    if al != "l": x -= k.text_extents(s)[4] * (.5 if al == "c" else 1)
    k.move_to(x, y); k.show_text(s)
def line(k, pts, w=1, rgb=WHT, a=1., close=False):
    k.set_line_width(w); k.set_source_rgba(*rgb, a); k.move_to(*pts[0])
    for p in pts[1:]: k.line_to(*p)
    if close: k.close_path()
    k.stroke()

# ---- attitude view: rocket inside a unit sphere, nose track burned onto the sphere
AX, AY, AR = 1108, 214, 112
az, el = math.radians(-60), math.radians(20)
E1 = np.array([-math.sin(az), math.cos(az), 0]); E3 = np.array([math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el)]); E2 = np.cross(E3, E1)
def pj(p): p = np.atleast_2d(p); return np.stack([AX + AR * p @ E1, AY - AR * p @ E2], 1), p @ E3
th = np.linspace(0, 2*np.pi, 73)
LAT = [np.stack([math.cos(l)*np.cos(th), math.cos(l)*np.sin(th), 0*th + math.sin(l)], 1) for l in np.radians([-60, -30, 0, 30, 60])]
LON = [np.stack([np.cos(th)*math.cos(l), np.cos(th)*math.sin(l), np.sin(th)], 1) for l in np.radians([0, 45, 90, 135])]
def split(k, pts, w, rgb, af, ab):
    s, z = pj(pts)
    for i in range(len(s)-1): line(k, [s[i], s[i+1]], w, rgb, af if z[i] + z[i+1] > 0 else ab)
def attitude(k, x):
    k.set_source_rgba(0, 0, 0, .62); k.rectangle(AX-150, 44, 300, 372); k.fill()
    line(k, [(AX-150, 44), (AX+150, 44)], 1.5, WHT, .8)
    txt(k, AX-138, 64, "ATTITUDE", 13, WHT, .95, True); txt(k, AX+138, 64, "MAHONY", 13, AMB, 1, True, "r")
    g = cairo.RadialGradient(AX-30, AY-40, 8, AX, AY, AR); g.add_color_stop_rgba(0, .20, .24, .30, .5); g.add_color_stop_rgba(1, .03, .04, .06, .5)
    k.set_source(g); k.new_path(); k.arc(AX, AY, AR, 0, 7); k.fill()
    for i, L in enumerate(LAT): split(k, L, 1.4 if i == 2 else .8, WHT, .55 if i == 2 else .18, .08)
    for L in LON: split(k, L, .8, WHT, .16, .06)
    q = quat(max(x, 0)); M = FLIP @ R(q); roll = math.radians(ip(max(x, 0), ROLL))
    for i in range(72):                                   # roll dial turns with integrated roll
        a = roll + i * math.pi / 36; r0, r1 = AR + 6, AR + (16 if i % 9 == 0 else 10); hot = i == 0
        line(k, [(AX+r0*math.sin(a), AY-r0*math.cos(a)), (AX+(r1+4*hot)*math.sin(a), AY-(r1+4*hot)*math.cos(a))], 3 if hot else 1.2, AMB if hot else WHT, 1 if hot else (.75 if i % 9 == 0 else .3))
    n = np.searchsorted(t, x); a0 = max(np.searchsorted(t, T0), 0)
    if n > a0 + 1:                                        # nose track, newest brightest
        s, z = pj(NOSE[a0:n]); m = len(s)
        for i in range(m-1): line(k, [s[i], s[i+1]], 2.4, AMB, (.25 + .75 * math.exp(-(m-i)/45)) * (1 if z[i] > 0 else .4))
    # rocket: solid sections shaded by facing, long axis = body X
    r, seg = .085, 20; an = np.linspace(0, 2*np.pi, seg+1)
    def ring(xx, rr): return np.stack([0*an + xx, rr*np.cos(an), rr*np.sin(an)], 1)
    prof = [(-.78, r), (-.05, r), (.32, r), (.45, r*.93), (.60, r*.70), (.72, r*.38), (.80, .004)]
    faces = []
    for j in range(len(prof)-1):
        a_, b_ = ring(*prof[j]), ring(*prof[j+1]); base = (.10, .35, .95) if j == 0 else (.92, .93, .95)
        for i in range(seg): faces.append((np.array([a_[i], a_[i+1], b_[i+1], b_[i]]), base))
    for f in range(4):
        a = math.pi/4 + f*math.pi/2; u = np.array([0, math.cos(a), math.sin(a)])
        faces.append((np.array([[-.78, 0, 0]+u*r, [-.55, 0, 0]+u*r, [-.68, 0, 0]+u*.26, [-.82, 0, 0]+u*.26]), (AMB if f == 0 else (.92, .93, .95))))
    out = []
    lgt = E3*.75 + E2*.6 - E1*.3; lgt /= np.linalg.norm(lgt)
    for v, base in faces:
        w = v @ M.T; nn = np.cross(w[1]-w[0], w[3]-w[0]); nn = nn / (np.linalg.norm(nn) + 1e-9)
        ce = w.mean(0); fin = len(out) >= 0 and abs(np.linalg.norm(v[2][1:]) - .26) < 1e-6
        if not fin and nn @ E3 * (1 if (nn @ (ce - M[:, 0]*(ce @ M[:, 0]))) > 0 else -1) < 0: continue
        out.append((ce @ E3, pj(w)[0], base, .25 + .75 * abs(nn @ lgt)))
    for _, s, b, sh in sorted(out, key=lambda z: z[0]):
        k.set_source_rgba(*(ch*sh for ch in b), 1); k.move_to(*s[0]); [k.line_to(*p) for p in s[1:]]; k.close_path(); k.fill_preserve(); k.set_line_width(.6); k.stroke()
    nz = M[:, 0]; (tip,), _ = pj(nz); k.new_path(); k.arc(*tip, 4, 0, 7); k.set_source_rgba(*AMB, 1); k.fill()
    tilt = math.degrees(math.acos(np.clip(nz[2], -1, 1))); live = x >= 0
    y = 366; txt(k, AX-138, y, "TILT", 13, WHT, .7); txt(k, AX-138, y+34, f"{tilt:5.1f}°" if live else "--.-°", 25, WHT, 1, True)
    txt(k, AX+138, y, "ROLL RATE °/s", 13, WHT, .7, al="r")
    txt(k, AX+138, y+18, f"GYRO {ip(x, G[:,0]):+6.0f}" if live else "GYRO    ---", 14, WHT, 1, True, "r")
    ok = T0+.4 < x < 17.2; txt(k, AX+138, y+36, f"VIDEO {np.interp(x, CT, CR):+6.0f}" if ok else "VIDEO    ---", 14, AMB, 1 if ok else .55, True, "r")

yy, xx = np.mgrid[0:H, 0:W]
SHADE = (255*np.clip(1 - .85*np.clip((yy-H*.70)/(H*.22), 0, 1) - .25*np.clip((H*.1-yy)/(H*.1), 0, 1), 0, 1)).astype(np.uint8); SHADE = cv2.merge([SHADE]*3)
NAMES = {3: "LAUNCH DETECT", 4: "ASCENT", 5: "COAST"}
def frame(img, ct):
    x = ct - OFFSET; T = x - T0; live = x >= 0
    img = cv2.multiply(img, SHADE, scale=1/255); buf = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA); s = cairo.ImageSurface.create_for_data(memoryview(buf).cast("B"), cairo.FORMAT_RGB24, W, H); k = cairo.Context(s)
    # sensor board: every sensor shown in the film, with what it logged
    k.set_source_rgba(0, 0, 0, .60); k.rectangle(22, 44, 282, 482); k.fill(); line(k, [(22, 44), (304, 44)], 1.5, WHT, .8)
    txt(k, 34, 64, "FLIGHT LOG", 13, WHT, .95, True); txt(k, 292, 64, f"{int(np.searchsorted(t, x)):04d}" if live else "WAIT", 13, WHT, .7, al="r")
    i = max(np.searchsorted(t, x, "right") - 1, 0); y = 86; use = ST[i] <= 3
    def head(n, note="", rgb=WHT):
        nonlocal y; line(k, [(34, y-13), (292, y-13)], .8, WHT, .22); txt(k, 34, y+3, n, 13, WHT, .95, True); txt(k, 292, y+3, note, 12, rgb, .85, al="r"); y += 20
    def row(n, val, u, rgb=WHT, a=1.):
        nonlocal y; txt(k, 34, y, n, 13, WHT, .65); txt(k, 226, y, val if live else "---", 14, rgb, a, True, "r"); txt(k, 292, y, u, 12, WHT, .6, al="r"); y += 17
    head("IMU", "FEEDS FILTER", AMB)
    for j, n in enumerate("XYZ"): row("GYRO " + n, f"{G[i,j]:+8.1f}", "°/s", AMB)
    for j, n in enumerate("XYZ"): row("ACC  " + n, f"{A[i,j]:+8.1f}", "m/s²", AMB if use else WHT)
    y += 8; head("MAG", "UNCALIBRATED")
    for j, n in enumerate("XYZ"): row("MAG  " + n, f"{MAG[i,j]:+8.1f}", "raw")
    y += 8; head("BARO"); row("PRESSURE", f"{P[i]:,.0f}", "Pa"); row("TEMP", f"{TMP[i]:.1f}", "°C")
    fresh = live and x - FIX_T[i] < 1.6; y += 8; head("GPS", ("FIX" if fresh else "NO NEW FIX") if live else "--", WHT if fresh or not live else RED)
    a = 1 if fresh else .55; row("LAT", f"{FIX[i,0]:.4f}", "°N", WHT, a); row("LON", f"{-FIX[i,1]:.4f}", "°W", WHT, a); row("GROUND SPD", f"{FIX[i,2]/3.6:.0f}", "m/s", WHT, a)
    y += 8; head("ACCEL CORRECTION", ("ON" if use else "OFF") if live else "--", AMB if use else WHT)
    y += 6; head("ATTITUDE q", "FILTER OUTPUT", AMB)
    for j, n in enumerate("wxyz"): txt(k, 34 + 134*(j % 2), y + 17*(j//2), f"q{n}", 13, WHT, .65); txt(k, 158 + 134*(j % 2), y + 17*(j//2), f"{Q[i,j]:+.4f}" if live else "---", 13, AMB, 1, True, "r")
    y += 36
    if live and np.abs(A[i]).max() > 156.5: txt(k, 34, y+2, "ACCEL SATURATED 16 G", 13, RED, 1, True)
    attitude(k, x)
    # lower band
    ins = live and x < SEP
    txt(k, 150, 592, "SPEED", 13, WHT, .75, al="c", mono=False); txt(k, 150, 640, f"{ip(x, SPD):.0f}" if ins else "---", 46, WHT, 1, True, "c", False); txt(k, 150, 664, "M/S  INERTIAL", 13, WHT, .75, al="c", mono=False)
    txt(k, 1130, 592, "ALTITUDE AGL", 13, WHT, .75, al="c", mono=False); txt(k, 1130, 640, f"{max(ip(x, ALT)-PAD, 0):.0f}" if live else "---", 46, WHT, 1, True, "c", False)
    txt(k, 1130, 664, "M  BAROMETER", 13, WHT, .75, al="c", mono=False); txt(k, 1130, 688, f"INERTIAL {ip(x, HI):.0f}" if ins else "INERTIAL ---", 13, WHT, .75, al="c", mono=False)
    sg = "+" if T >= 0 else "-"; txt(k, 640, 622, f"T{sg}00:{abs(T):04.1f}", 40, WHT, 1, True, "c", False)
    txt(k, 640, 582, "STATE  " + (NAMES[ST[i]] if live else "STANDBY"), 13, WHT, .85, True, "c")
    x0, x1, yb = 330, 950, 652; X = lambda ct_: x0 + (x1-x0)*(ct_-START)/(STOP-START)
    line(k, [(x0, yb), (x1, yb)], 2, WHT, .3); line(k, [(x0, yb), (X(ct), yb)], 3, WHT, 1)
    for tt, n, dy in ((T0, "LIFTOFF", 22), (BURNOUT, "BURNOUT", 22), (APOGEE, "APOGEE", 22), (SEP, "DEPLOY", 22)):
        on = x >= tt; k.new_path(); k.arc(X(tt+OFFSET), yb, 5, 0, 7); k.set_source_rgba(*((1,1,1) if on else (.45,.45,.45)), 1); k.fill(); txt(k, X(tt+OFFSET), yb+dy, n, 12, WHT, .95 if on else .55, al="c", mono=False)
    if APOGEE + .3 < x < APOGEE + 2.5: txt(k, 640, 698, "APOGEE NOT DETECTED ONBOARD: STATE HELD AT COAST", 13, (1, .35, .25), 1, True, "c")
    s.flush(); return cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)

if __name__ == "__main__":
    v = cv2.VideoCapture(sys.argv[2])
    if "--still" in sys.argv:
        j = sys.argv.index("--still"); a = float(sys.argv[j+1]); v.set(cv2.CAP_PROP_POS_FRAMES, round(a*30)); cv2.imwrite(sys.argv[j+2], frame(v.read()[1], a)); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE)
    n0 = round(START*30); v.set(cv2.CAP_PROP_POS_FRAMES, n0)
    for n in range(n0, round(STOP*30)): ff.stdin.write(cv2.cvtColor(frame(v.read()[1], n/30), cv2.COLOR_BGR2RGB).tobytes())
    ff.stdin.close(); ff.wait()
