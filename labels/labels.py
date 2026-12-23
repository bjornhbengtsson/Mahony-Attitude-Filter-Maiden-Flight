"""Typed sensor labels, drawn in 2D over the rendered take. Never baked into Blender.
  python labels.py frames_dir fps labels.json flight.csv out.mp4 [--still t out.png]"""
import sys, os, json, glob, random, subprocess, math
import numpy as np, cv2, cairocffi as cairo, pandas as pd
W, H = 1280, 720; AMB, WHT = (1, .64, .24), (1, 1, 1)
TEXT = {"U3": ("IMU", "Inertial Measurement Unit", "Gyroscope + Accelerometer", "BMI270   ±2000 °/s   ±16 g"),
        "U12": ("MAG", "Magnetometer", "Senses Earth's magnetic field", "BMM150"),
        "U5": ("BARO", "Barometer", "Air pressure, turned into altitude", "BMP390"),
        "U4": ("GPS", "Global Positioning System", "Position and ground speed", "u-blox MAX-8C"),
        "U1": ("MCU", "Microcontroller", "Runs the Mahony filter", "STM32H750")}
CPS = (20, 75, 85, 90); GAP = .04
def schedule(a):                       # start time of each line for a chip arriving at time a
    return a - .30
def lines(ref, a):
    t = schedule(a); out = []
    for s, c in zip(TEXT[ref], CPS): out.append((s, t, c)); t += len(s)/c + GAP
    return out, t
def ticks(beats):                      # times a character lands, for the sound pass
    return [(st + i/c, k) for r, a in beats for k, (s, st, c) in enumerate(lines(r, a)[0]) for i, ch in enumerate(s) if ch != " "]
def pad_line(ref, d, t):               # real values logged on the pad before launch
    r = d.iloc[int(t*8) % 15]; g = lambda n: r[n]
    return {"U3": f"GYRO X {g('Pre-converted Gyro X'):+6.2f} °/s   ACC X {g('Pre-converted Accel X'):+6.2f} m/s²",
            "U12": f"X {g('Pre-converted Magnetometer X'):+7.2f}   Y {g('Pre-converted Magnetometer Y'):+7.2f}   Z {g('Pre-converted Magnetometer Z'):+9.2f}   RAW",
            "U5": f"{g('Barometric Pressure'):,.0f} Pa   {g('Barometric Temperature'):.1f} °C   {g('Barometric Altitude'):.1f} m",
            "U4": f"{g('GPS Latitude (deg)'):.4f} N   {-g('GPS Longitude (deg)'):.4f} W",
            "U1": f"q  {g('Unit Quaternion W'):+.3f}  {g('Unit Quaternion X'):+.3f}  {g('Unit Quaternion Y'):+.3f}  {g('Unit Quaternion Z'):+.3f}"}[ref]
GLYPH = "ABCDEFGHKLMNPRSTUVXYZ0123456789#/+"
def typed(s, st, c, t, off):
    n = int((t - st)*c) if t < off else int(len(s)*(1 - (t - off)/.22)); n = max(0, min(n, len(s)))
    live = 0 < n < len(s); rng = random.Random(int(t*30)*131 + len(s)); return s[:max(n - (1 if live else 0), 0)] + (rng.choice(GLYPH) if live else ""), live
HALF = {"U3": 92, "U12": 66, "U5": 80, "U4": 178, "U1": 196}
def draw(img, t, J, d):
    for ref, a in J["beats"]:
        off = a + J["hold"] - .05
        if not schedule(a) - .1 <= t < off + .3: continue
        img = img.copy(); g = np.linspace(0, 1, W); m = (1 - .62*np.clip(1 - g/.62, 0, 1)**.7*min(1, (t - schedule(a) + .1)/.3)*(1 if t < off else max(0, 1 - (t - off)/.3)))
        img = cv2.multiply(img, cv2.merge([np.tile((m*255).astype(np.uint8), (H, 1))]*3), scale=1/255)
        buf = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA); s = cairo.ImageSurface.create_for_data(memoryview(buf).cast("B"), cairo.FORMAT_RGB24, W, H); k = cairo.Context(s)
        tr = np.array(J["track"][ref]); cx, cy = np.interp(t, tr[:, 0], tr[:, 1])*W, np.interp(t, tr[:, 0], tr[:, 2])*H; L, end = lines(ref, a)
        def T(x, y, q, size, rgb, al, face, bold=False):
            k.select_font_face(face, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL); k.set_font_size(size); k.set_source_rgba(*rgb, al); k.new_path(); k.move_to(x, y); k.show_text(q); return x + k.text_extents(q)[4]
        x0 = 72
        for (txt, st, c), dy, size, rgb, al, face, bold in zip(L, (-16, 44, 78, 112), (84, 30, 23, 17), (WHT, WHT, WHT, WHT), (1, 1, .82, .62), ("Inter", "Inter", "Inter", "B612 Mono"), (True, True, False, False)):
            q, live = typed(txt, st, c, t, off)
            if q:
                xe = T(x0, cy + dy, q, size, rgb, al, face, bold)
                if live: k.rectangle(xe + 4, cy + dy - size*.72, max(size*.08, 3), size*.78); k.set_source_rgba(*AMB, 1); k.fill()
        if end < t < off: T(x0, cy + 144, pad_line(ref, d, t), 17, AMB, min(1, (t - end)/.15), "B612 Mono", True)
        u = np.clip((t - schedule(a))/.45, 0, 1); u = 1 - (1 - u)**3; u *= 1 if t < off else max(0, 1 - (t - off)/.22)      # hairline leader to the chip
        xe = x0 + (cx - HALF[ref] - x0)*u; k.set_line_width(1.6); k.set_source_rgba(*AMB, .95); k.new_path(); k.move_to(x0, cy); k.line_to(xe, cy); k.stroke()
        if u > .05: k.new_path(); k.arc(xe, cy, 3.4, 0, 7); k.fill()
        s.flush(); return cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
    return img
if __name__ == "__main__":
    D, fps, J, d = sys.argv[1], int(sys.argv[2]), json.load(open(sys.argv[3])), pd.read_csv(sys.argv[4]); fr = sorted(glob.glob(D + "/*.png"))
    up = lambda p: cv2.resize(cv2.imread(p), (W, H), interpolation=cv2.INTER_LANCZOS4)
    if "--still" in sys.argv: i = sys.argv.index("--still"); t = float(sys.argv[i+1]); cv2.imwrite(sys.argv[i+2], draw(up(fr[min(int(t*fps + 1e-6), len(fr)-1)]), t, J, d)); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", sys.argv[5]], stdin=subprocess.PIPE); last = None
    for n in range(round((J["end"] + .3)*30)):
        i = min(int(n/30*fps + 1e-6), len(fr)-1)
        if i != last: base, last = up(fr[i]), i
        ff.stdin.write(cv2.cvtColor(draw(base, n/30, J, d), cv2.COLOR_BGR2RGB).tobytes())
    ff.stdin.close(); ff.wait()
