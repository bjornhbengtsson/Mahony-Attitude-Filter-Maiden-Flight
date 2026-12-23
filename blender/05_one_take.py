"""
The whole pre-launch film as ONE continuous camera move. No cuts.

One scene is built once. pose(t) places every part, light and the camera for
time t in seconds, so any moment can be checked as a still before it is animated.

  python 05_one_take.py --stills 0,3,6,9 --tier grey --out stills/
  python 05_one_take.py --range 0 44.6 --fps 12 --tier play --out play/
  blender -b -P 05_one_take.py -- --range 0 44.6 --fps 30 --tier final --engine eevee --out final/

World: the finished rocket stands upright on +Z, fins at z = 0, units in cm.
The board also stands upright from the first frame. The camera starts rolled 90
degrees so the board LOOKS flat; un-rolling the camera is the first reveal.
"""
import argparse, bisect, importlib.util, json, math, os, sys
import bpy
from mathutils import Matrix, Vector
HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("shots", os.path.join(HERE, "03_shots.py"))
S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
ease, lerp = S.ease, S.lerp

# Sensor beats: (reference designator, arrival time). Each holds for HOLD seconds.
BEATS = [("U3", 10.8), ("U12", 14.2), ("U5", 17.6), ("U4", 21.0), ("U1", 24.4)]
HOLD = 2.6
O = 9.6                    # everything after the sensors starts this much later than in cut 1
END = 35.0 + O
R = 3.9                    # airframe radius: PLACEHOLDER until the real CAD arrives
JOINT = 70.0               # booster / payload joint height
BAY = Vector((0, 0, JOINT))
# board axes -> world: long axis up, component side facing -Y
B2W = Matrix(((0, -1, 0, 0), (0, 0, -1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
SEAT = 0.95                # onboard camera lens height above the skin, fitted by eye to the footage
LIFT = Vector((0, -0.6, 0))   # board sits just off the bay centreline


def ramp(t, a, b): return ease((t - a) / (b - a))


class Keys:
    """Smooth curve through (time, value) keys: cubic Hermite, monotone-safe tangents."""
    def __init__(self, ks): self.t = [k[0] for k in ks]; self.v = [Vector(k[1]) for k in ks]
    def tan(self, i):
        t, v = self.t, self.v
        if i in (0, len(t) - 1): return v[0] * 0
        a, b = (v[i] - v[i-1]) / (t[i] - t[i-1]), (v[i+1] - v[i]) / (t[i+1] - t[i])
        return Vector([0 if p * q <= 0 else 2 * p * q / (p + q) for p, q in zip(a, b)])
    def __call__(self, x):
        t = self.t
        if x <= t[0]: return self.v[0].copy()
        if x >= t[-1]: return self.v[-1].copy()
        i = bisect.bisect_right(t, x) - 1; h = t[i+1] - t[i]; s = (x - t[i]) / h
        return (self.v[i] * (2*s**3 - 3*s*s + 1) + self.tan(i) * h * (s**3 - 2*s*s + s)
                + self.v[i+1] * (3*s*s - 2*s**3) + self.tan(i+1) * h * (s**3 - s*s))


class Film:
    def __init__(self, tier):
        self.clay = tier == "grey"
        b = self.board = S.Board(self.clay)
        self.home = Matrix.Translation(BAY + LIFT) @ B2W
        self.M = lambda p: self.home @ Vector(p)                    # board coords -> world point
        self.D = lambda v: (B2W.to_3x3() @ Vector(v)).normalized()  # board coords -> world direction
        self._pulse_setup()
        mat = S.material
        white, blue = mat("white", (.55,.55,.55), .3), mat("blue", (.01,.06,.28), .25)
        dark, steel, ply = mat("coupler", (.05,.055,.065), .35), mat("steel", (.45,.45,.47), .25, 1), mat("sled", (.05,.05,.055), .6)
        up = Matrix.Rotation(-math.pi/2, 4, "Y")   # tubes are built along X; stand them on Z
        def stand(o): o.matrix_world = up @ o.matrix_world; return o
        self.objs = {}
        def add(name, objs): self.objs[name] = [(o, o.matrix_world.copy()) for o in objs]
        add("booster", [stand(S.tube("booster", R, JOINT-.15, blue, JOINT/2))] + [stand(f) for f in S.fins(R, 9, white)])
        add("payload", [stand(S.tube("payload", R, 36, white, JOINT+18))])
        add("nose", [stand(S.nose(R, 27, white, JOINT+36))])
        add("coupler", [stand(S.tube("bay", R-.2, 17, dark, JOINT))])
        bpy.ops.mesh.primitive_cube_add(size=1); s = bpy.context.object; s.data.materials.append(ply)
        s.matrix_world = Matrix.Translation(BAY + Vector((0, 0.15, 0))) @ Matrix.Diagonal((5.6, .3, 13, 1))
        rods = []
        for x in (-2.45, 2.45):
            bpy.ops.mesh.primitive_cylinder_add(radius=.16, depth=17, vertices=24); o = bpy.context.object
            o.data.materials.append(steel); o.matrix_world = Matrix.Translation(BAY + Vector((x, .55, 0))); rods.append(o)
        add("sled", [s, *rods])
        A = S.area; z = (0, 0, 0)
        self.L = {n: A(n, (0, 0, 1), z, 1, 0, sy) for n, sy in
                  (("sweep", 3.2), ("logo", 2), ("key", 3), ("rim", 8), ("fill", 3), ("stripL", 150), ("stripR", 150), ("top", 30), ("sun", 60))}
        c = bpy.data.lights.new("chip", "POINT"); c.color, c.shadow_soft_size = S.ACCENT, .05
        self.chip = bpy.data.objects.new("chip", c); bpy.context.collection.objects.link(self.chip)
        self._camera_path()

    # ------------------------------------------------ current running through the real copper
    def _pulse_setup(self):
        b = self.board
        bpy.ops.mesh.primitive_plane_add(size=1); o = bpy.context.object; o.name = "copper"
        o.scale = (b.size.x, b.size.y, 1); o.location = (0, 0, .0012); o.parent = b.root; o.matrix_parent_inverse = b.root.matrix_world.inverted()
        m = bpy.data.materials.new("current"); m.use_nodes = True; o.data.materials.append(m); t = m.node_tree; N, K = t.nodes, t.links; N.clear()
        def math_(op, a, b=None, clamp=False):
            n = N.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
            for i, v in enumerate((a, b)):
                if v is None: continue
                if isinstance(v, (int, float)): n.inputs[i].default_value = v
                else: K.new(v, n.inputs[i])
            return n.outputs[0]
        def val(): n = N.new("ShaderNodeValue"); n.outputs[0].default_value = 0; return n.outputs[0]
        img = N.new("ShaderNodeTexImage"); img.image = bpy.data.images.load(os.path.join(HERE, "assets", "copper_top.png")); img.image.colorspace_settings.name = "Non-Color"
        geo = N.new("ShaderNodeNewGeometry"); d = N.new("ShaderNodeVectorMath"); d.operation = "DISTANCE"; K.new(geo.outputs["Position"], d.inputs[0]); self.p_centre = d.inputs[1]
        dist = d.outputs["Value"]; self.p_sign, self.p_gain, self.p_r = val(), val(), [val(), val()]; tot = hot = 0.0
        for r in self.p_r:                       # behind = how far the wavefront has already passed this point
            behind = math_("MULTIPLY", math_("SUBTRACT", r, dist), self.p_sign); on = math_("GREATER_THAN", behind, 0.0)
            tot = math_("ADD", tot, math_("MULTIPLY", on, math_("EXPONENT", math_("MULTIPLY", behind, -3.2))))
            hot = math_("ADD", hot, math_("MULTIPLY", on, math_("EXPONENT", math_("MULTIPLY", behind, -14.0))))
        mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; K.new(math_("MULTIPLY", hot, 1.0, True), mix.inputs["Factor"])
        cols = [i for i in mix.inputs if i.type == "RGBA"]; cols[0].default_value = (*S.ACCENT, 1); cols[1].default_value = (1, .93, .8, 1)
        em = N.new("ShaderNodeEmission"); K.new(next(x for x in mix.outputs if x.type == "RGBA"), em.inputs[0])
        K.new(math_("MULTIPLY", math_("ADD", tot, math_("MULTIPLY", hot, 2.5)), self.p_gain), em.inputs[1])
        tr, ms, out = N.new("ShaderNodeBsdfTransparent"), N.new("ShaderNodeMixShader"), N.new("ShaderNodeOutputMaterial")
        K.new(math_("MULTIPLY", img.outputs["Color"], math_("MULTIPLY", tot, 3.0, True)), ms.inputs[0]); K.new(tr.outputs[0], ms.inputs[1]); K.new(em.outputs[0], ms.inputs[2]); K.new(ms.outputs[0], out.inputs[0])
        self.copper = o
        # hairline outline on each chip's top edge and foot
        self.edge = {}
        for ref, _ in BEATS:
            lo, hi = b.bounds(b.parts[ref]); e = bpy.data.materials.new("edge_" + ref); e.use_nodes = True; e.node_tree.nodes.clear()
            em = e.node_tree.nodes.new("ShaderNodeEmission"); em.inputs[0].default_value = (1, .62, .25, 1); ou = e.node_tree.nodes.new("ShaderNodeOutputMaterial"); e.node_tree.links.new(em.outputs[0], ou.inputs[0])
            cu = bpy.data.curves.new("edge", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = .0035 * max(1, (hi.x - lo.x) / .35) ** .5
            for z in (hi.z + .002, .006):
                sp = cu.splines.new("POLY"); sp.points.add(3); sp.use_cyclic_u = True
                for p, (x, y) in zip(sp.points, ((lo.x, lo.y), (hi.x, lo.y), (hi.x, hi.y), (lo.x, hi.y))): p.co = (x, y, z, 1)
            q = bpy.data.objects.new("edge_" + ref, cu); bpy.context.collection.objects.link(q); cu.materials.append(e)
            q.parent = b.root; q.matrix_parent_inverse = b.root.matrix_world.inverted(); self.edge[ref] = (q, em.inputs[1])

    def _pulse(self, t):
        PERIOD, live = 1.15, None
        for ref, a in BEATS:
            k = ramp(t, a - .55, a - .35) * (1 - ramp(t, a + HOLD - .15, a + HOLD + .35)); q, e = self.edge[ref]; q.hide_render = k < .01
            if k < .01: continue
            live = ref; x = max(t - (a - .45), 0); ph = (x % PERIOD) / PERIOD; beat = math.exp(-ph * 5.5)
            flick = 1 if x > .5 else (1 if int(x * 30) % 3 else .15)         # two quick stutters as it powers on
            mcu = ref == S.MCU; reach = 5.2 if mcu else 3.4
            self.p_centre.default_value = self.M(self.board.centre[ref]); self.p_sign.default_value = -1 if mcu else 1
            for i, r in enumerate(self.p_r):
                n = x / PERIOD - i; f = (n % 2) / 2 if n >= 0 else None      # each front lives two periods
                r.default_value = (-99 if not mcu else 99) if f is None else (reach * (1 - f) if mcu else .1 + reach * f)
            self.p_gain.default_value = 9 * k * flick
            if mcu: beat = math.exp(-((ph - .98) % 1) * 5.5)
            e.default_value = k * flick * (1.2 + 16 * beat); self.chip.data.energy = k * flick * (.10 + .9 * beat) * (3 if ref in ("U4", "U1") else 1)
            self.chip.location = self.M(Vector(self.board.centre[ref]) + Vector((.0, .15, .75 if ref in ("U4", "U1") else .4)))
        self.copper.hide_render = live is None; self.chip.hide_render = live is None
        return live

    # ------------------------------------------------ camera
    def _camera_path(self):
        M, c = self.M, self.board.centre
        # board.centre is measured with the board flat at the origin: that IS board coords
        def over(ref, off): return M(Vector(c[ref]) + Vector(off))
        flat = self.D((0, 0, 1)); up = Vector((0, 0, 1))
        # framing for each chip: camera offset, and how far left of the chip we aim (leaves room for its label)
        VIEW = {"U3": ((-.35, -2.3, 2.9), .34), "U12": ((-.35, -2.2, 2.7), .32), "U5": ((-.35, -2.3, 2.7), .32),
                "U4": ((-.5, -4.0, 5.0), .62), "U1": ((-.7, -6.4, 7.6), 1.15)}
        P, G = [], []
        for ref, a in BEATS:
            off, left = VIEW[ref]; aim_ = Vector(c[ref]) + Vector((-left, 0, 0))
            for tt, push in ((a, 1.0), (a + HOLD, .90)): P.append((tt, M(aim_ + Vector(off) * push))); G.append((tt, M(aim_)))
        LOGO = Vector((-3.18, -1.66, 0))
        self.pos = Keys([
            (0.0, M(LOGO + Vector((-.15, -1.55, 3.7)))), (3.0, M(LOGO + Vector((.05, -1.75, 3.35)))),   # square on to the logo
            (6.2, M((-0.9, -11.6, 6.0))), (9.0, M((0.0, -13.4, 8.6))), *P,
            (20.0 + O, (5, -20, JOINT + 5)), (23.0 + O, (15, -26, JOINT + 11)), (25.0 + O, (34, -112, JOINT + 11)),
            (27.5 + O, (66, -285, JOINT + 10)), (29.0 + O, (58, -262, JOINT + 40)), (31.0 + O, (5, -40, 172)),
            (32.2 + O, (0, 2.2, 147)), (33.6 + O, (0, R + 2.6, 112)), (34.6 + O, (0, R + SEAT, 67)), (END, (0, R + SEAT, 67))])
        self.tgt = Keys([
            (0.0, M(LOGO)), (3.0, M(LOGO)), (6.2, M((-.3, 0, 1.1))), (9.0, M((0, 0, .1))), *G,
            (20.0 + O, BAY), (23.0 + O, BAY + Vector((0, 0, 1))), (27.5 + O, (0, 0, 64)), (29.0 + O, (0, 0, 72)), (31.0 + O, (0, 0, 125)),
            (32.2 + O, (0, 2.3, 100)), (33.6 + O, (0, R + 2.6, 20)), (34.6 + O, (0, R + SEAT, 0)), (END, (0, R + SEAT, 0))])
        self.up = Keys([(0, self.D((0, 1, .3))), (3, self.D((0, 1, .3))), (6, flat), (17.8 + O, flat), (21.5 + O, up), (30.0 + O, up), (32.0 + O, (0, 1, .02)), (END, (0, 1, .02))])
        self.lens = Keys([(0, (62,0,0)), (3, (62,0,0)), (6, (50,0,0)), (9, (50,0,0)), (10.8, (70,0,0)), (17.4 + O, (70,0,0)), (20 + O, (45,0,0)),
                          (23 + O, (42,0,0)), (27.5 + O, (38,0,0)), (31 + O, (28,0,0)), (34.6 + O, (19.0,0,0)), (END, (19.0,0,0))])
        self.stop = Keys([(0, (2.2,0,0)), (3, (2.2,0,0)), (6, (2.4,0,0)), (9, (2.0,0,0)), (10.8, (.9,0,0)), (20.4, (.9,0,0)), (21.0, (1.6,0,0)), (17.4 + O, (2.2,0,0)), (20 + O, (3,0,0)), (24 + O, (6,0,0))])

    def _cam(self, t):
        cam = bpy.context.scene.camera; p, q = self.pos(t), self.tgt(t)
        f = (q - p).normalized(); r = f.cross(self.up(t)).normalized(); u = r.cross(f)
        cam.matrix_world = Matrix.Translation(p) @ Matrix((r, u, -f)).transposed().to_4x4()
        d = cam.data; d.lens = self.lens(t)[0]; d.shift_y = -.016 * ramp(t, 33 + O, 34.6 + O); d.clip_start, d.clip_end = .05, 2000
        d.dof.use_dof = not self.clay and t < 25 + O; d.dof.focus_distance = (q - p).length; d.dof.aperture_fstop = self.stop(t)[0]

    def _light(self, name, loc, target, power, size):
        o = self.L[name]; o.data.energy, o.data.size = power, size; o.hide_render = power <= 0.01; S.aim(o, loc, target)

    # ------------------------------------------------ everything else
    def pose(self, t):
        b = self.board
        # 1. parts land. explode() works in board coords, so pose flat, then stand the lot up.
        b.root.matrix_world = b.home; bpy.context.view_layer.update()
        b.explode(1 - min(max((t - 3.6) / 5.8, 0), 1))
        if t < 3.6:                                   # out of the opening macro frame
            for n, o in b.parts.items(): o.matrix_world = Matrix.Translation((0, 0, 9 * (1 - ramp(t, 2.7, 3.6)))) @ o.matrix_world
        bpy.context.view_layer.update(); b.root.matrix_world = self.home @ b.home
        # 2. chips wake in turn
        self._pulse(t)
        # 3. bay and airframe travel along the axis only
        t0, t = t, t - O
        off = {"sled": -34 * (1 - ramp(t, 17.8, 20.4)), "coupler": 34 * (1 - ramp(t, 20.0, 23.2)),
               "booster": -95 * (1 - ramp(t, 22.6, 27.4)), "payload": 95 * (1 - ramp(t, 23.0, 28.0)), "nose": 135 * (1 - ramp(t, 23.4, 28.7))}
        for n, items in self.objs.items():
            for o, m in items:
                o.matrix_world = Matrix.Translation((0, 0, off[n])) @ m
                o.hide_render = (n == "sled" and t < 17.6) or (n == "coupler" and t < 19.6) or (n in ("booster", "payload", "nose") and t < 22.4)
        t = t0
        # 4. light: one raking strip, then a soft key, near-dark for the chips, long strips for the airframe
        M = self.M; u = min(max((t - .5) / 2.7, 0), 1); board = ramp(t, 2.9, 5.4) * (1 - ramp(t, 24 + O, 26 + O))
        dim = 1 - .80 * ramp(t, 9.6, 10.6) * (1 - ramp(t, 17.6 + O, 19.4 + O)); read = ramp(t, .8, 2.6) * (1 - ramp(t, 4.0, 6.0))
        x = lerp(-5.6, -.4, u)                         # the light walks across the logo, then a soft fill keeps it readable
        self._light("sweep", M((x, -1.5, 1.3)), M((x + .15, -1.6, 0)), 26 * ramp(t, .2, .7) * (1 - ramp(t, 3.0, 4.2)), .35)
        self._light("logo", M((-4.6, 1.8, 3.6)), M((-3.1, -1.6, 0)), 34 * read, 2.0)
        self._light("key", M((-5, 7, 10)), M((0, 0, 1)), 1100 * board * dim, 7)
        self._light("rim", M((7, 6, 3)), M((0, 0, 1)), 320 * board * dim, 1.2)
        self._light("fill", M((-3, -12, 6)), M((0, 0, 1)), 330 * board * dim, 9)
        air = ramp(t, 21.5 + O, 26 + O)
        self._light("stripL", (-90, -40, 75), (0, 0, 70), 95000 * air, 10)
        self._light("stripR", (75, 45, 75), (0, 0, 70), 80000 * air, 8)
        self._light("top", (-30, 60, 240), (0, 0, 90), 60000 * air, 30)
        self._light("sun", (-25, 120, 190), (0, 4, 30), 260000 * ramp(t, 33.0 + O, 34.8 + O), 60)   # lift toward daylight for the match cut
        self._cam(t)


def main():
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser(); p.add_argument("--stills"); p.add_argument("--range", nargs=2, type=float); p.add_argument("--fps", type=int, default=30)
    p.add_argument("--tier", choices=S.TIERS, default="grey"); p.add_argument("--engine", choices=("cycles", "eevee"), default="cycles"); p.add_argument("--out", default="out"); p.add_argument("--anchors")
    a = p.parse_args(argv); S.setup(a.tier); sc = bpy.context.scene; sc.render.use_persistent_data = True
    if a.engine == "eevee":
        ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
        sc.render.engine = next((e for e in ids if "EEVEE" in e), "BLENDER_EEVEE")
        if hasattr(sc.eevee, "use_raytracing"): sc.eevee.use_raytracing = True
    film = Film(a.tier); os.makedirs(a.out, exist_ok=True)
    if a.anchors:                                    # screen position of each chip, for the 2D label pass
        from bpy_extras.object_utils import world_to_camera_view as w2c
        out = {}
        for ref, t0 in BEATS:
            out[ref] = []
            for i in range(int((HOLD + 1.2) * 30)):
                tt = t0 - .6 + i / 30; film.pose(tt); bpy.context.view_layer.update()
                v = w2c(sc, sc.camera, film.M(Vector(film.board.centre[ref]))); out[ref].append([round(tt, 4), v.x, 1 - v.y])
        json.dump({"beats": BEATS, "hold": HOLD, "end": END, "track": out}, open(a.anchors, "w")); return
    if a.stills: jobs = [(float(x), f"t{float(x):05.1f}.png") for x in a.stills.split(",")]
    else: jobs = [(a.range[0] + i/a.fps, f"{i:05d}.png") for i in range(round((a.range[1]-a.range[0])*a.fps))]
    for t, name in jobs:
        out = os.path.abspath(os.path.join(a.out, name))
        if not a.stills and os.path.exists(out): continue        # resume after a crash
        film.pose(t); sc.render.filepath = out; bpy.ops.render.render(write_still=True)


if __name__ == "__main__": main()
