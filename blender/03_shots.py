"""
Shot-by-shot renderer for the flight-computer film.

Every shot is a pure function of u in [0, 1] (0 = first frame, 1 = last frame).
The same function drives a single still, a low-res playblast, and the final
render, so nothing about the motion changes between review and final.

  python 03_shots.py --shot A2 --at 0.0 --tier look  --out stills/A2.png
  python 03_shots.py --shot A2 --frames 24 --tier grey --out playblast/A2/

Runs with the `bpy` pip package, or: blender -b -P 03_shots.py -- <args>

Tiers
  grey   480x270,   8 samples, clay material  -> motion and framing review
  play   640x360,  12 samples, real materials -> lit motion test, noisy on purpose
  look   960x540,  48 samples, real materials -> lighting review, stills only
  final 1920x1080, 192 samples                -> ONLY after Bjorn signs off the shot
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = {
    "grey": (480, 270, 8),
    "play": (640, 360, 12),
    "look": (960, 540, 48),
    "final": (1920, 1080, 192),
}
FPS = 30

# Reference designators, from the KiCad schematic (A0002 Rev 2).
SENSORS = {
    "U3": "IMU",          # BMI270 flew; the CAD model is a BMI323 stand-in
    "U12": "MAG",         # BMM150
    "U5": "BARO",         # BMP390
    "U4": "GPS",          # u-blox MAX-8C
}
MCU = "U1"                # STM32H750

# Scene units: 1 Blender unit = 1 cm.
SCALE = 100.0

ACCENT = (1.0, 0.42, 0.06)


# ---------------------------------------------------------------- helpers
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def vlerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def material(name, color, rough=0.45, metal=0.0, emit=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Emission Color"].default_value = (*color, 1)
    p.inputs["Emission Strength"].default_value = emit
    p.inputs["Alpha"].default_value = alpha
    return m


def area(name, loc, target, size, power, size_y=None, color=(1, 1, 1)):
    d = bpy.data.lights.new(name, "AREA")
    d.energy, d.size, d.color = power, size, color
    if size_y:
        d.shape, d.size_y = "RECTANGLE", size_y
    o = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(o)
    aim(o, loc, target)
    return o


def aim(o, loc, target, roll=0.0):
    loc, target = Vector(loc), Vector(target)
    q = (target - loc).to_track_quat("-Z", "Y")
    o.matrix_world = Matrix.Translation(loc) @ q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")


def camera(loc, target, lens=50, fstop=None, roll=0.0):
    cam = bpy.context.scene.camera
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.aperture_fstop = fstop
        cam.data.dof.focus_distance = (Vector(target) - Vector(loc)).length
    aim(cam, loc, target, roll)


# ---------------------------------------------------------------- the board
class Board:
    """The Rev 2 STEP assembly: one object per reference designator."""

    def __init__(self, clay=False):
        bpy.ops.import_scene.gltf(filepath=os.path.join(HERE, "assets", "fc_rev2.glb"))
        self.root = next(o for o in bpy.data.objects if not o.parent and o.name.startswith("Flight-Computer"))
        # importer leaves the component side facing -Y: stand it up as +Z, in cm
        self.base = Matrix.Scale(SCALE, 4) @ Matrix.Rotation(-math.pi / 2, 4, "X")
        self.root.matrix_world = self.base
        bpy.context.view_layer.update()

        self.parts = {}
        pcb = None
        for c in self.root.children:
            if c.name.startswith("=>"):
                pcb = c
            else:
                self.parts[c.name] = c
        self.pcb = pcb
        lo, hi = self.bounds(pcb)
        self.size = hi - lo
        self.top = hi.z
        # recentre: board middle at the origin, component side at z = 0
        self.home = Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z))) @ self.base
        self.root.matrix_world = self.home
        bpy.context.view_layer.update()

        self.rest = {n: o.matrix_world.copy() for n, o in self.parts.items()}
        self.centre = {}
        self.height = {}
        for n, o in self.parts.items():
            a, b = self.bounds(o)
            self.centre[n] = (a + b) / 2
            self.height[n] = (b - a).length
        self._materials(clay)

    @staticmethod
    def bounds(o):
        ms = [m for m in [o, *o.children_recursive] if m.type == "MESH"]
        pts = [m.matrix_world @ Vector(c) for m in ms for c in m.bound_box]
        return (Vector([min(p[i] for p in pts) for i in range(3)]),
                Vector([max(p[i] for p in pts) for i in range(3)]))

    def _materials(self, clay):
        if clay:
            grey = material("clay", (0.35, 0.35, 0.35), 0.8)
            for o in self.root.children_recursive:
                if o.type == "MESH":
                    for s in o.material_slots:
                        s.material = grey
            return
        # near-monochrome: keep each part's value, drain most of its hue
        for m in bpy.data.materials:
            if not m.node_tree or "Principled BSDF" not in m.node_tree.nodes:
                continue
            p = m.node_tree.nodes["Principled BSDF"]
            r, g, b, _ = p.inputs["Base Color"].default_value
            v = 0.3 * r + 0.59 * g + 0.11 * b
            gold = r > 0.5 and g > 0.35 and b < 0.35
            col = (0.75, 0.5, 0.2) if gold else tuple(0.55 * lerp(v, c, 0.12) for c in (r, g, b))
            p.inputs["Base Color"].default_value = (*col, 1)
            p.inputs["Metallic"].default_value = 1.0 if gold or v > 0.45 else 0.0
            p.inputs["Roughness"].default_value = 0.28 if gold or v > 0.45 else 0.42
        for o in [self.pcb, *self.pcb.children_recursive]:
            if o.type == "MESH":
                for s in o.material_slots:
                    s.material = material("pcb", (0.008, 0.010, 0.012), 0.33)
        silk = os.path.join(HERE, "assets", "silk_top.png")
        if os.path.exists(silk):
            self._silkscreen(silk)

    def _silkscreen(self, path):
        bpy.ops.mesh.primitive_plane_add(size=1)
        o = bpy.context.object
        o.name = "silk"
        o.scale = (self.size.x, self.size.y, 1)
        o.location = (0, 0, 0.0015)
        m = material("silk", (0.6, 0.6, 0.6), 0.7)
        t = m.node_tree
        img = t.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(path)
        t.links.new(img.outputs["Alpha"], t.nodes["Principled BSDF"].inputs["Alpha"])
        o.data.materials.append(m)
        o.parent = self.root
        o.matrix_parent_inverse = self.root.matrix_world.inverted()
        self.silk = o

    def explode(self, amount, order=None):
        """amount 1 = every part hanging above its pad, 0 = seated.

        Tall connectors lift least, passives next, silicon highest, so the
        layers read as strata. Parts land in a left-to-right wave.
        """
        half = self.size.x / 2
        for n, o in self.parts.items():
            layer = {"R": 1.1, "C": 1.5, "L": 1.5, "D": 1.9, "Q": 1.9, "Y": 2.3}.get(n[0], 2.6)
            if n in SENSORS:
                layer = 3.6
            if n == MCU:
                layer = 4.4
            if n[0] == "P":
                layer = 0.7 if n in ("P3", "P9") else 2.0
            wave = (self.centre[n].x + half) / (2 * half) * 0.35
            local = ease((amount * 1.35 - wave) / 1.0) if amount < 1 else 1.0
            o.matrix_world = Matrix.Translation((0, 0, layer * local)) @ self.rest[n]

    def glow(self, ref, strength):
        o = self.parts[ref]
        m = material("glow_" + ref, ACCENT, 0.4, 0, strength)
        for c in [o, *o.children_recursive]:
            if c.type == "MESH":
                c.data = c.data.copy()
                c.data.materials.clear()
                c.data.materials.append(m)


# ---------------------------------------------------------------- PLACEHOLDER rocket
def tube(name, r, length, mat, x=0.0, wall=0.12):
    """Open tube along X, centred at x."""
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=length, vertices=96, end_fill_type="NOTHING")
    o = bpy.context.object
    o.name = name
    o.matrix_world = Matrix.Translation((x, 0, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
    s = o.modifiers.new("wall", "SOLIDIFY")
    s.thickness = wall
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    return o


def nose(r, length, mat, x):
    """Tangent-ogive nose, base at x, tip toward +X."""
    n, seg = 40, 96
    rho = (r * r + length * length) / (2 * r)
    verts, faces = [], []
    for i in range(n + 1):
        s = length * i / n
        rad = max(math.sqrt(rho * rho - s * s) - (rho - r), 0.0)
        for k in range(seg):
            a = 2 * math.pi * k / seg
            verts.append((x + s, rad * math.cos(a), rad * math.sin(a)))
    for i in range(n):
        for k in range(seg):
            k2 = (k + 1) % seg
            faces.append((i * seg + k, i * seg + k2, (i + 1) * seg + k2, (i + 1) * seg + k))
    me = bpy.data.meshes.new("nose")
    me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new("nose", me)
    bpy.context.collection.objects.link(o)
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat)
    return o


def fins(r, x, mat, count=4, root=16.0, tip=7.0, span=9.0):
    out = []
    for i in range(count):
        v = [(x - root / 2, r), (x + root / 2, r), (x - root / 2 + tip, r + span), (x - root / 2 - 2, r + span)]
        me = bpy.data.meshes.new("fin")
        t = 0.2
        vs = [(a, -t, b) for a, b in v] + [(a, t, b) for a, b in v]
        me.from_pydata(vs, [], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
        o = bpy.data.objects.new("fin", me)
        bpy.context.collection.objects.link(o)
        o.matrix_world = Matrix.Rotation(math.pi / 4 + i * 2 * math.pi / count, 4, "X")
        me.materials.append(mat)
        out.append(o)
    return out


# ---------------------------------------------------------------- shots
def shot_A1(u, clay):
    """Cold open: a strip light rakes across the dark board, macro lens."""
    b = Board(clay)
    b.explode(0)
    x = lerp(-7, 7, ease(u))
    area("sweep", (x, 5.0, 2.2), (x * 0.6, 0, 0), 0.5, 160, 7)
    area("rim", (0, 9, 1.2), (0, 0, 0), 10, 45, 0.6)
    camera(vlerp((-3.4, -6.2, 2.1), (-1.2, -6.6, 2.4), u), vlerp((-0.7, 0, 0.05), (0.6, 0, 0.05), u), 60, 0.35)


def shot_A2(u, clay):
    """Assembly: exploded strata settle onto the bare PCB."""
    b = Board(clay)
    b.explode(1 - u)
    area("key", (-5, 7, 10), (0, 0, 1.5), 7, 1300, 3)
    area("rim", (7, 6, 3), (0, 0, 1.5), 1.2, 320, 8)
    area("fill", (-3, -12, 6), (0, 0, 2), 9, 420, 3)
    a = lerp(math.radians(-118), math.radians(-78), ease(u))
    d = lerp(19.5, 14.5, ease(u))
    camera((d * math.cos(a), d * math.sin(a), lerp(6.0, 8.0, ease(u))), (0, 0, lerp(1.9, 0.1, ease(u))), 50, 2.0)


def shot_A3(u, clay, ref="U3"):
    """Sensor call-out: everything else falls dark, one chip lights."""
    b = Board(clay)
    b.explode(0)
    if not clay:
        b.glow(ref, 0.22 * ease(min(u * 2, 1)))
    c = b.centre[ref]
    area("rim", (c.x - 3, c.y + 5, 2.0), c, 5, lerp(110, 60, ease(u)), 0.5)
    p = bpy.data.lights.new("chip", "POINT")
    p.energy, p.color, p.shadow_soft_size = 2.2 * ease(min(u * 2, 1)), ACCENT, 0.1
    o = bpy.data.objects.new("chip", p)
    bpy.context.collection.objects.link(o)
    o.location = c + Vector((0.15, 0.35, 0.5))
    camera(c + vlerp((-1.7, -4.2, 3.2), (-1.0, -3.2, 2.3), ease(u)), c, 70, 0.5)


def shot_A4(u, clay):
    """Hero: the finished board, slow turn."""
    b = Board(clay)
    b.explode(0)
    area("key", (-4, 7, 8), (0, 0, 0), 9, 520, 1.5)
    area("rim", (8, 4, 2), (0, 0, 0), 0.8, 200, 8)
    a = math.radians(lerp(-112, -92, u))
    camera((15.5 * math.cos(a), 15.5 * math.sin(a), 10.5), (-0.4, 0, 0), 50, 2.8)


def shot_B1(u, clay):
    """PLACEHOLDER av-bay: board on its sled slides into the coupler."""
    b = Board(clay)
    b.explode(0)
    steel = material("steel", (0.45, 0.45, 0.47), 0.25, 1.0)
    ply = material("sled", (0.05, 0.05, 0.055), 0.6)
    slide = lerp(-13, 0, ease(u))
    move = Matrix.Translation((slide, 0, 0.6))
    b.root.matrix_world = move @ b.home
    bpy.ops.mesh.primitive_cube_add(size=1)
    s = bpy.context.object
    s.matrix_world = Matrix.Translation((slide, 0, 0.0)) @ Matrix.Diagonal((13, 5.6, 0.32, 1))
    s.data.materials.append(ply)
    for y in (-2.45, 2.45):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.16, depth=30, vertices=32)
        r = bpy.context.object
        r.matrix_world = Matrix.Translation((slide * 0.5, y, -0.4)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
        r.data.materials.append(steel)
    tube("coupler", 3.7, 15, material("coupler", (0.06, 0.065, 0.075), 0.35), 1.5)
    area("key", (-6, 9, 9), (-3, 0, 0), 12, 900, 2)
    area("rim", (-4, -4, 9), (-4, 0, 0), 14, 260, 0.7)
    area("inside", (10, 0, 0), (0, 0, 0), 3, 60)
    camera((-24, -15, 10), (-4.5, 0, 0), 48, 2.8)


def shot_B2(u, clay):
    """PLACEHOLDER airframe: sections hang apart on the axis, then close."""
    gap = lerp(1.0, 0.0, ease(u))
    r = 3.9
    b = Board(clay)      # before the airframe materials, so they are not restyled
    b.explode(0)
    white = material("white", (0.55, 0.55, 0.55), 0.3)
    blue = material("blue", (0.01, 0.06, 0.28), 0.25)
    b.root.matrix_world = Matrix.Translation((14, 0, 0.6)) @ b.home
    tube("booster", r, 62, blue, -44 - 9 * gap)
    fins(r, -66 - 9 * gap, white)
    tube("coupler", r - 0.25, 15, material("coupler", (0.10, 0.10, 0.11), 0.35), 14 - 13.5 * gap)
    tube("payload", r, 36, white, 6 + 27.5 * gap + 0)
    nose(r, 27, white, 24 + 36 * gap)
    area("key", (-10, 45, 55), (-5, 0, 0), 130, 90000, 10)
    area("rim", (-10, -30, 50), (-5, 0, 0), 130, 22000, 3)
    area("low", (-10, -60, -20), (-5, 0, 0), 130, 14000, 6)
    camera((lerp(95, 30, u), lerp(-168, -165, u), lerp(46, 30, u)), (lerp(12, -8, u), 0, 0), lerp(36, 40, u))


SHOTS = {"A1": shot_A1, "A2": shot_A2, "A3": shot_A3, "A4": shot_A4, "B1": shot_B1, "B2": shot_B2}


# ---------------------------------------------------------------- run
def setup(tier):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    w, h, spp = TIERS[tier]
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.fps = FPS
    sc.render.engine = "CYCLES"
    sc.cycles.samples = spp
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    try:  # use the GPU when there is one
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                break
    except Exception as e:  # noqa: BLE001 - CPU is a fine fallback
        print("CPU render:", e)
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("black")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    if tier == "grey":  # flat ambient so framing is readable
        world.node_tree.nodes["Background"].inputs[0].default_value = (0.25, 0.25, 0.25, 1)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam


def render(shot, u, tier, out, ref):
    setup(tier)
    kw = {"ref": ref} if shot == "A3" else {}
    SHOTS[shot](u, tier == "grey", **kw)
    bpy.context.scene.render.filepath = os.path.abspath(out)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--shot", choices=SHOTS, required=True)
    p.add_argument("--tier", choices=TIERS, default="grey")
    p.add_argument("--at", type=float, help="render one still at this u")
    p.add_argument("--frames", type=int, help="render this many frames across the shot")
    p.add_argument("--ref", default="U3", choices=SENSORS, help="A3 only: which sensor")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        for i in range(a.frames):
            render(a.shot, i / max(a.frames - 1, 1), a.tier, os.path.join(a.out, f"{i:04d}.png"), a.ref)
    else:
        render(a.shot, a.at or 0.0, a.tier, a.out, a.ref)
