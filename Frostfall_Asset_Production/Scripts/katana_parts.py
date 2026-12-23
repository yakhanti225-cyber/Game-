"""Katana built the way a real one is: separate parts that assemble on the tang.
All parts share one origin, so importing every file at (0,0,0) reassembles it.
Textures: repository material library only.
Run: python katana_parts.py preview|export|render"""
import json, math, os, sys
import bpy, bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import hero
from hero import mat, tube_z, band, blade, obj, loft, lin, superellipse, TILE, PI

OUT = ROOT + "/Hero/katana_parts"
SCRATCH = "/tmp/claude-0/s/429772206123/scratchpad"

G = .130                      # blade shoulder (ha-machi)
LEN = .715
ZT = G + LEN
YK = ZT - .040
TSUKA = (-.135, .1065)        # handle
CORE_RX, CORE_RY = .0158, .0112
PARTS = {}                    # part id -> empty


SORI_R = LEN**2/(8*.017)      # one circular-like arc, 17 mm of sori over the blade


def bend(z):
    """Single curve for the whole sword. Zero offset and zero slope at the guard,
    so blade and handle leave the tsuba square to it, both sweeping to the spine."""
    return -(z - G)**2/(2*SORI_R)


def hx(z):
    return bend(z)


def part(pid):
    e = bpy.data.objects.new("P_" + pid, None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = PARTS["_root"]
    PARTS[pid] = e
    return e


def cut(target, cutters):
    for c in cutters:
        c.data.materials.clear(); c.data.materials.append(target.data.materials[0])
        m = target.modifiers.new("cut", "BOOLEAN")
        m.operation, m.solver, m.object = "DIFFERENCE", "EXACT", c
        bpy.context.view_layer.objects.active = target
        bpy.ops.object.modifier_apply(modifier=m.name)
    for c in cutters:
        bpy.data.objects.remove(c)
    for p in target.data.polygons:
        p.use_smooth = True
    target.data.set_sharp_from_angle(angle=math.radians(35))


def cylinder(centre, rx, ry, half_h, axis="Z", n=40):
    """Elliptical cutter prism."""
    rows = []
    for h in (-half_h, half_h):
        ring = []
        for j in range(n):
            a = 2*PI*j/n
            u, v = rx*math.cos(a), ry*math.sin(a)
            p = (u, v, h) if axis == "Z" else (u, h, v)
            ring.append(tuple(Vector(centre) + Vector(p)))
        rows.append(ring)
    return loft("cutter", rows, [[(0, 0)]*(n + 1)]*2, mat("MET01", key="cutter"))


def shell(name, zs, sec, m, thick, tile, parent, n=160):
    """Open-ended sleeve with real wall thickness."""
    rows, uvr = [], []
    path = [(z, 0.0) for z in zs] + [(z, -thick) for z in reversed(zs)] + [(zs[0], 0.0)]
    for z, off in path:
        ring = []
        for j in range(n):
            x, y = sec(z, 2*PI*j/n)
            dx = x - hx(z)
            r = math.hypot(dx, y) or 1
            k = (r + off)/r
            ring.append((hx(z) + dx*k, y*k, z))
        rows.append(ring)
        uvr.append([(j/n, z/tile + off*40) for j in range(n + 1)])
    return loft(name, rows, uvr, m, cap=False, parent=parent, sharp=50)


def handle_sec(z, a, grow=0.0):
    z0, z1 = TSUKA
    t = (z - z0)/(z1 - z0)
    rx = CORE_RX*(1 - .085*math.sin(PI*t)) + grow
    ry = CORE_RY*(1 - .06*math.sin(PI*t)) + grow
    x, y = superellipse(rx, ry, 2.25)(a)
    return (x + hx(z), y)


# ---------------------------------------------------------------- blade + tang
def make_blade():
    e = part("01_blade")
    keys = []
    for z in lin(G, YK, 14):
        t = (z - G)/(YK - G); w = .0315 - .0095*t
        keys.append((z, bend(z) - w/2, bend(z) + w/2, .0036 - .0011*t))
    for u in (.2, .4, .55, .7, .82, .91, .97, 1.0):
        z = YK + (ZT - YK)*u; w = .022*max(0.0, 1 - u**1.9)**.62
        back = bend(z) - .011
        keys.append((z, back, back + w + .00005, .0025*(1 - u*.82)))

    def section(z, w, th):
        fade = min(1.0, max(0.0, (z - G - .030)/.05), max(0.0, (YK - .012 - z)/.04))
        groove = []
        for i in range(25):
            f = .055 + .245*i/24
            c = (f - .1775)/.075
            dip = .62*th*math.sqrt(max(0.0, 1 - c*c))*fade if abs(c) < 1 else 0.0
            groove.append((f, th*(.74 + .24*i/24) - dip))
        ji = []
        for i in range(1, 33):
            u = i/32
            ji.append((.36 + .64*u, th*(1 - u + .012) + th*.11*math.sin(PI*u)*(1 - .4*u)))
        return [(-.028, 0.0), (0.0, th*.66)] + groove + [(.36, th*1.04)] + ji
    uvf = lambda z, t: ((z - G)/.19, min(.985, max(.01, t*.93 + .012)))
    blade("blade", keys, section, mat("WPN02", .015, .40, .035, key="kp_blade"), uvf=uvf).parent = e

    # nakago (tang): unpolished, rusty, pierced for the peg
    def tsec(z, a):
        t = (z + .062)/(G + .062)
        w = .0185 + .0118*t
        x, y = superellipse(w/2, .0022 + .0012*t, 4.0)(a)
        return (x + hx(z) + (bend(G) - hx(G))*t, y)
    tang = tube_z("nakago", [-.066, -.064] + lin(-.062, G + .0005, 80), lambda z, a: tsec(max(z, -.062), a) if z >= -.062
                  else (hx(z) + (tsec(-.062, a)[0] - hx(-.062))*.6, tsec(-.062, a)[1]*.6),
                  mat("MET11", .2, .5, .1, tint=(.38, .34, .32), key="kp_tang"), n=64,
                  uv=lambda z, f: (f*.4, z/TILE["MET11"]), parent=e)
    cut(tang, [cylinder((hx(.070), 0, .070), .0031, .0031, .012, "Y")])


def make_habaki():
    e = part("02_habaki")
    z0, z1 = G - .0005, G + .027

    def sec(z, a):
        t = (z - z0)/(z1 - z0)
        w = .0315 + .0034 - .0012*t
        c, s = math.cos(a), math.sin(a)
        x = (w/2)*math.copysign(abs(c)**(2/5), c)
        half = .0057 - .0030*((x/(w/2) + 1)/2)**1.6 - .0004*t      # thick at spine, thin at edge
        y = half*math.copysign(abs(s)**(2/3), s)
        files = -.00016 if (math.sin((z*1350 + x*900)*2) > .55 and z0 + .007 < z < z1 - .002) else 0.0
        step = .0007 if z < z0 + .006 else 0.0
        return (x + bend(z) + .0002 + math.copysign(step + files, c)*(abs(c) > .9),
                y + math.copysign(step + files, s))
    zs = [z0, z0 + .0004] + lin(z0 + .0008, z0 + .0058, 6) + lin(z0 + .0064, z1 - .0008, 120) + [z1]
    tube_z("habaki", zs, sec, mat("MET02", .10, .2, .04, tint=(.90, .66, .28), key="kp_brass"), n=240,
           uv=lambda z, f: (f*.3, z/TILE["MET02"]), parent=e)


def make_seppa(pid, z):
    e = part(pid)
    brass = mat("MET02", .12, .2, .06, tint=(.82, .60, .26), key="kp_seppa")

    def sec(zz, a):
        k = 1 + .010*(math.sin(a*96) > 0)
        x, y = superellipse(.0208*k, .0142*k, 2.2)(a)
        return (x + bend(G), y)
    o = tube_z("seppa", [z, z + .0002, z + .0014, z + .0016], sec, brass, n=384, parent=e)
    cut(o, [cylinder((bend(G), 0, z), .0168, .0042, .006)])


def make_tsuba():
    e = part("04_tsuba")
    zc, na = .1268, 240
    iron = mat("MET01", .12, .5, .10, tint=(.22, .20, .19), key="kp_iron")
    gold = mat("WPN43", .08, .5, .04, tint=(1.0, .80, .46), key="kp_gold")

    def rad(a):
        return .0395*(1 + .050*math.cos(4*a))
    rows, uvr = [], []
    profile = [(.0010, -.0026), (.55, -.0022), (.86, -.0022), (.885, -.0035), (.93, -.0038), (.985, -.0030),
               (1.0, -.0012), (1.0, .0012), (.985, .0030), (.93, .0038), (.885, .0035), (.86, .0022),
               (.55, .0022), (.0010, .0026)]
    for k, dz in profile:
        ring = [(k*rad(2*PI*j/na)*math.cos(2*PI*j/na) + bend(G), k*rad(2*PI*j/na)*math.sin(2*PI*j/na), zc + dz)
                for j in range(na)]
        rows.append(ring)
        uvr.append([(.5 + (p[0] - bend(G))/.09, .5 + p[1]/.09) for p in ring + ring[:1]])
    body = loft("tsuba", rows, uvr, iron, cap=True, parent=e, sharp=40)
    holes = [cylinder((bend(G), 0, zc), .0160, .0040, .012)]
    for s in (-1, 1):       # kozuka / kogai openings either side of the blade
        holes.append(cylinder((bend(G), s*.0170, zc), .0105, .0058, .012))
    cut(body, holes)
    for s in (-1, 1):       # gold wave inlay laid into both rims
        r2, u2 = [], []
        for k, dz in ((.885, .00355), (.90, .00400), (.93, .00415), (.965, .00385)):
            ring = [(k*rad(2*PI*j/na)*math.cos(2*PI*j/na) + bend(G), k*rad(2*PI*j/na)*math.sin(2*PI*j/na),
                     zc + s*dz) for j in range(na)]
            r2.append(ring)
            u2.append([(j/na*3, k*2.6) for j in range(na + 1)])
        loft("tsuba_inlay%d" % s, r2, u2, gold, cap=False, parent=e, sharp=60)


# ---------------------------------------------------------------- handle
def fitting(name, parent, z0, z1, grow, m, cap_end=False):
    zs = [z0, z0 + .0004, z0 + .0016] + lin(z0 + .0022, z1 - .0022, 30) + [z1 - .0016, z1 - .0004, z1]

    def sec(z, a):
        e = min(z - z0, z1 - z)
        g = grow - .0009*max(0.0, 1 - e/.0016)
        if cap_end:                                  # domed pommel cap
            t = max(0.0, (z0 + .010 - z)/.010)
            g -= .0062*t**2.4
        if .0028 < e < .0038:
            g -= .0004                               # turned groove
        return handle_sec(z, a, g)
    return tube_z(name, zs, sec, m, n=200, uv=lambda z, f: (f*2, z/TILE["MET07"]), parent=parent, sharp=40)


def make_handle():
    z0, z1 = TSUKA
    f = mat("MET07", .12, .6, .06, tint=(.85, .80, .74), key="kp_fitting")
    e = part("06_fuchi")
    o = fitting("fuchi", e, .1050, .1208, .0034, f)
    e2 = part("10_kashira")
    fitting("kashira", e2, z0 - .0150, z0 + .0030, .0033, f, cap_end=True)

    # ho-wood core, hollow for the tang
    e = part("07_tsuka_core")
    wood = mat("WOD02", .1, .4, .3, tint=(2.0, 2.1, 2.1), key="kp_hoo", gray=False)
    core = tube_z("tsuka_core", lin(z0, z1, 90), lambda z, a: handle_sec(z, a, -.0009), wood, n=120,
                  uv=lambda z, fr: (z/.25, fr*.14 + .80), parent=e)
    cut(core, [cylinder((hx(0), 0, .02), .0165, .0040, .16)])

    e = part("08_samegawa")
    skin = mat("LEA13", .05, .9, .05, tint=(3.6, 3.3, 2.7), key="kp_same", gray=True)
    shell("samegawa", lin(z0 + .002, z1 - .002, 120), lambda z, a: handle_sec(z, a, .0001), skin,
          .0008, .075, e)


def ribbon(name, parent, phi, sign, m, pitch=.052, width=.0118):
    """One flat braided cord spiralling the handle; alternates over/under."""
    z0, z1 = TSUKA[0] + .002, .1048
    ns = 760
    prof = [(-.50, .0000), (-.47, .0008), (-.38, .0014), (-.22, .0016), (-.17, .0012), (-.12, .0016),
            (0, .0017), (.12, .0016), (.17, .0012), (.22, .0016), (.38, .0014), (.47, .0008), (.50, .0000),
            (.30, -.0001), (-.30, -.0001)]
    rows, uvr = [], []
    length = 0.0
    prev = None
    for i in range(ns + 1):
        zc = z0 + (z1 - z0)*i/ns
        theta = sign*2*PI*zc/pitch + phi
        weave = .00095*sign*math.cos(4*PI*zc/pitch)*(1 if phi == 0 else -1)*-1
        ring = []
        for u, h in prof:
            z = zc + u*width
            a = theta
            x, y = handle_sec(z, a, .00125 + weave + h)
            ring.append((x, y, z))
        c = Vector(ring[6])
        if prev is not None:
            length += (c - prev).length
        prev = c
        rows.append(ring)
        uvr.append([(length/.028, (u + .5)*.13) for u, h in prof] + [(length/.028, .13)])
    return loft(name, rows, uvr, m, parent=parent, sharp=55)


def make_ito():
    e = part("09_ito")
    silk = mat("FAB01", .08, 1.0, -.12, tint=(.070, .115, .30), key="kp_ito", gray=True)
    for i, phi in enumerate((0.0, PI)):
        ribbon("ito_a%d" % i, e, phi, 1, silk)
        ribbon("ito_b%d" % i, e, phi, -1, silk)
    for z in (TSUKA[0] + .0045, .1032):           # binding turns under the fittings
        tube_z("ito_end", lin(z - .0032, z + .0032, 8),
               lambda zz, a, z=z: handle_sec(zz, a, .0022 - 40*(zz - z)**2), silk, n=120,
               uv=lambda zz, f: (f*3, zz/.028*.13), parent=e)


def make_menuki():
    for idx, (s, zc) in enumerate(((1, .040), (-1, -.047))):
        e = part("11_menuki_%s" % "ab"[idx])
        bronze = mat("MET06", .15, .6, -.05, tint=(1.3, 1.0, .55), key="kp_menuki", gray=True)

        def sec(z, a, s=s, zc=zc):
            t = max(0.0, 1 - ((z - zc)/.022)**2)
            w = .0064*t**.6*(1 + .28*math.sin((z - zc)*720))
            x = w*math.cos(a)
            y = .0021*t**.5*math.sin(a)*(1 + .35*math.sin((z - zc)*1100 + 3*math.cos(a)))
            return (hx(z) + x + .0016*math.sin((z - zc)*190), s*(CORE_RY*.945 + .0009) + y)
        tube_z("menuki", lin(zc - .0219, zc + .0219, 90), sec, bronze, n=64,
               uv=lambda z, f: (f, z/TILE["MET06"]), parent=e)


def make_mekugi():
    e = part("12_mekugi")
    bamboo = mat("WOD02", .15, .4, .2, tint=(1.0, 1.25, 1.0), key="kp_bamboo")

    def sec(z, a):
        r = .0030 - .0005*(z + .0145)/.029
        return (r*math.cos(a), r*math.sin(a))
    o = tube_z("mekugi", [-.0145, -.0142] + lin(-.014, .014, 8) + [.0142, .0145], sec, bamboo, n=32,
               uv=lambda z, f: (f*.1, .85 + z*2), parent=e)
    o.data.transform(Matrix.Translation((hx(.070), 0, .070)) @ Matrix.Rotation(PI/2, 4, "X"))


# ---------------------------------------------------------------- scabbard
S0, S1 = G + .0285, ZT + .030
SAYA_AT = Vector((-.082, 0, -.028))


def make_saya():
    def sx(z):
        t = (z - S0)/(S1 - S0)
        return bend(G + t*LEN) - .0005

    def sec(z, a, grow=0.0):
        t = (z - S0)/(S1 - S0)
        x, y = superellipse(.0212 - .0050*t + grow, .0112 - .0020*t + grow, 2.3)(a)
        return (x + sx(z), y)

    def moved(objs):
        for o in objs:
            o.data.transform(Matrix.Translation(SAYA_AT))
    lac = mat("WPN05", .04, .4, -.02, key="kp_urushi")
    horn = mat("MET04", .05, .15, -.12, tint=(.7, .65, .62), key="kp_horn")
    e = part("13_saya")
    body = tube_z("saya", lin(S0, S1, 260), sec, lac, n=200, uv=lambda z, f: (z/.31, f), parent=e)
    cut(body, [cylinder((sx(S0), 0, S0), .0178, .0068, .045)])
    moved([body])
    e = part("14_koiguchi")
    o = tube_z("koiguchi", [S0 - .009, S0 - .0084] + lin(S0 - .0076, S0 + .0036, 10) + [S0 + .0044, S0 + .005],
               lambda z, a: sec(max(z, S0), a, .0008 if S0 - .0076 <= z <= S0 + .0036 else .0001), horn,
               n=160, parent=e)
    cut(o, [cylinder((sx(S0), 0, S0), .0178, .0068, .045)])
    moved([o])
    e = part("15_kojiri")
    o = tube_z("kojiri", lin(S1 - .001, S1 + .019, 24),
               lambda z, a: (lambda k: (sx(S1) + (sec(S1, a, .0008)[0] - sx(S1))*k, sec(S1, a, .0008)[1]*k))
               (math.sqrt(max(.02, 1 - (max(0.0, z - S1 - .004)/.0152)**2))), horn, n=160, parent=e)
    moved([o])
    e = part("16_kurikata")
    zk = S0 + .100
    o = tube_z("kurikata", lin(zk - .019, zk + .019, 40),
               lambda z, a: (lambda k: (sx(z) - .0215 + .0062*k*math.cos(a), .0085*k*math.sin(a)))
               (max(.25, 1 - abs((z - zk)/.020)**4)**.5), horn, n=80, parent=e)
    cut(o, [cylinder((sx(zk) - .0235, 0, zk), .0028, .0040, .02, "Y")])
    moved([o])
    e = part("17_sageo")
    cord = mat("WPN04", .06, .9, .0, tint=(.10, .16, .42), key="kp_sageo", gray=True)
    pts = [(-.0235, -.012, 0), (-.0235, .013, 0), (-.012, .0165, .010), (.006, .0150, .020), (.022, .009, .030),
           (.025, -.004, .040), (.012, -.015, .050), (-.010, -.015, .060), (-.026, -.008, .072),
           (-.038, .002, .098), (-.034, .004, .135), (-.044, .000, .175), (-.038, -.003, .215)]

    def path(t):
        i = min(int(t*(len(pts) - 1)), len(pts) - 2)
        u = t*(len(pts) - 1) - i
        p0, p1, p2, p3 = (Vector(pts[max(i - 1, 0)]), Vector(pts[i]), Vector(pts[i + 1]),
                          Vector(pts[min(i + 2, len(pts) - 1)]))
        q = .5*((2*p1) + (p2 - p0)*u + (2*p0 - 5*p1 + 4*p2 - p3)*u*u + (3*p1 - p0 - 3*p2 + p3)*u**3)
        return Vector((q.x + sx(zk), q.y, q.z + zk))
    rows, uvr, length, prev = [], [], 0.0, None
    for k in range(301):
        t = k/300
        p = path(t); d = (path(min(1, t + .002)) - path(max(0, t - .002))).normalized()
        a = d.orthogonal().normalized() if k == 0 else (a - d*a.dot(d)).normalized()
        b = d.cross(a)
        ring = [tuple(p + a*(.0030*math.cos(2*PI*j/20)) + b*(.0019*math.sin(2*PI*j/20))) for j in range(20)]
        if prev is not None:
            length += (p - prev).length
        prev = p
        rows.append(ring); uvr.append([(length/.03, j/20*.2) for j in range(21)])
    moved([loft("sageo", rows, uvr, cord, parent=e)])


def build(root):
    PARTS.clear()
    PARTS["_root"] = root
    make_blade(); make_habaki()
    make_seppa("03_seppa_blade", .1302); make_tsuba(); make_seppa("05_seppa_handle", .1216)
    make_handle(); make_ito(); make_menuki(); make_mekugi(); make_saya()


# ---------------------------------------------------------------- output
def new_scene():
    hero.katana = build
    hero.scene("katana")
    floor = bpy.data.materials["bg"].node_tree
    next(n for n in floor.nodes if n.type == "NORMAL_MAP").inputs["Strength"].default_value = .25


def children(e):
    out = []
    for c in e.children:
        if c.type == "MESH":
            out.append(c)
        out += children(c)
    return out


# knolling sheet: part -> (screen x of part centre, screen y, lay disc parts flat)
LAYOUT = {
    "01_blade": (.36, .175, False),
    "02_habaki": (-.075, .065, False), "03_seppa_blade": (.005, .065, True), "04_tsuba": (.115, .065, True),
    "05_seppa_handle": (.225, .065, True), "06_fuchi": (.310, .065, False), "10_kashira": (.375, .065, False),
    "11_menuki_a": (.470, .065, False), "11_menuki_b": (.545, .065, False), "12_mekugi": (.625, .065, False),
    "07_tsuka_core": (.020, -.015, False), "08_samegawa": (.300, -.015, False), "09_ito": (.580, -.015, False),
    "13_saya": (.270, -.105, False), "14_koiguchi": (-.135, -.105, False), "15_kojiri": (.700, -.105, False),
    "16_kurikata": (.560, -.180, False), "17_sageo": (.300, -.180, False),
}


def explode():
    bpy.context.view_layer.update()
    for pid, (sx, sy, flat) in LAYOUT.items():
        objs = children(PARTS[pid])
        if flat:            # turn discs so their face looks up at the camera
            pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
            c = sum(pts, Vector())/len(pts)
            R = Matrix.Translation(c) @ Matrix.Rotation(PI/2, 4, "Y") @ Matrix.Translation(-c)
            for o in objs:
                o.matrix_world = R @ o.matrix_world
        if pid == "12_mekugi":   # peg lies across the sheet so its length shows
            pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
            c = sum(pts, Vector())/len(pts)
            R = Matrix.Translation(c) @ Matrix.Rotation(PI/2, 4, "X") @ Matrix.Translation(-c)
            for o in objs:
                o.matrix_world = R @ o.matrix_world
        bpy.context.view_layer.update()
        pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
        cx = (max(p.x for p in pts) + min(p.x for p in pts))/2
        cy = (max(p.y for p in pts) + min(p.y for p in pts))/2
        low = min(p.z for p in pts)
        floor_z = bpy.data.objects["floor"].data.vertices[0].co.z
        move = Matrix.Translation((sx - cx, sy - cy, floor_z + .001 - low))
        for o in objs:
            o.matrix_world = move @ o.matrix_world
        bpy.context.view_layer.update()


def export():
    os.makedirs(OUT + "/FBX", exist_ok=True)
    manifest = []
    bpy.context.view_layer.update()
    root = PARTS["_root"]
    keep = root.matrix_world.copy()
    root.matrix_world = Matrix.Identity(4)          # export in assembly space
    bpy.context.view_layer.update()
    for pid in sorted(k for k in PARTS if k != "_root"):
        objs = children(PARTS[pid])
        tris = 0
        for o in objs:
            o.data.calc_loop_triangles(); tris += len(o.data.loop_triangles)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.export_scene.fbx(filepath=f"{OUT}/FBX/{pid}.fbx", use_selection=True, object_types={"MESH"},
                                 apply_unit_scale=True, axis_forward="-Y", axis_up="Z",
                                 mesh_smooth_type="FACE", path_mode="STRIP")
        manifest.append({"part": pid, "tris": tris,
                         "materials": sorted({o.data.materials[0].name for o in objs})})
    root.matrix_world = keep
    json.dump({"assembly": "every part shares one origin; import all at (0,0,0)", "game_ready": False,
               "parts": manifest}, open(OUT + "/parts.json", "w"), indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=OUT + "/FF_Katana_parts.blend", compress=True)
    bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True)
    print("EXPORTED", len(manifest), sum(p["tris"] for p in manifest), flush=True)


SHOTS = {"assembled": ((.345, .005, 0), 2.14, 82, 0, 70, 0),
         "hilt": ((.050, -.004, 0), .62, 52, -24, 85, -12),
         "parts": ((.290, -.008, -.02), 2.20, 88, 0, 70, 0)}


def shoot(folder, res, samples, names):
    for n in names:
        new_scene()
        if n == "parts":
            explode()
        hero.shot(f"{folder}/{n}.png", *SHOTS[n], res, samples, 5.6 if n == "hilt" else None)
        print("SHOT", n, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    names = sys.argv[2:] or list(SHOTS)
    os.makedirs(OUT, exist_ok=True)
    if mode == "preview":
        shoot(SCRATCH + "/kp", (960, 540), 24, names)
    elif mode == "export":
        new_scene(); export()
    else:
        shoot(OUT, (2560, 1440), 128, names)
