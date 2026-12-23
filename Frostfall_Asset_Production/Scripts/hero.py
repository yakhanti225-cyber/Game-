"""Hero (cinematic) katana and arming sword painted with the repository's material
library. Geometry is scripted; every surface colour/normal/ORM/height comes from
textures/<ID>. The FF_DynamicLayers 'Age' layer is ported to shader nodes.
Run: python hero.py build|test|render [katana|sword]"""
import json, math, os, sys
import bpy, bmesh
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
sys.path.insert(0, HERE)
from ffkit import interp

PI = math.pi
LOW = False          # game.py sets this to build the low-poly cage of the same forms
TILE = {i["id"]: float(i["tile_mm"])/1000 for i in json.load(open(REPO + "/manifest.json"))["items"] if not i["id"].startswith("PH_")}


# ------------------------------------------------------------------ materials
def img(path, data=True):
    i = bpy.data.images.load(path, check_existing=True)
    if data:
        i.colorspace_settings.name = "Non-Color"
    return i


def mat(mid, age=.06, nstr=1.0, rough=0.0, tint=(1, 1, 1), alpha=False, key=None, gray=False):
    name = key or f"{mid}_{age}_{nstr}_{rough}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = nt.nodes["Principled BSDF"]

    def tex(kind, data=True, path=None):
        n = N("ShaderNodeTexImage")
        n.image = img(path or f"{REPO}/textures/{mid}/T_FF_{mid}_{kind}.png", data)
        n.interpolation = "Cubic"
        return n.outputs

    def math_(op, a, c=None, clamp=False):
        n = N("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    def mix(a, c, f, blend="MIX"):
        n = N("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = blend
        for sock, v in ((n.inputs[0], f), (n.inputs[6], a), (n.inputs[7], c)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = (*v, 1)
            else:
                L(v, sock)
        return n.outputs[2]

    def split(sock):
        n = N("ShaderNodeSeparateColor"); L(sock, n.inputs[0]); return n.outputs

    base = tex("BaseColor", False)[0]
    orm = split(tex("ORM")[0])
    cav = split(tex("Mask")[0])[1]
    uvm = N("ShaderNodeMapping"); uvm.inputs["Scale"].default_value = (3, 3, 1)
    uvn = N("ShaderNodeUVMap"); L(uvn.outputs[0], uvm.inputs[0])
    fxn = N("ShaderNodeTexImage"); fxn.image = img(f"{REPO}/textures/_shared/T_FF_FXMask.png")
    L(uvm.outputs[0], fxn.inputs[0])
    fx_r, fx_a = split(fxn.outputs[0])[0], fxn.outputs["Alpha"]

    # FF_DynamicLayers.hlsl, Age block
    sm = N("ShaderNodeMapRange"); sm.interpolation_type = "SMOOTHSTEP"
    sm.inputs["From Min"].default_value = .35; sm.inputs["From Max"].default_value = .62
    L(cav, sm.inputs[0])
    low = math_("SUBTRACT", 1.0, sm.outputs[0])
    k = math_("ADD", math_("MULTIPLY", low, 1.5), math_("MULTIPLY", math_("SUBTRACT", fx_a, .5), 2.2))
    k = math_("ADD", k, math_("SUBTRACT", fx_r, .5))
    k = math_("MULTIPLY", k, age, clamp=True)
    metal = orm[2]
    isMetal = math_("GREATER_THAN", metal, .5)
    grime = mix((.035, .025, .015), (.16, .055, .015), isMetal)
    if gray:             # keep the library texture's detail, replace its hue with `tint`
        bw = N("ShaderNodeRGBToBW"); L(base, bw.inputs[0]); base = bw.outputs[0]
    col = mix(mix(base, tint, 1.0, "MULTIPLY"), grime, math_("MULTIPLY", k, .85))
    r = math_("ADD", orm[1], rough, clamp=True)
    r = math_("ADD", r, math_("MULTIPLY", math_("SUBTRACT", .85, r), k), clamp=True)
    metal = math_("MULTIPLY", metal, math_("SUBTRACT", 1.0, math_("MULTIPLY", k, .85)))
    L(mix(col, (0, 0, 0), math_("MULTIPLY", math_("SUBTRACT", 1.0, orm[0]), .5)), b.inputs["Base Color"])
    L(r, b.inputs["Roughness"]); L(metal, b.inputs["Metallic"])
    nc = split(tex("Normal_DX")[0])
    flip = N("ShaderNodeCombineColor")
    L(nc[0], flip.inputs[0]); L(math_("SUBTRACT", 1.0, nc[1]), flip.inputs[1]); L(nc[2], flip.inputs[2])
    nm = N("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = nstr
    L(flip.outputs[0], nm.inputs["Color"]); L(nm.outputs[0], b.inputs["Normal"])
    if alpha:
        L(tex("Opacity")[0], b.inputs["Alpha"])
    return m


def height(mid):
    im = img(f"{REPO}/textures/{mid}/T_FF_{mid}_Height.png")
    w, h = im.size
    a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a)
    a = a.reshape(h, w, 4)[..., 0]
    lo, hi = np.percentile(a, (2, 98))

    def sample(u, v):
        x, y = (u % 1)*w - .5, (v % 1)*h - .5
        x0, y0 = int(math.floor(x)), int(math.floor(y)); fx, fy = x - x0, y - y0
        g = lambda i, j: a[j % h, i % w]
        s = (g(x0, y0)*(1-fx)*(1-fy) + g(x0+1, y0)*fx*(1-fy)
             + g(x0, y0+1)*(1-fx)*fy + g(x0+1, y0+1)*fx*fy)
        return min(1.0, max(0.0, (s - lo)/(hi - lo))) - .5
    return sample


# ------------------------------------------------------------------ geometry
def obj(name, verts, faces, uvs, m, sharp=35, parent=None):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces)
    lay = me.uv_layers.new(name="UVMap"); li = 0
    for f in uvs:
        for t in f:
            lay.data[li].uv = t; li += 1
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(sharp))
    me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    o.parent = parent
    return o


def loft(name, rows, uvrows, m, cap=True, **kw):
    """rows[i][j] closed rings; uvrows[i][j] has n+1 entries (seam)."""
    n = len(rows[0]); verts = [p for r in rows for p in r]; faces, uvs = [], []
    for i in range(len(rows) - 1):
        for j in range(n):
            k = (j + 1) % n
            faces.append((i*n+j, i*n+k, (i+1)*n+k, (i+1)*n+j))
            uvs.append([uvrows[i][j], uvrows[i][j+1], uvrows[i+1][j+1], uvrows[i+1][j]])
    if cap:
        for i in (0, len(rows) - 1):
            idx = [i*n+j for j in range(n)]
            faces.append(tuple(idx[::-1] if i == 0 else idx))
            pts = [verts[v] for v in (idx[::-1] if i == 0 else idx)]
            uvs.append([(p[0]*12, p[1]*12) for p in pts])
    return obj(name, verts, faces, uvs, m, **kw)


def tube_z(name, zs, section, m, uv=None, disp=None, n=160, **kw):
    """Elliptical/any tube along Z. section(z, a)->(x, y). uv(z, frac)."""
    if LOW:
        disp = None
        if n > 48:
            n = 48 if n >= 200 else 32
    rows, uvr = [], []
    for z in zs:
        row = []
        for j in range(n):
            a = 2*PI*j/n
            x, y = section(z, a)
            if disp:
                d = disp(z, j/n)
                x2, y2 = section(z, a + 1e-3); tx, ty = x2 - x, y2 - y
                l = math.hypot(tx, ty) or 1
                x, y = x + d*ty/l, y - d*tx/l
            row.append((x, y, z))
        rows.append(row)
        uvr.append([uv(z, j/n) if uv else (j/n, z*8) for j in range(n + 1)])
    return loft(name, rows, uvr, m, **kw)


def lin(a, b, n):
    if LOW and n >= 20:
        n = max(3, round(n*.12))
    return [a + (b - a)*i/n for i in range(n + 1)]


def superellipse(rx, ry, p=2.4):
    def f(a):
        c, s = math.cos(a), math.sin(a)
        return (rx*math.copysign(abs(c)**(2/p), c), ry*math.copysign(abs(s)**(2/p), s))
    return f


def band(name, z0, z1, rx, ry, m, tile, cx=0.0, bevel=.0014, ridges=0.0, p=2.4, **kw):
    """Fitting with chamfered lips (and optional turned grooves)."""
    zs = [z0, z0 + bevel*.3, z0 + bevel] + lin(z0 + bevel, z1 - bevel, 60)[1:-1] + [z1 - bevel, z1 - bevel*.3, z1]

    def sec(z, a):
        e = min(z - z0, z1 - z)
        k = 1 - .07*max(0.0, 1 - e/bevel)**2
        g = 0.0
        if ridges:
            t = (z - z0)/(z1 - z0)
            g = -ridges*max(0.0, 1 - min(abs(t - .25), abs(t - .75))/.04)
        x, y = superellipse(rx*k + g, ry*k + g, p)(a)
        return (x + cx, y)
    per = PI*(3*(rx + ry) - math.sqrt((3*rx + ry)*(rx + 3*ry)))
    rep = max(1, round(per/tile))
    return tube_z(name, zs, sec, m, uv=lambda z, f: (f*rep, z/tile), **kw)


def blade(name, keys, half_section, m, nz=520, uvf=None, m_tip=None):
    """keys: (z, x_back, x_edge, half_thick). half_section(w,th,t_z) -> [(x_frac, y)]."""
    z0, z1 = keys[0][0], keys[-1][0]
    zs = lin(z0, z1 - .06, nz) + lin(z1 - .06, z1 - .0002, 160)[1:] + [z1]
    rows, uvr = [], []
    for z in zs:
        back, edge, th = interp(keys, z)
        w = max(edge - back, .00004)
        half = half_section(z, w, max(th, .00001))
        if LOW:
            half = (half[::4] if len(half) == 61 else half[:2] + half[2:-1:4] + half[-1:])
        ring = [(back + w*f, y, z) for f, y in half]
        ring += [(back + w*f, -y, z) for f, y in half[::-1][1:-1]]
        rows.append(ring)
        uvr.append([uvf(z, (back + w - p[0])/w) for p in ring + ring[:1]])
    return loft(name, rows, uvr, m, sharp=24)


def sampled(pts, per=10):
    """Subdivide a polyline [(x_frac, y)] evenly."""
    out = []
    for a, b in zip(pts, pts[1:]):
        out += [(a[0] + (b[0]-a[0])*i/per, a[1] + (b[1]-a[1])*i/per) for i in range(per)]
    return out + [pts[-1]]


# ------------------------------------------------------------------ katana
def katana(root):
    P = dict(parent=root)
    g = .130; L = .715; zt = g + L; yk = zt - .040
    bend = lambda z: .017*math.sin(PI*min(max((z - g)/L, 0), 1)) - .012*((z - g)/L)**2
    keys = []
    for z in lin(g, yk, 14):
        t = (z - g)/(yk - g); w = .0315 - .0095*t
        keys.append((z, bend(z) - w/2, bend(z) + w/2, .0036 - .0011*t))
    for u in (.2, .4, .55, .7, .82, .91, .97, 1.0):      # kissaki: fukura curve to the point
        z = yk + (zt - yk)*u; w = .022*max(0.0, 1 - u**1.9)**.62
        back = bend(z) - .011
        keys.append((z, back, back + w + .00005, .0025*(1 - u*.82)))

    def section(z, w, th):      # shinogi-zukuri, iori-mune, bo-hi groove
        fade = min(1.0, max(0.0, (z - g - .045)/.05), max(0.0, (yk - .012 - z)/.04))
        hi = []
        for i in range(25):
            f = .055 + (.30 - .055)*i/24
            c = (f - .1775)/.075
            dip = .62*th*math.sqrt(max(0.0, 1 - c*c))*fade if abs(c) < 1 else 0.0
            y = th*(.74 + (.98 - .74)*(i/24))
            hi.append((f, y - dip))
        ji = []
        for i in range(1, 33):
            u = i/32
            ji.append((.36 + .64*u, th*(1.0*(1-u) + .012) + th*.11*math.sin(PI*u)*(1 - .4*u)))
        return [(-.028, 0.0), (0.0, th*.66)] + hi + [(.36, th*1.04)] + ji

    def uvf(z, edge_t):         # WPN02: hamon sits at v=0 -> the cutting edge
        return ((z - g)/.19, min(.985, max(.01, edge_t*.93 + .012)))
    blade("blade", keys, section, mat("WPN02", .015, .22, -.04, key="kt_blade"), uvf=uvf).parent = root

    # habaki + seppa
    tube_z("habaki", [.1335, .135] + lin(.135, .166, 40)[1:-1] + [.166, .1672],
           lambda z, a: (superellipse(.0178 if z < .166 else .0171, .0056 if z < .150 else .0050, 3.5)(a)[0]
                         + bend(z), superellipse(.0178, .0056 if z < .150 else .0050, 3.5)(a)[1]),
           mat("MET08", .12, .45, .02, tint=(.92, .78, .46), key="habaki"), uv=lambda z, f: (f, z/.12), disp=lambda z, f: -.00018*(math.sin((z*1100 + f*55)*2) > .6), **P)
    for i, (za, zb) in enumerate(((.1302, .1336), (.1208, .1242))):
        band("seppa%d" % i, za, zb, .0212, .0145, mat("MET08", .14, .3, tint=(.85, .70, .42), key="seppa"), .1, cx=bend(g), bevel=.0006, **P)
    # tsuba: mokko outline, raised rim, openwork from WPN10 opacity
    zc, R = .1272, .0405
    nr, na = (14, 96) if LOW else (90, 360)
    ring = superellipse(.0205, .0135, 2.2)

    def rad(a):
        return R*(1 + .055*math.cos(4*a))

    def tsuba_side(sgn):
        verts, faces, uvs = [], [], []
        for i in range(nr + 1):
            t = i/nr
            for j in range(na):
                a = 2*PI*j/na
                ix, iy = ring(a); r0 = math.hypot(ix, iy)
                r = r0*(1 - t) + rad(a)*t
                rim = .0014*math.exp(-((t - .93)/.05)**2) - .0010*max(0.0, (t - .975)/.025)
                verts.append((r*math.cos(a) + bend(g), r*math.sin(a)*(1 - .04*t), zc + sgn*(.0021 + rim)))
        uv = lambda v: (.5 + (v[0] - bend(g))/.0880, .5 + v[1]/.0880)
        for i in range(nr):
            for j in range(na):
                k = (j + 1) % na
                f = (i*na+j, (i+1)*na+j, (i+1)*na+k, i*na+k)
                faces.append(f); uvs.append([uv(verts[q]) for q in f])
        obj("tsuba_%d" % sgn, verts, faces, uvs, mat("WPN10", .08, .8, alpha=True, key="kt_tsuba"), **P)
        return verts[-na:]
    a_, b_ = tsuba_side(1), tsuba_side(-1)
    edge_rows = [b_, a_]
    loft("tsuba_edge", edge_rows, [[(j/na*3, r*.04) for j in range(na + 1)] for r in range(2)],
         mat("MET07", .10, .7), cap=False, **P)

    fx = lambda z: bend(g)*max(0.0, (z + .13)/.25)
    band("fuchi", .1055, .1208, .0192, .0137, mat("MET07", .10, .9), TILE["MET07"], cx=fx(.113), ridges=.0004, **P)
    # tsuka: WPN03 wrapped four diamonds around, relief from its height map
    h = height("WPN03"); z0, z1 = -.135, .1055
    core = lambda z, a: (superellipse(.0172*(1 - .085*math.sin(PI*(z - z0)/(z1 - z0))),
                                      .0122*(1 - .06*math.sin(PI*(z - z0)/(z1 - z0))), 2.25)(a)[0] + fx(z),
                         superellipse(.0172*(1 - .085*math.sin(PI*(z - z0)/(z1 - z0))),
                                      .0122*(1 - .06*math.sin(PI*(z - z0)/(z1 - z0))), 2.25)(a)[1])
    per = .093; rep = 1
    tuv = lambda z, f: (f*rep + .125, z/per*1.0)
    tube_z("tsuka", lin(z0, z1, 900), core, mat("WPN03", .07, .7, .02), n=360, uv=tuv,
           disp=lambda z, f: .0021*h(*tuv(z, f)), sharp=60, **P)
    band("kashira", -.153, -.1345, .0182, .0133, mat("MET07", .10, .9), TILE["MET07"], cx=fx(-.14), bevel=.004, ridges=.0004, **P)
    for s in (1, -1):    # mekugi peg
        band_o = tube_z("mekugi%d" % s, lin(0, .0016, 4), lambda z, a: (.0033*math.cos(a), .0033*math.sin(a)),
                        mat("WPN04", .15, .5), n=32, **P)
        band_o.matrix_local = Matrix.Translation((fx(.07), s*.0122, .068)) @ Matrix.Rotation(-s*PI/2, 4, "X")

    # saya (scabbard), lying beside the sword
    saya = bpy.data.objects.new("saya_root", None); bpy.context.scene.collection.objects.link(saya)
    saya.parent = root; saya.location = (-.092, 0, -.028)
    s0, s1 = g + .006, zt + .028
    sx = lambda z: .017*math.sin(PI*(z - s0)/(s1 - s0)) - .012*((z - s0)/(s1 - s0))**2

    def sec(z, a):
        t = (z - s0)/(s1 - s0)
        x, y = superellipse(.0208 - .0052*t, .0118 - .0022*t, 2.3)(a)
        return (x + sx(z), y)
    tube_z("saya", lin(s0, s1, 260), sec, mat("WPN05", .05, .5), uv=lambda z, f: (z/.31, f), parent=saya)
    band("koiguchi", s0 - .010, s0 + .006, .0216, .0124, mat("MET07", .10, .7), TILE["MET07"], cx=sx(s0), parent=saya)
    band("kojiri", s1 - .004, s1 + .024, .0160, .0100, mat("MET07", .12, .7), TILE["MET07"], cx=sx(s1), bevel=.006, parent=saya)
    band("kurikata", s0 + .085, s0 + .122, .0240, .0100, mat("MET07", .12, .6), TILE["MET07"], cx=sx(s0 + .1) - .004, bevel=.005, parent=saya)
    for k in range(5):   # sageo cord wrapped at the kurikata
        band("sageo%d" % k, s0 + .126 + k*.0058, s0 + .1312 + k*.0058, .0214, .0129,
             mat("WPN04", .08, 1.0), TILE["WPN04"], cx=sx(s0 + .14), bevel=.0022, parent=saya)


# ------------------------------------------------------------------ arming sword
def sword(root):
    P = dict(parent=root)
    g = .066
    keys = [(g, -.0285, .0285, .0033), (.16, -.0262, .0262, .0031), (.40, -.0232, .0232, .0027),
            (.62, -.0195, .0195, .0022), (.74, -.0150, .0150, .0018), (.81, -.0090, .0090, .0014),
            (.845, -.0042, .0042, .0009), (.862, -.00002, .00002, .0002)]

    def section(z, w, th):
        fade = min(1.0, max(0.0, (.58 - z)/.09))
        pts = []
        for i in range(61):
            f = i/60
            c = 2*f - 1                         # -1 edge .. 0 spine .. 1 edge
            bevel = min(1.0, (1 - abs(c))/.24)  # secondary edge bevel
            y = th*(.34 + .66*(1 - abs(c)))*bevel if bevel < 1 else th*(.34 + .66*(1 - abs(c)))
            if abs(c) < .34:
                y -= th*.62*math.cos(c/.34*PI/2)**.8*fade
            pts.append((f, max(y, .00003)))
        return pts
    uvf = lambda z, e: ((z - g)/.155, min(.99, max(.01, e)))
    blade("blade", keys, section, mat("WPN12", .03, .55, -.03, key="sw_blade"), uvf=uvf).parent = root

    # cross: octagonal, swelling toward the finials, gentle droop
    half = .112
    cy = lambda x: .052 - .008*(x/half)**2
    stations = [-1, -.985, -.95, -.90, -.875, -.85, -.7, -.5, -.32, -.24, -.20, -.12, 0,
                .12, .20, .24, .32, .5, .7, .85, .875, .90, .95, .985, 1]
    prof = {1: .50, .985: .80, .95: 1.18, .90: 1.12, .875: .70, .85: .80, .7: .76, .5: .82,
            .32: .92, .24: 1.05, .20: 1.45, .12: 1.55, 0: 1.58}
    rows, uvr = [], []
    fine = []
    for a, b in zip(stations, stations[1:]):
        fine += lin(a, b, 2 if LOW else 6)[:-1]
    fine.append(1)
    ks = sorted((k, v) for k, v in prof.items())
    for u in fine:
        x = u*half
        kk = float(np.interp(abs(u), [k for k, _ in ks], [v for _, v in ks]))
        hz, hy = .0088*kk, .0080*kk
        oct_ = [(-1, -.42), (-1, .42), (-.42, 1), (.42, 1), (1, .42), (1, -.42), (.42, -1), (-.42, -1)]
        ring = []
        for i, a in enumerate(oct_):
            b = oct_[(i + 1) % 8]
            for t in (0, .08, .5, .92):
                ring.append((x, (a[0] + (b[0]-a[0])*t)*hy, cy(x) + (a[1] + (b[1]-a[1])*t)*hz))
        rows.append(ring)
        uvr.append([(x/TILE["WPN43"], j/len(ring)*.6) for j in range(len(ring) + 1)])
    loft("cross", rows, uvr, mat("WPN43", .12, .8), sharp=28, **P)
    for s in (1, -1):     # ecusson lozenge on each face
        verts = [(0, s*.0125, .052 + .020), (.013, s*.0125, .052), (0, s*.0125, .052 - .016), (-.013, s*.0125, .052),
                 (0, s*.0158, .053)]
        faces = [(i, (i+1) % 4, 4) for i in range(4)]
        obj("ecusson%d" % s, verts, faces, [[(.5 + verts[v][0]*18, .5 + verts[v][2]*9) for v in f] for f in faces],
            mat("MET07", .08, .8), sharp=20, **P)

    # grip: WPN06 wire-wrapped leather over a waisted core with risers
    h = height("WPN06"); z0, z1 = -.058, .042
    def core(z, a):
        t = (z - z0)/(z1 - z0)
        k = 1 + .05*(1 - t) - .085*math.sin(PI*t)
        k += sum(.085*math.exp(-((t - c)/.022)**2) for c in (.04, .52, .96))
        return superellipse(.0152*k, .0121*k, 2.15)(a)
    guv = lambda z, f: (f*1.0, z/TILE["WPN06"])
    tube_z("grip", lin(z0, z1, 420), core, mat("WPN06", .10, .8), n=280, uv=guv,
           disp=lambda z, f: .0015*h(*guv(z, f)), sharp=60, **P)
    band("ferrule_lo", -.066, -.057, .0172, .0138, mat("MET07", .12, .8), TILE["MET07"], **P)
    band("ferrule_hi", .0405, .0455, .0170, .0136, mat("MET07", .12, .8), TILE["MET07"], **P)

    # wheel pommel: chamfered steel wheel, recessed hub, filigree boss, peen
    zc, R = -.094, .0285
    steel = mat("MET02", .10, .45, .03, key="sw_pommel")

    def turned(name, prof, m, n=128, uvs=.16):
        n = 40 if LOW else n
        rows, uvr = [], []
        for y, r in prof:
            rows.append([(r*math.cos(2*PI*j/n), y, zc + r*math.sin(2*PI*j/n)) for j in range(n)])
            uvr.append([(j/n*(2*PI*R/uvs), (y + r)/uvs*2) for j in range(n + 1)])
        loft(name, rows, uvr, m, sharp=30, **P)
    turned("wheel", [(-.0062, .0150), (-.0062, .0158), (-.0105, .0170), (-.0112, .0180), (-.0112, .0225),
                     (-.0105, .0240), (-.0072, R - .0008), (-.0060, R), (.0060, R), (.0072, R - .0008),
                     (.0105, .0240), (.0112, .0225), (.0112, .0180), (.0105, .0170), (.0062, .0158), (.0062, .0150)], steel)
    for s in (1, -1):
        turned("boss%d" % s, [(s*.0060, .0155), (s*.0092, .0148), (s*.0112, .0118), (s*.0124, .0070), (s*.0128, .0005)],
               mat("MET07", .08, 1.0))
    band("neck", -.0705, -.064, .0100, .0085, steel, .1, **P)
    band("peen", -.1275, -.1215, .0056, .0056, steel, .1, bevel=.0026, p=2, **P)

    # scabbard: old saddle leather, brass chape and locket
    sc = bpy.data.objects.new("scab_root", None); bpy.context.scene.collection.objects.link(sc)
    sc.parent = root; sc.location = (-.098, 0, 0)
    s0, s1 = .075, .885

    def half_w(z):
        return float(np.interp(z, [s0, .16, .40, .62, .74, .81, .85, s1], [.0325, .030, .027, .0232, .019, .0135, .009, .0045]))

    def sec(z, a):
        rib = .0007*math.exp(-(math.cos(a)/.10)**2)*abs(math.sin(a))
        x, y = superellipse(half_w(z), .0090 - .004*(z - s0)/(s1 - s0), 1.75)(a)
        return (x, y + math.copysign(rib, y))
    tube_z("scabbard", lin(s0, s1, 300), sec, mat("LEA12", .10, .9, tint=(.55, .45, .40), key="sw_scab"),
           uv=lambda z, f: (f, z/TILE["LEA12"]), parent=sc)
    for name, a, b in (("locket", s0 - .004, s0 + .060), ("chape", s1 - .085, s1 + .012)):
        tube_z(name, [a, a + .0012] + lin(a + .0012, b - .0012, 60)[1:-1] + [b - .0012, b],
               lambda z, t, a=a, b=b: (lambda k: (sec(min(z, s1), t)[0]*k + math.copysign(.0006, math.cos(t)),
                                                  sec(min(z, s1), t)[1]*k + math.copysign(.0006, math.sin(t))))
               (1.05 if min(z - a, b - z) > .0011 else 1.0),
               mat("MET12", .22, .8), uv=lambda z, f: (f, z/TILE["MET12"]), parent=sc)
    for k, z in enumerate((.19, .235)):
        band("strap%d" % k, z, z + .020, half_w(z) + .0016, .0106, mat("LEA01", .10, .8), TILE["LEA01"], bevel=.003, p=1.8, parent=sc)


# ------------------------------------------------------------------ scene
def scene(kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    root = bpy.data.objects.new("ROOT", None); sc.collection.objects.link(root)
    {"katana": katana, "sword": sword}[kind](root)
    # lay flat: blade along +X, face up
    root.matrix_world = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    bpy.context.view_layer.update()
    meshes = [o for o in sc.objects if o.type == "MESH"]
    zmin = min((o.matrix_world @ v.co).z for o in meshes for v in o.data.vertices)

    # backdrop: slate from the library (STN03 surface kept subtle under dark tint)
    S = 4.0
    floor = obj("floor", [(-S, -S, zmin - .0006), (S, -S, zmin - .0006), (S, S, zmin - .0006), (-S, S, zmin - .0006)],
                [(0, 1, 2, 3)], [[(0, 0), (6, 0), (6, 6), (0, 6)]],
                mat("FAB02", .05, .7, .1, tint=(.10, .11, .13) if kind == "katana" else (.16, .10, .08), key="bg"), sharp=80)
    floor.parent = None

    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.16, .18, .22, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .55

    def area(name, loc, e, sx, sy, col, tgt=(.3, 0, 0)):
        d = bpy.data.lights.new(name, "AREA"); d.shape = "RECTANGLE"; d.size = sx; d.size_y = sy
        d.energy = e; d.color = col
        o = bpy.data.objects.new(name, d); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    area("strip", (.35, .62, .85), 11, 1.9, .42, (.93, .96, 1.0))     # mirrored by the flat of the blade
    area("key", (-.75, -.35, .80), 13, .35, .35, (1.0, .87, .70), (0, 0, 0))
    area("rim", (1.35, .25, .22), 8, .12, .9, (.55, .72, 1.0))
    area("fill", (.4, -.9, .7), 3.5, 1.2, 1.2, (.85, .88, .95))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = .008
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    return root


def shot(path, target, dist, el, az, lens, roll, res, samples, fstop=None):
    sc = bpy.context.scene; cam = sc.camera
    t = Vector(target); e, a = math.radians(el), math.radians(az)
    d = Vector((math.sin(a)*math.cos(e), -math.cos(a)*math.cos(e), math.sin(e)))
    cam.location = t + d*dist
    q = (-d).to_track_quat("-Z", "Y")
    cam.rotation_euler = (q.to_matrix() @ Matrix.Rotation(math.radians(roll), 3, "Z")).to_euler()
    cam.data.lens = lens
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.focus_distance = dist; cam.data.dof.aperture_fstop = fstop
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.cycles.samples = samples
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


# target, distance, elevation, azimuth, lens, roll
SHOTS = {
    "katana": {"full": ((.350, .045, 0), 2.14, 68, 0, 70, -9),
               "hilt": ((.055, -.004, 0), .62, 52, -24, 85, -12),
               "blade": ((.755, .004, 0), .50, 46, 22, 85, 8)},
    "sword": {"full": ((.375, .045, 0), 2.16, 70, 0, 70, -9),
              "hilt": ((-.014, -.004, 0), .68, 54, -26, 85, -14),
              "blade": ((.34, 0, 0), .52, 44, 20, 85, 8)},
}

if __name__ == "__main__":
    mode = sys.argv[1]
    for kind in sys.argv[2:] or ["katana", "sword"]:
        scene(kind)
        out = f"{ROOT}/Hero/{kind}"
        os.makedirs(out, exist_ok=True)
        if mode == "test":
            for n, s in SHOTS[kind].items():
                shot(f"/tmp/claude-0/s/429772206123/scratchpad/t_{kind}_{n}.png", *s, (960, 540), 24)
        else:
            bpy.ops.wm.save_as_mainfile(filepath=f"{out}/FF_Hero_{kind}.blend", compress=True)
            bpy.ops.file.make_paths_relative()
            bpy.ops.wm.save_mainfile(compress=True)
            if mode == "render":
                for n, s in SHOTS[kind].items():
                    shot(f"{out}/{kind}_{n}_4k.png", *s, (3840, 2160), 320 if n == "full" else 256,
                         None if n == "full" else 4.0)
                    print("SHOT", kind, n, flush=True)
        tris = 0
        for o in bpy.context.scene.objects:
            if o.type == "MESH":
                o.data.calc_loop_triangles(); tris += len(o.data.loop_triangles)
        print("OK", kind, tris, flush=True)
