"""Parametric surface kit. Every part is a loft: stations along u, a polygon
ring at each station. The same function yields the game mesh (sub=1) and the
high poly (sub>1, plus displacement), so the two always line up for baking.
Units: metres. Z = weapon long axis, grip centre at origin, cutting edge +X."""
import math
import bpy
from mathutils import Vector, noise

V = Vector


def interp(keys, t):
    """Smooth (Catmull-Rom) interpolation of [(t, a, b, ...)] rows."""
    if t <= keys[0][0]:
        return keys[0][1:]
    if t >= keys[-1][0]:
        return keys[-1][1:]
    for i in range(len(keys) - 1):
        if keys[i][0] <= t <= keys[i + 1][0]:
            break
    p0, p1 = keys[max(i - 1, 0)], keys[i]
    p2, p3 = keys[i + 1], keys[min(i + 2, len(keys) - 1)]
    h = p2[0] - p1[0]
    s = (t - p1[0]) / h
    out = []
    for k in range(1, len(p1)):
        m1 = (p2[k] - p0[k]) / (p2[0] - p0[0]) * h
        m2 = (p3[k] - p1[k]) / (p3[0] - p1[0]) * h
        s2, s3 = s * s, s * s * s
        out.append((2*s3 - 3*s2 + 1)*p1[k] + (s3 - 2*s2 + s)*m1
                   + (-2*s3 + 3*s2)*p2[k] + (s3 - s2)*m2)
    return tuple(out)


class Part:
    def __init__(self, name, mat, stations, ring, disp=None, sub=(5, 5),
                 cap=True, tex=None, low_sub=1):
        self.name, self.mat, self.stations, self.ring = name, mat, stations, ring
        self.disp, self.sub, self.cap, self.tex = disp, sub, cap, tex
        self.low_sub = low_sub
        self.fill = 1.0            # <1 for hollow / sheet parts (mass estimate)

    def grid(self, high):
        su, sv = self.sub if high else (self.low_sub, self.low_sub)
        us = []
        for a, b in zip(self.stations, self.stations[1:]):
            us += [a + (b - a) * i / su for i in range(su)]
        us.append(self.stations[-1])
        rows = []
        for u in us:
            poly = [V(p) for p in self.ring(u)]
            row = []
            for j, a in enumerate(poly):
                b = poly[(j + 1) % len(poly)]
                row += [a.lerp(b, i / sv) for i in range(sv)]
            rows.append(row)
        return us, rows

    def build(self, high=False):
        us, rows = self.grid(high)
        n = len(rows[0])
        # surface texture coordinates in metres: (along, around)
        along = [0.0]
        for i in range(1, len(rows)):
            along.append(along[-1] + sum((a - b).length for a, b in zip(rows[i], rows[i-1])) / n)
        around = []
        for row in rows:
            acc = [0.0]
            for j in range(n):
                acc.append(acc[-1] + (row[(j + 1) % n] - row[j]).length)
            around.append(acc)
        width = max(a[-1] for a in around)
        if high and self.disp:
            moved = []
            for i, row in enumerate(rows):
                c = sum(row, V()) / n
                new = []
                for j, p in enumerate(row):
                    du = rows[min(i+1, len(rows)-1)][j] - rows[max(i-1, 0)][j]
                    dv = row[(j+1) % n] - row[(j-1) % n]
                    nr = dv.cross(du)
                    if nr.length < 1e-12:
                        nr = p - c
                    nr.normalize()
                    if nr.dot(p - c) < 0:
                        nr = -nr
                    f = around[i][j] / max(around[i][-1], 1e-9)
                    new.append(p + nr * self.disp(along[i], f, p))
                moved.append(new)
            rows = moved
        verts = [p for row in rows for p in row]
        faces, uvs = [], []
        for i in range(len(rows) - 1):
            for j in range(n):
                k = (j + 1) % n
                faces.append((i*n+j, i*n+k, (i+1)*n+k, (i+1)*n+j))
                quad = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
                if self.tex:
                    uvs.append([self.tex(us[a], rows[a][b % n], along[a]) for a, b in quad])
                else:
                    uvs.append([(along[a], around[a][b] / max(around[a][-1], 1e-9) * width)
                                for a, b in quad])
        if self.cap:
            for i, flip in ((0, True), (len(rows) - 1, False)):
                idx = [i*n+j for j in range(n)]
                if flip:
                    idx = idx[::-1]
                faces.append(tuple(idx))
                uvs.append([(verts[v].x, verts[v].y) for v in idx])
        return mesh_object(self.name + ("_hi" if high else "_lo"), verts, faces, uvs)


def mesh_object(name, verts, faces, uvs):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    layer = me.uv_layers.new(name="tex")
    li = 0
    for f in uvs:
        for uv in f:
            layer.data[li].uv = uv
            li += 1
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    # weld coincident vertices (pointed tips, poles) and fix winding
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(38))
    return ob


# ---------------------------------------------------------------- ring shapes
def ellipse(cx, cy, z, rx, ry, n):
    return [(cx + rx*math.cos(2*math.pi*i/n), cy + ry*math.sin(2*math.pi*i/n), z) for i in range(n)]


def lathe(name, mat, profile, n=20, z0=0.0, sq=1.0, **kw):
    """profile = [(z, radius)] ; sq scales Y."""
    st = list(range(len(profile)))

    def ring(u):
        i = min(int(u), len(profile) - 2)
        t = u - i
        z = profile[i][0]*(1-t) + profile[i+1][0]*t
        r = profile[i][1]*(1-t) + profile[i+1][1]*t
        return ellipse(0, 0, z0 + z, r, r*sq, n)
    return Part(name, mat, st, ring, **kw)


def tube(name, mat, path, radius, n=10, stations=24, squash=1.0, side=(0, 1, 0), **kw):
    """path(t)->point, radius(t)->r ; frame fixed to `side` so it never twists."""
    side = V(side)

    def ring(t):
        p = V(path(t))
        if kw.get("cap", True):
            d = V(path(min(t + 1e-3, 1))) - V(path(max(t - 1e-3, 0)))
        else:                      # closed loop: identical frame at both ends
            d = V(path((t + 1e-3) % 1)) - V(path((t - 1e-3) % 1))
            p = V(path(t % 1))
        d.normalize()
        a = side - d * side.dot(d)
        a.normalize()
        b = d.cross(a)
        r = radius(t)
        return [p + a*(r*math.cos(2*math.pi*i/n)) + b*(r*squash*math.sin(2*math.pi*i/n))
                for i in range(n)]
    return Part(name, mat, [i/stations for i in range(stations + 1)], ring, **kw)


def rivet(name, mat, pos, normal, r):
    nrm = V(normal).normalized()
    a = nrm.orthogonal().normalized()
    b = nrm.cross(a)
    prof = [(-0.4*r, r), (0.15*r, r*0.95), (0.55*r, r*0.65), (0.7*r, r*0.15)]

    def ring(u):
        i = min(int(u), len(prof) - 2)
        t = u - i
        h = prof[i][0]*(1-t) + prof[i+1][0]*t
        rr = prof[i][1]*(1-t) + prof[i+1][1]*t
        return [V(pos) + nrm*h + a*(rr*math.cos(2*math.pi*k/8)) + b*(rr*math.sin(2*math.pi*k/8))
                for k in range(8)]
    return Part(name, mat, [0, 1, 2, 3], ring, sub=(3, 3))


# ---------------------------------------------------------------- blades
def blade(name, mat, keys, ridge=True, fuller=None, **kw):
    """keys = [(z, x_back, x_edge, half_thickness)], fuller = (z0, z1, depth_frac)."""
    zs = sorted({k[0] for k in keys} | ({fuller[0], fuller[1]} if fuller else set()))
    st = []
    for a, b in zip(zs, zs[1:]):
        m = max(1, int(math.ceil((b - a) / 0.05)))
        st += [a + (b - a)*i/m for i in range(m)]
    st.append(zs[-1])

    def ring(z):
        back, edge, th = interp(keys, z)
        w = edge - back
        mid = back + w*(0.5 if ridge is True else ridge or 0.5)
        th = max(th, 0.00022)
        g = 0.0
        if fuller and fuller[0] <= z <= fuller[1]:
            s = (z - fuller[0]) / (fuller[1] - fuller[0])
            g = fuller[2] * min(1.0, s*5, (1 - s)*5)
        half = [(back, 0.00018), (back + (mid-back)*0.45, th*0.86),
                (mid - w*0.11, th), (mid, th*(1 - g)), (mid + w*0.11, th),
                (mid + (edge-mid)*0.62, th*0.62), (edge, 0.00018)]
        top = [(x, y, z) for x, y in half]
        bot = [(x, -y, z) for x, y in half[::-1]]
        return top + bot
    return Part(name, mat, st, ring, sub=(6, 4), **kw)


def grip(name, mat, z0, z1, rx, ry, waist=0.0, swell=0.0, n=18, pattern=None,
         cx=lambda z: 0.0):
    def ring(z):
        t = (z - z0) / (z1 - z0)
        k = 1 - waist*math.sin(math.pi*t) + swell*t
        return ellipse(cx(z), 0, z, rx*k, ry*k, n)
    m = max(8, int((z1 - z0)/0.014))
    return Part(name, mat, [z0 + (z1-z0)*i/m for i in range(m+1)], ring,
                disp=pattern, sub=(8, 5))


# ---------------------------------------------------------------- displacement
def hammered(amp=0.00045, scale=60, seed=0.0):
    def f(s, a, p):
        d = noise.voronoi(p*scale + V((seed, 0, 0)))[0][0]
        return amp*(d - 0.5) + amp*0.35*noise.noise(p*scale*4)
    return f


def wrap(pitch=0.012, amp=0.0011, turns=1):
    """Spiral leather strap: overlapping bands."""
    def f(s, a, p):
        ph = (s/pitch + a*turns) % 1.0
        return amp*(min(ph*5, 1.0) - 0.5) + 0.00012*noise.noise(p*900)
    return f


def crosswrap(pitch=0.024, amp=0.0014):
    """Two opposed spirals -> diamond (tsuka-ito style) braid."""
    def f(s, a, p):
        u = abs(((s/pitch + a*2) % 1.0) - 0.5)
        v = abs(((s/pitch - a*2) % 1.0) - 0.5)
        return amp*max(0.0, 1 - min(u, v)*3.2) - amp*0.4
    return f


def grain(amp=0.0004, freq=260):
    def f(s, a, p):
        q = V((p.x*freq, p.y*freq, p.z*freq*0.07))
        return amp*noise.noise(q) + amp*0.4*noise.noise(q*3.1)
    return f
