"""Batch 13: completes Ground and Nature (40), and with it the 375 base materials."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b8 import _polar
from mat_b10 import _warp, _net
from mat_b11 import _border


class Scene:
    """Height/colour buffers with wrapped local stamping, so thousands of props stay cheap."""

    def __init__(self, c, h, base, rough=None):
        self.c, self.h, self.base = c, np.array(h, F), np.array(base, F)
        self.rough = np.full_like(self.h, .9) if rough is None else np.array(rough, F)
        self.id = np.zeros_like(self.h)

    def stamp(self, x, y, a, L, fn, lift=.0, shadow=.35, tag=1.):
        """fn(p, s) in units of L -> (mask, height, colour[, rough]); drawn over what is there."""
        n = self.c.res
        R = int(L * n * 1.25) + 3
        cx, cy = int(x * n), int(y * n)
        ys, xs = np.arange(cy - R, cy + R + 1), np.arange(cx - R, cx + R + 1)
        dx, dy = ((xs + .5) / n - x)[None, :] / L, ((ys + .5) / n - y)[:, None] / L
        p, s = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        out = fn(p.astype(F), s.astype(F))
        m, z, col = out[:3]
        ix = np.ix_(ys % n, xs % n)
        if shadow:
            sh = np.roll(np.roll(m, max(1, n // 340), 0), max(1, n // 340), 1) & ~m
            self.base[ix] = np.where(sh[..., None], self.base[ix] * (1 - shadow), self.base[ix])
        ground = float(self.h[cy % n, cx % n])
        self.h[ix] = np.where(m, np.minimum(ground, .7) + lift + z, self.h[ix])
        self.base[ix] = np.where(m[..., None], col, self.base[ix])
        self.rough[ix] = np.where(m, out[3] if len(out) > 3 else .8, self.rough[ix])
        self.id[ix] = np.where(m, tag, self.id[ix])

    def out(self, **k):
        d = dict(height=_cl(self.h), base=_cl(self.base), rough=_cl(self.rough), ids=self.id)
        d.update(k)
        return d


def _leaf(col, w=.3, z=.08, vein=.5, curl=0., rough=.7):
    col = np.asarray(col, F)

    def f(p, s):
        t = np.clip(p + .5, 0, 1)
        half = w * _cl(np.sin(np.pi * t ** .8)) ** .85
        m = (np.abs(p) < .5) & (np.abs(s) < half)
        v = np.maximum(smooth(.04, .01, np.abs(s)), .5 * smooth(.12, .03, np.abs(_wrap((p - np.abs(s) * .8) * 7))))
        k = _dome(s / (half + 1e-5))
        return m, z * (.4 + .6 * k) + curl * p * p, col * (.72 + .3 * k - .14 * v * vein)[..., None], rough
    return f


def _pebble(col, asp=.7, z=.15, tex=None, rough=.75):
    col = np.asarray(col, F)

    def f(p, s):
        d = np.sqrt((p / .5) ** 2 + (s / (.5 * asp)) ** 2)
        k = _dome(d)
        return d < 1, z * k, col * (.6 + .45 * k)[..., None], rough
    return f


def _soil(c, a, b, k=1, f=12):
    s = c.fbm(f, oct=6, gain=.62, k=k)
    g = c.worley(60, k=k + 1)
    gr = _dome(g[0] / (.25 + .3 * g[2])) * (g[2] > .5)
    return .25 + .14 * s + .08 * gr, _tone(c, a, b, f, k + 2) * (1 + .45 * s + .16 * gr * (g[2] - .4))[..., None]


def _grass(c, count, L, w, k, mask=None, z=(.5, 1), up=None, steps=2):
    r = c.rng(k)
    n = c.res
    segs = []
    for x, y in r.random((count, 2)):
        if mask is not None and mask[int(y * n), int(x * n)] < r.random():
            continue
        a, l, t, h = (r.random() * 6.28 if up is None else up + r.normal(0, .5)), L * r.uniform(.5, 1.2), r.random(), r.uniform(*z)
        for q in range(steps):
            nx, ny = x + np.cos(a) * l / steps, y + np.sin(a) * l / steps
            segs.append((x, y, nx, ny, w * (1 - .8 * q / steps), w * (1 - .8 * (q + 1) / steps), h * (.7 + .3 * (q + 1) / steps), t))
            x, y = nx, ny
            a += r.normal(0, .5)
    T = np.zeros_like(c.u)
    return c.strokes(segs, val=T), T


# ----------------
def ground_heather(c):
    """Moor heather: wiry stems crowded with small bells, lichen and peat below."""
    h, base = _soil(c, "3a2c22", "5c4a38")
    S = Scene(c, h, base)
    r = c.rng(4)
    dens = c.fbm(4, oct=4, k=5)
    g, T = _grass(c, 5200, .05, .0016, 6, smooth(-.35, .05, dens))
    m = smooth(.15, .4, g)
    S.base = mix(S.base, ramp(T, [(0, "4c5428"), (.6, "78803c"), (1, "8c6c44")]) * (.5 + .6 * g)[..., None], m)
    S.h = np.maximum(S.h, .25 + .35 * g)
    n = c.res
    pal = [rgb(q) for q in ("8c3c74", "a8508c", "c47cac", "9c5c90", "b88c9c")]
    for _ in range(1500):
        x, y = r.random(2)
        if dens[int(y * n), int(x * n)] < -.08 + r.normal(0, .06):
            continue
        a, col = r.random() * 6.28, pal[r.integers(5)]
        for q in range(9):
            L = .0125 * (1 - q * .05)
            px, py = x + np.cos(a) * q * .0048, y + np.sin(a) * q * .0048
            S.stamp(px % 1, py % 1, a + (1.0 if q % 2 else -1.0), L, _leaf(col * r.uniform(.8, 1.15), .36, .06, 0), lift=.04, shadow=.18)
    return S.out(sss=(S.id > 0) * .3)


def ground_salt_flat(c):
    """Salt pan: hexagon-like plates with raised crystalline ridges."""
    f1, f2, cid, _, _ = c.worley(5, k=1, jitter=.6, u=c.u + .015 * c.fbm(7, k=2), v=c.v + .015 * c.fbm(7, k=3))
    e = _border(c, f1, f2, 9)
    ridge = np.exp(-e / .055) * _cl(.8 + .9 * c.fbm(9, k=4))
    cr = c.worley(80, k=5)
    fac = _cl(.5 + cr[3] * np.cos(cr[2] * 6.28) + cr[4] * np.sin(cr[2] * 6.28))
    minor = smooth(.05, 0, c.worley(19, k=6)[1] - c.worley(19, k=6)[0]) * .4
    bl = c.fbm(30, oct=4, k=7)
    base = _tone(c, "c4b8a8", "e4dcd0", 4) * (1 + .12 * bl)[..., None]
    base = mix(base, rgb("f4f2ee"), _cl(ridge * 1.2) * (.6 + .4 * fac))
    base = mix(base, rgb("a08c78"), smooth(.05, .35, c.fbm(3, oct=5, k=8)) * .4 * (1 - _cl(ridge)))
    base = base * (1 - .15 * minor)[..., None]
    return dict(height=_cl(.3 + .45 * ridge * (.65 + .45 * fac) + .04 * bl + .04 * minor), base=_cl(base), rough=_cl(.62 - .25 * ridge * fac), sss=_cl(ridge * .4), ids=_cl(ridge))


def ground_furrows(c):
    """Ploughed field: turned clods, share-polished slices, rows of seedlings."""
    n = 5
    x = c.u * n + .37 + .06 * c.fbm(4, 7, k=1)
    fx = _wrap(x)
    rid = .5 + .5 * np.cos(2 * np.pi * fx)
    f = c.worley(26, k=2)
    clod = _dome(f[0] / (.3 + .3 * f[2])) * (f[2] > .3)
    g = c.worley(60, k=3)
    crumb = _dome(g[0] / .5)
    s = c.fbm(16, oct=5, gain=.6, k=4)
    h = .12 + .38 * rid + .16 * clod * (.4 + .6 * rid) + .05 * crumb + .06 * s
    base = _tone(c, "3e2a1c", "644630", 8) * (.62 + .35 * rid + .22 * clod + .3 * s)[..., None]
    base = mix(base, rgb("9c805c"), smooth(.55, .95, clod) * smooth(.4, .9, rid) * .35)
    S = Scene(c, h, base)
    r = c.rng(5)
    bend = c.fbm(4, 7, k=1)
    for k in range(n):
        for q in range(17):
            if r.random() < .12:
                continue
            yy = (q + .5) / 17 + r.normal(0, .006)
            xx = (k - .37) / n - .06 / n * float(bend[int(yy % 1 * c.res), int(((k - .37) / n % 1) * c.res)]) + r.normal(0, .004)
            a0, m_ = r.random() * 6.28, r.integers(4, 7)
            L = r.uniform(.022, .036)
            for l in range(m_):
                a = a0 + l * 6.28 / m_ + r.normal(0, .15)
                S.stamp((xx + np.cos(a) * L * .55) % 1, (yy + np.sin(a) * L * .55) % 1, a, L, _leaf(rgb(["5c8c2c", "74a43c", "4c7c30"][r.integers(3)]), .27, .1), lift=.04)
    return S.out()


def ground_shell_beach(c):
    """Tide line: scallops, spiral shells, sea glass and bladder-wrack on ribbed sand."""
    s = c.noise(230, k=1)
    rip = np.sin(2 * np.pi * (c.v * 9 + .5 * c.fbm(3, k=2)))
    h = .25 + .03 * s + .035 * rip + .05 * c.fbm(5, k=3)
    wet = smooth(-.05, .2, c.fbm(2, oct=4, k=4))
    base = mix(_tone(c, "c4a880", "dcc49c", 6), rgb("8c7454"), wet * .7) * (1 + .13 * s)[..., None]
    S = Scene(c, h, base, .85 - .45 * wet)
    r = c.rng(5)

    def scallop(col):
        def f(p, q):
            rr, a = _polar(p + .5, q)
            rib = .5 + .5 * np.cos(a * 26)
            ed = .93 * (1 - .02 * rib) * np.cos(np.clip(a, -1.2, 1.2)) ** .35
            m = (rr < ed) & (np.abs(a) < .98)
            z = .2 * np.sqrt(_cl(1 - (rr / .97) ** 3)) * _cl(rr * 4) + .02 * rib
            ring = .5 + .5 * np.sin(rr * 40)
            return m, z, col * (.7 + .25 * rib + .12 * ring)[..., None], .4
        return f

    def spiral(col):
        def f(p, q):
            t = p + .5
            half = .24 * _cl(1 - t) ** .8 * smooth(0, .12, t) + .0
            m = (np.abs(q) < half) & (t > 0) & (t < 1)
            w = np.abs(np.sin((_cl(t) ** .7 * 6 + q * .55) * np.pi))
            return m, .22 * _dome(q / (half + 1e-5)) * (.7 + .3 * w) * (.4 + half * 2.4), col * (.5 + .35 * _dome(q / (half + 1e-5)) + .25 * w)[..., None], .3
        return f
    for _ in range(420):
        S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.006, .018), _pebble(rgb(["e8dccc", "a48c74", "6c6860", "c4a088", "f0e8dc"][r.integers(5)]), r.uniform(.5, .9), .06, rough=.5))
    for _ in range(34):
        x, y, a = r.random(), r.random(), r.random() * 6.28
        for q in range(r.integers(6, 14)):
            S.stamp(x % 1, y % 1, a, .034, _leaf(rgb("4c4420") * r.uniform(.8, 1.3), .24, .06, 0, rough=.25), shadow=.25)
            if q % 3 == 1:
                S.stamp((x + .008) % 1, y % 1, 0, .012, _pebble(rgb("7c7030"), .9, .09, rough=.2), lift=.03)
            x, y = x + np.cos(a) * .022, y + np.sin(a) * .022
            a += r.normal(0, .4)
    for _ in range(44):
        S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.035, .075), scallop(rgb(["e8b498", "f0dcc4", "c87c6c", "d8c0a8", "b88c94"][r.integers(5)])))
    for _ in range(34):
        S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.045, .08), spiral(rgb(["dcc4a0", "b48460", "ece0d0", "a89c94"][r.integers(4)])))
    return S.out()


def ground_scree(c):
    """Alpine scree: tumbled angular slabs in three sizes, dust-filled gaps."""
    h, base = _soil(c, "5c5850", "7c766a", f=20)
    S = Scene(c, h * .5, base * .7)
    r = c.rng(5)
    tx = c.fbm(24, oct=5, gain=.6, k=6)

    def slab(col, k):
        q = np.random.default_rng(k)
        A = np.sort(q.random(q.integers(5, 8)) * 6.28)
        D = q.uniform(.3, .5, len(A))
        ti, lay = q.normal(0, .16, 2), q.uniform(6, 14)

        def f(p, s):
            d = np.max([p * np.cos(a) + s * np.sin(a) - e for a, e in zip(A, D)], 0)
            m = (d < 0) & (np.hypot(p, s) < .62)
            bev = smooth(0, -.07, d)
            lam = np.floor((p * .3 + s) * lay) % 2 * .5
            return m, .16 + .1 * bev + ti[0] * p + ti[1] * s, col * (.55 + .42 * bev + .09 * lam + .6 * (ti[0] * -.7 + ti[1] * -.7))[..., None], .85
        return f
    for cnt, a, b in ((1500, .018, .035), (520, .045, .085), (120, .1, .18)):
        for _ in range(cnt):
            col = ramp(np.array([[r.random()]]), [(0, "5c6068"), (.4, "7c7c7c"), (.7, "94887a"), (1, "a8a49c")])[0, 0]
            S.stamp(*r.random(2), r.random() * 6.28, r.uniform(a, b), slab(col * r.uniform(.85, 1.15), r.integers(1 << 30)), shadow=.5)
    S.base = S.base * (1 + .35 * tx)[..., None]
    li = smooth(.2, .32, c.fbm(16, oct=6, k=7)) * (S.id > 0)
    S.base = mix(S.base, rgb("b4b47c"), li * .5)
    S.h = S.h * .85 + .03 * tx
    return S.out()


def ground_petal_path(c):
    """Packed path under blossom trees: petals drifted into soft heaps."""
    h, base = _soil(c, "5c4a38", "806a50", f=9)
    S = Scene(c, h * .8, base)
    r = c.rng(5)
    d = c.fbm(3, oct=4, k=6)
    n = c.res

    def petal(col):
        def f(p, s):
            t = np.clip(p + .5, 0, 1)
            half = .42 * _cl(np.sin(np.pi * t ** 1.35)) ** .7
            notch = (t > .9 - .0) & (np.abs(s) < (t - .84) * .55)
            m = (np.abs(p) < .5) & (np.abs(s) < half) & ~notch
            cup = (s / .42) ** 2 + (t - .5) ** 2
            return m, .05 + .06 * cup, mix(col, rgb("d87c94"), smooth(.35, .0, t) * .7) * (.86 + .16 * _cl(cup * 2) - .05 * smooth(.03, .0, np.abs(s)))[..., None], .6
        return f
    for _ in range(4200):
        x, y = r.random(2)
        if d[int(y * n), int(x * n)] + r.normal(0, .16) < -.06:
            continue
        S.stamp(x, y, r.random() * 6.28, r.uniform(.017, .027), petal(rgb(["f4d8dc", "f0c4cc", "f8e8e8", "e8b0bc"][r.integers(4)])), shadow=.28)
    for _ in range(26):
        S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.04, .06), _leaf(rgb("5c7434"), .28), shadow=.35)
    return S.out(sss=(S.id > 0) * .35)


def ground_zen_gravel(c):
    """Raked court: comb lines flowing round mossy stones set as islands."""
    r = c.rng(1)
    I = [(.27, .3, .1), (.74, .66, .13), (.66, .16, .055), (.17, .78, .06)]
    dist = np.min([np.sqrt(_wrap(c.u - x) ** 2 + _wrap(c.v - y) ** 2 * 1.3) - R for x, y, R in I], 0) + .004 * c.fbm(7, k=2)
    near = smooth(.115, .1, dist)
    ph = np.where(near > .5, dist * 60, c.v * 28 + .12 * np.sin(2 * np.pi * c.u))
    rk = .5 + .5 * np.cos(ph * 2 * np.pi)
    f = c.worley(125, k=3)
    gv = _dome(f[0] / .62)
    base = ramp(f[2], [(0, "a49c90"), (.4, "c8c0b4"), (.8, "dcd6cc"), (1, "8c8880")]) * (.5 + .32 * gv + .26 * rk)[..., None]
    h = .12 + .16 * rk + .08 * gv
    isl = smooth(.004, -.004, dist)
    moss = c.fbm(30, oct=4, k=4)
    fz = c.noise(230, k=5)
    mh = .3 + .18 * _cl(-dist / .05) + .06 * moss + .03 * fz
    base = mix(base, _tone(c, "42581c", "78903c", 10) * (.9 + .5 * moss + .25 * fz)[..., None], isl)
    h = mix(h, mh, isl)
    S = Scene(c, h, base, np.full_like(h, .9))
    for x, y, R in I:
        A = np.sort(r.random(7) * 6.28)
        D = r.uniform(.33, .48, 7)

        def rock(p, s, A=A, D=D):
            d = np.max([p * np.cos(a) + s * np.sin(a) - e for a, e in zip(A, D)], 0)
            k = smooth(0, -.3, d)
            stn = .5 + .5 * np.sin(p * 40 + 6 * s)
            return (d < 0) & (np.hypot(p, s) < .6), .15 + .35 * k, rgb("6c6e70") * (.55 + .5 * k + .08 * stn + .25 * (-p - s))[..., None], .85
        S.stamp(x, y, r.random() * 6, R * 1.25, rock, shadow=.5)
    return S.out()


def ground_brambles(c):
    """Bramble thicket: arching thorned canes, toothed leaves, black fruit clusters."""
    h, base = _soil(c, "2e2418", "4a3a28")
    S = Scene(c, h * .5, base * .8)
    r = c.rng(5)

    def leaf(col):
        def f(p, s):
            t = np.clip(p + .5, 0, 1)
            half = .33 * _cl(np.sin(np.pi * t ** .75)) ** .8 * (.88 + .12 * np.abs(_wrap(t * 11)) * 2)
            m = (np.abs(p) < .5) & (np.abs(s) < half)
            v = np.maximum(smooth(.03, .01, np.abs(s)), smooth(.1, .03, np.abs(_wrap((p - np.abs(s) * .7) * 6))))
            return m, .06 + .05 * np.abs(s) * 3 - .02 * v, col * (.8 + .5 * np.abs(s) + .2 * v)[..., None], .5
        return f

    def cane(x, y, a, N):
        cv = r.normal(0, .06)
        col = rgb(["6c3434", "7c4c34", "586030"][r.integers(3)])
        for q in range(N):
            def seg(p, s):
                m = (np.abs(p) < .62) & (np.abs(s) < .17)
                return m, .16 * _dome(s / .17) + .1, col * (.5 + .6 * _dome(s / .17))[..., None], .5
            if q % 2 == 0:
                for sd in (1, -1):
                    S.stamp((x - np.sin(a) * .008 * sd) % 1, (y + np.cos(a) * .008 * sd) % 1, a + sd * 1.2, .016,
                            lambda p, s: ((np.abs(s) < .2 * (.5 - p)) & (np.abs(p) < .5), .12 + 0 * p, np.broadcast_to(rgb("b48c6c"), (*p.shape, 3)), .5), lift=.06, shadow=.2)
            S.stamp(x % 1, y % 1, a, .024, seg, lift=.05, shadow=.4)
            x, y = x + np.cos(a) * .021, y + np.sin(a) * .021
            a += cv + r.normal(0, .05)
            if q % 5 == 3:
                b = a + r.choice([-1, 1]) * r.uniform(.8, 1.5)
                g = rgb(["4c6c2c", "5c7c34", "3c5c28", "8c5c34"][r.choice(4, p=[.35, .3, .28, .07])])
                for w, L in ((-1.0, .042), (1.0, .042), (0, .055)):
                    S.stamp((x + np.cos(b + w) * L * .6) % 1, (y + np.sin(b + w) * L * .6) % 1, b + w, L, leaf(g * r.uniform(.85, 1.15)), lift=.08, shadow=.4)
    for _ in range(46):
        cane(r.random(), r.random(), r.random() * 6.28, r.integers(12, 26))
    for _ in range(38):
        x, y, col = r.random(), r.random(), rgb(["241828", "2c1c30", "8c2430"][r.choice(3, p=[.45, .3, .25])])
        for q in range(13):
            a = q * 2.4
            S.stamp((x + np.cos(a) * .0038 * np.sqrt(q)) % 1, (y + np.sin(a) * .0038 * np.sqrt(q)) % 1, 0, .0105, _pebble(col * 1.35, 1, .07, rough=.15), lift=.06, shadow=.1)
    S.h = S.h * .85
    return S.out()


def ground_peat_bog(c):
    """Raised bog: sphagnum hummocks in reds and greens, tea-dark pools, sundew."""
    n = c.fbm(4, oct=5, gain=.55, k=1)
    pool = smooth(-.05, -.09, n)
    f = c.worley(60, k=2, u=c.u + .006 * c.fbm(20, k=3), v=c.v + .006 * c.fbm(20, k=4))
    a = np.arctan2(f[4], f[3])
    star = _cl(1 - f[0] / (.42 + .2 * np.cos(a * 7 + f[2] * 6)))
    hue = _cl(.5 + 1.2 * c.fbm(5, oct=4, k=5) + .3 * (f[2] - .5))
    moss = ramp(hue, [(0, "8c3424"), (.35, "b87840"), (.6, "94983c"), (1, "5c7c30")]) * (.45 + .75 * star ** .6)[..., None]
    h = .3 + .35 * _cl(n + .1) + .2 * star
    edge = np.exp(-_cl(n + .05) / .03)
    moss = mix(moss, rgb("3c2c1c"), edge * .5)
    ref = c.fbm(3, oct=3, k=6)
    base = mix(moss, _tone(c, "281c14", "3a2a1c", 4) * (1 + .4 * ref)[..., None], pool)
    h = mix(h, np.full_like(h, .24), pool)
    S = Scene(c, h, base, mix(np.full_like(h, .9), np.full_like(h, .04), pool))
    r = c.rng(7)
    q = c.res
    k = 0
    while k < 46:
        x, y = r.random(2)
        if n[int(y * q), int(x * q)] < 0:
            continue
        k += 1
        a0 = r.random() * 6
        for l in range(8):
            a = a0 + l * .785
            for t in (.4, .7, 1.):
                S.stamp((x + np.cos(a) * .019 * t) % 1, (y + np.sin(a) * .019 * t) % 1, a, .009 + .004 * (t == 1), _pebble(rgb("c83c34") if t == 1 else rgb("98a048"), .55 if t < 1 else .9, .05, rough=.2), lift=.03, shadow=.15)
    return S.out(sss=(1 - pool) * .3)


def ground_rimstone(c):
    """Hot-spring terraces: scalloped rims, stepped turquoise pools, flowstone falls."""
    f = c.fbm(3, oct=3, gain=.42, k=1) * 5.5 + .47 + .1 * c.fbm(22, oct=3, k=2)
    k, t = np.floor(f), f % 1
    rim = np.exp(-(np.minimum(t, 1 - t) * (t < .5) + 9 * (t >= .5)) / .07)
    pool = smooth(.1, .2, t)
    depth = smooth(.15, 1, t)
    fall = smooth(.93, 1, t)
    rib = .5 + .5 * np.sin(c.fbm(34, oct=2, k=3) * 14)
    h = .18 + .075 * (k + 4) * 1.0 + .07 * rim - .02 * pool
    spar = c.fbm(60, oct=3, k=4)
    base = _tone(c, "d8c4a4", "f0e4cc", 6) * (.94 + .12 * rib + .1 * spar)[..., None]
    water = ramp(depth, [(0, "b8e0d8"), (.4, "5cb8c0"), (1, "2c88a4")])
    ca = np.exp(-(lambda q: q[1] - q[0])(c.worley(22, k=5, u=c.u + .01 * c.fbm(9, k=6))) / .07)
    water = mix(water, rgb("e4fcf4"), ca * .25)
    base = mix(base, water, pool * .92)
    base = mix(base, rgb("c47c3c"), smooth(.05, .3, c.fbm(6, oct=5, k=7)) * (1 - pool) * .55)
    st = smooth(-.3, .5, c.noise(3, k=8)) * 0
    return dict(height=_cl(h + .02 * spar * (1 - pool)), base=_cl(base), rough=_cl(mix(.6, .05, pool)), sss=_cl(.3 + .4 * pool), ids=pool)


def ground_sulphur_vents(c):
    """Fumarole field: yellow crystal crusts round vents, bubbling grey mud, bleached clay."""
    clay = c.fbm(8, oct=6, gain=.6, k=1)
    base = _tone(c, "9c8c80", "c8b8a8", 5) * (1 + .3 * clay)[..., None]
    base = mix(base, rgb("a4583c"), smooth(.02, .3, c.fbm(3, oct=5, k=2)) * .7)
    h = .35 + .1 * clay
    f = c.worley(4, k=3, jitter=.8, u=c.u + .025 * c.fbm(9, k=4), v=c.v + .025 * c.fbm(9, k=5))
    vent = (f[2] > .45)
    d = f[0]
    ndl = c.worley(70, k=6)
    fac = _cl(.5 + ndl[3] * np.cos(ndl[2] * 6.28) + ndl[4] * np.sin(ndl[2] * 6.28))
    crust = smooth(.42, .22, d + .12 * c.fbm(16, k=7)) * vent
    mound = np.exp(-((d - .16) / .1) ** 2) * vent
    hole = smooth(.085, .06, d) * vent
    base = mix(base, ramp(fac, [(0, "b89818"), (.5, "e0c830"), (1, "f8f0a0")]), crust * .95)
    base = mix(base, rgb("d87c20"), np.exp(-((d - .1) / .03) ** 2) * vent * .7)
    base = mix(base, rgb("241c14"), hole)
    h = h + .22 * mound + .09 * crust * fac - .35 * hole
    mud = smooth(.05, .13, c.fbm(3, oct=3, k=8)) * (1 - crust)
    b = c.worley(13, k=9)
    ring = np.zeros_like(h)
    for q in range(4):
        ring = ring + np.exp(-((b[0] - .1 * q - .1 * b[2]) / .022) ** 2) * (1 - .2 * q)
    ring = ring * (b[2] > .3)
    bub = _dome(b[0] / .12) * (b[2] > .55)
    base = mix(base, rgb("7c7874") * (.92 + .2 * _cl(ring) + .2 * bub)[..., None], mud)
    h = mix(h, .28 + .06 * _cl(ring) + .16 * bub, mud)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.88 - .3 * crust * fac, .16, mud)), ids=_cl(crust + mud * .5))


def ground_reef(c):
    """Coral garden: brain corals, branching staghorn, tube sponges, anemones on sand."""
    s = c.noise(220, k=1)
    S = Scene(c, .15 + .02 * s + .04 * c.fbm(5, k=2), _tone(c, "b8a88c", "dcd0b4", 6) * (1 + .12 * s)[..., None])
    r = c.rng(3)

    def brain(col, seed):
        q = np.random.default_rng(seed).random(6) * 6.28

        def f(p, s):
            d = np.hypot(p, s) / .5
            w = np.sin(p * 26 + 2.4 * np.sin(s * 15 + q[0]) + q[1]) + np.sin(s * 24 + 2.6 * np.sin(p * 13 + q[2]) + q[3])
            g = smooth(-.3, .3, np.abs(w) - .55)
            return d < 1, .42 * _dome(d) + .05 * g, col * (.38 + .4 * _dome(d) + .32 * g)[..., None], .7
        return f

    def tube(col):
        def f(p, s):
            d = np.hypot(p, s) / .5
            return d < 1, np.where(d < .55, .12, .4 * _dome((d - .76) / .27) + .25), col * np.where(d < .55, .25 + .4 * d, .6 + .45 * _dome((d - .76) / .27))[..., None], .75
        return f

    def anem(col, tip):
        def f(p, s):
            rr, a = _polar(p, s)
            m = np.zeros_like(rr, bool)
            z, cc = np.zeros_like(rr), np.zeros((*rr.shape, 3), F)
            for R, n, o in ((.5, 22, 0), (.36, 16, .2), (.22, 10, .1)):
                k = _wrap((a + o + .25 * np.sin(rr * 11)) * n / 6.2832)
                w = np.abs(k) / n * 6.28 * rr
                mm = (w < .03) & (rr < R)
                z = np.where(mm, .22 + .2 * (1 - R) + .08 * _dome(w / .03), z)
                cc = np.where(mm[..., None], np.where((rr > R - .06)[..., None], tip, col * (.45 + rr / R * .5)[..., None]), cc)
                m |= mm
            core = rr < .1
            return m | core, np.where(core, .2, z), np.where(core[..., None], col * .5, cc), .4
        return f
    for _ in range(520):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.008, .022), _pebble(rgb(["dcccb0", "a89880", "c48c84", "8c8c80"][r.integers(4)]), r.uniform(.5, .9), .06))
    for _ in range(20):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.12, .22), brain(rgb(["b8843c", "7c8c44", "a85c5c", "5c8078"][r.integers(4)]), r.integers(1 << 30)), shadow=.5)

    def stag(x, y, a, w, dep, col):
        for q in range(r.integers(4, 8)):
            S.stamp(x % 1, y % 1, a, w * 1.9, lambda p, s: ((np.hypot(p, s) < .5), .26 * _dome(np.hypot(p, s) / .5), col * (.5 + .55 * _dome(np.hypot(p, s) / .5))[..., None], .75), lift=.1, shadow=.3)
            x, y = x + np.cos(a) * w * .9, y + np.sin(a) * w * .9
            a += r.normal(0, .16)
        if dep:
            for sd in (-1, 1):
                stag(x, y, a + sd * r.uniform(.35, .75), w * .85, dep - 1, col)
        else:
            S.stamp(x % 1, y % 1, a, w * 1.5, _pebble(rgb("f0e4e8"), 1, .2), lift=.12, shadow=0)
    for _ in range(15):
        col = rgb(["7c64b0", "c8709c", "d89040", "5c94b8"][r.integers(4)])
        x, y = r.random(2)
        for b in range(3):
            stag(x, y, r.random() * 2 + b * 2.09, .0105, 2, col)
    for _ in range(16):
        x, y, col = r.random(), r.random(), rgb(["c84c38", "d8a838", "8c4c94"][r.integers(3)])
        for q in range(r.integers(3, 7)):
            S.stamp((x + r.normal(0, .024)) % 1, (y + r.normal(0, .024)) % 1, 0, r.uniform(.028, .046), tube(col), shadow=.45)
    for _ in range(11):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.08, .12), anem(rgb(["58a088", "a87ca8", "98a858"][r.integers(3)]), rgb("f0d0e4")), shadow=.45)
    return S.out(height=_cl(S.h * .95), sss=np.full_like(c.u, .25))


def ground_battlefield(c):
    """After the battle: churned mud, spent arrows, split shields, a trampled pennon."""
    n = c.fbm(5, oct=6, gain=.6, k=1)
    h = .3 + .24 * n
    pud = smooth(-.13, -.17, n)
    base = _tone(c, "3c2e20", "644e38", 9) * (1 + .5 * n + .16 * c.noise(130, k=2))[..., None]
    base = mix(base, rgb("4c1c14"), smooth(.1, .3, c.fbm(4, oct=4, k=3)) * .4)
    base = mix(base, rgb("2c2824"), pud * .8)
    S = Scene(c, mix(h, np.full_like(h, .255), pud), base, mix(np.full_like(h, .82), np.full_like(h, .06), pud))
    r = c.rng(4)

    def shield(c1, c2):
        cut = r.normal(0, .1)

        def f(p, s):
            d = np.hypot(p, s)
            m = (d < .5) & ~((np.abs(s - cut - .08 * np.sin(p * 14)) < .022) & (p > -.15))
            pl = np.abs(_wrap(s * 6))
            q = (p > 0) ^ (s > 0)
            paint = np.where(q[..., None], c1, c2) * (.72 + .3 * smooth(.02, .12, pl) + .1 * np.sin(p * 60 + np.floor(s * 6 + .5) * 5))[..., None]
            rim, boss = np.abs(d - .465) < .035, _dome(d / .13)
            steel = rgb("8c8c8c") * (.6 + .6 * np.where(rim, _dome((d - .465) / .035), boss))[..., None]
            return m, .14 + .05 * smooth(.02, .1, pl) + .14 * boss + .05 * rim, np.where((rim | (d < .13))[..., None], steel, paint), .6
        return f

    def arrow(broken):
        def f(p, s):
            sh = (np.abs(s) < .011) & (p > (-.02 if broken else -.42)) & (p < .4)
            hd = (p >= .4) & (p < .5) & (np.abs(s) < .035 * (1 - (p - .4) / .1))
            ft = (p < -.28) & (p > -.42) & (np.abs(s) < .035) & (~np.bool_(broken))
            col = np.where(hd[..., None], rgb("a4a8ac"), np.where((ft & ~sh)[..., None], rgb("c8b8a0") * (.8 + .25 * np.sin(p * 300))[..., None], rgb("94703c")))
            return sh | hd | ft, .1 + .05 * _dome(s / .012), col, .5
        return f

    def sword(p, s):
        w = .035 * np.interp(p, [-.2, .4, .5], [1, .8, 0]).astype(F)
        bl = (p > -.2) & (p < .5) & (np.abs(s) < w)
        gd = (np.abs(p + .215) < .016) & (np.abs(s) < .11)
        gp = (p > -.4) & (p <= -.2) & (np.abs(s) < .019)
        pm = np.hypot(p + .42, s) < .034
        col = np.where(bl[..., None], rgb("a8acb0") * (.72 + .4 * (s > 0) - .25 * (np.abs(s) < .007))[..., None], np.where((gd | pm)[..., None], rgb("a88444"), rgb("4c2c1c") * (.8 + .4 * np.sin(p * 200))[..., None]))
        return bl | gd | gp | pm, .13 + .05 * _dome(s / .035), col, .35

    def flag(p, s):
        t = p + .5
        half = .2 * (1 - .75 * t) + .012 * np.sin(t * 30)
        fo = .5 + .5 * np.sin(t * 24 + s * 9)
        m = (t > 0) & (t < 1) & (np.abs(s) < half) & ~((t > .8) & (np.abs(s) < (t - .8) * .25))
        return m, .06 + .06 * fo, np.where((np.abs(s) < .035)[..., None], rgb("d8b868"), rgb("7c1c24")) * (.6 + .45 * fo)[..., None], .9
    for _ in range(170):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.01, .03), _pebble(rgb("7c705c") * r.uniform(.6, 1.2), r.uniform(.5, .9), .08))
    for k in range(3):
        S.stamp(*r.random(2), r.random() * 6, .3, flag, shadow=.35)
    for k, (x, y) in enumerate([(.2, .22), (.68, .4), (.36, .72), (.88, .84)]):
        S.stamp(x, y, r.random() * 6, .19, shield(rgb(["8c2820", "2c4870", "3c5c34", "b89040"][k]), rgb(["d0c4a8", "c8b078", "2c2824", "5c2420"][k])), shadow=.5)
    for k in range(5):
        S.stamp(*r.random(2), r.random() * 6, .27, sword, shadow=.5)
    for k in range(34):
        S.stamp(*r.random(2), r.normal(.7, .7), r.uniform(.18, .22), arrow(r.random() < .35), shadow=.45)
    cov = smooth(.1, .22, c.fbm(12, oct=5, k=5) + .1) * (S.id > 0)       # mud thrown over the props
    S.base = mix(S.base, _tone(c, "44342a", "5c4832", 20), cov * .8)
    S.rough = mix(S.rough, .85, cov)
    met = _cl((np.abs(S.base[..., 0] - S.base[..., 2]) < .035) * (S.base[..., 0] > .42) * (S.id > 0) * 1.)
    return S.out(metal=(c.blur(met, .0008) > .5).astype(F))


def ground_hoard(c):
    """Dragon's hoard: deep drift of struck coins, cut gems, a few rings."""
    S = Scene(c, np.full_like(c.u, .12), _tone(c, "5c4018", "7c5820", 8))
    r = c.rng(1)

    def coin(col, seed, tilt):
        q = np.random.default_rng(seed)
        kind, n = q.integers(4), q.integers(3, 8)

        def f(p, s):
            s2 = s / (1 - .45 * tilt)
            d, a = _polar(p, s2)
            m = d < .5 * (1 + .012 * np.sin(a * 5 + seed))
            rim = np.exp(-((d - .45) / .035) ** 2)
            bead = smooth(.0, .5, np.cos(a * 34)) * (np.abs(d - .385) < .025)
            dev = [np.abs(np.sin(a * n / 2)) * d < .05, (np.abs(p) < .05) | (np.abs(s2) < .05), np.abs(d - .2) < .04 + .03 * np.sin(a * n), np.abs(np.abs(p) + np.abs(s2) - .2) < .045][kind] & (d < .31)
            e = _cl(rim + bead * .8 + dev * .8)
            return m, .1 + .07 * e + .14 * tilt * s2, col * (.68 + .4 * e + .35 * tilt * -s2)[..., None], .24
        return f

    def gem(col, seed):
        n = 8

        def f(p, s):
            a = np.arctan2(s, p)
            d = np.hypot(p, s) * np.cos(_wrap(a * n / 6.2832) * 6.2832 / n)
            k = np.floor(a * n / 6.2832 + .5)
            fc = np.where(d < .24, .95, .55 + .45 * np.sin(k * 2.1 + seed))
            return d < .46, .16 + .2 * smooth(.46, .24, d), col * fc[..., None] + .12 * (d < .24)[..., None], .04
        return f
    for lay, cnt in ((0, 900), (1, 620), (2, 420)):
        for _ in range(cnt):
            col = rgb(["d8a83c", "e4bc54", "c89434", "c4c4c0", "b87848"][r.choice(5, p=[.36, .26, .16, .15, .07])])
            S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.045, .07), coin(col * r.uniform(.88, 1.08), int(r.integers(1 << 20)), r.random() ** 2), shadow=.5)
        S.h = .12 + (S.h - .12) * .72
    met = np.ones_like(c.u)
    S.id[:] = 0
    for _ in range(42):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.028, .055), gem(rgb(["b81c30", "1c5cb8", "1c8c4c", "8c3cb0", "b8ccd8"][r.integers(5)]), int(r.integers(9))), shadow=.45)
    met = np.where(S.id > 0, 0, met)
    return S.out(metal=met.astype(F), height=_cl(S.h * 1.3), sss=(S.id > 0) * .4)


def ground_rubble(c):
    """Collapsed masonry: broken bricks, plaster lumps and splintered lath in mortar dust."""
    h, base = _soil(c, "988872", "b8a890", f=14)
    S = Scene(c, h * .6, base)
    r = c.rng(5)
    tx = c.fbm(26, oct=5, gain=.62, k=6)

    def brick(col, L, k):
        q = np.random.default_rng(k)
        br, ang, ti = q.uniform(-.1, .5), q.normal(0, .5), q.normal(0, .15, 2)

        def f(p, s):
            e = np.minimum(np.minimum(.5 - np.abs(p), .23 - np.abs(s)), br - p - ang * s - .03 * np.sin(s * 40 + k))
            m = e > 0
            b = smooth(0, .035, e)
            mort = (np.sin(p * 6 + 3 * np.sin(s * 5 + k) + k) * np.sin(s * 8 + 2 * np.sin(p * 9) + k) > .74)
            return m, .18 + .07 * b + ti[0] * p + ti[1] * s, np.where(mort[..., None], rgb("c4b8a0"), col) * (.6 + .4 * b - .8 * (ti[0] + ti[1]) * .5)[..., None], .9
        return f

    def lath(p, s):
        m = (np.abs(s) < .035) & (p > -.5 + .05 * np.sin(s * 200)) & (p < .5 - .06 * np.abs(np.sin(s * 160)))
        return m, .2 + .02 * np.sin(s * 300), rgb("84644a") * (.8 + .25 * np.sin(s * 260 + p * 5))[..., None], .85
    for _ in range(1500):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.008, .026), _pebble(rgb(["a4604c", "c4b49c", "8c8478", "b48468"][r.integers(4)]), r.uniform(.5, .95), .1), shadow=.35)
    for k in range(150):
        col = ramp(np.array([[r.random()]]), [(0, "7c3c30"), (.5, "a45844"), (1, "bc7c60")])[0, 0]
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.12, .15), brick(col, 0, int(r.integers(1 << 20))), shadow=.5)
        if k % 6 == 0:
            S.stamp(*r.random(2), r.random() * 6, r.uniform(.2, .3), lath, shadow=.45)
    S.base = S.base * (1 + .35 * tx)[..., None]
    dust = smooth(-.05, .3, c.fbm(5, oct=5, k=7))
    S.base = mix(S.base, rgb("c0b098"), dust * .4)
    return S.out(height=_cl(S.h * .95 + .03 * tx))


def ground_stable_straw(c):
    """Stable floor: strewn golden straw over trodden dung-dark earth."""
    h, base = _soil(c, "3c2c1c", "5c442c")
    dens = c.fbm(3, oct=4, k=5)
    r = c.rng(6)
    n = c.res
    segs = []
    for k in range(3600):
        x, y = r.random(2)
        if dens[int(y * n), int(x * n)] + r.normal(0, .14) < -.12:
            continue
        a, L, z, t = r.random() * 6.28, r.uniform(.05, .14), .4 + .6 * k / 3600, r.random()
        mx, my = x + np.cos(a) * L * .55, y + np.sin(a) * L * .55
        b = a + (r.normal(0, .5) if r.random() < .3 else 0)
        segs += [(x, y, mx, my, .0023, .0023, z, t), (mx, my, mx + np.cos(b) * L * .45, my + np.sin(b) * L * .45, .0023, .0019, z, t)]
    T = np.zeros_like(h)
    s = c.strokes(segs, val=T)
    m = smooth(.1, .3, s)
    fine = c.scatter_scratches(5000, .012, .0009, k=7)
    base = mix(base, rgb("a08040"), smooth(.2, .6, fine) * .6)
    col = ramp(T, [(0, "8c6828"), (.35, "c09c48"), (.75, "dcc070"), (1, "9c8c4c")]) * (.42 + .65 * s)[..., None]
    base = mix(base, col, m)
    return dict(height=_cl(h * .6 + .04 * fine + .6 * s), base=_cl(base), rough=_cl(.92 - .3 * m), ids=m)


def ground_desert_pavement(c):
    """Desert pavement: varnished pebbles fitted tight, wind polish, bleached bones."""
    wu, wv = c.u + .006 * c.fbm(20, k=1), c.v + .006 * c.fbm(20, k=2)
    H, base = .2 + .02 * c.noise(220, k=3), _tone(c, "c08c5c", "dcac78", 9) * (1 + .12 * c.noise(220, k=3))[..., None]
    P = np.zeros_like(c.u)
    for n, k, thr, z in ((42, 4, .1, .1), (21, 5, .35, .18), (10, 6, .72, .28)):
        f = c.worley(n, k=k, u=wu, v=wv)
        a = f[2] * 11
        ang = np.arctan2(f[4], f[3])
        R = .4 + .08 * (f[2] * 7 % 1) + .04 * np.cos(ang * 3 + a) + .03 * np.cos(ang * 5 + a * 2)
        d = f[0] / R
        m = (d < 1) & (f[2] > thr)
        fl = np.minimum(_dome(d) * 1.35, 1)
        t = f[2] * 23 % 1
        col = ramp(t, [(0, "3c2c28"), (.3, "6c4434"), (.55, "94644a"), (.8, "4c4440"), (1, "b08c70")]) * (.62 + .45 * fl)[..., None]
        sh = (d >= 1) & (d < 1.12) & (f[2] > thr)
        base = np.where(m[..., None], col, base * np.where(sh, .7, 1)[..., None])
        H = np.where(m, .2 + z * fl, H)
        P = np.where(m, 1, P)
    S = Scene(c, H, base, np.where(P > 0, .36, .92))
    drift = smooth(.06, .16, c.fbm(3, oct=4, k=7))
    rip = .5 + .5 * np.sin(2 * np.pi * (c.u * 22 + c.v * 9) + 4 * c.fbm(4, k=8))
    S.base = mix(S.base, _tone(c, "c89464", "e0b484", 9) * (.88 + .16 * rip)[..., None], drift)
    S.h = mix(S.h, .36 + .04 * rip, drift)
    S.rough = mix(S.rough, .92, drift)
    r = c.rng(9)

    def bone(p, s):
        sh = (np.abs(s) < .055 + .5 * _cl(np.abs(p) - .3) ** 2) & (np.abs(p) < .42)
        kn = np.hypot(np.abs(p) - .42, np.abs(s) - .05) < .075
        k = _dome(s / .13)
        return sh | kn, .1 * k + .06, rgb("e0d4bc") * (.6 + .42 * k)[..., None], .6
    for _ in range(9):
        S.stamp(*r.random(2), r.random() * 6, r.uniform(.1, .17), bone, shadow=.4)
    return S.out()


def ground_glacier(c):
    """Glacier surface: deep blue crevasses, stretched foliation, cryoconite pits, snow bridges."""
    wu, wv = _warp(c, 3, .05, 1)
    q = c.v * 4 + 1.0 * c.fbm(3, oct=3, k=3, u=wu) + .3 * np.sin(2 * np.pi * c.u)
    fq = np.abs(_wrap(q))
    w = .07 * _cl(.4 + 2.2 * c.fbm(4, 3, oct=3, k=4))
    wall = smooth(w + .07, w - .02, fq)
    deep = smooth(w, w * .2, fq) * (w > .008)
    lay = .5 + .5 * np.sin((c.v * 40 + 7 * c.fbm(3, k=5, u=wu)) * 2 * np.pi)
    foli = c.fbm(5, 44, oct=3, k=6, v=wv)
    ice = ramp(_cl(.5 + .7 * foli), [(0, "8cb8cc"), (.5, "b8d8e4"), (1, "e4f0f4")])
    base = mix(ice, ramp(_cl(.35 + .65 * lay), [(0, "2c84b4"), (1, "5cb4d8")]), wall)
    base = mix(base, rgb("144c78"), deep)
    pit = c.worley(26, k=7)
    pm = smooth(.17, .12, pit[0]) * (pit[2] > .74) * (1 - wall)
    base = mix(base, rgb("3c3830"), pm * .9)
    snow = smooth(.03, .14, c.fbm(3, oct=6, k=8)) * (1 - deep * .6) * (1 - .9 * wall)
    base = mix(base, rgb("f4f6f8"), snow)
    spark = c.noise(240, k=9)
    h = .7 + .05 * foli - .3 * wall - .3 * deep - .12 * pm + snow * (.07 + .02 * spark)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.14 + .55 * snow + .1 * _cl(foli) + .3 * pm), sss=_cl(.6 + .3 * wall), ids=wall)


def ground_surf(c):
    """Shallow surf sliding over sand: lace foam, trapped bubbles, wet mirror edge."""
    s = c.noise(230, k=1)
    y = c.v + .06 * np.sin(2 * np.pi * c.u) + .05 * c.fbm(4, oct=4, k=2)
    t = _wrap(y - .5) + .5                                      # 0..1 repeating waves
    film = smooth(.0, .012, t) * smooth(1, .72, t)
    wu, wv = _warp(c, 7, .035, 3)
    f = c.worley(13, k=5, u=wu, v=wv)
    g = c.worley(31, k=6, u=wu, v=wv)
    dens = smooth(.85, .0, t)
    lace = smooth(.05 + .17 * dens, .02 + .05 * dens, f[1] - f[0]) + .75 * smooth(.04 + .22 * dens ** 2, .02, g[1] - g[0]) * smooth(.1, .7, dens)
    front = smooth(.05, .012, t) * smooth(-.002, .006, t)
    foam = _cl(_cl(lace) * film * (.25 + .8 * dens) + front)
    bub = _dome(c.worley(90, k=7)[0] / .5)
    rip = np.sin(2 * np.pi * (c.v * 13 + .8 * c.fbm(4, k=8)))
    sand = _tone(c, "a08860", "c8ac80", 5) * (1 + .1 * s + .06 * rip)[..., None]
    wet = smooth(.86, 1, t) + smooth(.1, 0, 1 - t) * 0
    sand = mix(sand, rgb("7c6444"), .55)
    ca = np.exp(-(g[1] - g[0]) / .06) * film
    base = mix(sand, rgb("5c9c98"), film * smooth(.9, .2, t) * .6)
    base = mix(base, rgb("d8f0e4"), ca * .22)
    base = mix(base, rgb("f4f8f6") * (.86 + .14 * bub)[..., None], foam)
    h = .25 + .02 * rip + .012 * s * (1 - film) + .05 * film + .12 * foam * (.6 + .4 * bub) + .08 * front
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.3, .04, film), .55, foam)), ids=foam)


def ground_ivy(c):
    """Ivy mat: runners rooting over leaf-mould, glossy lobed leaves with pale veins."""
    h, base = _soil(c, "2c2418", "4c3c28")
    S = Scene(c, h * .5, base * .85)
    r = c.rng(5)
    segs = []
    for _ in range(26):
        x, y, a = r.random(), r.random(), r.random() * 6.28
        for q in range(26):
            nx, ny = x + np.cos(a) * .022, y + np.sin(a) * .022
            segs.append((x, y, nx, ny, .0032, .0032, .8))
            x, y = nx, ny
            a += r.normal(0, .22)
    st = c.strokes(segs)
    S.base = mix(S.base, rgb("6c5438") * (.6 + .5 * st)[..., None], smooth(.1, .4, st))
    S.h += .1 * st

    def leaf(col, var):
        def f(p, s):
            rr, a = _polar(p + .22, s)
            lobe = np.max([L * np.exp(-((a - b) / w) ** 2) for b, L, w in ((0, .5, .5), (1.05, .36, .4), (-1.05, .36, .4), (2.1, .24, .45), (-2.1, .24, .45))], 0) + .2
            m = rr < lobe
            v = np.max([smooth(.022, .006, np.abs(np.sin(a - b)) * rr) * (np.abs(_wrap((a - b) / 6.2832)) < .2) for b in (0, 1.0, -1.0, 2.05, -2.05)], 0)
            ed = smooth(.0, .16, lobe - rr)
            cc = col * (.72 + .3 * ed)[..., None]
            if var:
                cc = mix(cc, rgb("d8d8a8"), smooth(.15, .05, lobe - rr + .05 * np.sin(a * 9)) * .8)
            return m, .07 + .06 * ed + .06 * rr, mix(cc, rgb("b4c888"), v * .6), .28
        return f
    for lay in range(2):
        for _ in range(430):
            col = rgb(["24441c", "345c24", "487430", "5c8838", "6c4430"][r.choice(5, p=[.25, .32, .25, .14, .04])]) * (.8 + .22 * lay)
            S.stamp(*r.random(2), r.random() * 6.28, r.uniform(.05, .085) * (1 - .1 * lay), leaf(col * r.uniform(.9, 1.12), r.random() < .12), shadow=.45)
        S.h = S.h * .8
    return S.out(height=_cl(S.h * 1.35), sss=(S.id > 0) * .3)


def ground_blight(c):
    """Blighted earth: sinew roots, pustules, ash soil and sick violet seepage."""
    h, base = _soil(c, "38303a", "584c54", f=10)
    r = c.rng(5)
    segs = []

    def root(x, y, a, w, dep):
        for q in range(r.integers(16, 34)):
            nx, ny = x + np.cos(a) * .014, y + np.sin(a) * .014
            segs.append((x, y, nx, ny, w, w * .97, .55 + .45 * min(1, w / .012)))
            x, y, w = nx, ny, w * .965
            a += r.normal(0, .2)
            if dep and r.random() < .1:
                root(x, y, a + r.choice([-1, 1]) * r.uniform(.4, 1), w * .7, dep - 1)
    for _ in range(15):
        root(r.random(), r.random(), r.random() * 6.28, r.uniform(.008, .015), 2)
    v = c.strokes(segs)
    m = smooth(.1, .3, v)
    wrk = c.fbm(60, oct=3, k=6)
    base = base * (1 - .5 * _cl(c.blur(v, .008) * 1.5) * (1 - m))[..., None]
    base = mix(base, ramp(_cl(v), [(0, "4c2430"), (.6, "8c4850"), (1, "c88880")]) * (.85 + .35 * wrk)[..., None], m)
    f = c.worley(15, k=7)
    R = .15 + .2 * f[2]
    pus = _dome(f[0] / R) * (f[2] > .5)
    tip = smooth(.4, .1, f[0] / R) * (f[2] > .5)
    pm = smooth(0, .3, pus)
    base = mix(base, rgb("944c60") * (.6 + .5 * pus)[..., None], pm)
    base = mix(base, rgb("d8d070"), tip * .9)
    seep = smooth(.03, .0, np.abs(c.fbm(7, oct=4, k=8))) * smooth(-.1, .15, c.fbm(3, k=9)) * (1 - pm)
    base = mix(base, rgb("b060e0"), seep * .8 * (1 - m))
    em = rgb("a040ff") * (seep * .6 * (1 - m) + c.blur(seep, .008) * .15)[..., None] + rgb("d0c840") * (tip * .15)[..., None]
    H = np.maximum(h * .8 - .08 * seep, .18 + .55 * v + .03 * wrk * m)
    H = np.where(pm > .3, np.maximum(H, .25 + .4 * pus), H)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(mix(.9, .4, _cl(m + pm)) - .6 * seep * (1 - m)), emissive=_cl(em), sss=_cl(m * .4 + pm * .6), ids=m)
