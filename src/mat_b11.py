"""Batch 11: completes Leather (35) and Magical Materials (25)."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b6 import _disc
from mat_b7 import _cell, _grain
from mat_b8 import _polar
from mat_b10 import _warp, _net, _coat


def _border(c, f1, f2, scale):
    """Approximate true distance to a cell border from Worley f1/f2."""
    e = f2 - f1
    gx, gy = (np.roll(e, -2, 1) - np.roll(e, 2, 1)) * c.res / 4, (np.roll(e, -2, 0) - np.roll(e, 2, 0)) * c.res / 4
    return e / (np.sqrt(gx * gx + gy * gy) + .1 * scale) * scale


# ---------------- leather
def leather_studded(c):
    """Brigand's jack: domed and pyramid studs set through oiled hide."""
    gr = _grain(c, 95, 1)
    x, y, i, j = _cell(c, 6, 6, stagger=True)
    r = np.sqrt(x * x + y * y)
    dome = _dome(r / .27)
    x2, y2, _, _ = _cell(c, 6, 6, .87, .37, stagger=True)
    pyr = _cl(1 - (np.abs(x2) + np.abs(y2)) / .17)
    sink = np.exp(-_cl(r - .27) / .06) * (r > .27)
    crease = (1 - np.abs(c.fbm(5, 8, oct=5, k=2))) ** 9
    m = smooth(0, .15, np.maximum(dome, pyr))
    lost = (c.rng(3).random((6, 6)).astype(F)[j, i] > .9) & (r < .3)
    m = np.where(lost, 0, m)
    hide = _tone(c, "3c2618", "684228", 6) * (.75 + .3 * gr)[..., None]
    hide = mix(hide, rgb("96683e"), crease * .6)
    hide = mix(hide, rgb("20140c"), _cl(sink * .7 + lost * .5))
    dent = c.noise(30, k=4)
    met = _tone(c, "9c968a", "c4beb0", 14, 61) * (1 + .08 * dent)[..., None]
    base = mix(hide, met, m)
    h = .3 + .05 * gr - .05 * crease - .09 * sink + np.where(lost, -.08, .5 * np.maximum(dome, pyr * .8))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.55 + .1 * gr, .3, m)), metal=(m > .5).astype(F), ids=m)


def leather_crocodile(c):
    """Belly crocodile: rectangular tiles grading from broad centre to small flanks."""
    q = c.u + .1 / (2 * np.pi) * np.sin(4 * np.pi * c.u) * 1.2
    row = c.v * 12 + .43 + .3 * c.noise(4, k=1)
    j = np.floor(row).astype(int)
    r = c.rng(2)
    X = q * 10 + .4 + .5 * (j % 2) + .3 * c.noise(8, k=3)
    i = np.floor(X).astype(int)
    fx, fy = X % 1, row % 1
    e = np.minimum(np.minimum(fx, 1 - fx) * 1.33, np.minimum(fy, 1 - fy))
    qx, qy = np.abs(2 * fx - 1) + .05 * c.noise(26, k=6), np.abs(2 * fy - 1) + .05 * c.noise(26, k=7)
    pil = np.sqrt(_cl(1 - _cl(qx) ** 3.4 - _cl(qy) ** 3.4))           # rounded, puffed tiles
    rnd = r.random((12, 10)).astype(F)[j % 12, i % 10]
    fine = _grain(c, 70, 4)
    ln = smooth(.05, .0, np.abs(c.fbm(14, 3, oct=3, k=5))) * pil
    pit = smooth(.09, .05, np.sqrt((fx - .5) ** 2 * 1.7 + (fy - .8) ** 2)) * (rnd > .4)
    base = _tone(c, "342416", "5e4024", 5) * (.55 + .5 * pil + .3 * (rnd - .5))[..., None]
    base = mix(base, rgb("a07c4c"), smooth(.75, 1, pil) * .22)
    base = base * (1 - .25 * ln - .45 * pit)[..., None]
    return dict(height=_cl(.15 + .55 * pil + .06 * rnd - .04 * ln - .1 * pit + .02 * fine * (1 - pil)), base=_cl(base), rough=_cl(.2 + .45 * (1 - pil) + .06 * ln), ids=pil)


def leather_python(c):
    """Python skin: tiny overlapping rhomb scales carrying a saddle pattern."""
    n = 34
    a, b = c.u * n + .37, c.v * n + .37
    j = np.floor(b).astype(int)
    p, q = c.u * n + c.v * n, c.u * n - c.v * n
    fp, fq = (p + .37) % 1 - .5, (q + .37) % 1 - .5
    ip, iq = np.floor(p + .37), np.floor(q + .37)
    cu, cv = (ip + iq) / 2 / n, (ip - iq) / 2 / n
    d = np.maximum(np.abs(fp), np.abs(fq))
    sc = smooth(.5, .38, d)
    lift = _cl(.5 + (fp - fq) * .5)
    keel = smooth(.1, .02, np.abs(fp + fq)) * sc
    U, V = 2 * np.pi * cu, 2 * np.pi * cv
    pat = np.sin(3 * U) * np.cos(3 * V) + .45 * np.sin(6 * U + 1.2) * np.sin(3 * V) + .25 * np.cos(9 * V)
    base = np.where((pat > .52)[..., None], rgb("5c4428"), rgb("c4b088"))
    base = np.where((np.abs(pat - .45) < .13)[..., None], rgb("2a2018"), base)
    base = np.where((pat < -.62)[..., None], rgb("8c7650"), base)
    sp = c.rng(1).random((71, 73)).astype(F)[(ip - iq).astype(int) % (2 * n) % 71, (ip + iq).astype(int) % (2 * n) % 73]
    base = base * (.88 + .24 * sp)[..., None] * (.45 + .55 * sc + .15 * lift * sc)[..., None]
    loose = smooth(.2, .35, c.fbm(5, oct=5, k=2))
    base = mix(base, rgb("d8ccb0"), loose * .35 * sc)
    return dict(height=_cl(.2 + .35 * sc * (.55 + .6 * lift) + .06 * keel), base=_cl(base), rough=_cl(.62 - .3 * sc + .15 * loose), ids=_cl(pat * .5 + .5))


def leather_elephant(c):
    """War-beast hide: deep crossing wrinkles, papillae, dust packed in folds."""
    wu, wv = _warp(c, 4, .06, 1)
    f = c.worley(9, 6, k=3, u=wu, v=wv)
    big = smooth(.0, .3, f[1] - f[0])
    g = c.worley(27, 18, k=4, u=wu, v=wv)
    mid = smooth(.0, .28, g[1] - g[0])
    p = _dome(c.worley(95, k=5, u=wu, v=wv)[0] / .6)
    h = .1 + .42 * big ** .6 + .22 * mid * (.4 + .6 * big) + .1 * p * mid
    base = _tone(c, "54504a", "827a70", 5) * (.55 + .3 * mid + .22 * p)[..., None]
    base = mix(base, rgb("b09a74"), (1 - big) * .45 + smooth(.1, .4, c.fbm(3, oct=5, k=6)) * .3 * (1 - mid))
    bristle = c.scatter_scratches(160, .03, .0008, k=7)
    base = mix(base, rgb("28221e"), smooth(.1, .4, bristle) * .8)
    return dict(height=_cl(h + .1 * bristle), base=_cl(base), rough=_cl(.86 - .12 * p), ids=big)


def leather_shearling(c):
    """Flying-coat panels: suede faces with curly fleece bursting from the seams."""
    x, y, i, j = _cell(c, 3, 2, stagger=True)
    ex, ey = .5 - np.abs(x), (.5 - np.abs(y)) * 1.5
    e = np.minimum(ex, ey) + .012 * c.fbm(20, oct=3, k=1)
    fl = smooth(.105, .085, e)
    wu, wv = _warp(c, 26, .012, 2)
    f = c.worley(48, k=4, u=wu, v=wv)
    curl = _dome(f[0] / .75) * (.65 + .35 * np.sin(np.arctan2(f[4], f[3]) * 2 + f[0] * 16 + f[2] * 6))
    nap = c.scatter_scratches(9000, .012, .0007, k=5)
    st = (np.abs(e - .125) < .006) * (np.abs(_wrap((c.u * 3 + c.v * 3) * 16)) < .3)
    tr = c.rng(6).random((2, 3)).astype(F)[j, i]
    sm = c.fbm(4, oct=5, k=7)
    sued = _tone(c, "8a5c36", "aa7848", 6) * (.72 + .3 * nap + .16 * tr + .2 * sm)[..., None]
    wool = _tone(c, "d0bf9c", "ece0c6", 9, 61) * (.4 + .65 * curl)[..., None]
    base = mix(sued, wool, fl)
    base = mix(base, rgb("50341e"), smooth(.02, .0, e - .105) * (1 - fl) * .5)
    base = mix(base, rgb("e4d0a0"), st)
    h = mix(.3 + .06 * nap + .08 * smooth(.1, .25, e), .4 + .5 * curl, fl) + .05 * st
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .93), sss=fl * .25, ids=fl)


def leather_branded(c):
    """Pale hide with hot-iron brands: scorched marks sunk in, smoke halo, blistered edge."""
    gr = _grain(c, 80, 1)
    r = c.rng(2)
    mk = np.full_like(c.u, 9.)
    for k in range(13):
        cx, cy, a, s = r.random(), r.random(), r.normal(0, .5), r.uniform(.05, .075)
        dx, dy = _wrap(c.u - cx) / s, _wrap(c.v - cy) / s
        x, y = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        rr, th = _polar(x, y)
        kind = k % 4
        ring = np.abs(rr - 1)
        if kind == 0:                                      # sun wheel
            d = np.minimum(ring, np.where(rr < 1, np.abs(np.sin(th * 3)) * rr / 3, 9))
        elif kind == 1:                                    # crowned chevron
            d = np.minimum(np.abs(y + .1 - np.abs(x)) * .7 + 9 * (np.abs(x) > .85), np.abs(y - .4 - np.abs(x)) * .7 + 9 * (np.abs(x) > .85))
        elif kind == 2:                                    # crescent and star
            d = np.maximum(rr - .95, .75 - np.sqrt((x - .4) ** 2 + y ** 2))
            d = np.where(d < 0, 0, d)
            d = np.minimum(d, np.maximum(0, np.abs(x - .55) + np.abs(y) - .28))
        else:                                              # rune stave
            d = np.minimum(np.abs(x) + 9 * (np.abs(y) > 1), np.minimum(np.abs(y + .3 - x * .8) + 9 * (np.abs(x) > .6), np.abs(y - .3 + x * .8) + 9 * (np.abs(x) > .6)))
        mk = np.minimum(mk, d * s)
    mk = mk + .0018 * c.noise(45, k=3)
    burn = smooth(.0085, .005, mk)
    lip = np.exp(-((mk - .0105) / .003) ** 2)
    halo = np.exp(-_cl(mk) / .012)
    base = _tone(c, "b48a5c", "d0a878", 5) * (.8 + .22 * gr)[..., None]
    base = mix(base, rgb("6c3c1c"), halo * .75)
    base = mix(base, rgb("2c1c14") * (.9 + .3 * c.noise(120, k=4))[..., None], burn * .95)
    return dict(height=_cl(.5 + .05 * gr - .22 * burn + .1 * lip), base=_cl(base), rough=_cl(.55 + .3 * burn), ids=burn)


def leather_quilted(c):
    """Padded arming leather, stitched in diamonds with a stud at each crossing."""
    a, b = (c.u + c.v) * 5 + .37, (c.u - c.v) * 5 + .14
    fa, fb = _wrap(a), _wrap(b)
    e = np.minimum(np.abs(fa), np.abs(fb))
    pad = smooth(0, .4, e) ** .6
    pull = np.sin(np.where(np.abs(fa) < np.abs(fb), b, a) * 2 * np.pi * 9) * np.exp(-e / .06)
    st = (np.abs(e) < .014) * (np.abs(_wrap(np.where(np.abs(fa) < np.abs(fb), b, a) * 9)) < .33)
    r = np.sqrt(fa ** 2 + fb ** 2)
    stud = _dome(r / .075)
    gr = _grain(c, 100, 1)
    cr = (1 - np.abs(c.fbm(10, oct=4, k=2))) ** 10
    base = _tone(c, "5c2020", "843630", 5) * (.5 + .5 * pad + .12 * gr + .06 * pull)[..., None]
    base = mix(base, rgb("b8705c"), cr * .35 * pad + smooth(.85, 1, pad) * .15)
    base = mix(base, rgb("d8b878"), st * (stud <= 0) * .9)
    m = smooth(.0, .25, stud)
    base = mix(base, rgb("c8a860"), m)
    return dict(height=_cl(.15 + .5 * pad + .04 * pull + .03 * gr - .03 * cr + .05 * st + .4 * stud), base=_cl(base), rough=_cl(mix(.42 + .1 * gr, .26, m)), metal=(m > .5).astype(F), ids=_cl(pad * .5 + m))


def leather_waxed_pullup(c):
    """Oil-pull hide: wax bloom broken pale along bends, scuffs, edge burnish."""
    wu, wv = _warp(c, 3, .07, 1)
    folds = np.zeros_like(c.u)
    for k, (fx, fy) in enumerate(((3, 6), (7, 11), (15, 22))):
        folds = np.maximum(folds, smooth(.09, .0, np.abs(c.fbm(fx, fy, oct=2, k=3 + k, u=wu, v=wv))) * (1, .7, .45)[k])
    folds = folds * _cl(.5 + 1.2 * c.fbm(3, k=8))
    pull = c.blur(folds, .008)
    gr = _grain(c, 75, 9)
    sc = c.scatter_scratches(260, .12, .0009, k=10) + .6 * c.scatter_scratches(1500, .02, .0007, k=11)
    drip = smooth(.3, .1, c.worley(7, k=12)[0]) * (c.worley(7, k=12)[2] > .65)
    base = _tone(c, "4a3420", "6c4a2c", 4) * (.85 + .15 * gr)[..., None]
    base = mix(base, rgb("b48050"), _cl(pull * 1.3) * .75)
    base = mix(base, rgb("d0a878"), _cl(sc) * .55)
    base = mix(base, rgb("2c1e14"), drip * .5)
    return dict(height=_cl(.5 - .2 * folds + .04 * gr - .05 * _cl(sc)), base=_cl(base), rough=_cl(.34 + .28 * pull + .2 * _cl(sc) - .12 * drip), ids=pull)


def leather_molded_leaves(c):
    """Wet-moulded vest panels: oak-leaf garlands raised by modelling tools."""
    H, V, M = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    r = c.rng(1)
    bg = _dome(c.worley(80, k=2)[0] / .55)
    for k in range(56):
        g = k % 28
        base_u = (g + .5) / 28
        cx = base_u + r.normal(0, .008)
        cy = (.25 if k < 28 else .75) + .12 * np.sin(2 * np.pi * base_u * 2)
        a = .3 + (1.1 if k % 2 else -1.1) + r.normal(0, .15) + .8 * np.cos(2 * np.pi * base_u * 2)
        L = r.uniform(.12, .16)
        dx, dy = _wrap(c.u - cx), _wrap(c.v - cy)
        p, s = (dx * np.cos(a) + dy * np.sin(a)) / L, (-dx * np.sin(a) + dy * np.cos(a)) / L
        t = np.clip(p, 0, 1)
        half = .3 * np.sin(np.pi * t ** .8) ** .7 * (.72 + .28 * np.cos(t * 2 * np.pi * 4.5 + np.pi))
        m = (p > 0) & (p < 1) & (np.abs(s) < half)
        vein = np.maximum(smooth(.02, .006, np.abs(s)), .8 * smooth(.1, .03, np.abs(_wrap((p - np.abs(s) * .7) * 4.5))) * (np.abs(s) < half * .85))
        z = .35 + .004 * (k % 25) + .4 * _cl(1 - np.abs(s) / (half + 1e-5)) ** .5 * (.8 + .2 * np.sin(p * 9))
        H = np.where(m, z, H)
        V = np.where(m, vein, V)
        M = np.where(m, 1, M)
    edge = c.blur(M, .004)
    under = (1 - M) * smooth(.05, .5, edge)
    base = _tone(c, "6a4022", "8c5a32", 5)
    base = mix(base, rgb("3a2212") * (.7 + .6 * bg)[..., None], (1 - M) * .75)
    base = mix(base, rgb("b87c48"), M * smooth(.5, .75, H) * .5)
    base = mix(base, rgb("2c180c"), _cl(V * .7 + under * .6))
    return dict(height=_cl(.15 + .06 * bg + .8 * H - .07 * V - .06 * under), base=_cl(base), rough=_cl(.42 + .25 * (1 - M)), ids=M.astype(F))


def leather_point_scales(c):
    """Scout scale armour: pointed hide scales with burnished ridges and rivets."""
    n, rows = 8, 12
    y0 = c.v * rows + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    rnd, lean = r.random((rows, n)).astype(F), r.normal(0, .09, (rows, n)).astype(F)
    H, T, E, R = (np.zeros_like(c.u) for _ in range(4))
    for dj in (0, -1, -2):
        j = bj + dj
        X = c.u * n + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % n
        dx, dy = X % 1 - .5, (y0 - j) / 1.9
        dx = dx - lean[j % rows, i] * dy
        half = np.where(dy < .55, .47, .47 * np.clip((1 - dy) / .45, 0, 1) ** .62)
        m = (np.abs(dx) < half) & (dy >= 0) & (dy < 1)
        e = half - np.abs(dx)
        z = .2 + .38 * dy + .16 * smooth(0, .3, e) + .1 * smooth(.12, .0, np.abs(dx))
        H = np.where(m, z, H)
        T = np.where(m, rnd[j % rows, i], T)
        E = np.where(m, smooth(.07, .01, np.minimum(e, 9)) * (dy > .45), E)
        R = np.where(m, _dome(np.sqrt((dx) ** 2 + ((dy - .66) * 1.27) ** 2) / .055), R)
    gr = _grain(c, 85, 2)
    wear = c.scatter_scratches(700, .04, .0006, k=3)
    base = ramp(T, [(0, "3c3424"), (.5, "54482e"), (1, "6c5838")]) * (.4 + .85 * H + .12 * gr)[..., None]
    base = mix(base, rgb("a88c5c"), _cl(E * .55 + wear * .4))
    m = smooth(.05, .3, R)
    base = mix(base, rgb("b89c60"), m)
    return dict(height=_cl(H + .02 * gr + .1 * R), base=_cl(base), rough=_cl(mix(.55 + .1 * gr, .3, m)), metal=(m > .5).astype(F), ids=T)


def leather_ring_sewn(c):
    """Ring armour: flat iron rings couched to leather with crossed thongs."""
    x, y, i, j = _cell(c, 5, 6, stagger=True)
    y = y * 5 / 6
    r, a = _polar(x, y)
    ring = _dome((r - .3) / .085)
    ham = c.noise(60, k=1)
    th = np.zeros_like(c.u)
    for q in range(4):
        b = q * np.pi / 2 + np.pi / 4
        p, s = x * np.cos(b) + y * np.sin(b), -x * np.sin(b) + y * np.cos(b)
        th = np.maximum(th, _dome(s / .045) * smooth(.19, .21, p) * smooth(.43, .41, p))
    hole = smooth(.035, .02, np.abs(r - .43)) * (np.abs(np.sin(2 * a)) > .97)
    gr = _grain(c, 85, 2)
    rust = smooth(.05, .3, c.fbm(12, oct=5, k=3))
    m = smooth(.05, .3, ring) * (th < .1)
    shadow = np.exp(-_cl(np.abs(r - .3) - .085) / .03) * (ring <= 0)
    base = _tone(c, "5c4430", "80603e", 6) * (.78 + .25 * gr - .3 * shadow)[..., None]
    iron = mix(_tone(c, "82807c", "a4a29c", 12, 61) * (1 + .1 * ham)[..., None], rgb("7c4a2c"), rust * .6)
    base = mix(base, iron, m)
    base = mix(base, rgb("a88858") * (.6 + .5 * th)[..., None], smooth(.05, .3, th))
    base = mix(base, rgb("20160e"), hole * .8)
    return dict(height=_cl(.25 + .05 * gr + .35 * ring + .3 * th - .1 * hole), base=_cl(base), rough=_cl(mix(.62, .4 + .3 * rust, m)), metal=(m * (1 - .7 * rust)).astype(F), ids=m)


def leather_salmon(c):
    """Fish leather: empty scale pockets, frilled thin edges, lattice of dermis."""
    nx, ny = 15, 22
    y0 = c.v * ny + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    rnd = r.random((ny, nx)).astype(F)
    H, T, E = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    fr = .12 * c.fbm(60, oct=3, k=2)
    for dj in (1, 0, -1):
        j = bj + dj
        X = c.u * nx + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % nx
        dx, dy = X % 1 - .5, y0 - j
        rv = rnd[j % ny, i]
        yy = dy - (.55 + .55 * (.8 - 4 * dx * dx)) - fr * (.6 + rv)
        m = (yy < 0) & (dy > -.6)
        H = np.where(m, .3 + .25 * np.exp(yy / .18) + .12 * smooth(-.3, -1.1, yy), H)
        E = np.where(m, np.exp(yy / .1), E)
        T = np.where(m, rv, T)
    fib = c.fbm(150, 40, oct=3, k=3)
    band = .5 + .5 * np.cos(2 * np.pi * (c.v * 1) + 1.2 * c.fbm(4, k=4))
    base = ramp(_cl(.75 * band + .3 * T), [(0, "c09a80"), (.5, "8c6858"), (1, "4a3c3c")]) * (.72 + .5 * fib * .3 + .2 * T)[..., None]
    base = mix(base, rgb("f0d8bc"), E * .55)
    dark = np.exp(-_cl(.38 - H) * 0) * (1 - smooth(.3, .5, H))
    base = base * (1 - .35 * dark)[..., None]
    return dict(height=_cl(H + .03 * fib), base=_cl(base), rough=_cl(.4 + .25 * E), sss=np.full_like(c.u, .15), ids=T)


def leather_clawed(c):
    """Battle-torn hide: parallel claw rakes gaping to the raw flesh side, old mends."""
    gr = _grain(c, 80, 1)
    r = c.rng(2)
    d = np.full_like(c.u, 9.)
    mend = np.zeros_like(c.u)
    for k in range(6):
        cx, cy, a = r.random(), r.random(), r.choice([.9, 2.1]) + r.normal(0, .2)
        fixed = k % 3 == 2
        for q in range(4):
            ox = (q - 1.5) * .04
            L = r.uniform(.12, .2) * (1 - .12 * abs(q - 1.5))
            dx, dy = _wrap(c.u - cx + np.sin(a) * ox), _wrap(c.v - cy - np.cos(a) * ox)
            p, s = (dx * np.cos(a) + dy * np.sin(a)) / L, -dx * np.sin(a) + dy * np.cos(a)
            s = s + .012 * p * p + .002 * c.noise(40, k=3)
            w = .0095 * np.sqrt(np.clip(1 - p * p, 0, 1)) * (.25 if fixed else 1)
            d = np.minimum(d, np.where(np.abs(p) < 1, np.abs(s) - w, 9))
            if fixed:
                mend = np.maximum(mend, _dome(_wrap(p * L * 38) / .2) * (np.abs(p) < .95) * smooth(.014, .012, np.abs(s)))
    cut = smooth(.0015, -.0015, d)
    curl = np.exp(-_cl(d) / .006) * (1 - cut)
    raw = c.fbm(160, oct=3, k=4)
    sc = c.scatter_scratches(500, .06, .0007, k=5)
    base = _tone(c, "3c342c", "5c5040", 5) * (.78 + .26 * gr)[..., None]
    base = mix(base, rgb("a88c68"), _cl(curl * .75 + sc * .35))
    base = mix(base, rgb("c0986c") * (.6 + .5 * raw)[..., None], cut * .9)
    base = mix(base, rgb("d8c8a0"), smooth(.1, .4, mend))
    return dict(height=_cl(.5 + .05 * gr + .16 * curl - .4 * cut + .2 * mend - .03 * sc), base=_cl(base), rough=_cl(.5 + .1 * gr + .3 * cut), ids=cut)


def leather_wing(c):
    """Dragon wing membrane: thin, translucent, branching vessels, finger struts, nicks."""
    r = c.rng(1)
    segs = []

    def grow(x, y, a, w, L, dep):
        n = int(L / .014) + 2
        for q in range(n):
            nx, ny = x + np.cos(a) * .014, y + np.sin(a) * .014
            segs.append((x, y, nx, ny, w * (1 - .4 * q / n), w * (1 - .4 * (q + 1) / n), 1))
            x, y = nx, ny
            a += r.normal(0, .09)
            if dep and r.random() < .2:
                grow(x, y, a + r.choice([-1, 1]) * r.uniform(.5, .9), w * .6, L * .55, dep - 1)
    for k in range(9):
        grow((k + r.random() * .6) / 9, r.random(), 1.57 + r.normal(0, .35), .0038, .45, 3)
    v = c.strokes(segs)
    vb = c.blur(v, .003)
    st = _wrap(c.u * 2 + .06 * np.sin(2 * np.pi * c.v) + .25)
    strut = _dome(st / .055)
    ten = np.sin((st * 30) * (1 + .0 * c.v) + 3 * c.fbm(4, 7, k=2)) * np.exp(-np.abs(st) / .12)
    wr = (1 - np.abs(c.fbm(24, 5, oct=4, k=3))) ** 6
    f = c.worley(5, k=4, u=c.u + .02 * c.fbm(18, k=5), v=c.v + .02 * c.fbm(18, k=6))
    tear = smooth(.02, -.01, f[0] - .16 * f[2]) * (f[2] > .72) * (np.abs(st) > .12)
    rim = np.exp(-_cl(f[0] - .16 * f[2]) / .04) * (f[2] > .72) * (1 - tear)
    pig = _n01(c, 4, 7)
    base = ramp(pig, [(0, "7c3428"), (.5, "a4583a"), (1, "c4845a")]) * (.85 + .25 * wr)[..., None]
    base = mix(base, rgb("5a1c1c"), _cl(vb * 1.3) * .75)
    base = mix(base, rgb("3c2420") * (.7 + .6 * strut)[..., None], smooth(.0, .4, strut))
    base = mix(base, rgb("4c2820"), rim * .6)
    h = .3 + .5 * strut + .12 * vb + .06 * wr + .05 * ten
    thick = _cl(strut + .3 * vb)
    return dict(height=_cl(h - .2 * tear), base=_cl(base), rough=_cl(.38 + .15 * wr), sss=_cl(.95 - thick), opacity=_cl(1 - tear), ids=strut)


def leather_banded(c):
    """Horizontal hoops of hardened leather, rolled lower edges, rivets on straps."""
    n = 6
    fy = (c.v * n + .37) % 1
    j = np.floor(c.v * n + .37).astype(int) % n
    prof = .25 + .45 * fy + .2 * _dome((fy - .92) / .09)
    shadow = smooth(.16, .0, fy)
    x = _wrap(c.u * 4 + .13)
    strap = smooth(.12, .11, np.abs(x))
    riv = _dome(np.sqrt((x * 1.0) ** 2 + ((fy - .55) * 4 / n) ** 2 * 1.0) / .05)
    tool = np.abs(fy - .3 - .05 * np.sin(2 * np.pi * c.u * 24))
    line = smooth(.02, .01, tool) + smooth(.012, .006, np.abs(fy - .2)) + smooth(.012, .006, np.abs(fy - .4))
    gr = c.fbm(12, 90, oct=3, k=1)
    crack = smooth(.05, .0, np.abs(c.fbm(40, 8, oct=3, k=2))) * smooth(.05, .3, c.fbm(5, k=3))
    tint = c.rng(4).uniform(.82, 1.15, n).astype(F)[j]
    base = _tone(c, "5a3018", "84502c", 5) * (tint * (.62 + .45 * fy))[..., None]
    base = mix(base, rgb("241208"), _cl(shadow * .7 + _cl(line) * .55 + crack * .5))
    base = mix(base, rgb("bc8450"), smooth(.4, 1, _dome((fy - .92) / .09)) * .5)
    base = mix(base, rgb("38241a"), strap * .6)
    m = smooth(.05, .3, riv)
    base = mix(base, rgb("b0a890"), m)
    h = prof + .02 * gr - .05 * _cl(line) - .05 * crack + .06 * strap + .22 * riv
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.4 + .2 * crack + .1 * shadow, .3, m)), metal=(m > .5).astype(F), ids=strap)


def leather_moldy(c):
    """Tomb leather: grain delaminating, fungal rosettes, salt bloom."""
    wu, wv = _warp(c, 12, .02, 1)
    d = c.fbm(5, oct=6, gain=.6, k=3)
    peel = smooth(.08, .1, d)
    lip = np.exp(-_cl((.09 - d) / .03)) * (1 - peel)
    fib = c.fbm(120, oct=3, k=4)
    ck = c.worley(26, k=5, u=wu, v=wv)
    crack = smooth(.1, 0, ck[1] - ck[0]) * (1 - peel)
    f = c.worley(9, k=6, u=wu, v=wv)
    R = .2 + .3 * f[2]
    col = smooth(R, R - .1, f[0]) * (f[2] > .35)
    rings = col * (.55 + .45 * np.cos(f[0] / R * 14))
    fuzz = .5 + .5 * c.noise(200, k=7)
    salt = smooth(.25, .5, c.noise(150, k=8) * .6 + c.fbm(6, k=9))
    base = _tone(c, "42382c", "64543e", 6) * (1 - .45 * crack)[..., None]
    base = mix(base, rgb("94785a") * (.7 + .6 * fib)[..., None], peel)
    base = mix(base, rgb("2a2018"), lip * .3)
    base = mix(base, np.where((f[2] > .7)[..., None], rgb("b8c4b0"), rgb("5c7458")) * (.7 + .4 * fuzz)[..., None], rings * .85)
    base = mix(base, rgb("dcd8c8"), salt * .55)
    h = .45 + .05 * lip - .14 * peel - .07 * crack + .1 * rings * fuzz + .04 * fib * peel
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .92), ids=col)


def leather_cowhide(c):
    """Hair-on hide: irregular dark patches, whorls in the short coat."""
    ang = 1.57 + 2.2 * c.fbm(2, oct=2, k=1)
    s, t = _coat(c, 19000, .02, .0011, ang, 2, .16, steps=2)
    n = c.fbm(3, oct=3, k=3, u=c.u + .015 * (t - .5), v=c.v + .02 * (t - .5))
    patch = smooth(-.01, .025, n)
    fleck = smooth(.2, .1, c.worley(30, k=4, u=c.u + .01 * t)[0]) * (c.worley(30, k=4, u=c.u + .01 * t)[2] > .65) * smooth(-.2, -.02, n) * (1 - patch)
    light = ramp(t, [(0, "c8b498"), (1, "f0e4d0")])
    dark = ramp(t, [(0, "3c1c10"), (1, "74402a")])
    base = mix(light, dark, _cl(patch + fleck)) * (.55 + .5 * s)[..., None]
    sheen = c.blur(s, .01)
    return dict(height=_cl(.25 + .5 * s + .2 * sheen), base=_cl(base), rough=_cl(.5 - .1 * s), ids=patch)


def leather_gathered(c):
    """Soft glove hide drawn up on cords: rows of deep gathers fanning from each cord."""
    n = 5
    y = c.v * n + .37
    j = np.floor(y).astype(int) % n
    fy = _wrap(y)
    ph = c.rng(1).random(n).astype(F)[j]
    near = np.exp(-np.abs(fy) / .16)
    wob = c.noise(9, 5, k=2)
    fine = np.sin(2 * np.pi * (c.u * 44 + ph) + 2.6 * wob)
    broad = np.sin(2 * np.pi * (c.u * 22 + ph) + 1.3 * wob + .6)
    g = mix(broad, fine, near)
    puff = _cl(1 - (np.abs(fy) - .5) ** 2 * 0 - near * .75)
    cord = _dome(fy / .045)
    tw = .5 + .5 * np.sin(2 * np.pi * (c.u * 90) + fy * 40)
    gr = _grain(c, 110, 3)
    h = .15 + .35 * puff + .17 * g * (.45 + .55 * near) + .02 * gr
    base = _tone(c, "8c7c68", "b8a68c", 5) * (.72 + .22 * puff + .16 * g + .05 * gr)[..., None]
    m = smooth(.05, .3, cord)
    base = mix(base, rgb("4c3a2a") * (.6 + .5 * cord + .3 * tw)[..., None], m)
    return dict(height=_cl(np.maximum(h, .5 * cord + .05 * tw)), base=_cl(base), rough=_cl(.52 - .06 * g + .1 * m), ids=m)


# ---------------- magic
def magic_holy_script(c):
    """Consecrated alabaster: gilt scripture bands lit from within, ray fans between."""
    n = 8
    y = c.v * n + .3
    j = np.floor(y).astype(int) % n
    fy = y % 1
    r = c.rng(1)
    segs = []
    for row in range(n):
        if row % 4 == 3:
            continue
        for k in range(26):
            cx, cy, w, hh = (k + .5) / 26, (row + .5 - .3) / n, .011, .032
            for _ in range(r.integers(2, 5)):
                a, b = r.integers(0, 3, 2), r.integers(0, 3, 2)
                segs.append((cx + (a[0] - 1) * w, cy + (a[1] - 1) * hh, cx + (b[0] - 1) * w, cy + (b[1] - 1) * hh, .0021, .0012, 1))
            if r.random() > .5:
                segs += _segs_circle(cx, cy - hh * .4, .006, .008, .0014, 10)
    scr = smooth(.15, .6, c.strokes(segs))
    x = _wrap(c.u * 4)
    rr, th = _polar(x, (1 - fy) * .5)
    fan = (j % 4 == 3)
    ray = _dome(_wrap(th * 18 / np.pi) / .3) * smooth(.1, .13, rr) * smooth(.47, .43, rr) + _dome(rr / .09)
    rule = smooth(.05, .03, np.minimum(fy, 1 - fy))
    gold = _cl(np.where(fan, ray, scr) + rule * .9)
    al = c.fbm(5, oct=6, k=2)
    vein = smooth(.03, 0, np.abs(al)) * .5
    glow = _cl(c.blur(gold, .006))
    base = mix(_tone(c, "d0c4b0", "ece4d4", 5), rgb("b89c80"), vein)
    base = mix(base, rgb("f0c868"), smooth(.2, .6, gold))
    em = rgb("ffd880") * (.55 * gold * _cl(.7 + .8 * c.noise(4, k=3)) + .14 * glow)[..., None]
    return dict(height=_cl(.4 + .02 * al + .2 * gold), base=_cl(base), rough=_cl(.32 - .1 * gold), metal=(gold > .5).astype(F), emissive=_cl(em), sss=_cl(.6 - .6 * gold), ids=gold)


def magic_lightning_glass(c):
    """Fulgurite glass: Lichtenberg trees frozen in smoky slab, sand crust at strikes."""
    r = c.rng(1)
    segs = []

    def bolt(x, y, a, w, L, dep):
        n = max(3, int(L / .012))
        for q in range(n):
            a2 = a + r.normal(0, .45)
            nx, ny = x + np.cos(a2) * .012, y + np.sin(a2) * .012
            segs.append((x, y, nx, ny, w, w * .95, .4 + .6 * w / .005))
            x, y, w = nx, ny, w * .985
            if dep and r.random() < .3:
                bolt(x, y, a + r.choice([-1, 1]) * r.uniform(.4, 1.1), w * .55, L * .5, dep - 1)
    for _ in range(4):
        x, y = r.random(2)
        for q in range(5):
            bolt(x, y, q * 1.2566 + r.normal(0, .2), .0045, .26, 4)
    b = c.strokes(segs)
    core = smooth(.3, .8, b)
    g1, g2 = c.blur(b, .004), c.blur(b, .016)
    depth = c.fbm(4, oct=5, k=2)
    crust = smooth(.32, .6, g2 * 2.6 + .25 * c.fbm(20, k=3))
    grit = c.noise(220, k=4)
    base = _tone(c, "28304a", "48587c", 4) * (1 + .4 * depth)[..., None]
    base = mix(base, rgb("8c98d8"), _cl(g1 * 1.5) * .7)
    base = mix(base, rgb("b8a88c") * (.85 + .25 * grit)[..., None], crust * .8 * (1 - core))
    base = mix(base, rgb("f0f4ff"), core)
    em = rgb("88a0ff") * (_cl(g1 * 1.1) * .7 + g2 * .4)[..., None] + rgb("ffffff") * (core * .5)[..., None]
    return dict(height=_cl(.4 + .15 * crust * (.8 + .3 * grit) + .12 * g1 - .05 * core), base=_cl(base), rough=_cl(.07 + .75 * crust * (1 - core)), emissive=_cl(em), sss=np.full_like(c.u, .4), ids=core)


def magic_blood_sigil(c):
    """Blood-rite flesh stone: clotted runnels climbing between thorned sigils."""
    x, y, i, j = _cell(c, 2, 2, stagger=False)
    r, a = _polar(x, y)
    r = r + .008 * c.fbm(10, k=1)
    d = np.minimum(np.abs(r - .4), np.abs(r - .24))
    for k in range(3):                                     # triangle of blades
        b = k * 2.0944 + np.pi / 2 + (i + j) % 2 * np.pi
        p = x * np.cos(b) + y * np.sin(b)
        d = np.minimum(d, np.where(r < .4, np.abs(p + .2), 9))
    thorn = _cl(1 - np.abs(_wrap(a * 18 / 6.2832)) * 2 - (r - .4) / .06) * (r > .4)
    sig = _cl(smooth(.017, .008, d) + (thorn > .15))
    drip = c.fbm(26, 2, oct=3, k=2, u=c.u + .01 * c.fbm(6, k=3))
    run = smooth(.12, .26, drip) * smooth(-.2, .2, c.fbm(4, k=4))
    clot = _dome(c.worley(24, k=5)[0] / .3) * (c.worley(24, k=5)[2] > .6)
    blood = _cl(sig + run * .9 + smooth(.1, .5, clot))
    st = c.fbm(9, oct=6, gain=.6, k=6)
    por = smooth(.25, .1, c.worley(60, k=7)[0])
    base = _tone(c, "6a5450", "8e746c", 6) * (1 + .4 * st - .3 * por)[..., None]
    base = mix(base, rgb("7c100c"), blood * .92)
    base = mix(base, rgb("e03020"), smooth(.5, 1, sig) * .6)
    pul = _cl(.6 + c.noise(3, k=8))
    em = rgb("ff1c10") * (smooth(.4, 1, sig) * pul * .75 + c.blur(sig, .012) * .12)[..., None]
    h = .45 + .16 * st - .05 * por + .08 * run + .14 * clot - .12 * sig
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.78, .12, blood)), emissive=_cl(em), sss=blood * .5, ids=sig)


def magic_alchemic_ooze(c):
    """Toxic slime: bubbles in three sizes, burst craters, stringy folds, glowing dregs."""
    wu, wv = _warp(c, 4, .06, 1)
    flow = c.fbm(5, 5, oct=4, k=3, u=wu, v=wv)
    fold = np.abs(np.sin(flow * 9 + 2 * np.pi * c.v * 2)) ** .5
    B, rim, burst = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for n, k, z in ((6, 4, 1.), (14, 5, .5), (33, 6, .22)):
        f = c.worley(n, k=k)
        R = .16 + .24 * f[2]
        on = (f[2] > .35)
        b = _dome(f[0] / R) * on * z
        op = on * (f[2] % .1 > .07)
        rg = np.exp(-((f[0] / R - .95) / .09) ** 2) * on * z
        up = b > B
        B = np.where(up, np.where(op, .1 * b, b), B)
        burst = np.where(up, op * smooth(1, .9, f[0] / R), burst)
        rim = np.maximum(rim, rg)
    base = ramp(_cl(.5 + 1.1 * flow), [(0, "2c4c14"), (.5, "5c8c1c"), (1, "a4c83c")]) * (.7 + .3 * fold)[..., None]
    base = mix(base, rgb("d0e870"), _cl(rim * .6 + smooth(.8, 1, B) * .3))
    base = mix(base, rgb("1c3010"), burst * .6)
    dreg = smooth(.1, .35, c.fbm(7, oct=4, k=8)) * (1 - fold)
    em = rgb("90ff20") * (.35 * dreg + .22 * rim + .12 * B)[..., None]
    return dict(height=_cl(.2 + .12 * fold + .55 * B + .12 * rim - .12 * burst), base=_cl(base), rough=_cl(.08 + .1 * fold), emissive=_cl(em), sss=np.full_like(c.u, .8), ids=B)


def magic_opal(c):
    """Precious opal: harlequin flashes inside milky silica, ironstone matrix veins."""
    wu, wv = _warp(c, 5, .04, 1)
    f1, f2, cid, dx, dy = c.worley(15, k=3, u=wu, v=wv)
    g1, g2, gid, _, _ = c.worley(31, k=4, u=wu, v=wv)
    sheen = _cl(.5 + .6 * np.sin(9 * cid + dx * 5 * np.cos(cid * 6.28) + dy * 5 * np.sin(cid * 6.28)))
    hue = _cl(.5 + .5 * np.sin(cid * 11 + 2.2 * c.fbm(3, k=5) + gid))
    fire = ramp(hue, [(0, "2c50d8"), (.25, "18b0b0"), (.45, "38c860"), (.65, "e8d040"), (.82, "f07028"), (1, "d83068")])
    milk = _tone(c, "a8c0cc", "dce4e8", 4)
    amt = sheen * smooth(.02, .2, f2 - f1) * smooth(.0, .12, g2 - g1) * _cl(.75 + .9 * c.fbm(3, k=6))
    base = mix(milk, fire, amt * .8)
    vn = c.fbm(4, oct=5, k=7)
    vein = smooth(.035, .015, np.abs(vn))
    rock = c.fbm(40, oct=4, k=8)
    base = mix(base, _tone(c, "5c3c28", "885c3c", 20, 61) * (1 + .5 * rock)[..., None], vein)
    em = fire * (amt * .1 * (1 - vein))[..., None]
    return dict(height=_cl(.5 + .06 * c.fbm(3, k=9) + vein * (.06 + .14 * rock)), base=_cl(base), rough=_cl(mix(.06, .82, vein)), emissive=_cl(em), sss=(1 - vein) * .7, ids=cid)


def magic_phoenix(c):
    """Phoenix plumage: long lapped feathers with ember rachis and smouldering tips."""
    n, rows = 9, 8
    y0 = c.v * rows + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    lean, rnd = r.normal(0, .15, (rows, n)).astype(F), r.random((rows, n)).astype(F)
    H, G = np.zeros_like(c.u), np.zeros_like(c.u)
    base = _col(c, "4c1408")
    em = np.zeros_like(base)
    for dj in (0, -1, -2):
        j = bj + dj
        X = c.u * n + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % n
        rv = rnd[j % rows, i]
        dy = (y0 - j) / (2.3 + .4 * rv)
        dx = X % 1 - .5 - lean[j % rows, i] * dy
        half = .47 * np.clip((1 - dy), 0, 1) ** .4 * (.65 + .35 * smooth(0, .3, dy))
        barb = np.sin((dy * 1.0 - np.abs(dx) * .55) * 130)
        split = smooth(.8, .95, np.sin((dy - np.abs(dx) * .55) * 21 + rv * 9)) * smooth(.12, .4, np.abs(dx)) * .1
        m = (np.abs(dx) < half - split) & (dy > 0) & (dy < 1)
        rach = smooth(.045, .015, np.abs(dx))
        t = _cl(dy + .1 * barb)
        col = ramp(t, [(0, "701808"), (.45, "b83010"), (.75, "e87818"), (1, "ffd860")]) * (.82 + .16 * barb)[..., None]
        col = mix(col, rgb("ffe8a0"), rach * .8)
        gl = _cl(rach * .6 + smooth(.62, 1, dy + .06 * barb) * .7)
        z = .2 + .4 * dy + .15 * _dome(dx / .5) + .02 * barb + .06 * rach
        H = np.where(m, z, H)
        base = np.where(m[..., None], col, base * np.where((dy > 0) & (dy < 1.06) & (np.abs(dx) < .5), .75, 1)[..., None])
        em = np.where(m[..., None], ramp(t, [(0, "802000"), (.6, "ff5008"), (1, "ffb030")]) * gl[..., None], em * 1.0)
        G = np.where(m, gl, G)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(.45 - .1 * G), emissive=_cl(em), ids=G)


def magic_void_eyes(c):
    """Aberrant hide: lidded eyes of many sizes opening in slick ribbed tissue."""
    wu, wv = _warp(c, 5, .05, 1)
    r = c.rng(2)
    rib = np.abs(np.sin(c.fbm(4, oct=3, k=3, u=wu, v=wv) * 22)) ** .7
    H = .25 + .2 * rib + .04 * c.fbm(30, k=4)
    base = _tone(c, "3c2c4c", "604868", 6) * (.65 + .5 * rib)[..., None]
    rough, em, E = .32 + .1 * rib, np.zeros_like(base), np.zeros_like(c.u)
    P = []
    for _ in range(900):
        x, y, s = r.random(), r.random(), r.choice([.075, .045, .026], p=[.2, .4, .4])
        if all(np.hypot(_wrap(x - q[0]), _wrap(y - q[1])) > 1.25 * (s + q[2]) for q in P):
            P.append((x, y, s))
    for k, (cx, cy, s) in enumerate(P):
        a = r.normal(0, .6)
        dx, dy = _wrap(c.u - cx) / s, _wrap(c.v - cy) / s
        if k % 7 == 6:
            opn = .06
        else:
            opn = r.uniform(.35, .75)
        x, y = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        rr = np.sqrt(x * x + y * y)
        near = rr < 1.7
        lid = np.abs(y) - opn * np.clip(1 - x * x, 0, 1) ** .8
        eye = (lid < 0) & (np.abs(x) < 1)
        fold = np.exp(-((lid - .12) / .1) ** 2) * (rr < 1.35) + .5 * np.exp(-((lid - .42) / .08) ** 2) * (rr < 1.4)
        swell = np.exp(-(rr / .95) ** 4)
        ix, iy = x - r.uniform(-.25, .25), y
        ir, ith = _polar(ix, iy)
        iris = ir < .46
        slit = (np.abs(ix) / .11 + np.abs(iy) / .42) < 1
        fibr = .6 + .4 * np.sin(ith * 34 + 5 * np.sin(ir * 20))
        ball = mix(_col(c, "d8c8a8"), rgb("a04848"), smooth(.55, 1, np.abs(x)) * .6)
        icol = ramp(_cl(ir / .46), [(0, "ffe070"), (.6, "d08018"), (1, "4c1c30")]) * fibr[..., None]
        ball = np.where(iris[..., None], icol, ball)
        ball = np.where(slit[..., None], rgb("181018"), ball)
        ball = ball * (.6 + .4 * smooth(0, -.25, lid))[..., None]
        H = np.where(near, H + swell * .18 + fold * .2, H)
        H = np.where(eye, .42 + .25 * _dome(rr), H)
        base = np.where((near & ~eye)[..., None], mix(base, rgb("8c5478"), fold * .6), base)
        base = np.where(eye[..., None], ball, base)
        rough = np.where(eye, .05, rough)
        em = np.where((eye & iris & ~slit)[..., None], icol * .3, em)
        E = np.where(eye, 1, E)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(rough), emissive=_cl(em), sss=np.full_like(c.u, .4), ids=E.astype(F))


def magic_clockwork(c):
    """Arcane mechanism: meshing brass and steel gears over a lit cavity."""
    r = c.rng(1)
    H = .08 + .03 * c.fbm(20, k=2)
    base = _tone(c, "30343c", "484e58", 8) * 1.0
    met, G = np.zeros_like(c.u), np.zeros_like(c.u)
    base = mix(base, rgb("38a0b8"), smooth(.1, .4, c.fbm(3, k=3)) * .5)
    em = rgb("30d0ff") * (smooth(.05, .4, c.fbm(3, k=3)) * .35)[..., None]
    gears = [(.2, .22, .17, 20), (.52, .3, .13, 16), (.8, .16, .155, 18), (.33, .56, .14, 16), (.68, .58, .19, 24), (.1, .74, .15, 18), (.42, .86, .16, 20), (.88, .86, .13, 16),
             (.04, .44, .085, 12), (.5, .1, .07, 10), (.92, .42, .08, 12), (.24, .98, .07, 10), (.64, .84, .075, 12), (.33, .37, .06, 10), (.96, .64, .06, 10)]
    for k, (cx, cy, R, n) in enumerate(gears):
        dx, dy = _wrap(c.u - cx), _wrap(c.v - cy)
        d, a = _polar(dx, dy)
        a = a + r.random() * 6
        lvl = .22 + .035 * k
        tooth = smooth(-.25, .25, np.cos(a * n))
        rim = R * (.88 + .12 * tooth)
        ns = 4 + k % 3
        inner, hub = R * .68, R * .27
        spoke = np.abs(np.sin(a * ns / 2)) * d * 2 / ns < R * .075
        m = (d < rim) & ((d > inner) | (d < hub) | spoke)
        ax = d < R * .11
        bev = smooth(0, .008, rim - d) * np.where(d > inner, smooth(0, .006, d - inner), 1)
        groove = np.exp(-((d - R * .78) / .004) ** 2)
        lathe = .5 + .5 * np.sin(d * 900)
        col = rgb(["c89c4c", "9ca0a8", "b87850"][k % 3]) * (.72 + .24 * bev + .05 * lathe - .25 * groove)[..., None]
        col = np.where(ax[..., None], rgb("c02838"), col)
        sh = (d < rim + .012) & ~m
        base = np.where(m[..., None], col, np.where(sh[..., None], base * .7, base))
        em = np.where(m[..., None], 0, em)
        H = np.where(m, lvl + .1 * bev - .04 * groove + .1 * ax, H)
        met = np.where(m, np.where(ax, 0, 1), met)
        G = np.where(m, (k + 1) / 16, G)
    dirt = smooth(.05, .35, c.fbm(14, oct=5, k=4)) * (G > 0)
    base = mix(base, rgb("4c3c28"), dirt * .35)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(.26 + .3 * dirt), metal=met.astype(F), emissive=_cl(em), ids=G.astype(F))


def magic_spirit_water(c):
    """Moonwell: caustic web over sunken pebbles, expanding rings of rune light."""
    wu, wv = _warp(c, 6, .05, 1)
    f1, f2, _, _, _ = c.worley(7, k=3, u=wu, v=wv)
    g1, g2, _, _, _ = c.worley(11, k=4, u=wv, v=wu)
    ca = np.exp(-(f2 - f1) / .07) * .7 + np.exp(-(g2 - g1) / .06) * .45
    p1, p2, pid, _, _ = c.worley(12, k=5)
    peb = smooth(.04, .3, p2 - p1)
    ring, rn = np.zeros_like(c.u), np.zeros_like(c.u)
    r = c.rng(6)
    for k in range(6):
        cx, cy, R = r.random(), r.random(), r.uniform(.07, .16)
        d, a = _polar(_wrap(c.u - cx), _wrap(c.v - cy))
        for q, s in enumerate((1, .72, .44)):
            ring = np.maximum(ring, np.exp(-((d - R * s) / .0035) ** 2) * (1 - .25 * q))
        tick = (np.abs(d - R * .86) < R * .085) * (np.abs(_wrap(a * 14 / 6.2832)) < .1 + .28 * (np.floor(a * 14 / 6.2832 + .5) % 3 == 0) * (np.abs(d - R * .86) < R * .03))
        rn = np.maximum(rn, tick * .9)
    glow = _cl(ring + rn)
    base = ramp(pid, [(0, "24505c"), (.5, "3c7078"), (1, "5c8c88")]) * (.55 + .5 * peb)[..., None]
    base = mix(base, rgb("a8f0f0"), _cl(ca) * .55)
    base = mix(base, rgb("e0ffff"), glow * .85)
    em = rgb("60e8ff") * (_cl(ca) * .16 + glow * .7 + c.blur(glow, .008) * .3)[..., None]
    rip = np.sin(ring * 3) * .1 + .12 * c.fbm(9, oct=3, k=7)
    return dict(height=_cl(.45 + rip + .05 * _cl(ca)), base=_cl(base), rough=np.full_like(c.u, .05), emissive=_cl(em), sss=np.full_like(c.u, .6), ids=glow)


def magic_glow_gills(c):
    """Lantern-cap undersides: radiating gills, short lamellae, spore light in the clefts."""
    f1, f2, cid, dx, dy = c.worley(4, k=1, jitter=.7)
    r, a = _polar(dx, dy)
    a = a + .12 * np.sin(r * 14 + cid * 9)
    e = _border(c, f1, f2, 8)
    gill = np.abs(_wrap(a * 44 / 6.2832))
    sub = np.abs(_wrap(a * 44 / 6.2832 + .5))
    blade = _dome(gill / .3)
    b2 = _dome(sub / .2) * smooth(.24, .34, r)
    g = np.maximum(blade, b2 * .8) * smooth(.1, .16, r)
    stem = _dome(r / .13)
    lip = _dome((e - .05) / .07) * (e < .12)
    inside = smooth(.05, .12, e)
    cleft = (1 - g) * inside * smooth(.13, .2, r)
    sp = smooth(.2, .08, c.worley(90, k=3)[0]) * (c.noise(10, k=4) > .05)
    base = ramp(_cl(g * .8 + .2 * cid), [(0, "2c5868"), (.5, "78a0a8"), (1, "d8dcc8")])
    base = mix(base, rgb("b07c90") * (.7 + .3 * c.fbm(40, k=5))[..., None], (1 - inside))
    base = mix(base, rgb("e0d4b8"), smooth(.1, .4, stem))
    base = mix(base, rgb("d0fff0"), sp * .5)
    em = rgb("30f0c0") * (cleft * .5 * _cl(1.2 - r * 1.4) + sp * .4)[..., None]
    h = .15 + .4 * g * inside + .75 * stem + .5 * lip
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.6 - .2 * stem), emissive=_cl(em), sss=np.full_like(c.u, .7), ids=inside)


def magic_fate_web(c):
    """Threads of fate: orb webs of glowing silk with dew knots over dark velvet."""
    r = c.rng(1)
    segs, dots = [], []
    for k, (cx, cy) in enumerate([(.24, .27), (.74, .2), (.48, .7), (.98, .74)]):
        n = r.integers(13, 18)
        A = np.sort(np.linspace(0, 6.2832, n, endpoint=False) + r.normal(0, .07, n))
        R = r.uniform(.24, .32, n)
        for a, q in zip(A, R):
            segs.append((cx, cy, cx + np.cos(a) * q, cy + np.sin(a) * q, .0014, .001, 1))
        for t in np.linspace(.12, .95, 13):
            for u in range(n):
                v = (u + 1) % n
                x0, y0 = cx + np.cos(A[u]) * R[u] * t, cy + np.sin(A[u]) * R[u] * t
                x1, y1 = cx + np.cos(A[v]) * R[v] * t, cy + np.sin(A[v]) * R[v] * t
                mx, my = (x0 + x1) / 2 * .97 + cx * .03, (y0 + y1) / 2 * .97 + cy * .03
                if r.random() > .06:
                    segs += [(x0, y0, mx, my, .0009, .0009, .75), (mx, my, x1, y1, .0009, .0009, .75)]
                if r.random() > .72:
                    dots.append((x0, y0, x0 + .0001, y0, r.uniform(.003, .006), .003, 1))
    th = smooth(.08, .5, c.strokes(segs))
    dew = c.strokes(dots)
    dm = smooth(.1, .3, dew)
    velvet = c.noise(260, k=2)
    fold = c.fbm(3, oct=4, k=3)
    base = _tone(c, "3a1c3c", "5c305c", 4) * (.8 + .5 * fold + .2 * velvet)[..., None]
    base = mix(base, rgb("f0e0f8"), th)
    base = mix(base, rgb("ffd8f0"), dm)
    glow = c.blur(_cl(th + dew), .006)
    em = rgb("e890ff") * (th * .5 + dm * .5 + glow * .5)[..., None]
    return dict(height=_cl(.3 + .06 * fold + .03 * velvet + .2 * th + .45 * dew), base=_cl(base), rough=_cl(mix(mix(.92, .4, th), .05, dm)), emissive=_cl(em), sss=_cl(dm * .5), ids=th)


def magic_ley_maze(c):
    """Golem core stone: right-angled ley channels, node wells, carved chamfers."""
    n = 20
    r = c.rng(1)
    segs, nodes = [], []
    used = np.zeros((n, n), bool)
    for _ in range(140):
        x, y = r.integers(0, n, 2)
        if used[y, x]:
            continue
        path = [(x, y)]
        used[y, x] = True
        d = r.integers(4)
        for _ in range(r.integers(4, 13)):
            for t in ([d, d, (d + 1) % 4, (d + 3) % 4] if r.random() < .65 else [(d + 1) % 4, (d + 3) % 4, d]):
                X, Y = x + (1, 0, -1, 0)[t], y + (0, 1, 0, -1)[t]
                if not used[Y % n, X % n]:
                    break
            else:
                break
            used[Y % n, X % n] = True
            path.append((X, Y))
            x, y, d = X, Y, t
        if len(path) < 3:
            continue
        P = [((a + .5) / n, (b + .5) / n) for a, b in path]
        segs += [(*p, *q, .0085, .0085, 1) for p, q in zip(P[:-1], P[1:])]
        nodes += [P[0], P[-1]]
    ch = c.strokes(segs)
    nd = c.strokes([(x, y, x + .0001, y, .0165, .0165, 1) for x, y in nodes])
    core = c.strokes([(*s[:4], .0032, .0032, 1) for s in segs])
    nc = c.strokes([(x, y, x + .0001, y, .0075, .0075, 1) for x, y in nodes])
    cut = np.maximum(smooth(.05, .5, ch), smooth(.05, .5, nd))
    lit = np.maximum(smooth(.1, .7, core), smooth(.1, .7, nc))
    st = c.fbm(12, oct=6, gain=.62, k=2)
    chip = smooth(.2, .35, c.fbm(20, k=3)) * smooth(.0, .5, c.blur(cut, .006)) * (1 - cut)
    pulse = _cl(.65 + 1.1 * c.fbm(3, oct=2, k=4))
    base = _tone(c, "605c58", "88827a", 7) * (1 + .35 * st)[..., None]
    base = mix(base, rgb("a8a094"), chip * .6)
    base = mix(base, rgb("3c3a3a"), cut * .7)
    base = mix(base, rgb("ffc060"), lit)
    em = rgb("ff9828") * (lit * pulse + c.blur(lit, .008) * .35 * pulse)[..., None]
    return dict(height=_cl(.65 + .14 * st - .35 * cut - .08 * chip + .06 * lit), base=_cl(base), rough=_cl(.8 - .3 * lit), emissive=_cl(em), ids=cut)


def magic_shadow_flame(c):
    """Cold black fire: licking tongues lapped in depth, rimmed with violet light."""
    n, rows = 6, 7
    y0 = c.v * rows + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    rnd, ph = r.random((rows, n)).astype(F), r.random(rows).astype(F)
    H, T = np.zeros_like(c.u), np.zeros_like(c.u)
    base, em = _col(c, "1c1428"), np.zeros((*c.u.shape, 3), F)
    turb = c.fbm(9, 7, oct=4, k=2)
    for dj in (0, 1, 2, 3):                                # nearer sheets rise from lower rows
        j = bj + dj
        t = (j + 1 - y0) / 3.6
        jr = j % rows
        sway = .16 * np.sin(2 * np.pi * (t * 1.5 + ph[jr])) * smooth(.1, .8, t)
        X = c.u * n + ph[jr] + sway + .22 * turb * smooth(0, .6, t)
        i = np.floor(X).astype(int) % n
        fx = X % 1 - .5
        tip = .55 + .42 * rnd[jr, i]
        edge = tip * _cl(1 - np.abs(fx) * 2) ** .62 * (1 - .22 * np.exp(-((np.abs(fx) - .24) / .07) ** 2)) + .16
        d = edge - t
        m = d > 0
        rim, body = np.exp(-_cl(d) / .014), np.exp(-_cl(d) / .11)
        inner = np.exp(-((d - .13 - .03 * turb) / .012) ** 2) * .5
        col = mix(_col(c, "221430"), rgb("5c30a0"), body * .85)
        col = mix(col, rgb("dcb0ff"), _cl(rim + inner) * .8)
        base = np.where(m[..., None], col, base)
        em = np.where(m[..., None], rgb("9848ff") * (rim * .8 + inner * .5 + body * .2)[..., None], em)
        H = np.where(m, .28 + .12 * (j - y0) + .22 * (1 - body), H)
        T = np.where(m, body, T)
    return dict(height=_cl(H), base=_cl(base), rough=np.full_like(c.u, .55), emissive=_cl(em), ids=T)
