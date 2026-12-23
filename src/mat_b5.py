"""Batch 05. New constructions only."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave, _skin_base
from mat_b4 import _col, _wrap, _dome, _n01, _cl


def _tone(c, a, b, f=6, k=90):
    return ramp(_n01(c, f, k), [(0, a), (1, b)])


def _segs_circle(x, y, rx, ry, w, n=20, v=1, a0=0, a1=6.2832):
    a = np.linspace(a0, a1, n + 1)
    return [(x + np.cos(p) * rx, y + np.sin(p) * ry, x + np.cos(q) * rx, y + np.sin(q) * ry, w, w, v) for p, q in zip(a[:-1], a[1:])]


# ---------------- skin / hair
def skin_orc_hide(c):
    h, base, rough = _skin_base(c, 30, .16, "6f7a4c", "7d5a40", .1)
    f1, _, cid, _, _ = c.worley(17, k=30, u=c.u + .02 * c.fbm(9, k=31))
    wart = _dome(f1 / (.22 + .3 * cid)) * (cid > .55) * smooth(-.2, .2, c.fbm(3, k=32))
    fold = smooth(.05, .0, np.abs(c.fbm(3, 7, oct=4, k=33)))
    fold = c.blur(fold, .004)
    h = h + .35 * wart - .3 * fold
    base = mix(base, rgb("93975f"), wart * .7)
    base = mix(base, rgb("3c4228"), fold * .7 + smooth(.05, .45, c.fbm(5, k=34)) * .45)
    return dict(height=h, base=base, rough=_cl(rough + .1 * wart - .1 * fold), sss=np.full_like(c.u, .3), ids=wart)


def skin_shaved_scalp(c):
    h, base, rough = _skin_base(c, 58, .1, "a8765c", "96584a", .05)
    patch = smooth(-.3, .1, c.fbm(2, oct=5, k=30))
    hair = c.scatter_scratches(12000, .008, .0009, angle=1.2, spread=.5, k=31, strength=(.5, 1)) * patch
    nick = c.strokes([(.2, .3, .29, .34, .002, .001, 1), (.66, .7, .7, .62, .0025, .001, 1), (.5, .12, .57, .11, .0018, .001, 1)])
    h = h + .12 * hair - .1 * nick
    base = mix(base, rgb("7a6258"), patch * .35)
    base = mix(base, rgb("2a1b14"), smooth(.1, .5, hair) * .85)
    base = mix(base, rgb("8a3a30"), smooth(.05, .4, nick))
    return dict(height=h, base=base, rough=_cl(rough + .1 * patch), sss=.45 - .15 * patch, ids=patch)


def hair_fleece(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((2300, 2)):
        rad, a0 = r.uniform(.007, .018), r.uniform(0, 6.28)
        segs += _segs_circle(x, y, rad, rad * .8, .0022, 9, r.uniform(.3, 1), a0, a0 + r.uniform(3.5, 5.8))
    curl = c.strokes(segs)
    clump = c.worley(8, k=2, u=c.u + .03 * c.fbm(7, k=3))[0]
    mound = _cl(1 - clump ** 2 * .9)
    h = _cl(.45 * mound + .55 * curl)
    base = _tone(c, "a89878", "ded2b4", 5) * (.45 + .25 * mound + .42 * curl)[..., None]
    base = mix(base, rgb("7a6440"), smooth(.05, .4, c.fbm(4, oct=6, k=4)) * .5)
    return dict(height=h, base=_cl(base), rough=np.full_like(c.u, .85), ids=mound)


# ---------------- fabric
def fabric_quilted_satin(c):
    a, b = (c.u + c.v) * 6, (c.u - c.v) * 6
    da, db = np.abs(a % 1 - .5), np.abs(b % 1 - .5)
    puff = (_cl(1 - (2 * da) ** 2) * _cl(1 - (2 * db) ** 2)) ** .35
    seam = smooth(.45, .49, np.maximum(da, db))
    along = np.where(da > db, b, a)
    st = seam * (np.abs((along * 9) % 1 - .5) < .3)
    sheen = c.fbm(3, 90, oct=3, k=1)
    wr = (1 - np.abs(c.fbm(14, k=2))) ** 5 * (1 - puff)
    h = .15 + .65 * puff + .1 * wr + .05 * st
    base = _tone(c, "4c1024", "6e1c34") * (.6 + .4 * puff + .12 * sheen)[..., None]
    base = mix(base, rgb("d6b46a"), st)
    return dict(height=h, base=_cl(base), rough=_cl(.34 + .1 * sheen + .3 * seam), ids=st * 1.0)


def fabric_sashiko(c):
    w, _, tone = _weave(c, 150, 150, lambda i, j: (i + j) % 2 == 0, slub=.4, k=3)
    segs = []
    n = 6
    for i in range(n):
        for j in range(n):
            x, y = (i + .5 * (j % 2)) / n, j / n
            for rr in (1.0, .66, .33):
                pts = np.linspace(np.pi, 2 * np.pi, int(16 * rr) + 3)
                for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
                    if k % 2 == 0:
                        segs.append((x + np.cos(p) * rr / n * .5, y + np.sin(p) * rr / n, x + np.cos(q) * rr / n * .5, y + np.sin(q) * rr / n, .003, .003, 1))
    s = c.strokes(segs)
    t = smooth(.05, .3, s)
    base = _tone(c, "14223e", "24385e") * (.7 + .35 * w)[..., None]
    base = mix(base, rgb("e6e2d4"), t)
    return dict(height=.35 * w + .4 * s, base=_cl(base), rough=np.full_like(c.u, .9), ids=t)


def fabric_war_banner(c):
    w, _, _ = _weave(c, 130, 130, lambda i, j: (i // 2 + j) % 2 == 0, slub=.35, k=4)
    wu = c.u + .012 * c.fbm(9, k=1)
    wv = c.v + .012 * c.fbm(9, k=2)
    chev = smooth(.005, -.005, np.abs((wv * 2 + np.abs((wu * 2) % 1 - .5) * 1.1) % 1 - .5) - .16)
    fold = c.fbm(4, 2, oct=4, k=3)
    tear = c.strokes([(x, y, x + dx, y + .22, .016, .002, 1) for x, y, dx in ((.18, .1, .05), (.58, .55, -.07), (.84, .25, .03), (.38, .72, .04))])
    rip = smooth(.12, .3, tear + .15 * c.fbm(40, k=5))
    frayz = smooth(.0, .12, c.blur(rip.astype(F), .02)) * (1 - rip)
    threads = c.scatter_scratches(9000, .02, .0006, angle=0, spread=.3, k=6) * rip
    hole = smooth(.33, .37, c.fbm(7, oct=5, k=7))
    op = _cl((1 - rip) * (1 - hole) + threads * 1.5)
    base = mix(_col(c, "7a1616"), rgb("cdb98a"), chev) * (.7 + .3 * w + .3 * fold)[..., None]
    base = mix(base, rgb("3a2c22"), smooth(.0, .4, c.fbm(5, oct=6, k=8)) * .6)
    base = mix(base, base * 1.3, frayz * .6)
    base = np.where((op > .2)[..., None], base, rgb("5a2018"))
    return dict(height=_cl(.4 + .25 * fold + .15 * w - .2 * rip + .2 * threads), base=_cl(base), rough=np.full_like(c.u, .9), opacity=op, ids=chev)


def fabric_fish_net(c):
    n = 9
    wu = c.u + .02 * c.fbm(3, k=1)
    wv = c.v + .02 * c.fbm(3, k=2)
    a, b = (wu + wv) * n, (wu - wv) * n
    da, db = np.abs(_wrap(a)), np.abs(_wrap(b))
    cord = np.maximum(_dome(da / .09), _dome(db / .09))
    knot = _dome(np.sqrt(da ** 2 + db ** 2) / .19)
    ply = .5 + .5 * np.sin(2 * np.pi * np.where(da < db, b, a) * 7)
    h = _cl(.55 * cord * (.85 + .15 * ply) + .45 * knot)
    op = smooth(.02, .2, h)
    base = _tone(c, "5a4a30", "94805a", 8) * (.45 + .5 * h + .12 * ply)[..., None]
    base = mix(base, rgb("3c5448"), smooth(.0, .4, c.fbm(4, oct=6, k=3)) * .6)
    base = np.where((op > .1)[..., None], base, rgb("4a3e2a"))
    return dict(height=h, base=_cl(base), rough=np.full_like(c.u, .88), opacity=op, ids=knot)


def fabric_knotted_carpet(c):
    nk = 128
    gx, gy = np.floor(c.u * nk).astype(int), np.floor(c.v * nk).astype(int)
    cu, cv = (gx + .5) / nk, (gy + .5) / nk
    x, y = np.abs(_wrap(cu * 2 - .5)), np.abs(_wrap(cv * 2 - .5))
    d, m = x + y, np.maximum(x, y)
    idx = np.zeros(c.u.shape, int)
    idx[d < .46] = 1
    idx[d < .36] = 2
    idx[(d < .24) & (((gx + gy) // 4) % 2 == 0)] = 3
    idx[m < .08] = 1
    idx[(m > .41) & ((((gx + 2) // 4) + ((gy + 2) // 4)) % 2 == 0)] = 2
    idx[(d > .46) & (np.abs((x - y) % .12 - .06) < .012) & (m < .41)] = 3
    pal = np.stack([rgb(k) for k in ("5c1a18", "c8a86a", "1e3550", "7a6a3a")])
    abr = c.rng(1).random(nk).astype(F)[gy % nk]
    fx, fy = (c.u * nk) % 1 - .5, (c.v * nk) % 1 - .5
    tuft = _dome(np.sqrt(fx ** 2 + (fy * .8) ** 2) / .66)
    fib = c.noise(330, k=2)
    wear = smooth(.0, .45, c.fbm(2, oct=6, k=3))
    base = pal[idx] * (.55 + .5 * tuft + .14 * (abr - .5) + .2 * fib)[..., None]
    base = mix(base, rgb("9a8660"), wear * .45)
    return dict(height=.2 + .6 * tuft * (1 - .5 * wear) + .05 * fib, base=_cl(base), rough=np.full_like(c.u, .95), ids=idx / 3)


def fabric_smocked(c):
    nx, ny = 8, 10
    y = c.v * ny
    j = np.floor(y + .5).astype(int)
    x = c.u * nx + .5 * (j % 2)
    dx, dy = _wrap(x) / nx, (y - j) / ny
    dot = np.exp(-((dx / .014) ** 2 + (dy / .012) ** 2))
    ang = np.arctan2(dy * 1.6, dx)
    r = np.sqrt(dx ** 2 + (dy * 1.6) ** 2)
    pleats = np.cos(ang * 8) * np.exp(-(r / .06) ** 2)
    a, b = c.u * nx + c.v * ny, c.u * nx - c.v * ny
    ridge = _dome(_wrap(a) / .5) * .5 + _dome(_wrap(b) / .5) * .5
    w, _, _ = _weave(c, 190, 190, lambda i, k: (i + k) % 2 == 0, slub=.2, k=5)
    h = .25 + .4 * ridge + .16 * pleats - .2 * dot + .05 * w
    base = _tone(c, "7c8a62", "9aa87c") * (.55 + .55 * h + .12 * w)[..., None]
    st = smooth(.4, .7, dot)
    base = mix(base, rgb("e8dcc0"), st)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .82), ids=st)


# ---------------- leather
def leather_shagreen(c):
    wu = c.u + .012 * c.fbm(9, k=1)
    f1, f2, cid, _, _ = c.worley(48, k=2, jitter=.8, u=wu)
    g1, g2, gid, _, _ = c.worley(96, k=3, jitter=.8, u=wu)
    big = _dome(f1 / (.45 + .2 * cid))
    spine = np.exp(-(_wrap(c.u - .5) / .12) ** 2)
    bead = mix(_dome(g1 / .62), big, smooth(.15, .7, spine))
    ground = smooth(.2, .8, bead)
    top = smooth(.82, 1, bead)
    h = .15 + bead * (.4 + .4 * spine)
    base = mix(_col(c, "14241f"), _tone(c, "5a7a68", "8aa890"), ground)
    base = mix(base, rgb("d8ddc8"), top * (.25 + .6 * spine))
    return dict(height=_cl(h), base=base, rough=_cl(.5 - .34 * ground), ids=top)


def leather_basket_stamp(c):
    n = 10
    x, y = c.u * n + .37, c.v * n + .37
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x % 1 - .5, y % 1 - .5
    vert = (i + j) % 2 == 0
    across = np.where(vert, fx, fy)
    along = np.where(vert, fy, fx)
    bars = _dome((np.abs(across) % .333 - .1667) / .17)
    dish = _cl(1 - (np.abs(along) * 2) ** 4)
    imprint = .25 + .75 * bars * dish
    edge = smooth(.44, .5, np.maximum(np.abs(fx), np.abs(fy)))
    g1, g2, _, _, _ = c.worley(110, k=1)
    grain = smooth(0, .3, g2 - g1)
    h = .2 + .5 * imprint - .18 * edge + .05 * grain
    dye = (1 - imprint) * .7 + edge
    base = _tone(c, "8a5424", "b07c40", 5) * (.85 + .15 * grain)[..., None]
    base = mix(base, rgb("2e1606"), _cl(dye) * .85)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.55 - .25 * imprint + .1 * edge), ids=vert * 1.0)


def leather_pteruges(c):
    n = 6
    x = c.u * n
    i = np.floor(x).astype(int) % n
    fx = x % 1 - .5
    off = c.rng(1).random(n).astype(F)[i]
    y = (c.v * 2 - .12 * off) % 1
    end = .8 + .16 * np.sqrt(np.clip(1 - (fx / .42) ** 2, 0, 1))
    strap = smooth(.43, .41, np.abs(fx)) * smooth(.008, -.008, y - end)
    back = smooth(.43, .41, np.abs(_wrap(x)))
    stitch = strap * np.exp(-((np.abs(fx) - .34) / .018) ** 2) * (((c.v * 80) % 1) < .6)
    d = np.sqrt((fx / n) ** 2 + ((y - .78) / 2) ** 2)
    stud = _dome(d / .022) * strap
    g1, g2, _, _, _ = c.worley(80, k=2)
    grain = smooth(0, .3, g2 - g1)
    shade = .65 + .35 * smooth(.0, .25, y)
    h = .08 + .15 * back + strap * (.3 + .2 * y + .05 * grain) + .25 * stud - .05 * stitch
    base = mix(_col(c, "120a06"), rgb("3a2012") * (.7 + .3 * y)[..., None], back)
    leather = ramp(off[...] * .6 + .4 * _n01(c, 9, 3), [(0, "54230f"), (1, "8c4a22")]) * (shade * (.85 + .15 * grain))[..., None]
    base = mix(base, leather, strap)
    base = mix(base, rgb("c8a878"), stitch * .8)
    m = smooth(.05, .3, stud)
    base = mix(base, rgb("c29a54") * (.6 + .5 * stud)[..., None], m)
    return dict(height=_cl(h), base=_cl(base), rough=mix(.6 - .1 * grain, .35, m), metal=m.astype(F), ids=_cl(strap * .5 + m))


# ---------------- metal
def metal_odoshi_lamellar(c):
    rows, n = 6, 16
    y = c.v * rows + .2
    fy = y % 1
    x = c.u * n + .5 * (np.floor(y) % 2)
    fx = x % 1 - .5
    plate = _cl(_dome(fx / .56)) * smooth(.0, .06, fy)
    lace = np.zeros_like(c.u)
    for o in (-.2, .2):
        lace = np.maximum(lace, smooth(.12, .09, np.abs(fx - o)) * smooth(.34, .38, fy))
    weave = .5 + .5 * np.sin(2 * np.pi * (fy * 26 + fx * 3))
    cross = c.strokes([((i + .3 - .5 * (j % 2)) / n, (j + .42 - .2) / rows, (i + .7 - .5 * (j % 2)) / n, (j + .54 - .2) / rows, .004, .004, 1) for i in range(n) for j in range(rows)])
    h = .1 + .4 * plate + .1 * (1 - fy) + lace * (.22 + .05 * weave) + .15 * cross
    scr = c.scatter_scratches(500, .03, .0004, k=1)
    chip = smooth(.3, .36, c.fbm(14, oct=5, k=2)) * (1 - lace)
    base = _col(c, "2c272e")
    base = mix(base, rgb("6a1410"), smooth(.05, .4, c.fbm(3, k=3)) * .4)
    base = mix(base, rgb("8e8a86"), chip)
    base = mix(base, base + .12, scr * .6)
    silk = rgb("a8321e") * (.65 + .45 * weave)[..., None]
    base = mix(base, silk, lace)
    base = mix(base, rgb("d8c49a"), smooth(.05, .3, cross))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.2 + .3 * scr, .85, lace)), metal=chip.astype(F), ids=lace)


def metal_visor_breaths(c):
    nx, ny = 10, 10
    y = c.v * ny
    j = np.floor(y).astype(int)
    x = c.u * nx + .5 * (j % 2)
    dx, dy = (x % 1 - .5) / nx, (y % 1 - .5) / ny
    d = np.sqrt(dx ** 2 + dy ** 2)
    band = smooth(.085, .075, np.abs(_wrap(c.v - .5)))
    hole = smooth(.024, .021, d) * (1 - band)
    rim = _dome((d - .028) / .008) * (1 - band)
    riv = _dome(np.sqrt((_wrap(c.u * 12) / 12) ** 2 + (np.abs(_wrap(c.v - .5)) - .05) ** 2) / .015)
    brush = c.fbm(2, 260, oct=3, k=1)
    h = .5 + .15 * rim + .2 * band + .2 * riv + .008 * brush - .4 * hole
    soot = smooth(.0, .5, c.blur(hole.astype(F), .012)) * (1 - hole)
    base = _tone(c, "8c9096", "b4b6b8", 4) * (1 + .07 * brush)[..., None]
    base = mix(base, rgb("4a443c"), soot * .8)
    base = mix(base, rgb("d8d8d4"), smooth(.4, 1, riv) + rim * .4)
    op = 1 - hole
    base = np.where((op > .5)[..., None], base, rgb("6a6660"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.3 + .35 * soot + .08 * brush), metal=op.astype(F), opacity=op, ids=band)


def metal_coin_hoard(c):
    r = c.rng(1)
    h = np.zeros_like(c.u)
    base = _col(c, "6a501e")
    metal = np.zeros_like(c.u)
    N = 330
    for i, (x, y) in enumerate(r.random((N, 2))):
        rad = r.uniform(.045, .062)
        ang, sq = r.uniform(0, 3.14), r.uniform(.72, 1)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        a = dx * np.cos(ang) + dy * np.sin(ang)
        b = (-dx * np.sin(ang) + dy * np.cos(ang)) / sq
        d = np.sqrt(a * a + b * b) / rad
        m = d < 1
        if not m.any():
            continue
        rim = np.exp(-((d - .84) / .07) ** 2)
        emb = ((d < .55) & (np.cos(np.arctan2(b, a) * (3 + i % 5)) * .2 + .3 > d)) * 1.0
        z = .2 + .75 * i / N + .07 * rim + .05 * emb + .15 * a
        gold = rgb(["e0b552", "d4a043", "caa860", "b98a3c"][r.integers(4)])
        col = gold * (.85 + .15 * rim + .12 * emb - .25 * smooth(.9, 1, d))[..., None]
        shadow = smooth(1.25, 1.0, d) * ~m
        base = base * (1 - .25 * shadow)[..., None]
        base = np.where(m[..., None], col, base)
        h = np.where(m, z, h)
        metal = np.where(m, 1.0, metal)
    tar = smooth(.0, .45, c.fbm(6, oct=6, k=2))
    base = mix(base, base * .75, tar)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.28 + .2 * tar + .5 * (1 - metal)), metal=metal.astype(F), ids=metal.astype(F))


def metal_portcullis(c):
    n = 4
    dx, dy = _wrap(c.u * n - .5) / n, _wrap(c.v * n - .5) / n
    bx, by = _dome(dx / .033), _dome(dy / .03)
    boss = _cl(1 - (np.abs(dx) + np.abs(dy)) / .075)
    h = np.maximum(np.maximum(bx * .75, by * .6), boss * 1.3)
    ham, _, _, _, _ = c.worley(34, k=1)
    h = h - .05 * _cl(1 - ham) * (h > 0)
    op = smooth(.02, .15, h)
    rust = smooth(-.05, .3, c.fbm(7, oct=6, k=2))
    drip = smooth(.0, .4, c.fbm(22, 3, oct=4, k=3))
    base = mix(_tone(c, "726e68", "9a958c"), rgb("6e3416"), _cl(rust * .8 + drip * rust))
    base = mix(base, rgb("b8b2a6"), smooth(.7, 1, boss))
    base = base * (.55 + .45 * _cl(h))[..., None] + .06
    base = np.where((op > .1)[..., None], base, rgb("5a4a3e"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.5 + .35 * rust), metal=((1 - .7 * rust) * (op > .1)).astype(F), opacity=op, ids=boss)


# ---------------- weapons
def weapon_wootz(c):
    wu = c.u + .05 * c.fbm(4, 7, oct=4, k=1)
    wv = c.v + .05 * c.fbm(4, 7, oct=4, k=2)
    ladder = .035 * np.cos(2 * np.pi * c.u * 7) ** 6
    flow = c.fbm(3, 14, oct=4, k=3, u=wu, v=wv + ladder)
    water = smooth(.55, .9, np.abs(np.sin(flow * 34)))
    spark = smooth(.3, .1, c.worley(150, k=4)[0]) * water
    d = np.abs(c.v - .5)
    edge = smooth(.4, .46, d)
    h = .75 - .5 * smooth(.3, .5, d) + .012 * water
    base = mix(_col(c, "6c6a70"), rgb("b8b6b4"), _cl(water * .8 + spark))
    base = mix(base, rgb("d8d9da"), edge)
    return dict(height=h, base=base, rough=_cl(.3 - .1 * water - .12 * edge), metal=np.ones_like(c.u), ids=water)


def weapon_braided_whip(c):
    a, b = c.u * 24 + c.v * 8, c.u * 24 - c.v * 8
    over = (np.floor(a).astype(int) + np.floor(b * 1).astype(int)) % 2 == 0
    fa, fb = _wrap(a - .5), _wrap(b - .5)
    za = _dome(fa / .52) * np.where(over, 1, .6)
    zb = _dome(fb / .52) * np.where(~over, 1, .6)
    z = np.maximum(za, zb)
    collar = smooth(.062, .058, np.abs(c.v - .5))
    wire = _dome(_wrap(c.v * 60) / .5) * collar
    h = .15 + .55 * z * (1 - collar) + collar * (.7 + .15 * wire)
    g = c.noise(220, k=1)
    base = _tone(c, "1c130e", "4a3222", 6) * (.45 + .65 * z + .1 * g)[..., None]
    base = mix(base, rgb("8a6038"), smooth(.82, 1, z) * smooth(-.1, .4, c.fbm(4, k=2)))
    base = mix(base, rgb("b9b2a2") * (.55 + .5 * wire)[..., None], collar)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.55 - .2 * z, .3, collar)), metal=collar.astype(F), ids=collar)


def weapon_bone_inlay_stock(c):
    grain = (c.v * 28 + 3.5 * c.fbm(2, 6, oct=4, k=1)) % 1
    late = smooth(.5, .9, grain) * smooth(1, .93, grain)
    segs = []
    for y in (.2, .8):
        segs += [(i / 80, y, (i + 1) / 80, y, .006, .006, 1) for i in range(80)]
    lines = c.strokes(segs)
    inlay = smooth(.1, .4, lines)
    for k in range(6):
        x = (k + .5) / 6
        dx, dy = _wrap(c.u - x), c.v - .5
        diamond = smooth(.003, -.003, np.abs(dx) / .055 * .1 + np.abs(dy) / .17 * .1 - .1)
        inlay = np.maximum(inlay, diamond)
        for s in (-1, 1):
            inlay = np.maximum(inlay, smooth(.019, .016, np.sqrt(_wrap(c.u - x - 1 / 12) ** 2 + (dy - s * .2) ** 2)))
    eye = np.zeros_like(c.u)
    for k in range(6):
        r = np.sqrt(_wrap(c.u - (k + .5) / 6) ** 2 + (c.v - .5) ** 2)
        eye = np.maximum(eye, smooth(.004, .001, np.abs(r - .022)) + smooth(.008, .006, r))
    eye = _cl(eye)
    crack = smooth(.012, .0, np.abs(c.fbm(14, 40, oct=4, k=2))) * inlay
    wood = _tone(c, "2c160a", "5e3216", 4) * (1 - .4 * late)[..., None]
    bone = _tone(c, "c4b492", "eadfc2", 12, 91)
    base = mix(wood, bone, inlay)
    base = mix(base, rgb("2a1c10"), _cl(eye * inlay + crack * .7))
    h = .55 + .04 * inlay - .04 * late * (1 - inlay) - .08 * eye - .03 * crack
    return dict(height=h, base=_cl(base), rough=_cl(.36 - .12 * inlay + .15 * late), ids=inlay)


def weapon_vine_staff(c):
    x = c.u * 3 + c.v * 2 + .12 * c.fbm(4, k=1)
    d = np.abs(_wrap(x))
    vine = _dome(d / .19)
    x2 = c.u * 5 - c.v * 3 + .3 * c.fbm(5, k=2)
    thin = _dome(_wrap(x2) / .07) * (1 - smooth(.0, .3, vine))
    bark = (1 - np.abs(c.fbm(30, 6, oct=4, k=3, u=c.u + c.v))) ** 4
    grain = c.fbm(40, 4, oct=4, k=4, u=c.u + .02 * c.fbm(6, k=5))
    h = .25 + .06 * grain + vine * (.45 + .12 * bark) + .2 * thin
    base = _tone(c, "5a3c24", "8c6440", 4) * (1 + .5 * grain)[..., None]
    v = _tone(c, "2c2a16", "54502a", 8, 92) * (.6 + .5 * vine - .3 * bark)[..., None]
    base = mix(base, v, smooth(.05, .25, vine))
    base = mix(base, rgb("3c3a1c"), smooth(.05, .3, thin))
    base = base * (1 - .5 * smooth(.19, .24, d) * smooth(.32, .24, d))[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.5 + .3 * smooth(.05, .25, vine)), ids=smooth(.05, .25, vine))


# ---------------- wood
def wood_wattle(c):
    nx, ny = 8, 20
    y = c.v * ny + .35 * c.fbm(5, k=1)
    j = np.floor(y).astype(int)
    fy = y % 1 - .5
    phase = np.cos(np.pi * (c.u * nx + j % ny))
    rod = _dome(fy / .5) * (.55 + .3 * phase)
    sx = _wrap(c.u * nx - .5) / nx
    stake = _dome(sx / .028) * .62
    wood = np.maximum(rod, stake)
    isrod = rod >= stake
    bark = c.fbm(8, 90, oct=4, k=2)
    daub = smooth(.02, .05, c.fbm(2, oct=6, gain=.6, k=3) - .02)
    straw = c.scatter_scratches(900, .035, .0009, k=4)
    mud_h = .8 + .06 * c.fbm(9, oct=5, k=5) + .05 * straw
    h = mix(wood * .9 + .03 * bark, mud_h, daub)
    stick = ramp(_cl(.4 + bark), [(0, "3a2414"), (1, "80603a")]) * (.35 + .75 * wood)[..., None]
    stick = np.where(isrod[..., None], stick, stick * .85)
    mud = _tone(c, "8a6e4c", "b49a74", 5)
    mud = mix(mud, rgb("d8c080"), smooth(.1, .6, straw))
    crack = smooth(.016, .0, np.abs(c.fbm(7, oct=5, k=6))) * daub
    mud = mix(mud, rgb("4a3824"), crack)
    base = mix(stick, mud, daub)
    return dict(height=_cl(h - .08 * crack), base=_cl(base), rough=np.full_like(c.u, .88), ids=daub)


def wood_shingles(c):
    rows = 7
    y = c.v * rows + .3
    j = np.floor(y).astype(int) % rows
    fy = y % 1
    r = c.rng(1)
    edges = np.sort((np.arange(9) + r.uniform(-.25, .25, (rows, 9))) / 9, axis=1)
    idx = np.zeros(c.u.shape, int)
    dist = np.ones_like(c.u)
    for row in range(rows):
        m = j == row
        idx[m] = np.searchsorted(edges[row], c.u[m]) % 9
        dist[m] = np.min(np.abs(_wrap(c.u[m][:, None] - edges[row])), axis=1)
    rnd = r.random((rows, 9)).astype(F)[j, idx]
    gap = smooth(.002, .006, dist)
    grain = c.fbm(90, 5, oct=4, k=2)
    butt = fy + .05 * (rnd - .5)
    h = .1 + gap * (.25 + .45 * butt + .05 * grain)
    base = ramp(_cl(.25 + .5 * rnd + grain), [(0, "4c443a"), (1, "9a8c76")])
    base = mix(base, rgb("7a4e2c"), smooth(.0, .4, c.fbm(3, oct=5, k=3)) * .65)
    base = base * ((.45 + .55 * smooth(.0, .22, fy)) * (.3 + .7 * gap))[..., None]
    moss = smooth(.05, .3, c.fbm(5, oct=7, gain=.65, k=4)) * smooth(.5, .0, fy)
    base = mix(base, rgb("4e6428") * (.7 + .8 * c.noise(130, k=5))[..., None], moss)
    return dict(height=_cl(h + .08 * moss), base=_cl(base), rough=_cl(.82 + .12 * moss), ids=rnd)


def wood_burl(c):
    wu = c.u + .07 * c.fbm(3, oct=5, k=1)
    wv = c.v + .07 * c.fbm(3, oct=5, k=2)
    flame = c.fbm(5, oct=6, k=3, u=wu, v=wv)
    rings = smooth(.5, 1, np.abs(np.sin(flame * 26)))
    f1, _, cid, _, _ = c.worley(20, k=4, u=wu, v=wv)
    zone = smooth(-.15, .2, c.fbm(3, oct=4, k=5))
    eye = smooth(.3, .12, f1) * (cid > .35) * zone
    halo = np.exp(-((f1 - .38) / .09) ** 2) * (cid > .35) * zone
    base = ramp(_cl(.5 + 1.2 * flame), [(0, "3a1606"), (.5, "8a4614"), (1, "d89840")])
    base = mix(base, rgb("2a1004"), rings * .45 + halo * .5)
    base = mix(base, rgb("160802"), eye)
    return dict(height=.6 - .03 * eye - .012 * rings, base=base, rough=_cl(.14 + .06 * rings + .2 * eye), ids=eye)


# ---------------- stone
def stone_fossil_limestone(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((11, 2)):
        a, rad, sg = r.uniform(0, 6.28), .006, r.choice([-1, 1])
        px, py = x, y
        while rad < r.uniform(.05, .085):
            a += .33 * sg
            rad *= 1.052
            nx, ny = x + np.cos(a) * rad, y + np.sin(a) * rad
            segs.append((px, py, nx, ny, rad * .09, rad * .09, 1))
            segs.append((x + np.cos(a) * rad * .72, y + np.sin(a) * rad * .72, nx, ny, rad * .045, rad * .06, .8))
            px, py = nx, ny
    for x, y in r.random((30, 2)):
        a = r.uniform(0, 6.28)
        for t in np.linspace(-.9, .9, 7):
            segs.append((x, y, x + np.cos(a + t) * .032, y + np.sin(a + t) * .032, .0015, .0035, .7))
    fos = c.strokes(segs)
    pit = smooth(.25, .08, c.worley(55, k=2)[0]) * (c.noise(8, k=3) > 0)
    rough_s = c.fbm(7, oct=7, gain=.6, k=4)
    h = .5 + .18 * rough_s + .22 * fos - .1 * pit
    base = _tone(c, "a89c82", "d2c8ac", 4)
    base = base * (1 + .18 * rough_s - .3 * pit)[..., None]
    base = mix(base, rgb("6e5a3e"), smooth(.05, .4, fos))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.85 - .25 * fos), ids=smooth(.05, .3, fos))


def stone_knot_relief(c):
    n = 4
    h = np.zeros_like(c.u)
    band = np.zeros_like(c.u)
    for gi, (ox, oy) in enumerate(((0, 0), (.5, .5))):
        dx, dy = _wrap(c.u * n - ox) / n, _wrap(c.v * n - oy) / n
        r = np.sqrt(dx ** 2 + dy ** 2)
        for rad in (.135,):
            d = np.abs(r - rad)
            prof = _dome(d / .028) * (1 - .4 * np.exp(-(d / .006) ** 2))
            ang = np.arctan2(dy, dx)
            z = .55 + .2 * np.cos(ang * 4 + gi * np.pi)
            m = (prof > 0) & (z > h)
            h = np.where(m, z * (.5 + .5 * prof), h)
            band = np.maximum(band, smooth(.0, .3, prof))
    wear = c.fbm(9, oct=6, k=1)
    pit = smooth(.3, .1, c.worley(48, k=2)[0]) * (c.noise(10, k=3) > .1)
    h = .15 + .7 * h + .08 * wear - .08 * pit
    base = _tone(c, "6e6c64", "9a968a", 3) * (.55 + .6 * _cl(h) + .15 * c.noise(200, k=4))[..., None]
    base = mix(base, rgb("4c5a30"), smooth(.0, .4, c.fbm(4, oct=6, k=5)) * (1 - band) * .8)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .86), ids=band)


def stone_flowstone(c):
    x = c.u * 11 + 1.6 * c.fbm(3, 2, oct=4, k=1)
    col = 1 - np.abs(np.sin(np.pi * x))
    x2 = c.u * 29 + 1.8 * c.fbm(5, 3, oct=4, k=2)
    fine = 1 - np.abs(np.sin(np.pi * x2))
    drip = .5 + .5 * c.noise(13, 4, k=3)
    terr = (c.v * 9 + 1.4 * c.fbm(5, oct=4, k=4)) % 1
    lip = smooth(.6, .95, terr) * smooth(1, .96, terr)
    h = .15 + .4 * (1 - col) ** .6 * drip + .15 * (1 - fine) + .2 * lip
    wet = smooth(-.1, .3, c.fbm(3, oct=5, k=5))
    base = ramp(_cl(h + .5 * c.fbm(12, 2, oct=4, k=6)), [(0, "3a2414"), (.45, "a0784a"), (.8, "d8bc8c"), (1, "f0e4c8")])
    base = base * (1 - .2 * wet)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.7 - .55 * wet), sss=_cl(.3 * h), ids=wet)


def stone_dry_stack(c):
    rows = 9
    wv = c.v * rows + .5 + .45 * c.fbm(3, oct=4, k=1)
    j = np.floor(wv).astype(int) % rows
    fy = wv % 1
    r = c.rng(2)
    cnt = 6
    edges = np.sort((np.arange(cnt) + r.uniform(-.35, .35, (rows, cnt))) / cnt, axis=1)
    idx = np.zeros(c.u.shape, int)
    dist = np.ones_like(c.u)
    uu = (c.u + .02 * c.fbm(8, k=3)) % 1
    for row in range(rows):
        m = j == row
        idx[m] = np.searchsorted(edges[row], uu[m]) % cnt
        dist[m] = np.min(np.abs(_wrap(uu[m][:, None] - edges[row])), axis=1)
    rnd = r.random((rows, cnt)).astype(F)[j, idx]
    ey = np.minimum(fy, 1 - fy) / rows
    e = np.minimum(dist, ey) + .006 * c.fbm(24, oct=4, k=4)
    stone = smooth(.003, .009, e)
    round_ = smooth(.003, .04, e)
    rough_s = c.fbm(14, oct=6, gain=.6, k=5)
    h = .05 + stone * (.3 + .3 * round_ + .2 * rnd + .14 * rough_s)
    base = ramp(rnd, [(0, "4a4640"), (.4, "7a7266"), (.7, "8c7658"), (1, "9c968a")]) * (.85 + .5 * rough_s)[..., None]
    base = mix(rgb("0e0c0a") + 0 * base, base, stone)
    li = smooth(.05, .25, c.fbm(9, oct=7, gain=.65, k=6)) * stone
    base = mix(base, rgb("a4aa86"), li * .7)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .92), ids=stone)


# ---------------- ground
def ground_tracks_mud(c):
    """Churned road mud stamped with horseshoes."""
    h = .55 + .12 * c.fbm(4, oct=6, k=1) + .06 * c.fbm(24, oct=4, k=2)
    r = c.rng(3)
    shoe = np.zeros_like(c.u)
    push = np.zeros_like(c.u)
    nails = np.zeros_like(c.u)
    for x, y in ((.18, .12), (.42, .34), (.13, .62), (.4, .83), (.66, .05), (.88, .3), (.63, .56), (.86, .79)):
        a = r.normal(0, .25)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        px, py = dx * np.cos(a) - dy * np.sin(a), dx * np.sin(a) + dy * np.cos(a)
        d = np.sqrt(px ** 2 + (py * .92) ** 2)
        open_ = smooth(.55, .75, np.abs(np.arctan2(px, py)))     # gap at the back (+v)
        shoe = np.maximum(shoe, _dome((d - .075) / .024) * open_)
        push = np.maximum(push, np.exp(-((d - .11) / .014) ** 2) * open_)
        for t in (1.2, 1.75, 2.3, -1.2, -1.75, -2.3):
            nails = np.maximum(nails, smooth(.008, .005, np.sqrt((px - np.sin(t) * .075) ** 2 + (py - np.cos(t) * .081) ** 2)))
    m = smooth(.05, .4, shoe)
    h = h - .22 * shoe - .08 * nails + .09 * push
    water = smooth(.1, .25, c.fbm(3, oct=5, k=8)) * smooth(.62, .48, h)
    h = mix(h, np.full_like(c.u, .5), water)
    straw = c.scatter_scratches(260, .05, .0012, k=9) * (1 - m)
    h = h + .04 * straw
    base = ramp(_cl(h + .3 * c.noise(40, k=6)), [(0, "2a1a0a"), (.6, "62442a"), (1, "a08252")])
    base = base * (1 - .35 * m - .2 * nails)[..., None]
    base = mix(base, rgb("b89a5a"), smooth(.1, .6, straw))
    base = mix(base, rgb("46382a"), water)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.75 - .35 * m, .04, water)), ids=m)


def ground_fungi_floor(c):
    soil = c.fbm(12, oct=6, gain=.65, k=1)
    moss = smooth(-.05, .2, c.fbm(4, oct=6, k=2))
    tuft = c.noise(110, k=3)
    h = .2 + .1 * soil + .1 * moss + .04 * tuft * moss
    base = mix(_tone(c, "1e140a", "42301c"), _tone(c, "2c4014", "647a26", 9, 93), moss) * (1 + .35 * tuft)[..., None]
    r = c.rng(4)
    caps = np.zeros_like(c.u)
    for cx, cy in r.random((13, 2)):
        for _ in range(r.integers(2, 7)):
            x, y = cx + r.normal(0, .035), cy + r.normal(0, .035)
            rad = r.uniform(.018, .045)
            dx, dy = _wrap(c.u - x), _wrap(c.v - y)
            d = np.sqrt(dx * dx + dy * dy) / rad
            m = d < 1
            z = .45 + .35 * _dome(d) + rad * 2
            ring = .5 + .5 * np.sin(d * 14)
            col = rgb(["b8562a", "c89a5a", "8a3a20", "d8c8a0"][r.integers(4)]) * (.72 + .3 * _dome(d) + .08 * ring)[..., None]
            col = mix(col, rgb("eee2c4"), smooth(.84, .98, d))
            base = base * (1 - .45 * smooth(1.4, 1.0, d) * ~m)[..., None]
            base = np.where(m[..., None], col, base)
            h = np.where(m, np.maximum(h, z), h)
            caps = np.where(m, 1.0, caps)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.9 - .45 * caps), sss=(caps * .4).astype(F), ids=caps.astype(F))


def ground_pahoehoe(c):
    wu = c.u + .05 * c.fbm(4, oct=4, k=1)
    wv = c.v + .05 * c.fbm(4, oct=4, k=2)
    f1, f2, cid, dx, dy = c.worley(3, 4, k=3, u=wu, v=wv)
    arc = np.sqrt(dx ** 2 + (dy + .9) ** 2)
    rope = 1 - np.abs(np.sin(np.pi * (arc * 9 + .5 * c.fbm(9, k=4))))
    lobe = smooth(.0, .35, f2 - f1)
    skin = c.fbm(60, oct=3, k=5)
    h = .15 + .5 * lobe + .16 * (1 - rope) ** .7 * lobe + .02 * skin
    crack = smooth(.07, .0, f2 - f1)
    heat = crack * smooth(.0, .35, c.fbm(3, oct=4, k=6))
    base = _tone(c, "1a181c", "3a363a", 6) * (.7 + .5 * (1 - rope) + .2 * skin)[..., None]
    base = mix(base, rgb("6a6270"), smooth(.75, 1, 1 - rope) * lobe * .5)
    base = mix(base, rgb("d8501a"), heat)
    em = rgb("ff6a18") * (c.blur(heat.astype(F), .003) * 1.3)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.38 + .2 * rope + .25 * crack), emissive=_cl(em), ids=crack)
