"""Batch 08: cloth and armour, part 1. New constructions only."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b6 import _disc
from mat_b7 import _cell, _grain

PLAIN = lambda i, j: (i + j) % 2 == 0


def _polar(x, y):
    return np.sqrt(x * x + y * y), np.arctan2(y, x)


# ---------------- cloth
def fab_cable_knit(c):
    n = 5
    x = c.u * n + .37
    fx = x % 1 - .5
    ph = 2 * np.pi * c.v * 5
    h = np.zeros_like(c.u)
    across = np.zeros_like(c.u)
    for k in range(3):                                    # three-strand plait
        cx = .2 * np.sin(ph + k * 2.0944)
        z = .62 + .22 * np.cos(2 * (ph + k * 2.0944))
        d = (fx - cx) / .125
        s = _dome(d) * z
        across = np.where(s > h, d, across)
        h = np.maximum(h, s)
    cab = smooth(.0, .15, h)
    st = np.abs(_wrap(c.v * 60 + np.abs(across) * .55))
    stitch = smooth(.5, .1, st)
    px, py, pi, pj = _cell(c, 60, 60)
    purl = _dome(np.sqrt(px ** 2 + (py * 1.5) ** 2) / .6)
    hh = mix(.12 + .16 * purl, .2 + .55 * h + .1 * stitch, cab)
    fuzz = c.noise(300, k=2)
    base = _tone(c, "b8a888", "ddd0b2", 4) * (.4 + .65 * hh + .1 * fuzz + .1 * stitch * cab)[..., None]
    return dict(height=_cl(hh + .03 * fuzz), base=_cl(base), rough=np.full_like(c.u, .95), ids=cab)


def fab_houndstooth(c):
    n = 20
    i, j = np.floor(c.u * n * 8).astype(int), np.floor(c.v * n * 8).astype(int)
    w, _, _ = _weave(c, n * 8, n * 8, lambda a, b: (a + b) % 4 < 2, slub=.25, k=1)
    over = (i + j) % 4 < 2
    dark = np.where(over, (i % 8) < 4, (j % 8) < 4)
    base = np.where(dark[..., None], rgb("2e2622"), rgb("cabfa8")) * (.6 + .5 * w)[..., None]
    base = base * (1 + .22 * c.fbm(4, oct=5, k=2) + .16 * c.noise(260, k=3))[..., None]
    nap = c.scatter_scratches(6000, .012, .0005, k=4)
    base = mix(base, rgb("948876"), nap * .35)
    return dict(height=_cl(.5 * w + .2 * nap), base=_cl(base), rough=np.full_like(c.u, .92), ids=dark * 1.0)


def fab_boucle(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((3600, 2)):
        R = r.uniform(.006, .012)
        a0, t = r.random() * 6.28, r.random()
        a = np.linspace(a0, a0 + r.uniform(3.5, 6), 7)
        for p, q in zip(a[:-1], a[1:]):
            segs.append((x + np.cos(p) * R, y + np.sin(p) * R, x + np.cos(q) * R, y + np.sin(q) * R, .0028, .0028, r.uniform(.45, 1), t))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    base = ramp(tag, [(0, "5a2e3c"), (.45, "8a4a58"), (.8, "b0747c"), (1, "d8c0a8")]) * (.4 + .7 * s)[..., None]
    return dict(height=_cl(.1 + .85 * s), base=_cl(base), rough=np.full_like(c.u, .96), ids=tag)


def fab_seersucker(c):
    n = 9
    x = c.u * n + .37
    stripe = smooth(.03, -.03, np.abs(x % 1 - .5) - .24)
    k = np.floor(x).astype(int) % n
    off = c.rng(1).random(n).astype(F)[k]
    puck = c.noise(18, 46, k=2) * .6 + .5 * np.sin(2 * np.pi * (c.v * 24 + off + .7 * c.noise(18, 12, k=3)))
    w, _, _ = _weave(c, 200, 200, PLAIN, slub=.15, k=4)
    h = .3 + .22 * stripe * puck + .1 * w
    base = mix(_col(c, "e2dccb"), rgb("5e86a8"), stripe) * (.72 + .22 * w + .14 * stripe * puck)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .86), ids=stripe)


def fab_waffle(c):
    x, y, i, j = _cell(c, 26, 26)
    m = np.maximum(np.abs(x), np.abs(y)) * 2
    step = np.floor(m * 5) / 5
    warp = np.abs(x) > np.abs(y)
    ply = .5 + .5 * np.sin(2 * np.pi * np.where(warp, c.v, c.u) * 26 * 7)
    h = .1 + .7 * step + .08 * ply
    base = _tone(c, "b89c6c", "dcc698", 5) * (.42 + .55 * step + .12 * ply)[..., None]
    base = mix(base, rgb("6a5230"), smooth(.05, .5, c.fbm(3, oct=6, k=2)) * .4)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .94), ids=step)


def fab_bullion(c):
    """Goldwork: coiled bullion couched into scrolls on dark silk."""
    r = c.rng(1)
    segs = []
    for i in range(4):
        for j in range(4):
            x0, y0 = (i + .5 * (j % 2) + .2) / 4, (j + .4) / 4
            sg = 1 if (i + j) % 2 else -1
            R = np.linspace(.012, .085, 60)
            a = np.linspace(0, 4.6 * np.pi, 60) * sg
            X, Y = x0 + np.cos(a) * R, y0 + np.sin(a) * R
            segs += [(X[k], Y[k], X[k + 1], Y[k + 1], .0062, .0062, 1, k / 60) for k in range(59)]
            for t in range(3):
                q = a[-1] + sg * (t * .5 + .2)
                segs.append((X[-1], Y[-1], X[-1] + np.cos(q) * .05, Y[-1] + np.sin(q) * .05, .009, .003, .95, .5))
    g = c.strokes(segs)
    sp = smooth(.17, .1, c.worley(30, k=2)[0]) * (g < .02) * (c.noise(9, k=3) > .1)
    coil = .5 + .5 * np.sin(2 * np.pi * (c.u * 210 + c.v * 140))
    w, _, _ = _weave(c, 230, 230, lambda a, b: (a + 2 * b) % 5 != 0, slub=.08, k=4)
    m = smooth(.05, .3, np.maximum(g, sp))
    base = _tone(c, "2a1440", "42245e", 4) * (.75 + .3 * w)[..., None]
    base = mix(base, rgb("e0b860") * (.55 + .3 * g + .25 * coil)[..., None], m)
    return dict(height=_cl(.15 + .08 * w + .6 * g + .06 * coil * m + .25 * sp), base=_cl(base), rough=_cl(mix(.45, .3, m)), metal=m.astype(F), ids=m)


def fab_shibori(c):
    x, y, i, j = _cell(c, 4, 4, stagger=True)
    rn = c.rng(1).random((4, 4)).astype(F)[j, i]
    r, a = _polar(x, y)
    rr = r * (1 + .14 * np.sin(a * 5 + rn * 9)) + .04 * c.fbm(9, oct=4, k=2)
    rays = .5 + .5 * np.sin(a * 22 + 5 * c.noise(6, k=3))
    ring = np.exp(-((rr - .3) / .035) ** 2) + .8 * np.exp(-((rr - .16) / .03) ** 2) + np.exp(-(rr / .05) ** 2)
    white = _cl(ring * (.55 + .6 * rays))
    pucker = np.exp(-(r / .3) ** 2)
    w, _, _ = _weave(c, 180, 180, PLAIN, slub=.25, k=4)
    h = .3 + pucker * (.22 + .16 * rays) + .1 * w
    base = ramp(_cl(.5 + c.fbm(5, oct=6, k=5)), [(0, "14224a"), (1, "2c4c88")])
    base = mix(base, rgb("e4e6e2"), white) * (.75 + .25 * w)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .88), ids=white)


def fab_batik(c):
    x, y, i, j = _cell(c, 4, 4)
    r, a = _polar(x, y)
    flower = smooth(.012, -.012, r - (.15 + .17 * np.abs(np.cos(a * 4)))) * (r > .09)
    dots = smooth(.03, .015, np.abs(r - .42)) * smooth(.3, .7, np.cos(a * 20))
    ex, ey = _wrap(c.u * 4 + .87), _wrap(c.v * 4 + .87)
    r2, a2 = _polar(ex, ey)
    leaf = smooth(.012, -.012, r2 - .2 * np.abs(np.cos(a2 * 2)) ** .7)
    wax = _cl(flower + dots + leaf)
    wu, wv = c.u + .03 * c.fbm(7, k=1), c.v + .03 * c.fbm(7, k=2)
    f = c.worley(13, k=3, u=wu, v=wv)
    f2 = c.worley(31, k=4, u=wu, v=wv)
    crackle = _cl(smooth(.04, .0, f[1] - f[0]) + .6 * smooth(.05, .0, f2[1] - f2[0])) * smooth(-.3, .2, c.fbm(3, k=5))
    w, _, _ = _weave(c, 210, 210, PLAIN, slub=.2, k=6)
    field = ramp(_cl(.5 + c.fbm(6, oct=5, k=7)), [(0, "4a2410"), (1, "7a3e1a")])
    cream = mix(_col(c, "e2cfa2"), rgb("c08434"), leaf)
    base = mix(field, mix(cream, field, crackle * .85), wax) * (.8 + .22 * w)[..., None]
    return dict(height=_cl(.3 + .18 * w), base=_cl(base), rough=np.full_like(c.u, .84), ids=wax)


def fab_block_print(c):
    w, _, tone = _weave(c, 140, 140, PLAIN, slub=.45, k=1)
    ink = np.zeros_like(c.u)
    ink2 = np.zeros_like(c.u)
    r = c.rng(2)
    for i in range(3):
        for j in range(3):
            for layer, off in ((0, 0.0), (1, .012)):
                x, y = (i + .5) / 3 + r.normal(0, .003) + off, (j + .5) / 3 + r.normal(0, .003) + off * .6
                dx, dy = _wrap(c.u - x) * 3, _wrap(c.v - y) * 3
                d, a = _polar(dx, dy)
                if layer == 0:
                    m = smooth(.008, -.008, np.abs(d - (.2 + .1 * np.cos(a * 6))) - .02)
                    for s in (-1, 1):
                        for t in (-1, 1):
                            q = np.sqrt((dx - s * .38) ** 2 + (dy - t * .38) ** 2)
                            m = np.maximum(m, smooth(.09, .08, q) * smooth(.035, .045, q))
                    vein = smooth(.018, .008, np.abs(_wrap(a * 6 / 6.2832 + .5))) * (d < .27) * (d > .08)
                    inside = np.maximum(np.abs(dx), np.abs(dy)) < .5
                    ink = np.maximum(ink, np.maximum(m, vein) * inside)
                else:
                    ink2 = np.maximum(ink2, smooth(.01, -.01, d - (.17 + .1 * np.cos(a * 6))))
    dry = smooth(-.25, .15, c.fbm(26, oct=5, k=3) + .5 * (w - .4))
    base = _tone(c, "cbb990", "e6d8b4", 5) * (.72 + .32 * w)[..., None]
    base = mix(base, rgb("b8482c"), ink2 * dry * .85)
    base = mix(base, rgb("243a34"), ink * (.35 + .65 * dry))
    return dict(height=_cl(.4 * w + .05 * ink), base=_cl(base), rough=np.full_like(c.u, .88), ids=_cl(ink + .5 * ink2))


def fab_moire(c):
    """Watered silk: figure comes from two slightly bent rib sets interfering."""
    rib1 = np.sin(2 * np.pi * (c.v * 150 + .9 * c.fbm(3, 2, oct=3, k=1)))
    rib2 = np.sin(2 * np.pi * (c.v * 150 + 2.6 * c.fbm(2, 5, oct=4, k=2)))
    fig = c.blur((rib1 * rib2).astype(F), .005)
    fig = _cl(.5 + 1.1 * fig)
    h = .4 + .06 * rib1 + .04 * fig
    base = ramp(fig, [(0, "2e4a40"), (.5, "557a68"), (1, "a4c4ac")]) * (1 + .1 * rib1)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.48 - .26 * fig), ids=fig)


def fab_candlewick(c):
    x, y, i, j = _cell(c, 12, 12, stagger=True)
    ring = ((i + j // 2) % 3 != 0)
    r, a = _polar(x, y)
    fib = c.scatter_scratches(14000, .012, .0008, k=1)
    tuft = _dome(r / (.34 + .05 * c.noise(60, k=2))) * ring
    w, _, _ = _weave(c, 150, 150, PLAIN, slub=.3, k=3)
    h = .12 + .12 * w + tuft * (.5 + .3 * fib)
    base = _tone(c, "8a9478", "a8b092", 4) * (.7 + .3 * w)[..., None]
    base = mix(base, rgb("f0e8d4") * (.5 + .4 * tuft + .3 * fib)[..., None], smooth(.02, .25, tuft))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .94), ids=smooth(.02, .25, tuft))


def fab_macrame(c):
    """Square knots joined by slack cords; open between."""
    n = 6
    segs, knots = [], []
    for i in range(n):
        for j in range(n):
            x, y = (i + .5 * (j % 2)) / n, (j + .3) / n
            for s in (-1, 1):
                for t in (0, .014):
                    segs.append((x + s * (.012 + t), y + .045, x + s * (.5 / n - .012 - t), y + 1 / n - .045, .0055, .0055, .6))
            for k in range(5):
                yy = y - .036 + k * .018
                bow = .006 if k % 2 else -.006
                knots += [(x - .033, yy + bow, x, yy - bow, .0085, .0095, .85 + .03 * k), (x, yy - bow, x + .033, yy + bow, .0095, .0085, .85 + .03 * k)]
    s, k = c.strokes(segs), c.strokes(knots)
    h = np.maximum(s, k)
    ply = .5 + .5 * np.sin(2 * np.pi * (c.u * 150 + c.v * 110))
    op = smooth(.02, .2, h)
    base = _tone(c, "a88e60", "d6bf90", 7) * (.4 + .55 * h + .16 * ply)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("8a744e"))
    return dict(height=_cl(h * (.92 + .08 * ply)), base=_cl(base), rough=np.full_like(c.u, .92), opacity=op, ids=smooth(.02, .2, k))


def fab_granny_square(c):
    x, y, i, j = _cell(c, 3, 3)
    pick = c.rng(1).integers(0, 4, (3, 3))[j, i]
    m = np.maximum(np.abs(x), np.abs(y))
    ring = np.minimum(np.floor(m * 12), 5).astype(int)
    fr = (m * 12) % 1 - .5
    warp = np.abs(x) > np.abs(y)
    run = np.where(warp, y, x)
    cl = _wrap(run * 12 + .5 * (ring % 2))
    clus = _dome(np.sqrt((cl / .46) ** 2 + (fr / .62) ** 2))
    post = .5 + .5 * np.cos(cl * 2 * np.pi * 3)
    pal = np.stack([rgb(k) for k in ("a8322c", "d89a34", "2c6a70", "5a3a6a", "d8d0b8")])
    idx = np.where(ring == 5, 4, (ring + pick) % 4)
    yarn = pal[idx] * (.42 + .5 * clus + .16 * post + .12 * c.noise(240, k=2))[..., None]
    op = smooth(.05, .3, clus)
    base = np.where((op > .1)[..., None], yarn, pal[idx] * .6)
    return dict(height=_cl(clus * (.75 + .2 * post)), base=_cl(base), rough=np.full_like(c.u, .95), opacity=op, ids=idx / 4)


def fab_ribbon_weave(c):
    n = 8
    x, y, i, j = _cell(c, n, n)
    over = (i + j) % 2 == 0
    ex, ey = smooth(.47, .43, np.abs(x)), smooth(.47, .43, np.abs(y))
    zv = ex * np.where(over, .62 + .2 * np.cos(np.pi * y), .3)
    zh = ey * np.where(~over, .62 + .2 * np.cos(np.pi * x), .3)
    vert = zv > zh
    across = np.where(vert, x, y)
    sat = np.where(vert, c.fbm(170, 3, oct=2, k=1), c.fbm(3, 170, oct=2, k=2))
    pic = smooth(.03, .015, np.abs(np.abs(across) - .4))
    a = _tone(c, "7a2438", "a83c50", 5)
    b = _tone(c, "c49a58", "e4c488", 5, 61)
    top = np.maximum(zv, zh)
    base = np.where(vert[..., None], a, b) * (.45 + .65 * top + .16 * sat)[..., None]
    base = mix(base, base * .6, pic)
    return dict(height=_cl(top + .02 * sat - .05 * pic), base=_cl(base), rough=_cl(.36 + .1 * sat + .2 * pic), ids=vert * 1.0)


def fab_devore(c):
    """Burn-out velvet: pile leaves standing on sheer ground."""
    wu, wv = c.u + .02 * c.fbm(4, k=1), c.v + .02 * c.fbm(4, k=2)
    r = c.rng(3)
    leaf, vein = np.zeros_like(c.u), np.zeros_like(c.u)
    for x, y in r.random((34, 2)):
        a = r.random() * 6.28
        dx, dy = _wrap(wu - x), _wrap(wv - y)
        px, py = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        t = np.clip((px + .09) / .18, 0, 1)
        w_ = .042 * np.sin(np.pi * t ** .8)
        m = smooth(.002, -.002, np.abs(py) - w_) * (np.abs(px) < .09)
        v = np.maximum(smooth(.003, .0015, np.abs(py)), smooth(.16, .06, np.abs(_wrap((px + np.abs(py) * .9) * 48)))) * m
        vein = np.where(m > leaf, v, vein)
        leaf = np.maximum(leaf, m)
    pile = leaf * (1 - .85 * vein)
    nap = c.noise(320, k=4)
    sheer, _, _ = _weave(c, 110, 110, PLAIN, slub=.1, k=5, gap=.6)
    bend = c.fbm(3, oct=4, k=6)
    base = mix(_col(c, "7a4a70") * (.6 + .5 * sheer)[..., None], _tone(c, "3a1430", "6a2c58", 4) * (1 + .5 * bend + .2 * nap)[..., None], pile)
    op = _cl(.3 + .3 * sheer + pile)
    return dict(height=_cl(.15 + .1 * sheer + .5 * pile + .05 * nap * pile), base=_cl(base), rough=_cl(.55 + .4 * pile), opacity=op, ids=pile)


def fab_beadwork(c):
    n = 64
    x, y, i, j = _cell(c, n, n)
    r = np.sqrt(x ** 2 + (y * 1.1) ** 2)
    bead = _dome(r / .5)
    hole = smooth(.16, .08, np.abs(y)) * smooth(.3, .45, np.abs(x))
    a, b = np.abs((i % 32) - 15.5), np.abs((j % 32) - 15.5)
    d = np.floor(a + b).astype(int)
    pat = np.select([d < 4, d < 8, (d >= 12) & (d < 15), np.abs(a - b) < 1, d > 27], [1, 2, 3, 2, 1], 0)
    pal = np.stack([rgb(k) for k in ("e4dcc8", "b8281c", "1c4470", "e0a030")])
    lum = c.rng(1).uniform(.86, 1.1, (n, n)).astype(F)[j, i]
    base = pal[pat] * (lum * (.4 + .65 * bead))[..., None]
    base = mix(rgb("4a3c30") + 0 * base, base, smooth(.0, .3, bead))
    base = mix(base, rgb("ffffff"), smooth(.2, .06, np.sqrt((x + .14) ** 2 + (y + .16) ** 2)) * .45)
    return dict(height=_cl(.08 + .8 * bead - .2 * hole), base=_cl(base), rough=_cl(.12 + .7 * (1 - smooth(.0, .3, bead))), ids=pat / 3)


# ---------------- armour and metal
def met_etched_gilt(c):
    """Blued plate with etched, gilt foliage in a lozenge lattice."""
    a, b = (c.u + c.v) * 3 + .37, (c.u - c.v) * 3 + .37
    da, db = np.abs(_wrap(a)), np.abs(_wrap(b))
    lat = smooth(.07, .055, np.minimum(da, db))
    lat = lat * (1 - smooth(.018, .01, np.abs(np.minimum(da, db) - .035)))
    vines = c.fbm(9, oct=3, k=1)
    scroll = smooth(.05, .025, np.abs(vines)) * smooth(.1, .14, np.minimum(da, db))
    leaf = smooth(.2, .26, vines) * smooth(.1, .14, np.minimum(da, db))
    gilt = _cl(lat + scroll + leaf)
    stip = smooth(.4, .2, c.worley(120, k=2)[0]) * (1 - gilt)
    wear = smooth(.1, .4, c.fbm(7, oct=6, k=3))
    sc = c.scatter_scratches(500, .05, .0004, k=4)
    blue = _tone(c, "5e6c94", "7c8cb4", 3)
    blue = mix(blue, rgb("a8acb4"), _cl(wear * .6 + sc * .6))
    gold = _tone(c, "c49a48", "ecc878", 12, 61)
    base = mix(blue * (1 - .12 * stip)[..., None], mix(gold, rgb("a09a90"), wear * .5), gilt)
    return dict(height=_cl(.5 + .06 * gilt - .03 * stip - .01 * sc), base=_cl(base), rough=_cl(.24 + .12 * stip + .15 * wear + .06 * gilt), metal=np.ones_like(c.u), ids=gilt)


def met_star_inlay(c):
    """Interlaced eight-point star lattice hammered in silver wire on dark steel."""
    x, y, i, j = _cell(c, 5, 5)
    sq = np.maximum(np.abs(x), np.abs(y))
    di = (np.abs(x) + np.abs(y)) / np.sqrt(2)
    star = np.maximum(sq, di)
    out = np.minimum(sq, di)
    wire = _cl(smooth(.022, .012, np.abs(out - .33)) + smooth(.018, .01, np.abs(star - .2)))
    ax, ay = np.minimum(np.abs(x), np.abs(y)), np.maximum(np.abs(x), np.abs(y))
    wire = _cl(wire + smooth(.02, .012, ax) * (ay > .33) + smooth(.018, .01, np.abs(ax - (.5 - ay))) * (ay > .4))
    dot = smooth(.06, .05, np.sqrt(x * x + y * y))
    fill = smooth(.01, -.01, star - .18) * (1 - dot)
    ham = c.worley(70, k=1)[0]
    steel = _tone(c, "7a7470", "908a86", 7)
    base = steel * (1 + .1 * (ham - .4))[..., None]
    base = mix(base, rgb("c88a4c"), fill * .85)
    base = mix(base, rgb("dce0e4"), _cl(wire + dot))
    inlay = _cl(wire + dot + fill)
    return dict(height=_cl(.5 + .05 * wire + .08 * dot + .02 * fill - .03 * _cl(1 - ham) * (1 - inlay)), base=_cl(base), rough=_cl(.5 - .28 * inlay), metal=np.ones_like(c.u), ids=inlay)


def met_battle_scarred(c):
    r = c.rng(1)
    h = .6 + .03 * c.fbm(4, oct=4, k=2)
    bright = np.zeros_like(c.u)
    for x, y, R in zip(r.random(16), r.random(16), r.uniform(.03, .09, 16)):   # blunt dents
        d = _disc(c, x, y, R, R * r.uniform(.6, 1), r.random() * 3)
        h = h - .22 * np.exp(-d ** 2 * 2.2) * (R / .09)
        bright = np.maximum(bright, .5 * np.exp(-((d - .9) / .2) ** 2))
    cuts = []
    for _ in range(26):
        x, y, a, L = r.random(), r.random(), r.normal(.7, .5), r.uniform(.06, .24)
        cuts.append((x, y, x + np.cos(a) * L, y + np.sin(a) * L, .0045, .001, r.uniform(.5, 1)))
    cut = c.strokes(cuts)
    lip = _cl(c.blur((cut > .05).astype(F), .003) * 2) * (cut < .05)
    hole = np.zeros_like(c.u)
    burr = np.zeros_like(c.u)
    for x, y in r.random((7, 2)):
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        d = np.abs(dx) + np.abs(dy)
        hole = np.maximum(hole, smooth(.02, .017, d))
        burr = np.maximum(burr, np.exp(-((d - .026) / .007) ** 2))
    h = h - .25 * cut + .07 * lip + .16 * burr - .45 * hole
    grime = smooth(-.05, .4, c.fbm(6, oct=6, k=3))
    base = mix(_tone(c, "94969a", "b0b2b4", 5), rgb("5e5248"), grime * .6)
    base = mix(base, rgb("e4e6e8"), _cl(bright + smooth(.1, .6, cut) * .9 + burr * .8 + lip * .5))
    base = mix(base, rgb("2a2420"), hole)
    sc = c.scatter_scratches(1200, .04, .0004, k=4)
    return dict(height=_cl(h - .01 * sc), base=_cl(mix(base, rgb("d8d8d8"), sc * .3)), rough=_cl(.38 + .25 * grime - .1 * bright + .4 * hole), metal=(1 - hole).astype(F), ids=_cl(cut + hole))


def met_temper_colours(c):
    wu, wv = c.u + .1 * c.fbm(3, oct=4, k=1), c.v + .1 * c.fbm(3, oct=4, k=2)
    f1 = c.worley(3, k=3, u=wu, v=wv)[0]
    t = _cl(f1 / .95)
    base = ramp(t, [(0, "b4b8bc"), (.16, "9cc0c8"), (.3, "5a78c0"), (.42, "8a5aa8"), (.54, "b0624c"), (.68, "d49a48"), (.82, "dcc890"), (1, "c4c6c8")])
    brush = c.fbm(220, 3, oct=3, k=4)
    scale = smooth(.24, .3, c.fbm(12, oct=6, k=5)) * smooth(.4, .1, t)
    base = base * (1 + .1 * brush)[..., None]
    base = mix(base, rgb("5c5c62"), scale)
    return dict(height=_cl(.5 + .012 * brush + .05 * scale), base=_cl(base), rough=_cl(.2 + .06 * brush + .4 * scale), metal=np.ones_like(c.u), ids=t)


def met_wire_rosettes(c):
    """Openwork of coiled wire rosettes tied by small rings."""
    x, y, i, j = _cell(c, 5, 5)
    r, a = _polar(x, y)
    h = np.zeros_like(c.u)
    for k in range(6):
        cx, cy = .23 * np.cos(k * 1.0472), .23 * np.sin(k * 1.0472)
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        h = np.maximum(h, _dome((d - .17) / .032) * (.62 + .22 * np.sin(np.arctan2(y - cy, x - cx) * 2 + k * 2.1)))
    h = np.maximum(h, _dome((r - .455) / .035) * .8)
    h = np.maximum(h, _dome(r / .085) * 1.0)
    ex, ey = _wrap(c.u * 5 + .87), _wrap(c.v * 5 + .87)
    h = np.maximum(h, _dome((np.sqrt(ex ** 2 + ey ** 2) - .13) / .035) * .7)
    for s in (0, 1):
        lx, ly = (x, np.abs(y)) if s else (y, np.abs(x))
        h = np.maximum(h, _dome((np.sqrt(lx ** 2 + (ly - .5) ** 2) - .06) / .03) * .95)
    op = smooth(.03, .2, h)
    tar = smooth(.0, .45, c.fbm(5, oct=5, k=1)) * (1 - smooth(.6, .9, h))
    base = mix(_tone(c, "b8b4aa", "dcd8d0", 8), rgb("7a705e"), tar * .7) * (.65 + .4 * h)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("8a857a"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.24 + .3 * tar), metal=(op > .1).astype(F), opacity=op, ids=smooth(.85, 1, h))


def met_drake_scales(c):
    n, rows = 9, 14
    y = c.v * rows + .37
    j0 = np.floor(y).astype(int)
    h, tag, keel, edge = (np.zeros_like(c.u) for _ in range(4))
    rnd = c.rng(1).random((rows, n)).astype(F)
    for dj in (1, 0, -1):
        j = j0 + dj
        x = c.u * n + .37 + .5 * (j % 2)
        i = np.floor(x).astype(int) % n
        dx, dy = x % 1 - .5, y - j                      # dy runs 0 (root) -> 1.6 (tip)
        t = np.clip(dy / 1.55, 0, 1)
        half = .53 * np.minimum(1, 1.9 * (1 - t) ** .75)
        m = (np.abs(dx) < half) & (dy > -.3) & (dy < 1.55)
        z = .25 + .4 * t + .2 * _cl(1 - np.abs(dx) / (half + 1e-6))
        h = np.where(m, z, h)
        keel = np.where(m, smooth(.05, .01, np.abs(dx)), keel)
        edge = np.where(m, smooth(.09, .02, half - np.abs(dx)), edge)
        tag = np.where(m, rnd[j % rows, i], tag)
    ham = c.noise(60, k=2)
    base = ramp(tag, [(0, "7c5a4c"), (.5, "94665a"), (1, "a88474")]) * (1 + .1 * ham)[..., None]
    base = mix(base, rgb("dcb890"), _cl(edge * .8 + keel * .6))
    base = base * (.55 + .5 * smooth(.2, .7, h))[..., None] + .05
    return dict(height=_cl(h + .06 * keel + .02 * ham), base=_cl(base), rough=_cl(.38 - .14 * edge + .08 * ham), metal=np.ones_like(c.u), ids=tag)


def met_cloisonne(c):
    x, y, i, j = _cell(c, 3, 3)
    r, a = _polar(x, y)
    R1 = .2 + .16 * np.abs(np.cos(a * 4)) ** .8
    R2 = .1 + .05 * np.abs(np.sin(a * 4))
    ex, ey = _wrap(c.u * 3 + .87), _wrap(c.v * 3 + .87)
    r2, a2 = _polar(ex, ey)
    R3 = .11 + .05 * np.cos(a2 * 4)
    cloud = c.fbm(7, oct=2, k=1)
    d = np.minimum.reduce([np.abs(r - R1), np.abs(r - R2), np.abs(r2 - R3), np.abs(r - .43) + 10 * (r2 < R3), .16 * np.abs(cloud) + 10 * ((r < .43) | (r2 < R3))])
    wire = smooth(.013, .007, d)
    cell = np.select([r < R2, r < R1, r2 < R3, r < .43, cloud > 0], [0, 1, 2, 3, 4], 5)
    pal = np.stack([rgb(k) for k in ("e0b030", "b02430", "e8e0cc", "1c5c8c", "1a7a74", "14506a")])
    depth = c.fbm(40, oct=3, k=2)
    pit = smooth(.18, .08, c.worley(70, k=3)[0]) * (c.noise(20, k=4) > .25)
    en = pal[cell] * (.9 + .35 * depth)[..., None] * (1 - .35 * pit)[..., None]
    base = mix(en, rgb("e2b868"), wire)
    return dict(height=_cl(.5 + .05 * wire - .05 * pit + .01 * depth), base=_cl(base), rough=_cl(.09 + .16 * wire + .2 * pit), metal=wire.astype(F), ids=cell / 5)


def met_perlage(c):
    """Spotted (engine-turned) finish: overlapping polished discs."""
    n = 14
    x0, y0 = c.u * n + .37, c.v * n + .37
    i0, j0 = np.floor(x0), np.floor(y0)
    best = np.full_like(c.u, -1)
    rr = np.zeros_like(c.u)
    aa = np.zeros_like(c.u)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = (i0 + di), (j0 + dj)
            dx, dy = x0 - i - .5, y0 - j - .5
            d = np.sqrt(dx * dx + dy * dy)
            order = (dj + 1) * 3 + di + 1
            m = (d < .74) & (order > best)
            best = np.where(m, order, best)
            rr, aa = np.where(m, d, rr), np.where(m, np.arctan2(dy, dx), aa)
    swirl = np.sin(rr * 95) * .5 + .5
    fan = .5 + .5 * np.cos(aa * 2 + .8)
    sc = c.scatter_scratches(200, .1, .0005, k=1)
    edge = smooth(.68, .74, rr)
    base = _tone(c, "a4a8ac", "c0c4c8", 3) * (.78 + .24 * fan + .1 * swirl - .18 * edge)[..., None]
    base = mix(base, rgb("6e6254"), smooth(.05, .45, c.fbm(5, oct=6, k=2)) * .4)
    return dict(height=_cl(.5 + .02 * swirl - .04 * edge - .02 * sc), base=_cl(base), rough=_cl(.18 + .16 * swirl + .12 * edge), metal=np.ones_like(c.u), ids=edge)


def met_wire_gauze(c):
    n = 40
    u, v = c.u + .006 * c.fbm(4, k=1), c.v + .006 * c.fbm(4, k=2)
    x, y = u * n + .37, v * n + .37
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x % 1 - .5, y % 1 - .5
    s = np.where((i + j) % 2 == 0, 1, -1)
    zv = _dome(fx / .24) * (.6 + .3 * s * np.cos(np.pi * fy))
    zh = _dome(fy / .24) * (.6 - .3 * s * np.cos(np.pi * fx))
    h = np.maximum(zv, zh)
    tear = smooth(.33, .36, c.fbm(4, oct=5, k=3))
    h = h * (1 - tear)
    op = smooth(.04, .25, h)
    rust = smooth(.05, .3, c.fbm(6, oct=6, k=4))
    base = mix(_tone(c, "a8a49c", "c4c0b8", 9), rgb("7a4426"), rust) * (.55 + .5 * h)[..., None] + .05
    base = np.where((op > .1)[..., None], base, rgb("7a7268"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.36 + .4 * rust), metal=((op > .1) * (1 - .8 * rust)).astype(F), opacity=op, ids=rust)


def met_patched_hull(c):
    """Repaired armour: odd-shaped sheets riveted one over another."""
    r = c.rng(1)
    h = .15 + .04 * c.fbm(5, k=2)
    tone = np.full_like(c.u, .5)
    riv, edge = np.zeros_like(c.u), np.zeros_like(c.u)
    for k in range(15):
        x, y, a = r.random(), r.random(), r.normal(0, .3)
        w_, h_ = r.uniform(.1, .22), r.uniform(.09, .2)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        px, py = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        ed = np.minimum(w_ - np.abs(px), h_ - np.abs(py))
        ed = np.minimum(ed, (w_ + h_ - .035 - np.abs(px) - np.abs(py)) * .7071)   # clipped corners
        m = ed > 0
        nx, ny = max(2, int(w_ * 2 / .06)), max(2, int(h_ * 2 / .06))
        ix, iy = w_ - .018, h_ - .018
        qx = np.round((px + ix) / (2 * ix) * nx) / nx * 2 * ix - ix
        qy = np.round((py + iy) / (2 * iy) * ny) / ny * 2 * iy - iy
        d = np.minimum(np.sqrt((px - qx) ** 2 + (np.abs(py) - iy + .008) ** 2), np.sqrt((py - qy) ** 2 + (np.abs(px) - ix + .008) ** 2))
        rv = _dome(d / .0085) * m
        h = np.where(m, .2 + .035 * k, h)
        tone = np.where(m, r.random(), tone)
        riv = np.where(m, rv, riv)
        edge = np.where(m, smooth(.007, .001, ed), edge * (ed < -.004))
    ham = c.worley(26, k=3)[0]
    h = h + .14 * riv - .03 * _cl(1 - ham)
    rust = _cl(smooth(.05, .35, c.fbm(8, oct=6, k=4)) + .5 * smooth(.1, .6, c.blur((riv > .05).astype(F), .008)) * (riv < .05))
    base = ramp(tone, [(0, "74706c"), (.5, "908c88"), (1, "b09c80")])
    base = mix(base, rgb("6e3a20"), rust * .75)
    base = mix(base, rgb("d0ccc6"), _cl(edge * .7 + smooth(.6, 1, riv)))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.42 + .35 * rust - .12 * edge), metal=(1 - .75 * rust).astype(F), ids=smooth(.05, .3, riv))


def met_diamond_facets(c):
    """Chiselled pyramid ('diamond-pointed') armour with bevelled fillets."""
    a, b = (c.u + c.v) * 5 + .37, (c.u - c.v) * 5 + .14
    fa, fb = a % 1 - .5, b % 1 - .5
    m = np.maximum(np.abs(fa), np.abs(fb))
    pyr = _cl((.42 - m) / .42)
    fil = smooth(.43, .46, m)
    face = np.where(np.abs(fa) > np.abs(fb), np.where(fa > 0, 0, 1), np.where(fb > 0, 2, 3))
    shade = np.array([1.08, .92, 1.0, .86], F)[face]
    nick = c.blur(c.scatter_scratches(240, .02, .003, k=1), .001)
    dirt = smooth(.08, .0, np.abs(m - .43)) * smooth(-.3, .2, c.fbm(6, k=2))
    base = _tone(c, "8e8a92", "aca8b0", 5) * shade[..., None]
    base = mix(base, rgb("caa460"), fil)
    base = mix(base, rgb("e4e2e6"), _cl(smooth(.86, 1, pyr) + nick * .6))
    base = mix(base, rgb("3e342c"), dirt * .7)
    return dict(height=_cl(.2 + .6 * pyr + .12 * fil - .08 * nick), base=_cl(base), rough=_cl(.26 + .4 * dirt + .1 * nick), metal=(1 - .6 * dirt).astype(F), ids=fil)


def met_gold_leaf(c):
    """Gilding lifting off red clay ground: square leaf laps and losses."""
    x, y, i, j = _cell(c, 5, 5)
    tone = c.rng(1).random((5, 5)).astype(F)[j, i]
    lap = smooth(.45, .47, np.maximum(np.abs(x + .012 * c.noise(18, k=2)), np.abs(y + .012 * c.noise(18, k=3))))
    n = c.fbm(7, oct=7, gain=.66, k=4)
    crease = smooth(.03, .0, np.abs(c.fbm(6, oct=5, k=5)))
    loss = smooth(.17, .185, n + .05 * lap + .05 * crease)
    deep = smooth(.33, .35, n)
    lift = smooth(.13, .17, n) * (1 - loss)
    gold = ramp(tone, [(0, "d4a444"), (1, "f0cc78")]) * (1 + .1 * c.fbm(20, k=6) - .1 * crease + .08 * lap)[..., None]
    bole = _tone(c, "7a2a1a", "a04428", 14)
    base = mix(gold, bole, loss)
    base = mix(base, rgb("d8ccb0"), deep)
    m = 1 - loss
    return dict(height=_cl(.45 + .05 * m + .1 * lift + .03 * lap * m - .08 * deep + .02 * crease), base=_cl(base), rough=_cl(mix(.8, .2 + .1 * crease, m)), metal=m.astype(F), ids=_cl(loss * .5 + deep * .5))


def met_lead_sheet(c):
    """Soft roofing lead: beaten lumps, folded welts, white bloom and runs."""
    sx, sy, i, j = _cell(c, 2, 3, stagger=False)
    dx, dy = (np.abs(sx) - .5) / 2, (np.abs(sy) - .5) / 3
    welt = np.maximum(_dome(dx / .02), _dome(dy / .012) * .7)
    lump = c.worley(11, k=1, u=c.u + .03 * c.fbm(5, k=2), v=c.v + .03 * c.fbm(5, k=3))[0]
    sag = c.fbm(6, 3, oct=4, k=4)
    h = .35 + .12 * (lump - .4) + .1 * sag + .35 * welt
    bloom = smooth(-.05, .3, c.fbm(8, oct=7, gain=.62, k=5))
    run = smooth(.05, .4, c.fbm(34, 2, oct=4, k=6)) * smooth(.0, .3, sy + .3)
    sc = c.scatter_scratches(160, .09, .0008, k=7)
    base = _tone(c, "74787e", "8e9298", 5)
    base = mix(base, rgb("b4b8ba"), _cl(bloom * .55 + run * .5))
    base = mix(base, rgb("d0d2d6"), sc * .7)
    base = mix(base, rgb("565a60"), smooth(.35, .05, welt) * smooth(.0, .05, welt) * .6)
    return dict(height=_cl(h - .03 * sc), base=_cl(base), rough=_cl(.5 + .3 * bloom - .15 * sc), metal=(1 - .55 * bloom).astype(F), ids=smooth(.05, .3, welt))


def met_forge_scale(c):
    """Fresh from the fire: plates of grey-black scale popping off bright steel."""
    wu, wv = c.u + .05 * c.fbm(5, oct=5, k=1), c.v + .05 * c.fbm(5, oct=5, k=2)
    f1, f2, cid, dx, dy = c.worley(9, k=3, u=wu, v=wv)
    gone = (cid > .56)
    crack = smooth(.05, .015, f2 - f1)
    bl = c.worley(40, k=4)
    blis = _dome(bl[0] / .33) * (bl[2] > .72)
    tilt = (dx * np.cos(cid * 6.28) + dy * np.sin(cid * 6.28))
    scale = (~gone) * (1 - crack)
    ham = c.worley(16, k=5)[0]
    h = .35 - .05 * _cl(1 - ham) + scale * (.2 + .12 * tilt + .1 * blis)
    steel = _tone(c, "a09c98", "c4c0bc", 10) * (1 + .1 * c.fbm(60, oct=2, k=6))[..., None]
    steel = mix(steel, rgb("a88058"), smooth(.0, .4, c.fbm(6, oct=5, k=7)) * .5)
    sc_c = _tone(c, "6e6c72", "88868c", 7, 61) * (1 - .15 * blis)[..., None]
    base = mix(steel, sc_c, scale)
    base = mix(base, rgb("e0dcd6"), crack * (~gone) * .6)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.3, .66, scale)), metal=_cl(1 - .3 * scale), ids=scale.astype(F))
