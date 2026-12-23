"""Batch 06. New constructions only. Lattice offsets (+.37) keep hard edges off the tile border."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave, _skin_base
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle


def _disc(c, x, y, rx, ry=None, a=0.0):
    dx, dy = _wrap(c.u - x), _wrap(c.v - y)
    if a:
        dx, dy = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    return np.sqrt((dx / rx) ** 2 + (dy / (ry or rx)) ** 2)


# ---------------- skin / hair
def skin_scarification(c):
    h, base, rough = _skin_base(c, 52, .1, "6e4430", "7a3a30", .05)
    dots = []
    for k in range(4):
        y = (k + .5) / 4
        for i in range(44):
            x = (i + .5) / 44
            dots.append((x, y + .055 * np.sin(x * 2 * np.pi * 4 + k * np.pi)))
        for i in range(12):
            dots.append(((i + .25 + .5 * (k % 2)) / 12, y + .125))
    s = c.strokes([(x, y, x, y, .0085, .0085, 1) for x, y in dots])
    s = c.blur(s, .0015)
    h = h + .4 * s
    base = mix(base, rgb("96624a"), smooth(.5, 1, s) * .8)
    return dict(height=h, base=base, rough=_cl(rough - .15 * s), sss=_cl(.3 + .2 * s), ids=smooth(.1, .5, s))


def skin_cold_wet(c):
    h, base, rough = _skin_base(c, 46, .07, "bc907e", "a86a68", .04)
    f1, _, cid, _, _ = c.worley(46, k=30)
    bump = _cl(1 - (f1 / .42) ** 2) * (cid > .25)
    drop = np.zeros_like(c.u)
    r = c.rng(31)
    for x, y, rad in zip(r.random(150), r.random(150), .004 + .02 * r.random(150) ** 3):
        drop = np.maximum(drop, _dome(_disc(c, x, y, rad, rad * 1.25)))
    trail = c.strokes([(x, y, x + .006, y + l, .001, .006, 1) for x, y, l in zip(r.random(14), r.random(14), .06 + .14 * r.random(14))])
    water = _cl(smooth(.0, .3, drop) + smooth(.1, .6, trail))
    h = h + .12 * bump + .45 * drop + .06 * trail
    base = mix(base, rgb("9a8a96"), smooth(.0, .45, c.fbm(4, k=32)) * .4)
    base = base * (1 - .12 * water + .2 * smooth(.6, 1, drop))[..., None]
    return dict(height=h, base=_cl(base), rough=_cl(mix(rough - .05, .03, water)), sss=np.full_like(c.u, .55), ids=water)


def hair_horse_mane(c):
    r = c.rng(1)
    segs = []
    for _ in range(520):
        x, ph, amp, w = r.random(), r.random() * 6.28, r.uniform(.01, .035), r.uniform(.0012, .0035)
        y0, L, v, tag = r.random(), r.uniform(.35, .8), r.uniform(.35, 1), r.random()
        n = int(L * 45)
        for i in range(n):
            a, b = y0 + L * i / n, y0 + L * (i + 1) / n
            t = 1 - .7 * i / n
            segs.append((x + amp * np.sin(a * 12.566 + ph * .15 + x * 25), a, x + amp * np.sin(b * 12.566 + ph * .15 + x * 25), b, w * t, w * t, v, tag))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    op = smooth(.02, .12, s)
    sheen = .5 + .5 * np.sin(2 * np.pi * (c.v * 2 + .3 * c.noise(4, k=2)))
    base = ramp(_cl(.25 + .5 * tag + .25 * sheen), [(0, "3a2416"), (.6, "7a5232"), (1, "c8a070")]) * (.55 + .5 * s)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("4a3020"))
    return dict(height=s, base=_cl(base), rough=_cl(.42 - .12 * sheen), opacity=op, ids=tag)


def hair_boar_bristle(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((2600, 2)):
        a, L = 1.5708 + r.normal(0, .28), r.uniform(.03, .075)
        ex, ey = x + np.cos(a) * L, y + np.sin(a) * L
        t = r.random()
        segs.append((x, y, ex, ey, .0032, .0004, r.uniform(.4, 1), t))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    patch = c.fbm(4, oct=5, k=2)
    under = .15 + .1 * c.fbm(40, oct=3, k=3)
    h = np.maximum(under, s)
    base = ramp(_cl(.45 * tag + .5 + patch), [(0, "231a14"), (.55, "55442f"), (1, "b39a76")]) * (.55 + .55 * s)[..., None]
    base = mix(rgb("3a2a20") + 0 * base, base, smooth(.0, .2, s))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .62), ids=tag)


# ---------------- fabric
def fabric_ruffles(c):
    rows = 7
    y = c.v * rows + .41 + .12 * np.sin(2 * np.pi * (c.u * 9 + .6 * c.noise(5, k=1)))
    fy = y % 1
    wave = np.sin(2 * np.pi * (c.u * 26 + 1.2 * c.noise(8, rows, k=2) + .2 * np.floor(y % rows)))
    hem = smooth(.9, .97, fy)
    w, _, _ = _weave(c, 220, 220, lambda i, j: (i + j) % 2 == 0, slub=.15, k=3)
    h = .12 + fy * (.5 + .22 * wave) + .05 * w + .04 * hem
    base = _tone(c, "b4688a", "d890ac", 5) * (.5 + .45 * fy + .14 * wave * fy + .08 * w)[..., None]
    base = mix(base, rgb("f4dce4"), hem * .8)
    op = _cl(.72 + .2 * hem + .1 * w + .1 * smooth(.3, 0, fy))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .7), opacity=op, ids=hem)


def fabric_crewel(c):
    w, _, _ = _weave(c, 150, 150, lambda i, j: (i // 2 + j // 2) % 2 == 0, slub=.3, k=4)
    stems, petals, hearts = [], [], []
    r = c.rng(1)
    for i in range(3):
        for j in range(3):
            x, y = (i + .5 * (j % 2) + .2) / 3 + r.normal(0, .02), (j + .3) / 3 + r.normal(0, .02)
            for p in range(6):
                a = p * 1.047 + r.random() * .3
                for q in range(4):
                    off = (q - 1.5) * .12
                    petals.append((x + np.cos(a) * .022, y + np.sin(a) * .022, x + np.cos(a + off * .8) * .075, y + np.sin(a + off * .8) * .075, .0055, .0042, 1 - .12 * (q % 2), (i + j) % 3 / 3 + .1))
            hearts += [(x + dx, y + dy, x + dx, y + dy, .007, .007, 1) for dx, dy in r.normal(0, .009, (14, 2))]
            px, py = x, y + .03
            for k in range(1, 12):
                nx, ny = x + .06 * np.sin(k * .5), y + .03 + k * .021
                stems.append((px, py, nx, ny, .006, .006, .8))
                if k % 3 == 0:
                    s = 1 if k % 2 else -1
                    for t in (-.018, 0, .018):
                        stems.append((nx, ny, nx + s * .06, ny - .02 + t * (s * 1.0), .0045, .002, .85))
                px, py = nx, ny
    tag = np.zeros_like(c.u)
    st, pe, he = c.strokes(stems), c.strokes(petals, val=tag), c.strokes(hearts)
    twist = .75 + .25 * np.sin(2 * np.pi * (c.u + c.v) * 190)
    base = _tone(c, "cbbd9c", "e0d4b6", 7) * (.72 + .35 * w)[..., None]
    base = mix(base, rgb("47603a") * twist[..., None], smooth(.05, .3, st))
    wool = ramp(tag, [(0, "8c2c28"), (.45, "2c5a7a"), (.8, "b06a28")]) * (twist * (.55 + .5 * pe))[..., None]
    base = mix(base, wool, smooth(.05, .3, pe))
    base = mix(base, rgb("d8a828") * (.6 + .5 * he)[..., None], smooth(.05, .3, he))
    h = .25 * w + .35 * st + .55 * pe + .7 * he
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .92), ids=smooth(.05, .3, np.maximum(pe, he)))


def fabric_wrap_bandage(c):
    w, _, tone = _weave(c, 120, 120, lambda i, j: (i + j) % 2 == 0, slub=.55, k=5, gap=.85)
    h = np.zeros_like(c.u)
    base = _col(c, "6a5a44")
    top = np.zeros_like(c.u)
    for k, (a, b, ph, z) in enumerate(((1, 4, .13, .2), (-2, 5, .55, .38), (3, 4, .8, .56), (-1, 6, .3, .74))):
        t = (c.u * a + c.v * b + ph + .04 * c.fbm(4, k=10 + k)) % 1
        d = np.abs(t - .5)
        m = d < .33 + .02 * c.noise(60, k=20 + k)
        round_ = np.clip(1 - (d / .36) ** 4, 0, 1)
        zz = z + .16 * round_ + .05 * w
        col = ramp(_n01(c, 5, 30 + k), [(0, "a89778"), (1, "d6c8a8")]) * (.62 + .3 * w + .2 * round_)[..., None]
        fray = smooth(.29, .33, d)
        col = mix(col, rgb("7a6a50"), fray * .6)
        shadow = smooth(.45, .33, d) * ~m
        base = base * (1 - .3 * shadow * (zz > h))[..., None]
        mm = m & (zz > h)
        base = np.where(mm[..., None], col, base)
        top = np.where(mm, k / 3, top)
        h = np.where(mm, zz, h)
    grime = smooth(.0, .45, c.fbm(4, oct=6, k=6))
    base = mix(base, rgb("6e5636"), grime * .5)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .93), ids=top)


def fabric_sequin(c):
    n = 24
    y = c.v * n * 1.5
    j0 = np.floor(y).astype(int)
    h = np.full_like(c.u, .1)
    col_i = np.zeros(c.u.shape, int)
    base_t = np.zeros_like(c.u)
    mask = np.zeros_like(c.u)
    rnd = c.rng(1).random((36, n)).astype(F)
    for dj in (-1, 0, 1):
        j = j0 + dj
        x = c.u * n + .5 * (j % 2)
        i = np.floor(x).astype(int) % n
        dx, dy = (x % 1 - .5), (y - j - .5) / 1.5
        d = np.sqrt(dx ** 2 + dy ** 2) / .6
        tilt = rnd[j % 36, i]
        z = .4 + .3 * (dy + .5) + .12 * (tilt - .5) * dx * 2 - .12 * smooth(.3, 0, d)
        m = (d < 1) & (z > h)
        h = np.where(m, z, h)
        base_t = np.where(m, tilt, base_t)
        mask = np.where(m, 1 - smooth(.85, 1, d) * .5, mask)
        col_i = np.where(m, i, col_i)
    hole = smooth(.2, .12, np.abs(base_t - .5)) * 0
    base = ramp(base_t, [(0, "8a9ab0"), (.5, "c8ccd4"), (1, "e8dcc0")]) * (.55 + .5 * mask)[..., None]
    base = mix(_col(c, "202838"), base, smooth(0, .2, mask))
    metal = smooth(0, .2, mask)
    return dict(height=_cl(h + hole), base=_cl(base), rough=_cl(.12 + .25 * base_t + .6 * (1 - metal)), metal=metal.astype(F), ids=base_t)


def fabric_frogging(c):
    """Uniform front: looped cord closures and toggles over dense twill."""
    w, _, _ = _weave(c, 170, 170, lambda i, j: (i + j) % 4 < 2, slub=.1, k=6)
    segs = []
    n = 5
    for k in range(n):
        y = (k + .5) / n
        for s in (-1, 1):
            segs += [(.5, y, .5 + s * .24, y, .011, .011, 1)]
            for cx, rx, ry in ((.29, .055, .038), (.36, .032, .022)):
                segs += _segs_circle(.5 + s * cx, y, rx, ry, .009, 24)
            segs += _segs_circle(.5 + s * .25, y - .045, .022, .028, .007, 18) + _segs_circle(.5 + s * .25, y + .045, .022, .028, .007, 18)
    cord = c.strokes(segs)
    tog = np.zeros_like(c.u)
    for k in range(n):
        tog = np.maximum(tog, _dome(_disc(c, .5, (k + .5) / n, .05, .02)))
    twist = .5 + .5 * np.sin(2 * np.pi * (c.u * 130 + c.v * 130))
    m = smooth(.05, .3, cord)
    t = smooth(.02, .2, tog)
    base = _tone(c, "1e2c4a", "2e4066", 5) * (.7 + .4 * w)[..., None]
    base = mix(base, rgb("caa452") * (.5 + .35 * cord + .25 * twist)[..., None], m)
    base = mix(base, rgb("5a361c") * (.6 + .7 * tog)[..., None], t)
    h = .18 * w + m * (.3 + .3 * cord + .08 * twist)
    h = np.maximum(h, .4 + .6 * tog * t) * t + h * (1 - t)
    return dict(height=_cl(h), base=_cl(base), rough=mix(mix(.85, .45, m), .35, t), ids=_cl(m * .5 + t))


# ---------------- leather
def leather_painted_shield(c):
    g1, g2, _, _, _ = c.worley(75, k=1)
    grain = smooth(0, .3, g2 - g1)
    r = np.sqrt((c.u - .5) ** 2 + (c.v - .5) ** 2)
    a = np.arctan2(c.v - .5, c.u - .5)
    sun = smooth(.004, -.004, r - .13) + smooth(.004, -.004, r - (.2 + .16 * np.abs(np.cos(a * 6)) ** 5)) * (r > .16)
    ring = smooth(.012, .008, np.abs(r - .43))
    paint = _cl(sun + ring)
    flake_n = c.fbm(9, oct=7, gain=.65, k=2)
    loss = smooth(.1, .13, flake_n)
    wu = c.u + .02 * c.fbm(12, k=3)
    f1, f2, _, _, _ = c.worley(26, k=4, u=wu)
    crack = smooth(.06, .0, f2 - f1)
    leather = _tone(c, "4a2c18", "6e4626", 6) * (.85 + .15 * grain)[..., None]
    field = _tone(c, "1c3c5c", "2c5478", 4, 91)
    painted = mix(field, rgb("d8a838"), paint)
    painted = mix(painted, rgb("10202c"), crack * .6)
    keep = 1 - loss
    base = mix(leather, painted, keep)
    h = .4 + .05 * grain + keep * (.14 - .08 * crack + .06 * paint) + .03 * c.fbm(4, k=5)
    return dict(height=_cl(h), base=_cl(base), rough=mix(.62, .38, keep), ids=_cl(keep * (.5 + .5 * paint)))


def leather_cutwork(c):
    """Punched openwork leather over a red cloth backing."""
    n = 6
    dx, dy = _wrap(c.u * n - .37), _wrap(c.v * n - .37)
    a = np.arctan2(dy, dx)
    r = np.sqrt(dx ** 2 + dy ** 2)
    petal = smooth(.015, -.015, r - (.12 + .24 * np.abs(np.cos(2 * a)) ** 1.5)) * (r > .07)
    ex, ey = _wrap(c.u * n - .87), _wrap(c.v * n - .87)
    dia = smooth(.015, -.015, np.abs(ex) + np.abs(ey) - .2)
    hole = _cl(petal + dia)
    rim = _cl(c.blur(hole.astype(F), .006) * 2.2) * (1 - hole)
    g1, g2, _, _, _ = c.worley(95, k=1)
    grain = smooth(0, .3, g2 - g1)
    w, _, _ = _weave(c, 130, 130, lambda i, j: (i + j) % 2 == 0, slub=.3, k=2)
    dots = smooth(.05, .03, np.abs(r - .43)) * smooth(.6, .8, np.cos(a * 16))
    h = .65 + .05 * grain - .1 * rim - .1 * dots
    h = mix(h, .12 + .1 * w, hole)
    leather = _tone(c, "5a3a20", "8a5c34", 5) * (.85 + .15 * grain)[..., None]
    leather = mix(leather, rgb("2a180a"), _cl(rim * .7 + dots * .6))
    cloth = _col(c, "8a2024") * (.55 + .5 * w)[..., None]
    base = mix(leather, cloth, hole)
    return dict(height=_cl(h), base=_cl(base), rough=mix(.52, .92, hole), ids=hole)


# ---------------- metal
def metal_sabaton_lames(c):
    rows = 8
    bend = .7 * (1 - np.cos(2 * np.pi * c.u)) * .5
    y = c.v * rows + bend + .37
    fy = y % 1
    body = .2 + .55 * fy + .12 * smooth(.82, .95, fy) * smooth(1, .97, fy)
    keel = np.exp(-(_wrap(c.u - .5) / .03) ** 2)
    riv = np.zeros_like(c.u)
    for x in (.12, .88):
        riv = np.maximum(riv, _dome(np.sqrt((_wrap(c.u - x) / .022) ** 2 + ((fy - .55) / rows / .022) ** 2)))
    sc = c.scatter_scratches(600, .05, .0004, angle=.2, spread=.8, k=1)
    h = body + .08 * keel + .2 * riv - .015 * sc
    dirt = smooth(.22, .0, fy)
    base = _tone(c, "8e939a", "b6babe", 4)
    base = mix(base, rgb("3c3630"), dirt * .85)
    base = mix(base, rgb("d8dade"), _cl(smooth(.86, .97, fy) * .7 + sc * .4))
    base = mix(base, rgb("b89050"), smooth(.05, .3, riv))
    return dict(height=_cl(h), base=base, rough=_cl(.28 + .4 * dirt - .1 * keel + .12 * sc), metal=(1 - .5 * dirt).astype(F), ids=smooth(.05, .3, riv))


def metal_plated_mail(c):
    """Mail with rows of small rectangular plates worked into it."""
    n = 30
    y = c.v * n
    j = np.floor(y).astype(int)
    ring = np.zeros_like(c.u)
    for dj in (-1, 0, 1):
        jj = j + dj
        x = c.u * n + .5 * (jj % 2)
        d = np.sqrt((x % 1 - .5) ** 2 + ((y - jj - .5) * 1.15) ** 2)
        ring = np.maximum(ring, _dome((d - .5) / .17) * (.75 + .25 * (y - jj)).clip(0, 1))
    cols = 4
    px, py = _wrap(c.u * cols - .5), _wrap(c.v * 6 - .5)
    plate = smooth(.012, -.012, np.maximum(np.abs(px) - .39, (np.abs(py) - .3)))
    dome = _cl(1 - (px / .45) ** 2)
    riv = np.zeros_like(c.u)
    for sx in (-.28, .28):
        for sy in (-.19, .19):
            riv = np.maximum(riv, _dome(np.sqrt(((px - sx) / cols) ** 2 + ((py - sy) / 6) ** 2) / .0085))
    ridge = np.exp(-(px / .04) ** 2)
    h = mix(.1 + .4 * ring, .55 + .2 * dome + .1 * ridge + .15 * riv, plate)
    tar = smooth(-.05, .4, c.fbm(6, oct=6, k=2))
    base = mix(_col(c, "a8a49c"), _col(c, "8a8680"), 1 - ring)
    base = mix(base, _tone(c, "a4a6aa", "c4c6c8", 5), plate)
    base = mix(base, rgb("c49a54"), smooth(.05, .3, riv) * plate)
    base = mix(base, rgb("5a5044"), tar * (1 - ridge) * .5)
    base = base * (.5 + .5 * smooth(.0, .45, np.maximum(ring, plate)))[..., None] + .08
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.34 + .25 * tar), metal=np.ones_like(c.u), ids=plate)


def metal_clockwork(c):
    h = np.full_like(c.u, .08)
    base = _col(c, "3a3026")
    metal = np.zeros_like(c.u)
    r = c.rng(1)
    gears = [(.2, .22, .17, 22), (.62, .18, .2, 28), (.9, .5, .15, 18), (.4, .55, .22, 32), (.75, .78, .19, 24), (.14, .78, .14, 16), (.47, .9, .09, 12), (.08, .5, .08, 10), (.68, .47, .08, 11), (.95, .04, .09, 12)]
    for i, (x, y, R, teeth) in enumerate(gears):
        dx, dy = _wrap(c.u - x - .037), _wrap(c.v - y - .029)
        d, a = np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx)
        rim = R * (.9 + .1 * np.clip(2.5 * np.cos(a * teeth), -1, 1))
        spoke = (np.abs(np.sin(a * 2.5 + i)) < .014 / (d + .008)) 
        m = (d < rim) & ((d > R * .68) | (d < R * .25) | spoke) & (d > .012)
        z = .2 + .07 * i + .05 * smooth(R * .8, R * .74, d) + .06 * (d < R * .2)
        col = rgb(["c89c50", "b4764a", "a8a8a4", "d4b268"][i % 4]) * (.9 + .1 * np.sin(d * 420) + .08 * (d < R * .2))[..., None]
        shadow = smooth(R * 1.18, R * .95, d) * ~m
        base = base * (1 - .35 * shadow * (z > h))[..., None]
        mm = m & (z > h)
        base = np.where(mm[..., None], col, base)
        h = np.where(mm, z, h)
        metal = np.where(mm, 1.0, metal)
        hub = smooth(.014, .011, d)
        base = mix(base, rgb("d8d6d0"), hub)
        h = np.where(hub > .5, .95, h)
        metal = np.maximum(metal, hub)
    oil = smooth(.0, .4, c.fbm(7, oct=6, k=2))
    base = mix(base, base * .7, oil)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.36 - .18 * oil + .5 * (1 - metal)), metal=metal.astype(F), ids=metal.astype(F))


def metal_inscribed_bronze(c):
    """Bell-cast bronze: raised bands and rows of invented angular script."""
    r = c.rng(1)
    segs = []
    rows, per = 5, 16
    pts = [(x, y) for x in (0, .5, 1) for y in (0, .5, 1)]
    for j in range(rows):
        for i in range(per):
            x0, y0 = (i + .22) / per, (j + .28) / rows
            sx, sy = .56 / per, .44 / rows
            p = pts[r.integers(9)]
            for _ in range(4):
                q = pts[r.integers(9)]
                segs.append((x0 + p[0] * sx, y0 + p[1] * sy, x0 + q[0] * sx, y0 + q[1] * sy, .0042, .0042, 1))
                p = q
    glyph = c.strokes(segs)
    band = np.zeros_like(c.u)
    fy = (c.v * rows) % 1
    for y in (.08, .9):
        band = np.maximum(band, _dome((fy - y) / .06))
    cast = c.fbm(120, oct=2, k=2)
    h = .4 + .3 * glyph + .25 * band + .02 * cast + .05 * c.fbm(3, k=3)
    raised = _cl(smooth(.3, .9, glyph) + smooth(.3, .9, band))
    pat = smooth(-.1, .25, c.fbm(6, oct=7, gain=.62, k=4)) * (1 - raised)
    base = mix(_tone(c, "9a7440", "b8904e", 8), rgb("5a8a78"), pat * .8)
    base = mix(base, rgb("e0bc74"), raised * .85)
    return dict(height=_cl(h), base=base, rough=_cl(.5 - .25 * raised + .3 * pat), metal=(1 - .65 * pat).astype(F), ids=raised)


# ---------------- weapons
def weapon_tsuchime_cleaver(c):
    """Kitchen blade: hammer dimples, dark forge skin, bright ground edge."""
    d, _, did, _, _ = c.worley(15, 14, k=1, jitter=.7)
    dimple = _cl(1 - (d / .7) ** 2)
    zone = smooth(.52, .48, c.v + .02 * c.noise(5, k=2))
    edge = smooth(.68, .72, c.v) * smooth(.985, .96, c.v)
    line = .5 + .5 * np.sin(2 * np.pi * (c.v * 30 + 1.5 * c.fbm(3, 5, oct=4, k=3)))
    clad = smooth(.5, .54, c.v) * (1 - smooth(.66, .7, c.v))
    grind = c.fbm(3, 320, oct=2, k=4)
    h = .7 - .16 * dimple * zone - .35 * smooth(.7, .98, c.v) + .006 * grind
    base = mix(_col(c, "a4a8ac"), _tone(c, "646260", "86827c", 7), zone)
    base = base * (1 + .3 * dimple * zone * (did - .3) + .05 * grind * (1 - zone))[..., None]
    base = mix(base, mix(_col(c, "8a8c90"), rgb("cacccc"), line), clad)
    base = mix(base, rgb("dcdee0"), edge)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.3, .52 - .2 * dimple, zone) - .16 * edge), metal=np.ones_like(c.u), ids=zone)


def weapon_flame_blade(c):
    """Wave-edged blade with stepped ground facets. Tiles along U."""
    wave = .055 * np.sin(2 * np.pi * c.u * 6)
    d = (c.v - .5)
    half = .34 + wave * np.sign(d)
    t = np.abs(d) / half
    inside = smooth(1.02, .98, t)
    facet = np.where(t < .12, .9, np.where(t < .55, .8 - .15 * t, .73 - .9 * np.maximum(t - .55, 0)))
    h = mix(.1 + .02 * c.fbm(60, k=1), facet, inside)
    ridge = np.exp(-((t - .55) / .025) ** 2)
    grind = c.fbm(3, 300, oct=2, k=2)
    base = mix(_col(c, "9a9ea6"), rgb("cfd2d6"), smooth(.55, .9, t))
    base = mix(base, rgb("74767e"), smooth(.14, .1, t))
    base = base * (1 + .05 * grind)[..., None] + .1 * ridge[..., None]
    op = inside
    base = np.where((op > .1)[..., None], base, rgb("8a8c90"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.22 + .08 * grind + .15 * smooth(.14, .1, t)), metal=(op > .1).astype(F), opacity=op, ids=smooth(.55, .6, t) * inside)


def weapon_bow_serving(c):
    """Waxed cord serving over a many-strand string. Tiles along U."""
    serv = smooth(.3, .29, np.abs(c.v - .5))
    coil = _dome(_wrap(c.u * 46 + c.v * 1.0) / .52)
    strand = _dome(_wrap((c.v * 22 + c.u * 4)) / .5)
    nock = smooth(.035, .03, np.abs(c.v - .5))
    ncoil = _dome(_wrap(c.u * 120) / .5)
    h = mix(.15 + .3 * strand, .45 + .35 * coil, serv)
    h = mix(h, .75 + .15 * ncoil, nock)
    fuzz = c.noise(280, k=1)
    string = _tone(c, "8a7a56", "b4a47a", 8) * (.5 + .55 * strand + .1 * fuzz)[..., None]
    wrap_ = _tone(c, "22381e", "3a5630", 6, 92) * (.5 + .6 * coil + .12 * fuzz)[..., None]
    base = mix(string, wrap_, serv)
    base = mix(base, rgb("8a2a1e") * (.55 + .55 * ncoil)[..., None], nock)
    wax = smooth(-.1, .35, c.fbm(4, k=2))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.72 - .3 * wax), ids=_cl(serv * .5 + nock))


def weapon_flanged_mace(c):
    """Seven flanges rising from a spiked-rivet core, brass collars."""
    n = 7
    x = c.u * n + .5
    fx = np.abs(x % 1 - .5)
    prof = np.clip(1 - np.abs(c.v - .5) / .34, 0, 1)
    crown = np.minimum(1, prof * 2.2) * (.75 + .25 * np.abs(np.cos(c.v * np.pi * 6)) * smooth(.2, .45, np.abs(c.v - .5)) + .25 * smooth(.2, .1, np.abs(c.v - .5)))
    flange = smooth(.16, .1, fx) * crown
    bevel = smooth(.34, .1, fx) * crown
    collar = _dome((np.abs(c.v - .5) - .39) / .035)
    bead = _dome(_wrap(c.u * 56) / .5) * _dome((np.abs(c.v - .5) - .44) / .012)
    ham, _, _, _, _ = c.worley(30, k=1)
    h = .18 + .5 * flange + .2 * bevel + .4 * collar + .3 * bead - .04 * _cl(1 - ham)
    dirt = smooth(.0, .5, c.blur((bevel > .05).astype(F), .02)) * (bevel < .05) * (collar < .05)
    base = _tone(c, "76726c", "98948c", 7)
    base = mix(base, rgb("d0ccc4"), smooth(.3, .9, flange))
    base = mix(base, rgb("4a2c1c"), _cl(dirt * .7 + smooth(.0, .4, c.fbm(9, oct=6, k=2)) * .4 * (flange < .2)))
    br = smooth(.05, .3, np.maximum(collar, bead))
    base = mix(base, rgb("caa25a"), br)
    return dict(height=_cl(h), base=base, rough=_cl(.45 - .22 * flange + .25 * dirt - .1 * br), metal=(1 - .5 * dirt).astype(F), ids=br)


# ---------------- wood
def wood_deck_nailed(c):
    n = 7
    x = c.u * n + .37
    i = np.floor(x).astype(int) % n
    fx = x % 1
    r = c.rng(1)
    off, tone = r.random(n).astype(F)[i], r.random(n).astype(F)[i]
    y = (c.v * 2 + off) % 1
    gap = smooth(.012, .04, np.minimum(fx, 1 - fx)) * smooth(.002, .007, np.minimum(y, 1 - y))
    grain = (fx * 6 + 2.6 * c.fbm(7, 3, k=2) + off * 8) % 1
    late = smooth(.45, .9, grain) * smooth(1, .93, grain)
    splits = c.strokes([(a, b, a + r.normal(0, .004), b + .12, .0028, .0004, 1) for a, b in r.random((26, 2))])
    nail = np.zeros_like(c.u)
    ny = np.minimum(y, 1 - y) / 2
    for px in (.25, .75):
        nail = np.maximum(nail, smooth(1.1, .8, np.sqrt(((fx - px) / n / .011) ** 2 + ((ny - .025) / .011) ** 2)))
    halo = _cl(c.blur(nail.astype(F), .012) * 4) * (1 - nail)
    h = .1 + gap * (.5 + .08 * (tone - .5) - .05 * late + .1 * (fx - .5) * (tone - .5)) - .2 * splits + .08 * nail
    base = ramp(_cl(.2 + .6 * tone + .5 * c.fbm(30, 6, k=3)), [(0, "4e4438"), (1, "9c8a72")]) * (1 - .3 * late)[..., None]
    base = mix(base, rgb("6a3418"), halo * .8)
    base = mix(base, rgb("7c7872"), nail)
    base = base * ((.35 + .65 * gap) * (1 - .55 * splits))[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.78 - .25 * nail), metal=(nail * .6).astype(F), ids=nail)


def wood_worm_rot(c):
    """Punky log surface: insect galleries, exit holes, cubical rot."""
    grain = c.fbm(36, 4, oct=5, k=1, u=c.u + .03 * c.fbm(5, k=2))
    r = c.rng(3)
    segs = []
    for x, y in r.random((17, 2)):
        a = r.random() * 6.28
        for _ in range(22):
            a += r.normal(0, .5)
            nx, ny = x + np.cos(a) * .014, y + np.sin(a) * .014
            segs.append((x, y, nx, ny, .0065, .0065, 1))
            x, y = nx, ny
    gal = c.strokes(segs)
    hole = smooth(.2, .13, c.worley(30, k=4)[0]) * (c.noise(6, k=5) > .15)
    rot = smooth(.0, .12, c.fbm(3, oct=6, k=6))
    f1, f2, cid, _, _ = c.worley(20, 13, k=7, jitter=.6)
    cube = smooth(.1, .0, f2 - f1) * rot
    h = .6 + .14 * grain + rot * (-.08 + .1 * cid) - .22 * cube - .25 * gal - .35 * hole
    base = _tone(c, "7a5a34", "b08c58", 6) * (1 + .6 * grain)[..., None]
    base = mix(base, ramp(cid, [(0, "4a2612"), (1, "8a4a20")]), rot * .85)
    base = mix(base, rgb("d8bc88"), smooth(.05, .25, gal) * smooth(.8, .5, gal))
    base = mix(base, rgb("3a2814"), _cl(smooth(.5, .9, gal) * .7 + hole + cube * .8))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .9), ids=rot)


# ---------------- stone / architecture
def stone_stained_glass(c):
    nx, ny = 4, 6
    wu = c.u * nx + .37
    wv = c.v * ny + .37
    f1, f2, cid, dx, dy = c.worley(7, k=1, jitter=.8)
    col_x, col_y = np.abs(_wrap(wu)) / nx, np.abs(_wrap(wv * .5)) * 2 / ny
    a, b = (c.u + c.v) * 6 + .37, (c.u - c.v) * 6 + .37
    dia = np.minimum(np.abs(_wrap(a)), np.abs(_wrap(b))) / 8.5
    med = np.sqrt(_wrap(c.u * 2 - .5) ** 2 / 4 + _wrap(c.v * 2 - .5) ** 2 / 4)
    inmed = med < .15
    d = np.where(inmed, (f2 - f1) / 14, dia)
    d = np.minimum(d, np.abs(med - .15))
    d = np.minimum(d, np.abs(med - .075))
    lead = smooth(.0085, .006, d)
    pid = (np.floor(a + .5).astype(int) % 6 + 2 * (np.floor(b + .5).astype(int) % 6)) % 4
    pal = np.stack([rgb(k) for k in ("9ab4a0", "d8d0a8", "7a9ab0", "b8c0b0")])
    pal2 = np.stack([rgb(k) for k in ("a8201c", "1c48a0", "d89818", "1c7a4a", "6a2a80")])
    glass = np.where(inmed[..., None], pal2[(cid * 4.99).astype(int)], pal[pid])
    glass = np.where((inmed & (med < .075))[..., None], rgb("d8a020"), glass)
    wob = c.fbm(26, oct=3, k=2)
    glass = glass * (1 + .35 * wob)[..., None]
    base = mix(glass, rgb("5a5a58"), lead)
    h = .35 + .04 * wob * (1 - lead) + .35 * _dome(d / .0085) * lead
    em = glass * ((1 - lead) * (.35 + .25 * c.fbm(3, k=3)))[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=mix(.07, .55, lead), metal=(lead * 0).astype(F), emissive=_cl(em), ids=lead)


def stone_checker_floor(c):
    n = 6
    x, y = c.u * n + .37, c.v * n + .37
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    dark = (i + j) % 2 == 0
    fx, fy = x % 1, y % 1
    e = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy))
    joint = smooth(.014, .008, e)
    vein = smooth(.82, .99, 1 - np.abs(c.fbm(4, oct=6, k=1, u=c.u + .05 * c.fbm(6, k=2))))
    cloud = _n01(c, 8, 3)
    rnd = c.rng(4).random((n, n)).astype(F)[j % n, i % n]
    light = ramp(_cl(cloud * .7 + rnd * .3), [(0, "b4aa98"), (1, "e4dccc")])
    black = ramp(_cl(cloud * .7 + rnd * .3), [(0, "1e2224"), (1, "3c4446")])
    light = mix(light, rgb("7a6e60"), vein * .7)
    black = mix(black, rgb("b0b4b0"), vein * .65)
    base = np.where(dark[..., None], black, light)
    crack = smooth(.012, .0, np.abs(c.fbm(3, oct=7, gain=.6, k=5))) * smooth(.0, .3, c.noise(3, k=6))
    base = mix(base, rgb("4a4238"), _cl(joint + crack * .8))
    walk = smooth(-.1, .4, c.fbm(2, oct=6, k=7))
    base = mix(base, base * .8 + .06, walk * .5)
    h = .6 + .02 * (rnd - .5) - .25 * joint - .12 * crack - .05 * _cl(1 - e * 14)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.1 + .3 * walk + .55 * _cl(joint + crack)), ids=dark * 1.0)


def stone_thatch_roof(c):
    rows = 5
    y = c.v * rows + .37 + .06 * c.noise(26, 4, k=1)
    j = np.floor(y).astype(int) % rows
    fy = y % 1
    r = c.rng(2)
    segs = []
    for row in range(rows):
        for x in r.random(330):
            y0 = (row + r.uniform(.0, .55) - .37) / rows
            L = r.uniform(.45, .62) / rows
            segs.append((x, y0, x + r.normal(0, .008), y0 + L, .0026, .0018, r.uniform(.3, 1), r.random()))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    h = .1 + .45 * fy + .4 * s
    base = ramp(_cl(.55 * tag + .3 * c.fbm(9, k=3) + .25), [(0, "5a4420"), (.55, "a4843e"), (1, "d8bc74")]) * (.3 + .4 * smooth(.0, .35, fy) + .5 * s)[..., None]
    old = smooth(.0, .4, c.fbm(4, oct=6, k=4))
    base = mix(base, rgb("6e6656") * (.5 + .7 * s)[..., None], old * .6)
    ligger = _dome((fy - .42) / .035)
    spar = _dome(_wrap((c.u * 30 + (fy - .42) * 9)) / .1) * (np.abs(fy - .42) < .1)
    tie = np.maximum(ligger, spar * .9)
    base = mix(base, rgb("6a4c24") * (.55 + .6 * tie)[..., None], smooth(.05, .3, tie))
    return dict(height=_cl(h + .2 * tie), base=_cl(base), rough=np.full_like(c.u, .9), ids=smooth(.05, .3, tie))


# ---------------- ground
def ground_river_bed(c):
    h = np.full_like(c.u, .08)
    base = _tone(c, "4a3c26", "6e5a38", 30)
    r = c.rng(1)
    N = 420
    speck = c.fbm(90, oct=3, k=2)
    for i, (x, y) in enumerate(r.random((N, 2))):
        rx = r.uniform(.022, .06)
        d = _disc(c, x, y, rx, rx * r.uniform(.55, .9), r.random() * 3.14)
        z = .15 + .5 * i / N * .6 + .3 * _dome(d) * rx / .06
        m = (d < 1) & (z > h)
        col = rgb(["8a8478", "6a5a48", "9a7a54", "4e5654", "b0a48c", "7a4a34"][r.integers(6)]) * (.55 + .55 * _dome(d))[..., None]
        base = base * (1 - .2 * smooth(1.3, 1.0, d) * (d >= 1))[..., None]
        base = np.where(m[..., None], col, base)
        h = np.where(m, z, h)
    base = base * (1 + .35 * speck)[..., None]
    wu = c.u + .04 * c.fbm(5, k=3)
    wv = c.v + .04 * c.fbm(5, k=4)
    f1, f2, _, _, _ = c.worley(6, k=5, u=wu, v=wv)
    caust = smooth(.14, .0, f2 - f1)
    base = mix(base * np.array([.82, .95, .9], F), rgb("cfe0b0"), caust * .3)
    weed = smooth(.1, .3, c.fbm(5, oct=6, k=6))
    base = mix(base, rgb("34501e") * (1 + .5 * speck)[..., None], weed * .7)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.08 + .2 * weed), ids=smooth(.2, .35, h))


def ground_ash_bones(c):
    ash = c.fbm(9, oct=7, gain=.62, k=1)
    h = .25 + .18 * ash + .03 * c.noise(180, k=2)
    base = ramp(_cl(.5 + 1.1 * ash + .2 * c.noise(120, k=3)), [(0, "2c2a28"), (.5, "6a6660"), (1, "b0aca2")])
    r = c.rng(4)
    bones = []
    for x, y in r.random((16, 2)):
        a, L, w = r.random() * 3.14, r.uniform(.07, .17), r.uniform(.008, .013)
        ex, ey = x + np.cos(a) * L, y + np.sin(a) * L
        bones.append((x, y, ex, ey, w, w, .8))
        nx, ny = -np.sin(a) * w, np.cos(a) * w
        for px, py, sx in ((x, y, -1), (ex, ey, 1)):
            for s in (-1, 1):
                bones.append((px + s * nx, py + s * ny, px + s * nx * 1.1, py + s * ny * 1.1, w * 1.15, w * 1.15, 1))
    for x, y in r.random((5, 2)):
        for k in range(5):
            bones += _segs_circle(x + k * .026, y, .055 - .004 * k, .07 - .006 * k, .0055, 14, .75, 3.5, 5.9)
    b = c.strokes(bones)
    m = smooth(.05, .25, b)
    bury = smooth(.05, .3, c.fbm(5, oct=5, k=5))
    m = m * (1 - .8 * bury)
    ember = smooth(.2, .1, c.worley(38, k=6)[0]) * (c.noise(5, k=7) > .3) * (1 - m)
    h = h + .35 * b * (1 - .7 * bury) + .06 * ember
    coal = smooth(.1, .2, c.fbm(14, oct=5, k=8)) * (1 - m)
    base = mix(base, rgb("1e1a18"), coal * .85)
    base = mix(base, rgb("d8ccae") * (.65 + .4 * b)[..., None] * (1 + .25 * ash)[..., None], m)
    base = mix(base, rgb("e86418"), ember)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.95 - .3 * m), emissive=_cl(rgb("ff6a18") * ember[..., None]), ids=m)


def ground_swamp_reeds(c):
    peat = c.fbm(6, oct=7, gain=.6, k=11)
    water = smooth(.0, -.06, peat)
    h = mix(.28 + .3 * np.maximum(peat, 0), np.full_like(c.u, .2), water)
    base = mix(_tone(c, "2a2412", "4c4420", 12), rgb("161c12"), water)
    scum = (c.noise(230, k=2) > .5) * smooth(.0, .3, c.fbm(6, oct=5, k=3)) * water
    base = mix(base, rgb("6c8a24"), scum * .85)
    r = c.rng(5)
    segs = []
    for x, y in r.random((55, 2)):
        for _ in range(r.integers(7, 18)):
            a, L = -1.5708 + r.normal(0, .75), r.uniform(.03, .11)
            ox, oy = x + r.normal(0, .012), y + r.normal(0, .008)
            segs.append((ox, oy, ox + np.cos(a) * L, oy + np.sin(a) * L, .0038, .0008, r.uniform(.4, 1), r.random()))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    m = smooth(.02, .2, s)
    base = mix(base, ramp(tag, [(0, "445a20"), (.6, "7a8c34"), (1, "b4a058")]) * (.55 + .55 * s)[..., None], m)
    h = np.maximum(h, .35 + .6 * s * m)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.75, .04, water), .7, np.maximum(m, scum))), ids=m)


def ground_fern_carpet(c):
    soil = c.fbm(14, oct=6, k=1)
    r = c.rng(2)
    segs = []
    for x, y in r.random((60, 2)):
        a, bend, L = r.random() * 6.28, r.normal(0, .09), r.uniform(.13, .23)
        n, tag, v = 11, r.random(), r.uniform(.45, 1)
        px, py = x, y
        for k in range(n):
            a += bend
            nx, ny = px + np.cos(a) * L / n, py + np.sin(a) * L / n
            segs.append((px, py, nx, ny, .0026, .002, v, tag))
            leaf = .032 * (1 - k / n) + .006
            for s in (-1, 1):
                b = a + s * 1.15
                segs.append((nx, ny, nx + np.cos(b) * leaf, ny + np.sin(b) * leaf, .0052, .0008, v * .92, tag))
            px, py = nx, ny
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    m = smooth(.02, .2, s)
    base = _tone(c, "22170c", "46321c", 9) * (1 + .5 * soil)[..., None]
    base = mix(base, ramp(tag, [(0, "24481a"), (.5, "40701e"), (.85, "6c8a24"), (1, "8a5a20")]) * (.4 + .75 * s)[..., None], m)
    h = np.maximum(.2 + .15 * soil, .2 + .8 * s)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.9 - .25 * m), sss=(m * .5).astype(F), ids=m)


# ---------------- magic
def magic_vortex(c):
    dx, dy = c.u - .5, c.v - .5
    r = np.sqrt(dx ** 2 + dy ** 2)
    a = np.arctan2(dy, dx) / (2 * np.pi)
    fade = smooth(.49, .36, r)
    tw = a + r * 1.7
    n1 = c.fbm(7, 4, oct=5, k=1, u=tw % 1, v=r * 2)
    arms = (.5 + .5 * np.sin(2 * np.pi * (tw * 5 + .6 * n1))) ** 3
    core = np.exp(-(r / .07) ** 2)
    stars = smooth(.14, .06, c.worley(42, k=2)[0]) * (c.noise(9, k=3) > .1)
    e = _cl(fade * (arms * (.5 + 1.1 * _cl(.5 + n1))) * smooth(.04, .16, r) + core + stars * .9)
    base = ramp(e, [(0, "2e1c4a"), (.35, "4e2886"), (.7, "b048c8"), (1, "ffe6fa")])
    h = .4 + .2 * arms * fade - .3 * np.exp(-(r / .2) ** 2)
    return dict(height=_cl(h), base=base, rough=np.full_like(c.u, .18), emissive=_cl(rgb("c060ff") * (e ** 1.4)[..., None]), ids=_cl(arms * fade))


def magic_geode(c):
    wu = c.u + .03 * c.fbm(5, k=1)
    wv = c.v + .03 * c.fbm(5, k=2)
    zone = c.fbm(2, oct=5, k=3)
    inner = smooth(-.01, .03, zone)
    agate = np.sin(np.minimum(zone, 0) * 170)
    f1, f2, cid, dx, dy = c.worley(12, k=4, u=wu, v=wv)
    ang = np.arctan2(dy, dx)
    facet = np.floor((ang / (2 * np.pi) + cid) * 6) % 6
    pyr = _cl(1 - f1 * (1 + .18 * np.cos((ang + cid * 6) * 6)))
    crystal = ramp(_cl(.15 + .55 * cid + .09 * facet), [(0, "3a1456"), (.55, "8a48b0"), (1, "e8ccf4")]) * (.6 + .6 * pyr)[..., None]
    rock = ramp(_cl(.5 + .5 * agate), [(0, "5a4a40"), (.5, "b09a84"), (1, "e0d4c0")])
    grit = c.fbm(40, oct=4, k=5)
    out = smooth(-.14, -.1, -zone)
    rock = mix(rock, _tone(c, "4a443c", "746a5c", 14) * (1 + .5 * grit)[..., None], out)
    base = mix(rock, crystal, inner)
    h = mix(.6 + .02 * agate + out * (.2 * grit), .12 + .6 * pyr, inner)
    glow = inner * smooth(.6, 1, pyr)
    return dict(height=_cl(h), base=_cl(base), rough=mix(.45 + .4 * out, .06, inner), emissive=_cl(rgb("b070ff") * (glow * .55)[..., None]), sss=_cl(inner * .5), ids=inner)
