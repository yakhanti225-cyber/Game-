"""Batch 12: completes Wood (30) and Stone and Architecture (40)."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b7 import _cell, _grain
from mat_b8 import _polar
from mat_b10 import _warp, _net
from mat_b11 import _border


def _wood(c, along, across, k, dark, light, f=26):
    """Grain from local coordinates in UV units: rings, fibres, pores. Coordinates need not be periodic."""
    w = .35 * np.sin(along * 6.2832 + 5 * np.sin(across * 6.2832)) + .5 * c.fbm(4, k=k)
    ring = .5 + .5 * np.sin((across * f + w) * 6.2832)
    fib = c.noise(180, k=k + 1) * .5 + .5 * np.sin(across * 6.2832 * 143 + 6 * w)
    t = _cl(.2 + .6 * ring ** 2 + .16 * fib)
    return mix(rgb(light), rgb(dark), t[..., None] * np.ones(3, F)), .6 * (1 - ring ** 2) + .2 * fib


# ---------------- wood
def wood_oak_bark(c):
    """Old oak bark: long corky ridges that fork and rejoin over dark fissures."""
    wu = c.u + .03 * c.fbm(3, 4, oct=3, k=1)
    f = c.fbm(13, 3, oct=3, gain=.45, k=2, u=wu)
    ridge = _cl(1 - np.abs(f) * 3.2)
    fis = smooth(.5, .1, 1 - ridge)
    cork = smooth(.0, .5, 1 - ridge)
    cross = smooth(.09, 0, np.abs(c.fbm(16, 22, oct=3, k=3, u=wu))) * cork
    lay = c.fbm(30, 8, oct=5, gain=.6, k=4, u=wu)
    h = .1 + .6 * cork ** .8 + .18 * lay * cork - .12 * cross
    base = _tone(c, "5c5044", "8c7e6c", 7) * (.4 + .6 * cork + .35 * lay)[..., None]
    base = mix(base, rgb("6c3c24"), fis * .45)
    lich = smooth(.12, .3, c.fbm(9, oct=6, k=5)) * smooth(.5, .9, cork)
    base = mix(base, rgb("a4b094"), lich * .65)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .92), ids=cork)


def wood_pine_bark(c):
    """Pine bark: jigsaw plates built of thin exfoliating sheets, resin tears."""
    wu, wv = _warp(c, 5, .05, 1)
    f1, f2, cid, _, _ = c.worley(8, 5, k=3, u=wu, v=wv)
    e = f2 - f1
    plate = smooth(.04, .14, e)
    d = e + .28 * c.fbm(12, oct=4, k=4) + .2 * cid
    lev = d * 7
    step = np.floor(lev) + smooth(.0, .2, lev % 1)
    sh = smooth(.25, .0, lev % 1) * plate
    h = plate * (.25 + .07 * _cl(step / 7) * 7) + .03 * c.fbm(60, oct=3, k=5)
    tone = c.rng(6).random(12).astype(F)[np.clip(np.floor(lev), 0, 11).astype(int)]
    base = ramp(tone, [(0, "8c5434"), (.4, "a87450"), (.7, "987c68"), (1, "bc9478")]) * (.8 + .3 * c.fbm(26, k=7))[..., None]
    base = mix(rgb("2e1c14"), base, plate)
    base = base * (1 - .4 * sh)[..., None]
    f = c.worley(6, k=8)
    res = smooth(.12, .06, np.sqrt(f[3] ** 2 * 5 + _cl(np.abs(f[4])) ** 2 * .3)) * (f[2] > .68)
    base = mix(base, rgb("d89028"), res * .85)
    return dict(height=_cl(h + .08 * res), base=_cl(base), rough=_cl(.88 - .7 * res), sss=res * .6, ids=plate)


def wood_wicker(c):
    """Basketwork: split willow rods woven round upright stakes."""
    n, m = 10, 26
    x = c.u * n + .37
    y = c.v * m + .37
    j = np.floor(y).astype(int)
    fx, fy = _wrap(x), y % 1 - .5
    i = np.floor(x + .5).astype(int)
    s = np.cos(np.pi * (x + j))
    rod = _dome(fy / .54)
    zrod = .45 + .3 * s * (np.abs(s) ** .2) + .2 * rod
    stake = _dome(fx / .15)
    zst = .45 + .22 * stake
    top = (stake > 0) & (zst > zrod)
    r = c.rng(1)
    t = r.random((m, 40)).astype(F)[j % m, (np.floor(x / 2 + .5 * (j % 2))).astype(int) % 5]
    fib = c.noise(12, 200, k=2)
    base = ramp(t, [(0, "7c5430"), (.5, "a87c4c"), (1, "c8a470")]) * (.45 + .5 * rod + .12 * fib)[..., None] * (.75 + .3 * _cl(.5 + .5 * s))[..., None]
    base = np.where(top[..., None], rgb("8c6844") * (.5 + .55 * stake)[..., None], base)
    h = np.where(top, zst, zrod * smooth(0, .25, rod) + .05)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.62 + .1 * (1 - rod)), ids=top * 1.0)


def wood_marquetry(c):
    """Intarsia: eight-point stars of holly, walnut and cherry with string inlay."""
    x, y, i, j = _cell(c, 3, 3)
    r, a = _polar(x, y)
    k8 = np.floor(a / (np.pi / 4)).astype(int) % 8
    la = _wrap(a / (np.pi / 4)) * np.pi / 4
    star_d = r * np.cos(np.abs(la) - np.pi / 4 * 0) - .0
    q = a % (np.pi / 4) - np.pi / 8
    edge = .43 * np.cos(np.pi / 8 + .5) / np.cos(np.abs(np.pi / 8 - np.abs(q)) * -1 + np.pi / 8 + .5 - 0 * q)
    star = r < edge
    half = (q > 0).astype(int)
    diamond = (np.abs(np.abs(x) - .5) + np.abs(np.abs(y) - .5)) < .26
    frame = np.maximum(np.abs(x), np.abs(y)) > .465
    pid = np.select([star, diamond, frame], [k8 * 2 + half, 20 + (x > 0) * 1, 30], 24)
    ang = np.select([star, diamond, frame], [k8 * np.pi / 4 + np.pi / 8, np.pi / 4, 0], (i + j) % 2 * np.pi / 2)
    al, ac = (x * np.cos(ang) + y * np.sin(ang)) / 3, (-x * np.sin(ang) + y * np.cos(ang)) / 3
    cols = {"star0": ("b89468", "ecdcb4"), "star1": ("40281a", "6c4630"), "dia": ("6c2c1c", "a4553a"), "fr": ("2a1c14", "4a3424"), "bg": ("94683c", "c49460")}
    base = np.zeros((*c.u.shape, 3), F)
    hg = np.zeros_like(c.u)
    for m, (d, l), f in ((star & (half == 0), cols["star0"], 20), (star & (half == 1), cols["star1"], 28), (~star & diamond, cols["dia"], 24),
                         (~star & ~diamond & frame, cols["fr"], 30), (~star & ~diamond & ~frame, cols["bg"], 18)):
        b, h = _wood(c, al, ac + pid * .137, 1, d, l, f)
        base = np.where(m[..., None], b, base)
        hg = np.where(m, h, hg)
    P = pid.astype(F)
    gap = smooth(0, .5, c.blur(((P != np.roll(P, 1, 0)) | (P != np.roll(P, 1, 1))).astype(F), .0009) * 2)
    base = mix(base, rgb("1c120c"), gap * .7)
    sc = c.scatter_scratches(400, .06, .0004, k=5)
    return dict(height=_cl(.5 + .03 * hg - .12 * gap), base=_cl(base), rough=_cl(.24 + .08 * hg + .25 * gap + .1 * sc), ids=pid / 31)


def wood_log_wall(c):
    """Cabin wall: round hewn logs, checks along the grain, moss and clay chinking."""
    n = 5
    y = c.v * n + .37 + .06 * c.noise(3, 1, k=1)
    j = np.floor(y).astype(int) % n
    fy = y % 1 - .5
    log = _dome(fy / .47)
    m = smooth(.0, .12, log)
    ph = c.rng(2).random(n).astype(F)[j]
    al = c.fbm(3, 70, oct=3, k=3)
    adze = c.worley(26, 14, k=4)
    fac = adze[3] * .5 + adze[4] * .3
    chk = smooth(.05, .0, np.abs(c.fbm(4, 26, oct=3, k=5))) * smooth(.0, .3, c.fbm(4, 9, k=6)) * m
    kn = c.worley(7, 5, k=7, jitter=.5)
    kr = np.sqrt((kn[3] * 1.1) ** 2 + (kn[4] * .9) ** 2)
    knot = smooth(.1, .06, kr) * (kn[2] > .6)
    base = _tone(c, "6c5138", "9c7a54", 5) * (.42 + .55 * log + .22 * al + .1 * fac + .16 * (ph - .5))[..., None]
    base = mix(base, rgb("8c8478"), smooth(-.1, .4, c.fbm(4, k=8)) * .4 * m)
    base = mix(base, rgb("2c1c12"), _cl(chk * .85 + knot * .7))
    clay = c.fbm(40, oct=4, k=9)
    moss = smooth(-.05, .2, c.fbm(12, oct=5, k=10)) * (1 - m)
    fill = mix(_col(c, "a4947c") * (.85 + .3 * clay)[..., None], rgb("56682c") * (.8 + .5 * c.noise(200, k=11))[..., None], moss)
    base = mix(fill, base, m)
    h = mix(.16 + .05 * clay + .07 * moss, .15 + .7 * log + .03 * al + .05 * fac * log - .1 * chk, m)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .88), ids=m)


def wood_log_stack(c):
    """Split-stack ends: sawn log faces with rings, radial checks and bark rims."""
    f1, f2, cid, dx, dy = c.worley(7, 8, k=1, jitter=.28, offset_rows=.5)
    R = np.minimum(.45 + .1 * cid, f1 + (f2 - f1) / 2 + .0)
    rr = f1 * (1 + .06 * np.sin(np.arctan2(dy, dx) * 3 + cid * 20) + .06 * c.fbm(9, k=2))
    a = np.arctan2(dy, dx)
    face = smooth(R - .05, R - .075, rr)
    rim = smooth(R, R - .02, rr) * (1 - face)
    t = rr / R
    ring = .5 + .5 * np.sin(t * (34 + 26 * cid) + 2 * c.fbm(12, k=3))
    ck = smooth(.1, .02, np.abs(_wrap(a / 6.2832 * np.floor(3 + cid * 4) + cid * 7 + .04 * c.noise(24, k=4))) * t * 3) * smooth(.95, .5, t) * smooth(.02, .15, t)
    saw = .5 + .5 * np.sin((c.u * np.cos(cid * 6) + c.v * np.sin(cid * 6)) * 700)
    heart = smooth(.55, .35, t + .1 * c.fbm(12, k=5))
    base = ramp(cid, [(0, "a87c50"), (.5, "c89c68"), (1, "b48c70")]) * (.78 + .2 * ring + .05 * saw)[..., None]
    base = mix(base, rgb("8c5430"), heart * .4)
    base = mix(base, rgb("2c1a10"), ck * .85)
    bark = rgb("4c3a2c") * (.7 + .7 * _cl(.5 + c.noise(90, k=6)))[..., None]
    base = mix(np.broadcast_to(rgb("1c1410"), base.shape), mix(base, bark, _cl(rim) * (1 - face)), _cl(face + rim))
    h = face * (.6 + .3 * (cid * 7 % 1) + .03 * ring - .1 * ck) + rim * (.6 + .3 * (cid * 7 % 1) + .04)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .9), ids=face)


def wood_driftwood(c):
    """Wreck timber: silver, sand-etched grain, worm bores and barnacle colonies."""
    wv = c.v + .025 * c.fbm(3, 2, oct=3, k=1)
    g = c.fbm(3, 44, oct=4, gain=.65, k=2, v=wv)
    deep = smooth(.1, .35, g)
    f = c.worley(24, k=3)
    hole = smooth(.16, .1, f[0]) * (f[2] > .72) * smooth(-.1, .15, c.fbm(4, k=4))
    b = c.worley(30, k=5)
    zone = smooth(.06, .16, c.fbm(3, oct=4, k=6))
    R = .3 + .16 * b[2]
    cone = _cl(1 - b[0] / R) * zone * (b[2] > .18)
    a = np.arctan2(b[4], b[3])
    rib = .5 + .5 * np.sin(a * 11 + b[2] * 20)
    mouth = smooth(.36, .28, b[0] / R) * (cone > 0)
    bm = smooth(.0, .12, cone)
    base = _tone(c, "8c867c", "b8b0a4", 5) * (1 + .5 * g - .35 * deep)[..., None]
    base = mix(base, rgb("2a241e"), hole * .9)
    base = mix(base, rgb("d8d0c0") * (.68 + .35 * rib)[..., None], bm)
    base = mix(base, rgb("3c3834"), mouth)
    alg = smooth(.1, .3, c.fbm(8, oct=5, k=7)) * zone * (1 - bm)
    base = mix(base, rgb("4c5c30"), alg * .6)
    h = .35 + .2 * g - .1 * deep - .2 * hole + .5 * np.minimum(cone, .6) * (.85 + .15 * rib) - .22 * mouth
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .86), ids=bm)


def wood_peeling_paint(c):
    """Shutters: two generations of paint curling off grey boards."""
    n = 5
    x = c.u * n + .37
    i = np.floor(x).astype(int) % n
    fx = x % 1
    gap = smooth(.028, .012, np.minimum(fx, 1 - fx))
    ph = c.rng(1).random(n).astype(F)[i]
    g = c.fbm(48, 3, oct=4, k=2)
    p = c.fbm(7, 4, oct=6, gain=.6, k=3) + .22 * g - .12 * smooth(.12, .0, np.minimum(fx, 1 - fx))
    ck = c.worley(16, 6, k=4, u=c.u + .012 * c.fbm(20, k=5))
    crack = smooth(.07, 0, ck[1] - ck[0])
    top = smooth(-.06, -.045, p - .05 * crack)
    under = smooth(-.13, -.115, p) * (1 - top)
    curl = np.exp(-_cl(p + .05) / .025) * top
    base = _tone(c, "807668", "a89c8a", 6) * (1 + .4 * g + .2 * (ph - .5))[..., None]
    base = mix(base, rgb("c4b48c") * (.92 + .1 * g)[..., None], under)
    base = mix(base, _tone(c, "2c5c60", "44807c", 5, 61) * (1 - .35 * crack + .16 * curl)[..., None], top)
    base = mix(base, rgb("1c1814"), gap)
    h = .4 + .08 * g + .06 * under + top * (.12 + .1 * curl - .05 * crack) - .3 * gap
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.85, .42, top) + .2 * gap), ids=top)


def wood_linenfold(c):
    """Tudor linenfold panels: carved cloth folds in framed oak."""
    x, y, i, j = _cell(c, 4, 2)
    ax, ay = np.abs(x), np.abs(y)
    e = np.minimum(.5 - ax, (.5 - ay) * 2)
    frame = smooth(.105, .095, e)
    mould = _dome((e - .105) / .02) + .6 * _dome((e - .14) / .014)
    X = x / .34
    lim = .325 + .03 * np.cos(X * np.pi * 3)
    cloth = (ay < lim) & (np.abs(X) < 1)
    fold = np.abs(_wrap(X * 1.5 + .25) * 2) ** .8
    lay = .5 + .5 * np.cos(X * np.pi * 3)
    prof = .25 + .3 * lay + .12 * (1 - fold)
    hem = np.exp(-((lim - ay - .012) / .006) ** 2) * cloth
    al, ac = np.where(frame > .5, np.where(.5 - ax < (.5 - ay) * 2, c.v, c.u), c.v), np.where(frame > .5, np.where(.5 - ax < (.5 - ay) * 2, c.u, c.v), c.u)
    b, hg = _wood(c, al, ac + (i * 3 + j) * .21, 1, "3c2414", "74502e", 22)
    h = np.where(cloth, .25 + .6 * prof - .08 * hem, .22) * (1 - frame) + frame * .72 + .12 * _cl(mould) * (1 - frame) + .02 * hg
    peg = _dome(np.sqrt(((ax - .45) * 1) ** 2 + ((ay - .45 - .0) * 2) ** 2) / .022)
    occ = _cl(c.blur(h, .006) - h) * 4
    base = b * (.72 + .5 * h)[..., None]
    base = mix(base, rgb("1c100a"), _cl(occ) * .7)
    base = mix(base, rgb("a07444"), smooth(.7, 1, np.where(cloth, lay, 0)) * .35)
    base = mix(base, rgb("2c1a10"), smooth(0, .3, peg) * .6)
    return dict(height=_cl(h + .05 * peg), base=_cl(base), rough=_cl(.45 + .1 * hg), ids=frame)


def wood_coffer_ceiling(c):
    """Coffered ceiling: stepped beams, painted field, carved gilt rosettes."""
    x, y, i, j = _cell(c, 3, 3)
    m = np.maximum(np.abs(x), np.abs(y))
    st = .5 - m
    h = np.select([st < .09, st < .14, st < .19], [.92, .7, .5], .3).astype(F)
    h = h + .05 * _dome((st - .115) / .02) + .05 * _dome((st - .165) / .02)
    r, a = _polar(x, y)
    pet = np.zeros_like(r)
    for n, R, w, off in ((8, .25, .06, 0), (8, .17, .05, np.pi / 8), (5, .09, .035, 0)):
        q = _wrap((a + off) * n / 6.2832) * 6.2832 / n
        half = _cl(np.sin(np.pi * _cl(r / R) ** 1.3)) ** .7 * w
        d = np.abs(np.sin(q) * r)
        z = np.where((r < R) & (d < half), (.45 + .55 * (1 - r / R)) * (.55 + .45 * _dome(d / (half + 1e-5))) - .15 * smooth(.006, .001, d), 0)
        pet = np.maximum(pet, z * (.7 if n == 8 and R > .2 else 1))
    pet = np.maximum(pet, _dome(r / .035) * 1.05)
    egg = _dome(_wrap(np.where(np.abs(x) > np.abs(y), y, x) * 26) / .36) * (np.abs(st - .165) < .02)
    b, hg = _wood(c, np.where(np.abs(x) > np.abs(y), c.v, c.u), np.where(np.abs(x) > np.abs(y), c.u, c.v), 1, "3a2212", "6c4424", 24)
    fld = _tone(c, "1c3450", "2c5474", 9)
    wear = smooth(.05, .3, c.fbm(12, oct=5, k=5))
    star = smooth(.02, .012, np.abs(_wrap(x * 18)) * .06 + np.abs(_wrap(y * 18)) * .06) * (st > .2)
    fld = mix(fld, rgb("c8a050"), star * .7)
    base = np.where((st > .19)[..., None], mix(fld, b, wear * .6), b)
    base = base * (.7 + .35 * h)[..., None]
    gold = _cl(smooth(.05, .15, pet) + (egg > .1)) * (1 - .55 * wear * (pet < .5))
    base = mix(base, rgb("d8a848") * (.65 + .45 * _cl(pet + egg))[..., None], gold)
    return dict(height=_cl(h + .4 * pet + .05 * egg + .012 * hg), base=_cl(base), rough=_cl(mix(.55, .32, gold)), metal=(gold > .5).astype(F), ids=_cl(pet))


def wood_half_timber(c):
    """Timber framing: pegged posts, braces and rails over limewashed infill."""
    x, y, i, j = _cell(c, 2, 2)
    fl = np.where((i + j) % 2 == 0, x, -x)
    post = smooth(.075, .068, .5 - np.abs(x))
    rail = smooth(.075, .068, .5 - np.abs(y))
    dg = np.abs(fl - y * .95 + .05 * np.sin(y * 6)) * .72
    brace = smooth(.055, .048, dg)
    wob = .012 * c.fbm(6, k=1)
    w = np.maximum(np.maximum(post, rail), brace)
    ang = np.where(post > .5, np.pi / 2, np.where(rail > .5, 0, np.where((i + j) % 2 == 0, .8, -.8)))
    br = (post < .5) & (rail < .5)
    U, V = np.where(br, x / 2, c.u), np.where(br, y / 2, c.v)
    al, ac = U * np.cos(ang) + V * np.sin(ang), -U * np.sin(ang) + V * np.cos(ang)
    b, hg = _wood(c, al, ac + wob, 2, "34241a", "644832", 24)
    chk = smooth(.045, 0, np.abs(np.where(post > .5, c.fbm(30, 4, oct=3, k=4), c.fbm(4, 30, oct=3, k=5)))) * (brace * (1 - post) * (1 - rail) < .5)
    pl = c.fbm(9, oct=5, k=6)
    trowel = c.fbm(16, 7, oct=3, k=7)
    crack = smooth(.022, 0, np.abs(c.fbm(5, oct=5, k=8))) * smooth(.0, .25, c.fbm(3, k=9))
    infill = _tone(c, "c4b498", "e4d8c0", 4) * (.95 + .14 * pl)[..., None]
    near = np.exp(-c.edge_dist(w < .5) / .02) * (1 - w)
    infill = mix(infill, rgb("84705a"), _cl(near * .5 + crack * .7))
    peg = np.zeros_like(c.u)
    for px, py in ((.46, .46), (.46, -.46), (.4, .46), (.46, .4)):
        peg = np.maximum(peg, _dome(np.sqrt((np.abs(x) - abs(px)) ** 2 + (np.abs(y) - abs(py)) ** 2) / .012))
    base = mix(infill, b * (1 - .5 * chk)[..., None], w)
    base = mix(base, rgb("8c6c4c"), smooth(.05, .3, peg) * w)
    h = mix(.35 + .05 * pl + .03 * trowel - .05 * crack, .7 + .04 * hg - .09 * chk + .1 * peg, w)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.9, .74, w)), ids=w)


def wood_kumiko(c):
    """Lattice screen: hemp-leaf joinery of slim cypress slats, open behind."""
    n = 6
    H, A = np.zeros_like(c.u), np.zeros_like(c.u)
    r3 = np.sqrt(3)
    X, Y = c.u * n + .13, c.v * n * 2 / 2 + .21                  # affine triangular grid, tiles for integer n
    lines = [(X, 0.), (Y, np.pi / 2), (X + Y, np.pi / 4)]
    for k, (q, a) in enumerate(lines):
        d = np.abs(_wrap(q)) / n * (1 if k < 2 else 1 / 1.414)
        z = smooth(.0125, .0105, d) * (.92 + .02 * k)
        A = np.where(z > H, a, A)
        H = np.maximum(H, z)
    fx, fy = X % 1, Y % 1
    up = fx + fy > 1
    tx, ty = np.where(up, 1 - fx, fx), np.where(up, 1 - fy, fy)
    bc = np.stack([tx, ty, 1 - tx - ty])
    for k in range(3):                                         # thin leaf slats from each corner to the centroid
        d = np.abs(bc[k] - bc[(k + 1) % 3])
        g = d / n * (.707 if k == 0 else .447)
        m = (bc[(k + 2) % 3] >= np.minimum(bc[k], bc[(k + 1) % 3]))
        z = smooth(.0062, .0045, g) * .72
        A = np.where(z > H, k * 1.05 + .4, A)
        H = np.maximum(H, z)
    op = smooth(.1, .4, H)
    b, hg = _wood(c, (fx * np.cos(A) + fy * np.sin(A)) / n, (-fx * np.sin(A) + fy * np.cos(A)) / n, 2, "b08450", "e0bc88", 40)
    base = b * (.6 + .42 * H)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("a88458"))
    return dict(height=_cl(H + .02 * hg * op), base=_cl(base), rough=np.full_like(c.u, .55), opacity=op, ids=A / 3.2)


def wood_chip_carved(c):
    """Chip carving: six-petal rosettes and triangular nicks in pale lime wood."""
    x, y, i, j = _cell(c, 4, 4)
    r, a = _polar(x, y)
    cut = np.zeros_like(c.u)
    for k in range(6):                                         # petals = overlap of two arcs, V-cut
        b = k * np.pi / 3 + ((i + j) % 2) * np.pi / 6
        p, s = x * np.cos(b) + y * np.sin(b), -x * np.sin(b) + y * np.cos(b)
        L = .36
        hw = np.sqrt(np.clip(L ** 2 - (p - L / 2) ** 2, 0, None)) - np.sqrt(L ** 2 - (L / 2) ** 2)
        cut = np.maximum(cut, _cl((hw - np.abs(s)) / .05) * (p > 0) * (p < L))
    q = _wrap(a * 24 / 6.2832)
    cut = np.maximum(cut, _cl((.065 * (1 - np.abs(q) * 2) - np.abs(r - .4) * 1.0) / .03 * (r > .37)))
    cut = np.maximum(cut, _cl(1 - np.abs(r - .375) / .008) * .6)
    ex, ey = _wrap(c.u * 4 + .87), _wrap(c.v * 4 + .87)
    s4 = np.maximum(np.abs(ex), np.abs(ey))
    cut = np.maximum(cut, _cl((.16 - np.abs(ex) - np.abs(ey)) / .08) * (np.minimum(np.abs(ex), np.abs(ey)) > .012))
    gx = np.roll(cut, -1, 1) - np.roll(cut, 1, 1)
    b, hg = _wood(c, c.u, c.v, 1, "a87c4c", "dcb884", 26)
    base = mix(b, rgb("6c4422"), cut * .6) * (1 + .5 * np.clip(gx, -.3, .3))[..., None]
    pat = smooth(.0, .35, c.fbm(4, oct=5, k=3))
    base = mix(base, base * rgb("c89468"), pat * .6)
    return dict(height=_cl(.7 - .5 * cut + .02 * hg), base=_cl(base), rough=_cl(.5 + .15 * cut), ids=cut)


def wood_palm_trunk(c):
    """Palm trunk: spiralled leaf-base stubs with fibrous mesh between."""
    p, q = c.u * 6 + c.v * 6, c.u * 6 - c.v * 6
    fp, fq = (p + .37) % 1 - .5, (q + .37) % 1 - .5
    cid = c.rng(1).random((6, 6)).astype(F)[np.floor(p + .37).astype(int) % 6, np.floor(q + .37).astype(int) % 6]
    X, Y = (fp + fq), (fp - fq)                                # horizontal, vertical in the rhomb
    d = np.maximum(np.abs(fp), np.abs(fq))
    stub = smooth(.44, .36, d + .03 * c.fbm(20, k=2))
    lip = np.exp(-((Y + .34 - .45 * np.abs(X)) / .08) ** 2) * stub
    fib = c.fbm(16, 160, oct=3, k=3)
    vf = c.fbm(150, 14, oct=3, k=4)
    mesh = np.maximum(np.abs(np.sin((c.u + c.v) * 2 * np.pi * 70 + fib * 2)), np.abs(np.sin((c.u - c.v) * 2 * np.pi * 70 + fib * 2))) ** 4
    h = mix(.12 + .1 * mesh, .3 + .4 * _cl(.5 - Y * .7) + .16 * lip + .05 * vf, stub)
    base = mix(rgb("6c4828") * (.5 + .6 * mesh)[..., None], ramp(cid, [(0, "7c6c58"), (1, "a89478")]) * (.72 + .3 * vf + .3 * _cl(.5 - Y))[..., None], stub)
    base = mix(base, rgb("d0b890"), lip * .45)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .9), ids=stub)


def wood_living_weave(c):
    """Elven living wall: grown saplings plaited round each other, leaves at the joints."""
    n = 4
    H, T, B = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for k in range(n * 2):
        s = 1 if k % 2 else -1
        cx = (k + .5) / (2 * n) + s * .07 * np.sin(2 * np.pi * (c.v * 2 + k * .25)) + .012 * np.sin(2 * np.pi * (c.v * 5 + k * .37))
        w = .05 * (1 + .18 * np.sin(2 * np.pi * (c.v * 3 + k * .61)))
        d = _wrap(c.u - cx)
        z = _dome(d / w) * (.62 + .3 * np.sin(2 * np.pi * (c.v * 4 + k * .5 + .1)))
        up = z > H
        B = np.where(up, d / w, B)
        T = np.where(up, (k * .37) % 1, T)
        H = np.maximum(H, z)
    twist = c.fbm(9, 26, oct=4, k=2, u=c.u + .0 * T)
    lent = smooth(.1, .3, c.fbm(16, 60, oct=2, k=3))
    base = ramp(T, [(0, "5c5038"), (.5, "7c6c4c"), (1, "8c8468")]) * (.35 + .65 * H + .35 * twist)[..., None]
    base = mix(base, rgb("c0b490"), lent * .3)
    base = np.where((H < .03)[..., None], rgb("241e14"), base)
    r = c.rng(4)
    for _ in range(95):
        x, y, a, L = r.random(), r.random(), r.random() * 6.28, r.uniform(.022, .038)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        p, s = (dx * np.cos(a) + dy * np.sin(a)) / L, (-dx * np.sin(a) + dy * np.cos(a)) / L
        half = .3 * np.sin(np.pi * np.clip(p, 0, 1)) ** .8
        m = (np.abs(s) < half) & (p > 0) & (p < 1)
        v = smooth(.05, .01, np.abs(s))
        g = rgb(["4c7828", "6c9434", "8cac48"][r.integers(3)])
        base = np.where(m[..., None], mix(g * (.75 + .35 * _dome(s / (half + 1e-5)))[..., None], rgb("c8d890"), v * .5), base)
        H = np.where(m, .85 + .1 * _dome(s / (half + 1e-5)), H)
    return dict(height=_cl(H + .05 * twist * (H < .84)), base=_cl(base), rough=np.full_like(c.u, .74), sss=(H > .84) * .4, ids=T)


def wood_raden(c):
    """Black lacquer with mother-of-pearl vine inlay and gold dust drifts."""
    r = c.rng(1)
    nac = np.zeros_like(c.u)
    ln = []
    pts = []
    for k in range(5):
        x, y, a = r.random(), r.random(), r.random() * 6.28
        cv = r.choice([-1, 1]) * .16
        for q in range(46):
            nx, ny = x + np.cos(a) * .016, y + np.sin(a) * .016
            ln.append((x, y, nx, ny, .0017, .0017, 1))
            if q % 4 == 1:
                pts.append((nx, ny, a + (1 if q % 8 == 1 else -1) * 1.0, r.uniform(.03, .045)))
            x, y = nx, ny
            a += cv
            if q % 15 == 14:
                cv = -cv
    seg = np.zeros_like(c.u)
    for x, y, a, L in pts:
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        p, s = (dx * np.cos(a) + dy * np.sin(a)) / L, (-dx * np.sin(a) + dy * np.cos(a)) / L
        half = .27 * np.sin(np.pi * np.clip(p, 0, 1) ** .75)
        m = (np.abs(s) < half) & (p > .02) & (p < 1) & (np.abs(s) > .018)
        seg = np.where(m, a % 1 + .3 * (s > 0), seg)
        nac = np.maximum(nac, m * 1.0)
    for x, y in r.random((9, 2)):
        d, a = _polar(_wrap(c.u - x), _wrap(c.v - y))
        m = (d < .034 * (.62 + .38 * np.abs(np.cos(a * 2.5)))) & (np.abs(np.sin(a * 2.5)) * d > .0009) & (d > .007)
        nac = np.maximum(nac, m * 1.0)
        seg = np.where(m, np.floor(a / 1.2566) * .23 % 1, seg)
    gold = smooth(.15, .6, c.strokes(ln)) * (1 - nac)
    dust = smooth(.16, .1, c.worley(120, k=3)[0]) * smooth(.05, .5, c.fbm(3, oct=4, k=4) + .3 * c.worley(120, k=3)[2] - .1)
    gold = _cl(gold + dust)
    f = c.worley(20, k=5)
    craq = smooth(.02, 0, f[1] - f[0]) * smooth(.1, .3, c.fbm(3, k=6)) * (1 - nac)
    ir = _cl(.5 + .5 * np.sin(seg * 11 + 9 * c.fbm(9, 26, oct=3, k=7)))
    pearl = ramp(ir, [(0, "78c8b8"), (.35, "a8d8e8"), (.65, "e8d8f0"), (1, "f0b8c8")])
    base = _tone(c, "2a1816", "3c2220", 3)
    base = mix(base, rgb("6c4838"), craq * .5)
    base = mix(base, rgb("dcac50"), gold)
    base = mix(base, pearl, nac)
    return dict(height=_cl(.5 + .05 * nac + .05 * gold - .05 * craq), base=_cl(base), rough=_cl(.08 + .06 * nac + .2 * gold + .3 * craq), metal=(gold > .5).astype(F), ids=nac)


# ---------------- stone
def _stone(c, a, b, k, f=7, amt=.35):
    s = c.fbm(f, oct=6, gain=.6, k=k)
    return _tone(c, a, b, f, k + 50) * (1 + amt * s)[..., None], s


def stone_cosmati(c):
    """Cosmatesque floor: interlaced marble bands round porphyry discs, tesserae infill."""
    x, y, i, j = _cell(c, 2, 2)
    r, a = _polar(x, y)
    ex, ey = _wrap(c.u * 2 + .87), _wrap(c.v * 2 + .87)
    r2, a2 = _polar(ex, ey)
    disc, d2 = r < .2, r2 < .12
    band = ((r > .22) & (r < .285)) | ((r2 > .14) & (r2 < .205)) | (np.maximum(np.abs(x), np.abs(y)) > .47)
    s = 30
    tu, tv = c.u * s, c.v * s
    tri = ((tu % 1) + (tv % 1)) > 1
    chk = (np.floor(tu) + np.floor(tv)).astype(int) % 2
    tw = a * 24 / 6.2832
    tid = np.where((r > .285) & (r < .345), 5 + np.floor(tw).astype(int) % 2, chk * 2 + tri)
    pal = np.stack([rgb(k) for k in ("7c2c2c", "e0d8c4", "2c4c3c", "d8b468", "e4dccc", "2c4c3c", "d8b468")])
    vr = c.rng(1).uniform(.8, 1.15, (s, s)).astype(F)[np.floor(tv).astype(int) % s, np.floor(tu).astype(int) % s]
    base = pal[tid] * vr[..., None]
    g = np.minimum(np.minimum(tu % 1, 1 - tu % 1), np.minimum(tv % 1, 1 - tv % 1))
    g = np.minimum(g, np.abs((tu % 1) + (tv % 1) - 1) * .7)
    fl = c.noise(110, k=2)
    por = np.where((i + j)[..., None] % 2 == 0, rgb("6c2430"), rgb("2c5444")) * (1 + .35 * smooth(.3, .6, fl))[..., None]
    base = np.where(disc[..., None], por, base)
    base = np.where(d2[..., None], rgb("c8a050") * (1 + .16 * fl)[..., None], base)
    vn = smooth(.03, 0, np.abs(c.fbm(7, oct=5, k=3)))
    base = np.where(band[..., None], rgb("e0dccf") * (1 - .22 * vn)[..., None], base)
    solid = disc | d2 | band
    ed = np.minimum.reduce([np.abs(r - .21), np.abs(r2 - .13), np.abs(r - .285), np.abs(r2 - .205), np.abs(np.maximum(np.abs(x), np.abs(y)) - .47), np.abs(r - .345)])
    joint = np.maximum(smooth(.11, .05, g) * ~solid, smooth(.008, .004, ed))
    lost = (vr < .83) & ~solid
    base = mix(base, rgb("6c6254"), _cl(joint * .85 + lost * .9))
    return dict(height=_cl(.6 - .16 * joint - .14 * lost + .03 * vr), base=_cl(base), rough=_cl(.2 + .55 * joint + .5 * lost), ids=solid * 1.0)


def stone_travertine(c):
    """Travertine slabs: bedded voids, some still filled, soft band colours."""
    n = 3
    wv = c.v + .015 * c.fbm(3, 5, k=1)
    band = c.fbm(1, 18, oct=5, gain=.6, k=2, v=wv)
    f = c.worley(26, 70, k=3, v=wv)
    void = smooth(.36, .2, f[0] - .15 * smooth(0, .4, band)) * (f[2] > .6) * smooth(-.15, .15, c.fbm(4, 14, k=4))
    big = smooth(.17, .22, c.fbm(9, 34, oct=4, k=5))
    hole = _cl(void + big)
    fill = hole * (c.fbm(3, k=6) > .12)
    x, y, i, j = _cell(c, 2, 2, stagger=True)
    jt = smooth(.012, .006, np.minimum(.5 - np.abs(x), .5 - np.abs(y)))
    tn = c.rng(7).uniform(.92, 1.06, (2, 2)).astype(F)[j, i]
    base = ramp(_cl(.5 + 1.1 * band), [(0, "b89c78"), (.5, "d4bf9c"), (1, "e8dcc4")]) * tn[..., None]
    base = mix(base, rgb("6c5438"), hole * (1 - .6 * (fill > 0)) * .8)
    base = mix(base, rgb("6c5c48"), jt * .7)
    h = .6 + .04 * band - .35 * hole * (1 - .75 * (fill > 0)) - .15 * jt
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.35 + .45 * hole + .3 * jt), ids=hole)


def stone_flint_flushwork(c):
    """Knapped flint set in pale tracery: glassy black faces, white rinds, lime mortar."""
    x, y, i, j = _cell(c, 2, 2)
    r, a = _polar(x, y)
    q = np.minimum(np.sqrt((np.abs(x) - .17) ** 2 + y ** 2), np.sqrt(x ** 2 + (np.abs(y) - .17) ** 2)) - .2
    trac = _cl(smooth(.035, .028, np.abs(q)) + smooth(.05, .043, .5 - np.maximum(np.abs(x), np.abs(y))))
    wu, wv = _warp(c, 14, .01, 1)
    f = c.worley(20, k=3, u=wu, v=wv)
    e = f[1] - f[0]
    face = smooth(.1, .22, e)
    rind = smooth(.34, .16, e) * face * (f[2] > .35)
    con = .5 + .5 * np.sin(np.sqrt((f[3] - .4) ** 2 + (f[4] + .3) ** 2) * 34 + f[2] * 6)
    tone = ramp(f[2], [(0, "30343c"), (.4, "4c5058"), (.75, "68645c"), (1, "3c3a40")]) * (.85 + .2 * con)[..., None]
    fl = mix(tone, rgb("d8d4c8"), rind * .8)
    mort = _tone(c, "b0a48c", "ccc0a8", 20) * (.9 + .25 * c.noise(130, k=4))[..., None]
    wall = mix(mort, fl, face)
    ls, s = _stone(c, "c4b490", "e0d4b4", 5, 9, .2)
    base = mix(wall, ls, trac)
    h = mix(.3 + .04 * c.noise(130, k=4) * (1 - face) + face * (.12 + .05 * con + .12 * f[2]), .62 + .05 * s, trac)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.9, .16 + .5 * rind, face), .82, trac)), ids=_cl(trac + .5 * face))


def stone_herringbone_brick(c):
    """Floor of thin bricks laid herringbone, edges rounded by feet, sand in joints."""
    n = 12
    X, Y = c.u * n + .37, c.v * n + .37
    ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int)
    fx, fy = X % 1, Y % 1
    k = (ix - iy) % 4                                          # 2:1 bricks
    horiz = k < 2
    lx = np.where(horiz, np.where(k == 0, fx, fx + 1), fx)
    ly = np.where(horiz, fy, np.where(k == 3, fy, fy + 1))
    W, HH = np.where(horiz, 2, 1), np.where(horiz, 1, 2)
    e = np.minimum(np.minimum(lx, W - lx), np.minimum(ly, HH - ly))
    bx, by = np.where(horiz & (k == 1), ix - 1, ix), np.where(~horiz & (k == 2), iy - 1, iy)
    rn = c.rng(1).random((n, n)).astype(F)[by % n, bx % n]
    rn2 = c.rng(2).random((n, n)).astype(F)[by % n, bx % n]
    e = e + .03 * c.fbm(30, k=3)
    b = smooth(.035, .16, e)
    st = c.fbm(30, oct=5, gain=.6, k=4)
    wear = smooth(-.1, .35, c.fbm(3, oct=3, k=5))
    base = ramp(rn, [(0, "7c3c2c"), (.4, "a0543a"), (.75, "b4704c"), (1, "6c4038")]) * (1 + .4 * st)[..., None]
    base = mix(base, rgb("c89c7c"), wear * .3 * b)
    sand = _tone(c, "8c7c60", "b0a080", 30) * (1 + .2 * c.noise(200, k=6))[..., None]
    base = mix(sand, base, smooth(.02, .08, e))
    chip = smooth(.25, .4, c.fbm(26, k=7)) * smooth(.3, .1, e)
    return dict(height=_cl(.2 + b * (.4 + .14 * rn2 + .08 * st) - .12 * chip), base=_cl(base), rough=_cl(.86 - .18 * wear * b), ids=rn)


def stone_vermiculated(c):
    """Palace base course: chamfered blocks cut with worm-track rustication."""
    x, y, i, j = _cell(c, 3, 4, stagger=True)
    e = np.minimum((.5 - np.abs(x)) / 3, (.5 - np.abs(y)) / 4)
    joint = smooth(.007, .003, e)
    cham = smooth(.004, .028, e)
    marg = smooth(.04, .043, e)
    f = c.fbm(17, oct=2, k=1, u=c.u + .012 * c.noise(24, k=2), v=c.v + .012 * c.noise(24, k=3))
    worm = smooth(.02, .09, np.abs(f)) * marg
    pit = smooth(.3, .1, c.worley(110, k=4)[0])
    st, s = _stone(c, "9c9078", "c4b89c", 5, 8, .3)
    tn = c.rng(6).uniform(.86, 1.08, (4, 3)).astype(F)[j, i]
    deep = marg * (1 - worm)
    base = st * tn[..., None]
    base = mix(base, rgb("4c4236"), _cl(deep * .7 + joint * .8))
    streak = smooth(.05, .4, c.fbm(26, 2, oct=4, k=7)) * smooth(-.1, .3, c.fbm(4, k=8))
    base = mix(base, rgb("5c564c"), streak * .4)
    h = .1 + .4 * cham + .25 * worm * marg - .1 * marg + .04 * s - .04 * pit * deep
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .88), ids=worm)


def stone_blind_tracery(c):
    """Rose-window relief: twelve-petal tracery with cusps, carved shallow in limestone."""
    x, y, i, j = _cell(c, 2, 2)
    r, a = _polar(x, y)
    d = np.minimum.reduce([np.abs(r - .47), np.abs(r - .13), np.abs(r - .31) + .004])
    q = _wrap(a * 12 / 6.2832) * 6.2832 / 12
    d = np.minimum(d, np.where((r > .13) & (r < .31), np.abs(np.sin(q + np.pi / 12 - np.pi / 6 * (q > 0))) * r, 9))
    lx, ly = r * np.cos(q) - .39, r * np.sin(q)
    d = np.minimum(d, np.abs(np.sqrt(lx ** 2 + ly ** 2) - .066))
    q6 = _wrap(a * 6 / 6.2832) * 6.2832 / 6
    d = np.minimum(d, np.abs(np.sqrt((r * np.cos(q6) - .075) ** 2 + (r * np.sin(q6)) ** 2) - .034))
    px, py = r * np.cos(q) - .255, r * np.sin(q)
    d = np.minimum(d, np.where(px > 0, np.abs(np.sqrt(px ** 2 + py ** 2) - .056), 9))
    ex, ey = _wrap(c.u * 2 + .87), _wrap(c.v * 2 + .87)
    er = np.minimum(np.sqrt((np.abs(ex) - .052) ** 2 + ey ** 2), np.sqrt(ex ** 2 + (np.abs(ey) - .052) ** 2))
    d = np.minimum(d, np.where(r > .47, np.abs(er - .055), 9))
    d = np.minimum(d, .5 - np.maximum(np.abs(x), np.abs(y)) + .004)
    bar = _cl(1 - d / .02)
    prof = smooth(0, .35, bar) * .6 + smooth(.55, .75, bar) * .4
    st, s = _stone(c, "a89c84", "d0c4aa", 2, 9, .28)
    occ = _cl(c.blur(prof, .008) - prof)
    base = mix(st, rgb("5c5242"), _cl(occ * 1.4))
    soot = smooth(.05, .4, c.fbm(5, oct=5, k=4)) * (1 - prof)
    base = mix(base, rgb("48423a"), soot * .4)
    chip = smooth(.28, .36, c.fbm(18, k=6)) * prof
    return dict(height=_cl(.2 + .6 * prof - .2 * chip + .05 * s), base=_cl(base), rough=np.full_like(c.u, .86), ids=prof)


def stone_encaustic(c):
    """Medieval inlaid floor tiles: clay slip lions-foot scrolls, worn glaze, skewed set."""
    n = 6
    x, y, i, j = _cell(c, n, n)
    r = c.rng(1)
    rot = r.normal(0, .015, (n, n)).astype(F)[j, i]
    x, y = x - y * rot, y + x * rot
    kind = (i + j) % 2
    qx = np.where(kind == 0, x, np.where((i % 2) == 0, x + .5, x - .5))
    qy = np.where(kind == 0, y, np.where((j % 2) == 0, y + .5, y - .5))
    R, A = _polar(qx, qy)
    # kind 0: fleur cross
    ax, ay = np.abs(x), np.abs(y)
    u, v = np.maximum(ax, ay), np.minimum(ax, ay)
    fl = (np.sqrt(((u - .27) / .13) ** 2 + (v / .06) ** 2) < 1) | (np.abs(np.sqrt((u - .24) ** 2 + (v - .12) ** 2) - .07) < .022) | ((np.abs(u - .15) < .018) & (v < .09)) | (np.sqrt(x * x + y * y) < .055)
    fl |= np.abs(np.abs(ax - ay) + 0) * 0 + np.sqrt((ax - .37) ** 2 + (ay - .37) ** 2) < .06
    # kind 1: quarter circles forming a large ring across four tiles
    rg = (np.abs(R - .82) < .035) | (np.abs(R - .55) < .035) | ((np.abs(R - .685) < .075) & (np.abs(_wrap(A * 24 / 6.2832)) < .26)) | ((R < .38) & (np.abs(_wrap(A * 8 / 6.2832)) < .3 * (1 - R / .4) + .05) & (R > .08))
    pat = np.where(kind == 0, fl, rg).astype(F)
    pat = c.blur(pat, .0012)
    pat = smooth(.35, .65, pat + .12 * c.fbm(50, k=2))
    e = .5 - np.maximum(np.abs(x), np.abs(y))
    jt = smooth(.022, .01, e)
    tn = r.uniform(.8, 1.12, (n, n)).astype(F)[j, i]
    wear = smooth(-.02, .3, c.fbm(3, oct=4, k=3) + .3 * c.fbm(20, k=4))
    body = _tone(c, "7c2c1c", "a0482c", 9)
    slip = _tone(c, "c89848", "e4c078", 9, 61)
    base = mix(body, slip, pat) * tn[..., None]
    base = mix(base, base * .8 + .12, wear)
    crz = smooth(.03, 0, c.worley(60, k=5)[1] - c.worley(60, k=5)[0]) * (1 - wear)
    base = base * (1 - .2 * crz)[..., None]
    base = mix(base, rgb("5c5244"), jt * .9)
    tilt = r.normal(0, .04, (n, n)).astype(F)[j, i] * x + r.normal(0, .04, (n, n)).astype(F)[i, j] * y
    return dict(height=_cl(.55 + tilt + .05 * (tn - 1) + .02 * pat - .05 * wear - .25 * jt), base=_cl(base), rough=_cl(.25 + .45 * wear + .5 * jt), ids=pat)


def stone_cyclopean(c):
    """Polygonal masonry: huge pillowed blocks fitted without mortar, pry bosses left."""
    f1, f2, cid, dx, dy = c.worley(4, 5, k=1, jitter=.85, u=c.u + .012 * c.fbm(5, k=2), v=c.v + .012 * c.fbm(5, k=3))
    e = _border(c, f1, f2, 9)
    pil = smooth(0, .3, e) ** .55
    jt = smooth(.022, .004, e)
    boss = np.maximum(_dome(np.sqrt((dx - .13) ** 2 + (dy - .2) ** 2) / .05), _dome(np.sqrt((dx + .13) ** 2 + (dy - .2) ** 2) / .05)) * (cid > .6)
    peck = c.worley(80, k=4)[0]
    st, s = _stone(c, "6c6c68", "a09c92", 5, 6, .35)
    base = st * ramp(cid, [(0, "d8d4cc"), (.5, "f0ece4"), (1, "f8e8d4")]) * (.72 + .32 * pil)[..., None]
    base = mix(base, rgb("28261f"), jt * .85)
    lich = smooth(.15, .28, c.fbm(11, oct=6, k=7)) * pil
    base = mix(base, np.where((c.fbm(4, k=8) > 0)[..., None], rgb("c0b888"), rgb("d0d0c0")), lich * .6)
    moss = smooth(.0, .25, c.fbm(8, oct=5, k=9)) * smooth(.14, .02, e)
    base = mix(base, rgb("566430"), moss * .75)
    return dict(height=_cl(.1 + .62 * pil + .08 * s + .16 * boss - .04 * smooth(.4, .1, peck)), base=_cl(base), rough=np.full_like(c.u, .88), ids=cid)


def stone_reticulatum(c):
    """Roman net-work: small tufa lozenges on edge, brick bonding course."""
    a, b = (c.u + c.v) * 9 + .37, (c.u - c.v) * 9 + .14
    fa, fb = a % 1 - .5, b % 1 - .5
    ia, ib = np.floor(a).astype(int), np.floor(b).astype(int)
    rn = c.rng(1).random((9, 9)).astype(F)[ia % 9, ib % 9]
    d = np.maximum(np.abs(fa), np.abs(fb)) + .03 * c.fbm(40, k=2)
    blk = smooth(.45, .37, d)
    por = smooth(.3, .1, c.worley(90, k=3)[0]) * (c.worley(90, k=3)[2] > .4)
    st = c.fbm(26, oct=5, gain=.6, k=4)
    col = ramp(rn, [(0, "8c7454"), (.45, "b09468"), (.8, "a08c78"), (1, "6c6458")]) * (1 + .4 * st - .35 * por)[..., None]
    y = _wrap(c.v + .2)
    crs = np.abs(y) < .085
    by = y / .0567 + 1.5
    bj = np.floor(by).astype(int)
    bx = c.u * 7 + .5 * (bj % 2) + .2
    be = np.minimum(np.minimum(by % 1, 1 - by % 1) * .0567, np.minimum(bx % 1, 1 - bx % 1) / 7)
    bb = smooth(.004, .009, be + .001 * st)
    bt = c.rng(5).random((8, 7)).astype(F)[bj % 8, np.floor(bx).astype(int) % 7]
    col2 = ramp(bt, [(0, "8c4430"), (1, "b46c4c")]) * (1 + .3 * st)[..., None]
    mort = _tone(c, "a89c84", "c4b89c", 14, 61) * (1 + .16 * c.noise(150, k=6))[..., None]
    m = np.where(crs, bb, blk)
    base = mix(mort, np.where(crs[..., None], col2, col), m)
    lost = (rn > .93) & ~crs
    h = np.where(crs, .3 + .35 * bb, .3 + blk * (.28 + .16 * rn - .08 * por)) + .05 * st - .4 * lost * blk
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .92), ids=crs * 1.0)


def stone_egg_dart(c):
    """Classical mouldings: egg-and-dart, bead-and-reel, dentils and wave scroll in courses."""
    n = 2
    y = (c.v * n + .37) % 1
    H = np.full_like(c.u, .3)
    x = _wrap(c.u * 8 + .2)
    # egg and dart: y 0-.34
    ey = (y - .15) / .15
    egg = _dome(np.sqrt((x / .24) ** 2 + ((ey + .1) / .85) ** 2))
    shell = _dome((np.sqrt((x / .35) ** 2 + ((ey + .1) / 1.08) ** 2) - 1) / .12) * (ey < .75)
    dart = _cl(1 - np.abs(np.abs(x) - .5) / (.05 + .05 * _cl(ey))) * (np.abs(ey) < .95)
    z1 = .25 + .5 * egg + .3 * shell + .25 * dart
    # bead and reel .36-.45
    bx = _wrap(c.u * 24 + .1)
    by = (y - .405) / .04
    bead = _dome(np.sqrt((bx / .34) ** 2 + by ** 2))
    reel = _dome(by / .9) * (np.abs(np.abs(bx) - .43) < .03)
    z2 = .3 + .42 * np.maximum(bead, .8 * reel)
    # dentils .48-.66
    dx = np.abs(_wrap(c.u * 16 + .3))
    z3 = .3 + .45 * smooth(.32, .29, dx) * (np.abs(y - .57) < .075)
    # running dog .7-.96
    wx = _wrap(c.u * 6 + .45)
    r, a = _polar(wx * 1.0, (y - .83) * 2.6)
    sp = np.abs(_wrap((r * 5.2 - a / 6.2832)))
    z4 = .34 + .3 * smooth(.3, .2, sp) * (r < .42) * smooth(0, .03, r) + .3 * smooth(.02, .012, np.abs(y - .945))
    H = np.select([y < .33, y < .455, y < .67, y < .97], [z1, z2, z3, z4], .8)
    fil = np.max([smooth(.013, .009, np.abs(y - q)) for q in (.345, .465, .68, .985)], 0)
    H = np.maximum(H, .82 * fil)
    st, s = _stone(c, "b4a88c", "dcd0b4", 2, 9, .24)
    occ = _cl(c.blur(H, .006) - H)
    base = mix(st, rgb("5c5040"), _cl(occ * 2.4))
    chip = smooth(.27, .36, c.fbm(16, oct=5, k=4)) * smooth(.5, .8, H)
    base = mix(base, rgb("e8e0cc"), chip * .5)
    return dict(height=_cl(H - .2 * chip + .04 * s), base=_cl(base), rough=np.full_like(c.u, .82), ids=np.floor(y * 4) / 4)


def stone_scale_roof(c):
    """Beaver-tail roof: rounded clay scales in glazed and plain courses."""
    n, rows = 9, 12
    y0 = c.v * rows + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    rnd, tl, dr = r.random((rows, n)).astype(F), r.normal(0, .05, (rows, n)).astype(F), r.normal(0, .06, (rows, n)).astype(F)
    H, T, E, G = np.full_like(c.u, .1), np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for dj in (0, -1, -2):
        j = bj + dj
        X = c.u * n + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % n
        dx, dy = X % 1 - .5 - tl[j % rows, i] * (y0 - j - 1), y0 - j - dr[j % rows, i]
        L = 1.42 + .33 * np.sqrt(np.clip(1 - (dx / .48) ** 2, 0, 1))
        m = (dy > 0) & (dy < L) & (np.abs(dx) < .47)
        z = .2 + .33 * dy + .08 * _dome(dx / .55) + .05 * rnd[j % rows, i]
        H = np.where(m, z, H)
        E = np.where(m, np.minimum(L - dy, (.47 - np.abs(dx)) * 1.3), E)
        T = np.where(m, rnd[j % rows, i], T)
        G = np.where(m, ((j % 6) < 2) | ((j % 6 == 3) & (i % 3 == 0)), G)
    st = c.fbm(24, oct=5, gain=.6, k=2)
    rag = smooth(.0, .05, E)
    clay = ramp(T, [(0, "84402c"), (.5, "a85c3c"), (1, "bc7c54")]) * (1 + .3 * st)[..., None]
    glz = ramp(T, [(0, "1c4c44"), (.6, "2c6c58"), (1, "4c8868")]) * (1 + .16 * st)[..., None]
    base = np.where((G > 0)[..., None], glz, clay) * (.5 + .5 * rag)[..., None]
    base = base * (.7 + .4 * smooth(.2, .75, H))[..., None]
    lich = smooth(.18, .3, c.fbm(12, oct=6, k=3))
    base = mix(base, rgb("b8b090"), lich * .55)
    return dict(height=_cl(H + .02 * st), base=_cl(base), rough=_cl(np.where(G > 0, .2, .84) + .4 * lich), ids=G.astype(F))


def stone_zellige(c):
    """Zellige: hand-chipped glazed stars and crosses, uneven faces, crazing."""
    n = 5
    x, y, i, j = _cell(c, n, n)
    ax, ay = np.abs(x), np.abs(y)
    star = np.minimum(np.maximum(ax, ay) - .3535, (ax + ay) * .7071 - .3535)
    in8 = np.minimum(np.maximum(ax, ay) - .2, (ax + ay) * .7071 - .2)
    s = star < 0
    core = in8 < 0
    e = np.where(core, -in8, np.where(s, np.minimum(-star, in8), star)) + .004 * c.fbm(50, k=1)
    cr = c.rng(2).random((3, n, n)).astype(F)
    ii, jj = np.floor(c.u * n + .87).astype(int) % n, np.floor(c.v * n + .87).astype(int) % n
    pt = np.where(s & ~core, np.floor((np.arctan2(y, x) / 6.2832) * 8 + .5) % 8, 0)
    rn = np.where(core, cr[0][j, i], np.where(s, (cr[1][j, i] + pt * .37) % 1, cr[2][jj, ii]))
    pool = c.fbm(7, oct=3, k=3)
    col = np.where(core[..., None], ramp(rn, [(0, "d8a038"), (1, "ecc468")]), np.where(s[..., None], ramp(rn, [(0, "18485c"), (.5, "1c6c80"), (1, "3c949c")]), ramp(rn, [(0, "d8d4c4"), (1, "f0ecdc")])))
    col = col * (.95 + .3 * pool)[..., None]
    crz = smooth(.035, 0, c.worley(46, k=4)[1] - c.worley(46, k=4)[0]) * (rn > .45)
    chip = smooth(.2, .32, c.fbm(34, k=5)) * smooth(.05, .012, e)
    gt = smooth(.016, .008, e)
    base = mix(col, rgb("6c5c48"), crz * .25)
    base = mix(base, rgb("c08860"), chip * .8)
    base = mix(base, rgb("a49c88"), gt)
    tl = (rn - .5) * .16 * x + ((rn * 7 % 1) - .5) * .16 * y
    h = .5 + smooth(.008, .05, e) * .16 + tl + .03 * pool - .1 * chip - .1 * gt
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.12 + .7 * gt + .6 * chip + .06 * crz), ids=rn)


def stone_ossuary(c):
    """Ossuary wall: rows of skulls between courses of stacked long-bone ends."""
    rows = 3
    y = c.v * rows + .37
    j = np.floor(y).astype(int) % rows
    fy = y % 1
    n = 7
    X = c.u * n + .5 * (j % 2) * 0 + .23 + j / 3
    i = np.floor(X).astype(int) % n
    fx = X % 1 - .5
    r = c.rng(1)
    rn = r.random((rows, n)).astype(F)[j, i]
    tilt = r.normal(0, .1, (rows, n)).astype(F)[j, i]
    asp = n / rows
    sx, sy = fx, (fy - .3) * asp
    sx, sy = sx - tilt * sy, sy + tilt * sx
    cran = _dome(np.sqrt((sx / .46) ** 2 + ((sy + .1) / .5) ** 2))
    jaw = _dome(np.sqrt((sx / .27) ** 2 + ((sy - .38) / .3) ** 2)) * .82
    skull = np.maximum(cran, jaw)
    ax = np.abs(sx)
    eye = smooth(1.08, .85, np.sqrt(((ax - .185) / .115) ** 2 + ((sy - .1) / .115) ** 2))
    nose = smooth(1.1, .8, (np.abs(sx) / (.02 + .3 * _cl(sy - .17))) + 0) * (sy > .18) * (sy < .34)
    teeth = (np.abs(sy - .5) < .075) * (ax < .19)
    tl = _cl(smooth(.12, .03, np.abs(_wrap(sx * 17))) + smooth(.012, .005, np.abs(sy - .5)))
    cheek = _dome(np.sqrt(((ax - .3) / .1) ** 2 + ((sy - .24) / .07) ** 2)) * .16
    brow = np.exp(-((sy + .03 - .12 * ax) / .035) ** 2) * (ax < .33) * .12
    ck = smooth(.02, 0, np.abs(c.fbm(7, oct=5, k=2))) * smooth(0, .3, c.fbm(4, k=3))
    m = smooth(0, .15, skull)
    # bone ends
    bx, by = c.u * 26 + .3, (fy - .64) / .36 * 3
    bj = np.floor(by).astype(int)
    f = np.stack([_wrap(bx + .5 * (bj % 2)), by % 1 - .5])
    kb = _dome(np.sqrt(((np.abs(f[0]) - .17) / .28) ** 2 + (f[1] / .42) ** 2))
    zone = fy > .64
    bone = np.where(zone, kb, 0)
    h = np.where(zone, .15 + .5 * bone, .12 + m * (.2 + .6 * skull + cheek + brow) - m * (.45 * eye + .3 * nose + .06 * tl * teeth))
    tone = _tone(c, "a08c68", "d4c49c", 8)
    s = c.fbm(26, oct=4, k=4)
    base = tone * (.55 + .5 * np.where(zone, bone, skull) + .2 * s + .12 * (rn - .5))[..., None]
    base = mix(base, rgb("2a2018"), np.where(zone, smooth(.25, .0, bone), _cl(eye * .9 + nose * .9 + (1 - m) + tl * teeth * .55 + ck * .5)))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .82), sss=np.full_like(c.u, .1), ids=np.where(zone, .5, m))


def stone_glyph_wall(c):
    """Sunk-relief glyph wall: cartouches, birds, eyes, reeds in ruled registers."""
    cols, rows = 6, 6
    x, y, i, j = _cell(c, cols, rows)
    r = c.rng(1)
    kind = r.permutation(np.arange(cols * rows) % 9).reshape(rows, cols)[j, i]
    X, Y = x / .36, y / .36
    R, A = _polar(X, Y)
    ell = lambda cx, cy, rx, ry, a=0.: np.sqrt((((X - cx) * np.cos(a) + (Y - cy) * np.sin(a)) / rx) ** 2 + ((-(X - cx) * np.sin(a) + (Y - cy) * np.cos(a)) / ry) ** 2)
    bar = lambda x0, y0, x1, y1, w: np.sqrt((X - x0 - np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1) * (x1 - x0)) ** 2 + (Y - y0 - np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1) * (y1 - y0)) ** 2) - w
    sg = [
        np.minimum.reduce([ell(-.05, .1, .55, .3, .35) - 1, ell(-.5, -.45, .2, .2) - 1, bar(-.45, -.35, -.3, 0, .13), bar(-.75, -.42, -.6, -.45, .05), bar(0, .3, 0, .9, .05), bar(.2, .3, .2, .9, .05), bar(-.15, .9, .35, .9, .05), bar(.4, .3, .9, .55, .12)]),
        np.minimum.reduce([np.abs(ell(0, 0, .85, .42) - 1) * .4 - .05, ell(0, 0, .25, .25) - 1, bar(-.2, .45, -.35, .9, .05), bar(.2, .42, .7, .85, .05), bar(-.8, -.55, .8, -.62, .06)]),
        np.minimum.reduce([np.abs(R - .75) - .07, ell(0, 0, .22, .22) - 1]),
        np.minimum.reduce([np.abs(Y - k * .5 - .13 * np.sin(X * 9)) - .06 + 9 * (np.abs(X) > .9) for k in (-1, 0, 1)]),
        np.minimum.reduce([np.minimum(ell(k, -.25, .13, .6, .1) - 1, bar(k, .2, k, .9, .04)) for k in (-.55, 0, .55)]),
        np.minimum.reduce([np.abs(ell(0, -.4, .28, .42) - 1) * .3 - .06, bar(0, 0, 0, .95, .08), bar(-.55, .15, .55, .15, .08)]),
        np.minimum.reduce([ell(0, .15, .42, .55) - 1, ell(0, -.5, .28, .2) - 1, bar(-.35, 0, -.85, -.35, .05), bar(.35, 0, .85, -.35, .05), bar(-.4, .2, -.9, .3, .05), bar(.4, .2, .9, .3, .05), bar(-.35, .45, -.75, .85, .05), bar(.35, .45, .75, .85, .05)]),
        np.minimum.reduce([bar(-.8, .6, .8, .6, .1), bar(-.6, .3, .6, .3, .1), bar(-.4, 0, .4, 0, .1), bar(-.2, -.3, .2, -.3, .1), ell(0, -.72, .2, .2) - 1]),
        np.maximum(np.maximum(np.abs(X), np.abs(Y)) - .85, .07 - np.abs(_wrap(np.maximum(np.abs(X), np.abs(Y)) * 2.2) )) ,
    ]
    d = np.select([kind == k for k in range(9)], sg) * .36
    cut = smooth(.012, -.012, d + .006 * c.fbm(60, k=2))
    dome_ = smooth(0, .09, -d)
    rule = smooth(.016, .009, .5 - np.abs(x))
    rl2 = smooth(.016, .009, .5 - np.abs(y)) * (j % 3 == 0)
    ln = np.maximum(rule, rl2)
    st, s = _stone(c, "b89868", "d8bc8c", 3, 7, .3)
    er = smooth(.1, .3, c.fbm(5, oct=6, k=4))
    cut, ln = cut * (1 - er), ln * (1 - er)
    paint = np.stack([rgb(q) for q in ("2c6c7c", "a4442c", "c89030", "2c6c7c", "4c7038", "c89030", "2c4c74", "a4442c", "c89030")])[kind]
    keep = smooth(-.1, .15, c.fbm(12, oct=5, k=5))
    base = mix(st, paint * (.95 + .3 * s)[..., None], cut * keep * .75)
    base = mix(base, rgb("6c5434"), _cl(ln * .6 + np.exp(-(d / .008) ** 2) * .5 * (1 - er)))
    return dict(height=_cl(.65 - .3 * cut + .2 * cut * dome_ - .15 * ln - .1 * er + .06 * s), base=_cl(base), rough=np.full_like(c.u, .88), ids=cut)


def stone_banded_agate(c):
    """Cut agate: nested fortification bands closing on crystal hearts."""
    wu, wv = _warp(c, 4, .06, 1)
    f1, f2, cid, _, _ = c.worley(3, k=3, u=wu, v=wv)
    d = _cl((f2 - f1) * .9 + .1 * c.fbm(9, oct=3, k=4) + .05)
    t = d ** .8 * 26 + cid * 5
    k = np.floor(t)
    r = c.rng(5).random(64).astype(F)
    a, b = r[k.astype(int) % 64], r[(k.astype(int) + 1) % 64]
    v = mix(a, b, smooth(.75, 1, t % 1))
    fine = .5 + .5 * np.sin(t * 6.2832 * 2)
    col = ramp(v, [(0, "7c3420"), (.25, "c0683c"), (.45, "ecd8bc"), (.6, "a4aab4"), (.8, "5c6c84"), (1, "f4ece0")])
    col = col * (.94 + .1 * fine)[..., None]
    heart = smooth(.6, .64, d)
    q = c.worley(44, k=6)
    fac = _cl(.5 + q[3] * np.cos(q[2] * 6.28) + q[4] * np.sin(q[2] * 6.28))
    base = mix(col, ramp(fac, [(0, "8c84a0"), (1, "f0ecf8")]), heart)
    rind = smooth(.05, .02, d)
    base = mix(base, rgb("5c4c3c") * (1 + .5 * c.fbm(40, k=7))[..., None], rind)
    return dict(height=_cl(.6 - .25 * heart + .25 * heart * fac + .005 * fine), base=_cl(base), rough=_cl(.06 + .1 * heart + .6 * rind), sss=_cl(.5 * (1 - rind)), ids=v)


def stone_puddingstone(c):
    """Conglomerate: rounded pebbles of many rocks cemented in gritty matrix, broken face."""
    H, base = .25 + .06 * c.fbm(40, oct=4, k=1), _tone(c, "8c6c50", "a88a68", 14) * (1 + .25 * c.noise(180, k=2))[..., None]
    P = np.zeros_like(c.u)
    for n, k, thr in ((26, 3, .45), (13, 4, .35), (7, 5, .5)):
        f = c.worley(n, k=k, u=c.u + .008 * c.fbm(14, k=6), v=c.v + .008 * c.fbm(14, k=7))
        a = f[2] * 9
        X, Y = f[3] * np.cos(a) + f[4] * np.sin(a), -f[3] * np.sin(a) + f[4] * np.cos(a)
        R = .3 + .14 * (f[2] * 5 % 1)
        d = np.sqrt((X / R) ** 2 + (Y / (R * (.6 + .35 * (f[2] * 3 % 1)))) ** 2)
        m = (d < 1) & (f[2] > thr)
        t = (f[2] * 13) % 1
        kind = np.floor((f[2] * 31) % 4)
        tex = np.select([kind == 0, kind == 1, kind == 2], [.5 + .5 * np.sin(Y * 60 + 4 * c.fbm(12, k=8)), smooth(0, .5, c.noise(150, k=9)), smooth(.06, 0, np.abs(c.fbm(14, oct=4, k=10)))], .4)
        col = ramp(t, [(0, "5c3028"), (.2, "b89c80"), (.4, "4c5450"), (.6, "d8d0c0"), (.8, "8c5c40"), (1, "a0a4a0")]) * (.82 + .3 * tex)[..., None]
        cutf = (f[2] * 17 % 1) > .7                              # some pebbles sheared flat
        z = .3 + np.where(cutf, .12, .5 * _dome(d))
        sock = (d >= 1) & (d < 1.14) & (f[2] > thr)
        base = np.where(m[..., None], col, np.where(sock[..., None], base * .62, base))
        H = np.where(m, z, np.where(sock, H - .06, H))
        P = np.where(m, t, P)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(np.where(P > 0, .5, .92)), ids=P)


def stone_jade_clouds(c):
    """Imperial jade panel: ruyi cloud scrolls in polished relief over swept lines."""
    x, y, i, j = _cell(c, 4, 6, stagger=True)
    y = y * 4 / 6
    H = np.zeros_like(c.u)
    grv = np.zeros_like(c.u)
    for cx, cy, R, s in ((-.2, .03, .17, 1), (.2, .03, .17, -1), (0, -.13, .19, 1), (-.4, .15, .1, 1), (.4, .15, .1, -1)):
        r, a = _polar((x - cx) * s, y - cy)
        m = r < R
        sp = np.abs(_wrap(r / R * 1.6 - a / 6.2832))
        z = .45 + .3 * _dome(r / R)
        up = m & (z > H)
        grv = np.where(up, smooth(.14, .05, sp) * smooth(.05, .2, r / R), np.where(m, grv, grv))
        H = np.where(up, z, H)
    tail = smooth(.05, .04, np.abs(y - .17 - .05 * np.sin(x * 6.28))) * (H <= 0)
    H = np.where((H <= 0) & (tail > 0), .35 + .1 * tail, H)
    bg = H <= 0
    lines = .5 + .5 * np.sin(2 * np.pi * (c.v * 48 + .35 * np.sin(2 * np.pi * c.u * 4)))
    h = np.where(bg, .16 + .06 * lines, H - .16 * grv)
    cloud = c.fbm(4, oct=6, k=1)
    vn = smooth(.03, 0, np.abs(c.fbm(5, oct=5, k=2)))
    base = ramp(_cl(.5 + 1.0 * cloud), [(0, "2c6848"), (.45, "5c9c74"), (.8, "a0ccA8".lower()), (1, "dce8d4")])
    base = mix(base, rgb("b0783c"), vn * smooth(.0, .3, c.fbm(3, k=3)) * .55)
    occ = _cl(c.blur(h, .006) - h)
    base = mix(base, rgb("1c4030"), _cl(occ * 3) * .6)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.12 + .25 * bg + .2 * _cl(occ * 3)), sss=np.full_like(c.u, .65), ids=1. - bg)


def stone_flagstone_grass(c):
    """Ruined court: heaved irregular flags, grass and clover crowding the joints."""
    f1, f2, cid, dx, dy = c.worley(4, k=1, jitter=.9, u=c.u + .02 * c.fbm(6, k=2), v=c.v + .02 * c.fbm(6, k=3))
    e = _border(c, f1, f2, 8) + .03 * c.fbm(18, k=4)
    slab = smooth(.07, .11, e)
    tilt = dx * np.cos(cid * 40) + dy * np.sin(cid * 40)
    st, s = _stone(c, "84807a", "b0aa9c", 5, 8, .35)
    crack = smooth(.016, 0, np.abs(c.fbm(5, oct=5, k=6) - .05)) * (cid > .4) * slab
    base = mix(_tone(c, "3c2e20", "5c4832", 14, 61), st * (.86 + .24 * cid)[..., None], slab)
    base = mix(base, rgb("38322a"), crack * .8)
    H = mix(.18 + .05 * c.fbm(30, k=7), .42 + .14 * tilt + .1 * cid + .06 * s - .1 * crack, slab)
    r = c.rng(8)
    P = r.random((9000, 2))
    n = c.res
    segs = []
    for x, y in P:
        q = e[int(y * n), int(x * n)]
        if q > .1:
            continue
        a, L = r.random() * 6.28, r.uniform(.012, .034)
        b = a + r.normal(0, .5)
        mx, my = x + np.cos(a) * L * .5, y + np.sin(a) * L * .5
        t = r.random()
        segs += [(x, y, mx, my, .0021, .0017, .7, t), (mx, my, mx + np.cos(b) * L * .5, my + np.sin(b) * L * .5, .0017, .0005, 1, t)]
    T = np.zeros_like(c.u)
    g = c.strokes(segs, val=T)
    m = smooth(.15, .4, g)
    base = mix(base, ramp(T, [(0, "3c5a20"), (.6, "648434"), (.9, "94a850"), (1, "b8a860")]) * (.5 + .65 * g)[..., None], m)
    return dict(height=_cl(H + .3 * g), base=_cl(base), rough=np.full_like(c.u, .88), sss=m * .4, ids=slab)


def stone_coral_block(c):
    """Sea-temple masonry cut from fossil coral: meander brain and star corallites."""
    x, y, i, j = _cell(c, 3, 4, stagger=True)
    e = np.minimum((.5 - np.abs(x)) / 3, (.5 - np.abs(y)) / 4) + .003 * c.fbm(20, k=1)
    jt = smooth(.009, .004, e)
    kind = c.rng(2).permutation(12).reshape(4, 3)[j, i] % 3
    f = c.fbm(15, oct=2, k=3, u=c.u + .01 * c.fbm(12, k=4))
    mea = np.abs(_wrap(f * 3.2))
    wall = smooth(.18, .3, mea)
    sep = .5 + .5 * np.sin((c.noise(15, k=5) * 3 + c.u * 60 + c.v * 60) * 6.2832)
    z0 = .3 + .4 * wall + .1 * sep * (1 - wall)
    g = c.worley(26, k=6)
    a = np.arctan2(g[4], g[3])
    rad = np.abs(np.sin(a * 6))
    z1 = .7 - .4 * smooth(.42, .3, g[0]) + .2 * rad * smooth(.42, .1, g[0]) + .1 * _dome(g[0] / .1)
    p = c.worley(60, k=7)
    z2 = .65 - .35 * smooth(.35, .15, p[0])
    z = np.select([kind == 0, kind == 1], [z0, z1], z2)
    tn = c.rng(8).random((4, 3)).astype(F)[j, i]
    base = ramp(tn, [(0, "c8a88c"), (.5, "dccbb0"), (1, "c89c90")]) * (.45 + .7 * z)[..., None]
    alg = smooth(.05, .35, c.fbm(5, oct=5, k=9))
    base = mix(base, rgb("5c8474"), alg * .5)
    base = mix(base, rgb("5c5448"), jt * .8)
    return dict(height=_cl(.15 + .7 * z * smooth(.003, .014, e) - .1 * jt), base=_cl(base), rough=np.full_like(c.u, .85), ids=kind / 2)


def stone_boasted_ashlar(c):
    """Castle ashlar: diagonal boasting strokes, drafted margins, mason marks, putlog holes."""
    x, y, i, j = _cell(c, 3, 5, stagger=True)
    e = np.minimum((.5 - np.abs(x)) / 3, (.5 - np.abs(y)) / 5) + .0015 * c.fbm(30, k=1)
    jt = smooth(.0055, .002, e)
    rn = c.rng(2).random((5, 3)).astype(F)[j, i]
    dirn = np.where(rn > .5, 1, -1)
    ph = (c.u * 46 + dirn * c.v * 46) + .7 * c.fbm(9, k=3)
    saw = (ph % 1) ** 1.6
    brk = smooth(-.25, .1, c.noise(20, k=4))
    marg = smooth(.018, .02, e)
    drf = .5 + .5 * np.sin(np.where((.5 - np.abs(x)) / 3 < (.5 - np.abs(y)) / 5, c.v, c.u) * 2 * np.pi * 120)
    st, s = _stone(c, "9c8a6c", "c4b08c", 5, 7, .32)
    base = st * (.86 + .22 * rn)[..., None] * (1 + .1 * (saw - .5) * marg * brk)[..., None]
    mk = np.full_like(c.u, 9.)
    X, Y = x / 3 * 26, y / 5 * 26
    k = np.floor(rn * 97).astype(int) % 5
    seg = lambda x0, y0, x1, y1: np.hypot(X - x0 - np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1) * (x1 - x0), Y - y0 - np.clip(((X - x0) * (x1 - x0) + (Y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1) * (y1 - y0))
    mk = np.select([k == 0, k == 1, k == 2], [np.minimum(seg(-.7, .7, 0, -.7), seg(0, -.7, .7, .7)), np.minimum.reduce([seg(0, -.9, 0, .9), seg(0, -.9, .6, -.4), seg(-.5, .3, .5, .3)]),
                                              np.minimum.reduce([seg(-.7, -.7, .7, .7), seg(-.7, .7, .7, -.7), seg(-.7, -.7, .7, -.7)])], 9.)
    mark = smooth(.13, .05, mk)
    hole = (rn > .88) * smooth(.06, .054, np.maximum(np.abs(x) , np.abs(y)) )
    base = mix(base, rgb("5c4e3a"), _cl(jt * .75 + mark * .55))
    base = mix(base, rgb("241e18"), hole * .95)
    stain = smooth(.0, .4, c.fbm(20, 2, oct=4, k=6)) * smooth(-.1, .3, c.fbm(3, k=7))
    base = mix(base, rgb("6c6250"), stain * .35)
    h = .55 + marg * brk * .1 * saw + (1 - marg) * .02 * drf + .06 * s - .22 * jt - .1 * mark - .45 * hole
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .87), ids=rn)


def stone_muqarnas(c):
    """Honeycomb vault: stacked pointed niches in painted stucco with gilt arrises."""
    n, rows = 6, 6
    y = c.v * rows + .37
    j = np.floor(y).astype(int)
    fy = y % 1
    X = c.u * n + .37 + .5 * (j % 2)
    fx = X % 1 - .5
    ax = np.abs(fx)
    arch = .06 + .62 * (1 - (1 - _cl(1 - ax / .47)) ** 2.1) ** .5     # apex height profile, 0 at sides
    top = 1 - arch                                                  # niche opens where fy > top
    d = fy - (1 - .92 * np.sqrt(np.clip(1 - (ax / .46) ** 1.5, 0, 1)))
    inn = smooth(-.01, .01, d) * (ax < .46)
    depth = _dome(ax / .46) * _cl(d * 1.3 + .15)
    rib = np.abs(_wrap(np.arctan2(fx, 1.12 - fy) * 7 / np.pi * 2))
    arr = np.exp(-(d / .02) ** 2) * (ax < .47) + smooth(.03, .015, .5 - ax) * (fy > .85) + smooth(.022, .012, np.minimum(fy, 1 - fy))
    arr = _cl(arr)
    sp_x = (.5 - ax)
    tri = _cl((-d) * 2) * (1 - inn)
    st = c.fbm(9, oct=5, k=1)
    niche = np.where(((j % 2) == 0)[..., None], rgb("2c5c84"), rgb("8c3c34")) * (1 + .2 * st)[..., None]
    star = smooth(.12, .07, np.abs(_wrap(fx * 7)) + np.abs(_wrap(fy * 7)))
    niche = mix(niche, rgb("e0c070"), star * .7)
    niche = niche * (1 - .4 * depth + .15 * smooth(.2, .5, rib))[..., None]
    out = _tone(c, "c8b898", "e4d8bc", 6) * (.8 + .3 * tri)[..., None]
    base = mix(out, niche, inn)
    lost = smooth(.12, .22, c.fbm(8, oct=6, k=2))
    base = mix(base, rgb("cfc0a4") * (.85 + .3 * st)[..., None], lost * inn * .85)
    gold = arr * (1 - lost * .7)
    base = mix(base, rgb("d8a848"), gold)
    h = .75 - .55 * depth * inn + .05 * smooth(.2, .5, rib) * inn + .12 * tri + .1 * arr
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.7 - .4 * gold), metal=(gold > .5).astype(F), ids=inn)
