"""Batch 02. New constructions only - no recolours of Batch 01."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave, _skin_base


def _col(c, h):
    return np.broadcast_to(rgb(h), (*c.u.shape, 3)).copy()


def _wrap(d):
    return (d + .5) % 1 - .5


def _dome(d):
    return np.sqrt(np.clip(1 - d * d, 0, 1))


def _shingles(c, cols, rows, shape, jitter=0.0, k=0):
    """Overlapping rows of plates, top row over the one below. shape(lx, ly) -> signed inside (>0).
    Returns inside mask, local x, local y (0 top..1 tip), per-plate random."""
    r = c.rng(k + 70)
    rnd = r.random((rows, cols)).astype(F)
    y = c.v * rows + .37
    j = np.floor(y).astype(int)
    out = np.zeros(c.u.shape, bool)
    LX, LY, ID = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for back in (0, 1):                                     # paint own row first, upper row over it
        jj = j - back
        x = c.u * cols + .5 * (jj % 2) + .27
        i = np.floor(x).astype(int)
        ci, cj = i % cols, jj % rows
        lx = (x - i - .5 + jitter * (rnd[cj, ci] - .5)).astype(F)
        ly = ((y - jj) / 1.8).astype(F)
        m = shape(lx, ly) > 0
        out |= m
        LX, LY, ID = np.where(m, lx, LX), np.where(m, ly, LY), np.where(m, rnd[cj, ci], ID)
    return out, LX, LY, ID


# ------------------------------------------------------------------ SKIN
def skin_dragonkin(c):
    wu = c.u + .012 * c.fbm(9, k=1)
    wv = c.v + .012 * c.fbm(9, k=2)
    size = smooth(.2, .8, c.v)                              # large dorsal plates -> fine flank scales
    a1, a2, aid, ax, ay = c.worley(9, 11, k=3, jitter=.55, u=wu, v=wv, offset_rows=.5)
    b1, b2, bid, bx, by = c.worley(30, 36, k=4, jitter=.7, u=wu, v=wv, offset_rows=.5)
    big = np.abs(c.v - .5) < .22 + .05 * c.noise(4, k=5)
    gap = np.where(big, a2 - a1, (b2 - b1) * .8)
    dy = np.where(big, ay, by)
    cid = np.where(big, aid, bid)
    scale = smooth(.02, .16, gap)
    keel = np.exp(-(np.where(big, ax, bx) / .09) ** 2) * big
    h = .18 + scale * (.38 + .28 * smooth(-.6, .5, dy) + .1 * keel) + .04 * c.fbm(60, k=6)
    base = ramp(np.clip(.2 + .6 * cid + .5 * c.fbm(5, k=7), 0, 1), [(0, "23382f"), (.5, "3f5a41"), (1, "6d7446")])
    base = mix(base, rgb("b09a62"), smooth(.1, .6, dy) * scale * .55)
    base = mix(base, rgb("5a2e28"), (1 - scale) * .8)
    return dict(height=h, base=base, rough=.34 + .42 * (1 - scale) + .1 * c.fbm(25, k=8), sss=.2 + .5 * (1 - scale), ids=scale)


def skin_lips(c):
    r = c.rng(2)
    wu = c.u + .016 * c.fbm(7, 4, k=1) + .004 * c.noise(40, k=2)
    a1, a2, aid, _, _ = c.worley(30, 3, k=3, jitter=.9, u=wu)     # vertical lip furrows
    furrow = smooth(.16, 0, a2 - a1)
    b1, b2, _, _, _ = c.worley(70, 34, k=4, u=wu)
    cross = smooth(.14, 0, b2 - b1) * .5
    chap = smooth(.12, .42, c.fbm(16, oct=4, k=5)) * (c.noise(5, k=6) > .12)
    h = .6 - .3 * furrow - .12 * cross + .1 * np.sqrt(np.clip(a2 - a1, 0, 1)) + .09 * chap
    base = ramp(np.clip(.5 + .8 * c.fbm(5, k=7) + .2 * (aid - .5), 0, 1), [(0, "9b5254"), (.5, "b06460"), (1, "c27a72")])
    base = base * (1 - .2 * furrow)[..., None]
    base = mix(base, rgb("d2a79c"), chap * .6)
    return dict(height=h, base=base, rough=.34 + .18 * furrow + .4 * chap, sss=np.full_like(h, .85), ids=chap)


def skin_nails(c):
    """Atlas: four nail plates with cuticle, lunula, growth ridges and grime at the free edge."""
    lx = (c.u * 4) % 1 - .5
    idx = np.floor(c.u * 4).astype(int) % 4
    skinh, skin, skinr = _skin_base(c, 48, .1, "bd8a70", "a9584c", .07)
    top = .22 + .9 * lx * lx
    plate = smooth(0, .015, c.v - top) * smooth(0, .012, .82 - 1.0 * lx * lx - c.v) * smooth(0, .02, .34 - np.abs(lx))
    dome = _dome(lx / .36)
    ridges = c.fbm(90, 3, oct=2, k=1)
    fold = smooth(.05, 0, np.abs(c.v - top + .015)) * smooth(0, .03, .37 - np.abs(lx))
    nail = ramp(np.clip(.5 + .6 * c.fbm(12, 4, k=2), 0, 1), [(0, "b4736b"), (1, "cd918a")])
    lunula = smooth(1.1, .8, np.sqrt((lx / .2) ** 2 + ((c.v - top - .015) / .1) ** 2))
    free = smooth(.735, .755, c.v + .08 * lx * lx * 8)
    nail = mix(nail, rgb("dcc0b4"), lunula * .7)
    nail = mix(nail, rgb("d8ccb4"), free)
    grime = free * smooth(.05, .5, c.fbm(12, k=3)) * np.where(idx % 2 == 0, .6, .2)
    nail = mix(nail, rgb("4a3626"), grime * .8)
    h = skinh * .45 + plate * (.3 * dome + .02 * ridges + .08) + .12 * fold
    base = mix(skin, nail, plate)
    base = mix(base, rgb("d9b8a8"), fold * .6)
    return dict(height=h, base=base, rough=mix(skinr, .24 + .2 * free + .04 * ridges, plate), sss=mix(.6, .35, plate), ids=plate)


# ------------------------------------------------------------------ HAIR / FUR
def hair_braids(c):
    """Six plaited braids side by side, built from interlocking lobes with strand lines."""
    n = 6
    x = (c.u * n) % 1 - .5
    idx = np.floor(c.u * n).astype(int) % n
    y = c.v * 9 + idx * .37
    wav = x + .03 * np.sin(2 * np.pi * (c.v * 3 + idx / n))
    best, strand, tag = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for side, off in ((-1, 0.0), (1, .5)):
        p = (y + off) % 1 - .5
        s = (p - side * wav * 1.25)                          # diagonal lobe
        d = np.sqrt(((wav - side * .14) / .27) ** 2 + (s / .46) ** 2)
        z = _dome(d) * (.75 + .25 * (.5 - side * p))
        m = z > best
        best = np.where(m, z, best)
        strand = np.where(m, (wav * side * 17 + s * 8), strand)
        tag = np.where(m, (side + 1) / 2, tag)
    fine = np.sin(2 * np.pi * (strand + .35 * c.noise(40, 8, k=1))) * .5 + .5
    fine2 = c.noise(260, 30, k=2)
    op = smooth(.02, .2, best)
    h = best * (.82 + .14 * fine + .04 * fine2)
    base = ramp(np.clip(.25 + .5 * fine + .35 * fine2 + .2 * c.fbm(5, k=3), 0, 1), [(0, "3b1f10"), (.5, "73441f"), (1, "b17a3e")])
    base = base * (.4 + .6 * smooth(0, .8, best))[..., None]
    return dict(height=h, base=base, rough=.34 + .25 * (1 - fine), opacity=op, ids=tag)


def fur_spotted_short(c):
    """Short sleek pelt with broken rosettes (invented beast)."""
    r = c.rng(3)
    f1, _, cid, dx, dy = c.worley(6, k=1, u=c.u + .03 * c.fbm(9, k=2), v=c.v + .03 * c.fbm(9, k=3))
    ang = np.arctan2(dy, dx)
    ring = smooth(.1, .03, np.abs(f1 - .3 - .05 * cid)) * smooth(-.35, .1, np.sin(ang * 3 + cid * 20) + c.noise(20, k=4))
    core = smooth(.2, .12, f1) * (cid > .4)
    segs = []
    for x, y in r.random((11000, 2)):
        a = 1.57 + .35 * np.sin(2 * np.pi * (y + x)) + r.normal(0, .12)
        l = r.uniform(.012, .028)
        segs.append((x, y, x + np.cos(a) * l, y + np.sin(a) * l, .0014, .0003, r.uniform(.25, 1), r.random()))
    tag = np.zeros_like(c.u)
    h = c.strokes(segs, val=tag)
    coat = ramp(np.clip(.5 + .7 * c.fbm(3, k=5), 0, 1), [(0, "a06a30"), (1, "d3a564")])
    coat = mix(coat, rgb("7a4318"), core * .7)
    coat = mix(coat, rgb("22150b"), ring)
    base = coat * (.62 + .25 * smooth(0, .8, h) + .3 * tag)[..., None]
    return dict(height=h, base=np.clip(base, 0, 1), rough=.55 + .25 * (1 - h), ids=ring)


# ------------------------------------------------------------------ FABRIC
def fabric_gambeson(c):
    """Quilted padded jack: vertical channels, running stitch, puckering, sweat and rub."""
    weave, warp, tone = _weave(c, 110, 110, lambda i, j: (i + j) % 2 == 0, slub=.4, k=1)
    n = 6
    x = c.u * n + .5 + .05 * c.noise(3, 7, k=2)
    f = x % 1 - .5
    puff = (1 - (2 * np.abs(f)) ** 2.4)
    pucker = c.fbm(4, 40, oct=3, k=3) * smooth(.2, .5, np.abs(f))
    stitch = smooth(.022, .01, np.abs(np.abs(f) - .47)) * (((c.v * 46) % 1) < .68)
    h = .2 + .5 * puff + .1 * weave + .12 * pucker + .05 * stitch
    base = ramp(np.clip(.5 + .6 * (tone - 1) + .25 * c.fbm(5, k=4), 0, 1), [(0, "8a6f48"), (1, "b39a70")])
    base = base * (.7 + .3 * weave)[..., None] * (.62 + .38 * smooth(0, .5, puff))[..., None]
    rub = smooth(.75, 1, puff) * smooth(0, .4, c.fbm(4, k=5))
    base = mix(base, rgb("7a6446"), rub * .7)
    base = mix(base, rgb("5a4830"), smooth(.1, .5, c.fbm(6, oct=5, k=6)) * (1 - puff) * .7)
    base = mix(base, rgb("3a2c1c"), stitch * .9)
    return dict(height=h, base=base, rough=.9 - .15 * rub, ids=stitch * 1.0)


def fabric_embroidered_band(c):
    """Trim sheet: cross-stitched diamond border, vine of satin stitch, on dyed tabby."""
    ground, _, tone = _weave(c, 150, 150, lambda i, j: (i + j) % 2 == 0, slub=.3, k=2)
    base = ramp(np.clip(.5 + (tone - 1), 0, 1), [(0, "4a1414"), (1, "6b2320")]) * (.65 + .35 * ground)[..., None]
    h = .3 * ground
    g = 64
    gi, gj = np.floor(c.u * g).astype(int), np.floor(c.v * g).astype(int)
    lx, ly = (c.u * g) % 1 - .5, (c.v * g) % 1 - .5
    cross = np.maximum(smooth(.17, .08, np.abs(lx - ly)), smooth(.17, .08, np.abs(lx + ly))) * (np.maximum(np.abs(lx), np.abs(ly)) < .46)
    d = np.abs(gi % 8 - 4) + np.abs(gj % 8 - 4)
    for lo, hi, colour in ((4, 58, None),):
        pass
    border = ((gj >= 4) & (gj < 13)) | ((gj >= 51) & (gj < 60))
    dd = np.abs(gi % 8 - 4) + np.abs(((gj - 4) % 47) - 4)
    cm1 = border & ((dd == 4) | (dd <= 1))
    cm2 = border & (dd == 2)
    rails = (gj == 2) | (gj == 14) | (gj == 49) | (gj == 61)
    for mask, colr in ((cm1 | rails, "d9c28c"), (cm2, "2f5d62")):
        m = mask * cross
        base = mix(base, rgb(colr) * (.8 + .25 * _dome(lx))[..., None], m)
        h = h + .35 * m
    segs = []
    r = c.rng(4)
    for i in range(160):                                     # stem
        a, b = i / 160, (i + 1) / 160
        segs.append((a, .5 + .09 * np.sin(a * 8 * np.pi), b, .5 + .09 * np.sin(b * 8 * np.pi), .006, .006, .9, .2))
    for k in range(8):                                       # leaves filled with slanted satin stitch
        x0 = (k + .5) / 8
        side = 1 if k % 2 == 0 else -1
        y0 = .5 + .09 * np.sin(x0 * 8 * np.pi)
        for s in range(16):
            t = s / 15
            cx, cy = x0 + .055 * t, y0 - side * .12 * t
            w = .026 * np.sin(np.pi * (t * .9 + .05))
            segs.append((cx - w, cy - w * .6 * side, cx + w, cy + w * .6 * side, .0042, .0042, .75 + .2 * r.random(), .8))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    m = smooth(.02, .3, s)
    thread = np.where((tag > .5)[..., None], rgb("8f9a3e"), rgb("c9a14e")) * (.55 + .55 * s)[..., None]
    base = mix(base, np.clip(thread, 0, 1), m)
    h = np.maximum(h, s)
    return dict(height=h, base=base, rough=.85 - .4 * m - .2 * cross * (border | rails), ids=np.clip(m + cross * border, 0, 1))


def fabric_velvet_crushed(c):
    wu = c.u + .12 * c.fbm(2, oct=4, k=1)
    wv = c.v + .12 * c.fbm(2, oct=4, k=2)
    lay = c.fbm(4, oct=4, k=3, u=wu, v=wv)                   # pile direction patches
    creases = (1 - np.abs(c.fbm(3, 7, oct=4, k=4, u=wu, v=wv))) ** 5
    a1, _, aid, _, _ = c.worley(256, k=5)
    pile = _dome(a1 / .75)
    face = smooth(-.12, .12, lay)
    h = .35 + .06 * pile + .22 * creases + .06 * face
    base = mix(_col(c, "300b16"), rgb("7d2440"), face)
    base = base * (.82 + .18 * pile + .2 * (aid - .5))[..., None]
    base = mix(base, rgb("b25a72"), creases * .6)
    return dict(height=h, base=np.clip(base, 0, 1), rough=.92 - .35 * face * (1 - creases) - .3 * creases, ids=face)


def fabric_waxed_canvas_apron(c):
    """Heavy basket-weave canvas, waxed: whitened creases, grease, sauce splashes, scorch."""
    w, _, tone = _weave(c, 72, 72, lambda i, j: (i // 2 + j // 2) % 2 == 0, slub=.2, k=3, gap=1.0)
    cr = np.zeros_like(c.u)
    r = c.rng(1)
    segs = []
    for _ in range(26):
        x, y, a = r.random(), r.random(), r.normal(0, .5)
        for s in range(7):
            nx, ny = x + np.cos(a) * .035, y + np.sin(a) * .035
            segs.append((x, y, nx, ny, .0045, .002, 1 - s * .1))
            x, y, a = nx, ny, a + r.normal(0, .3)
    cr = c.blur(c.strokes(segs), .0025)
    h = .3 + .2 * w - .22 * cr + .12 * c.fbm(3, oct=4, k=4)
    base = ramp(np.clip(.5 + .5 * c.fbm(4, oct=5, k=5) + .3 * (tone - 1), 0, 1), [(0, "3f3a24"), (1, "625a39")])
    base = base * (.78 + .22 * w)[..., None]
    base = mix(base, rgb("8a825e"), cr * .45)
    front = np.exp(-(((c.u - .5) / .3) ** 2 + ((c.v - .62) / .24) ** 2))       # where the cook wipes
    grease = smooth(-.05, .4, c.fbm(6, oct=5, k=6)) * front
    splash = np.zeros_like(c.u)
    for x, y in zip(r.normal(.5, .16, 90), r.normal(.55, .15, 90)):
        rad = .004 + .016 * r.random() ** 3
        d = np.sqrt(_wrap(c.u - x) ** 2 + _wrap(c.v - y) ** 2) / rad + .4 * c.noise(60, k=7)
        splash = np.maximum(splash, smooth(1.1, .8, d))
    base = mix(base, rgb("2a2112"), grease * .65)
    base = mix(base, rgb("6e2a14"), splash * .85)
    scorch = smooth(1.2, .2, np.sqrt(((c.u - .14) / .1) ** 2 + ((c.v - .82) / .07) ** 2) + .4 * c.fbm(20, k=8))
    base = mix(base, rgb("1b130c"), scorch * .9)
    return dict(height=h, base=base, rough=.62 - .34 * grease + .2 * cr + .3 * scorch - .2 * splash, ids=np.clip(splash + grease, 0, 1))


# ------------------------------------------------------------------ LEATHER
def leather_reptile(c):
    wu = c.u + .02 * c.fbm(5, k=1)
    wv = c.v + .02 * c.fbm(5, k=2)
    cols, rows = 9, 13
    y = wv * rows
    j = np.floor(y).astype(int)
    r = c.rng(2)
    wid = r.uniform(-.28, .28, (rows, cols + 1)).astype(F)
    x = wu * cols + r.random(rows).astype(F)[j % rows]
    i = np.floor(x).astype(int)
    fx, fy = x - i, y - j
    left, right = wid[j % rows, i % cols], 1 + wid[j % rows, (i + 1) % cols]
    mid = .5 + .3 * np.sin(np.pi * c.u * 2) * 0
    dx = np.minimum(fx - left, right - fx)
    dy = np.minimum(fy, 1 - fy)
    d = np.minimum(dx / cols, dy / rows) * cols
    tile = smooth(.02, .2, d + .03 * c.noise(40, k=3))
    pit, _, _, _, _ = c.worley(cols * 4, rows * 3, k=4, u=wu, v=wv)
    pits = smooth(.18, .05, pit)
    h = .2 + tile * (.45 + .2 * smooth(0, .5, d) - .06 * pits) + .03 * c.fbm(50, k=5)
    base = ramp(np.clip(.5 + .8 * c.fbm(4, oct=5, k=6), 0, 1), [(0, "1d241c"), (.6, "35402a"), (1, "4d5434")])
    base = mix(base, rgb("8a7a4a"), smooth(.25, .6, d) * smooth(.0, .35, c.fbm(3, k=7)) * .6)
    base = base * (.4 + .6 * tile)[..., None]
    return dict(height=h, base=base, rough=.3 + .45 * (1 - tile) + .15 * pits, ids=tile)


def leather_boiled_lamellar(c):
    """Cuir bouilli lames laced with thong; hardened, crazed lacquer."""
    cols, rows = 5, 4
    x, y = c.u * cols, c.v * rows
    j = np.floor(y).astype(int)
    x = x + .5 * (j % 2)
    i = np.floor(x).astype(int)
    lx, ly = x % 1 - .5, y % 1
    r = c.rng(1)
    tone = r.random((rows, cols)).astype(F)[j % rows, i % cols]
    edge = np.minimum((.47 - np.abs(lx)) / cols, np.minimum(ly - .06 * (1 - (2 * lx) ** 2), .97 - ly) / rows)
    plate = smooth(0, .006, edge)
    bulge = _dome(lx / .58) * .2 + smooth(0, .03, edge) * .12
    a1, a2, _, _, _ = c.worley(44, k=2, u=c.u + .006 * c.fbm(30, k=3), v=c.v + .006 * c.fbm(30, k=4))
    craze = smooth(.05, 0, a2 - a1) * smooth(-.1, .3, c.noise(6, k=5))
    hole, lace = np.zeros_like(c.u), []
    for ox in (-.22, .22):
        d = np.sqrt(((lx - ox) / cols) ** 2 + ((ly - .2) / rows) ** 2)
        hole = np.maximum(hole, smooth(.013, .009, d))
        d2 = np.sqrt(((lx - ox) / cols) ** 2 + ((ly - .42) / rows) ** 2)
        hole = np.maximum(hole, smooth(.013, .009, d2))
    thong = np.zeros_like(c.u)
    for ox in (-.22, .22):
        dd = np.abs(lx - ox) / cols
        thong = np.maximum(thong, _dome(dd / .008) * ((ly > .2) & (ly < .42)))
    h = .15 + plate * (.35 + bulge - .05 * craze) - .15 * hole + .2 * thong
    base = ramp(np.clip(.2 + .5 * tone + .5 * c.fbm(9, k=6), 0, 1), [(0, "2a0f0a"), (1, "5e2414")])
    base = mix(base, rgb("9a6038"), smooth(.02, .003, edge) * plate * .8)
    base = mix(base, rgb("15090a"), np.clip(craze * .7 + hole + (1 - plate), 0, 1))
    base = mix(base, rgb("b99a68") * (.7 + .3 * ((c.v * 220) % 1))[..., None], thong)
    return dict(height=h, base=base, rough=.3 + .3 * craze + .4 * (1 - plate) + .4 * thong, ids=np.clip(plate * .5 + thong, 0, 1))


def leather_patchwork(c):
    """Irregular scraps joined with coarse cross stitch - a field repair."""
    wu = c.u + .02 * c.fbm(5, k=1)
    wv = c.v + .02 * c.fbm(5, k=2)
    f1, f2, cid, dx, dy = c.worley(3, k=3, jitter=.8, u=wu, v=wv)
    seamd = (f2 - f1)
    seam = smooth(.035, .008, seamd)
    g1, g2, _, _, _ = c.worley(70, k=4)
    grain = smooth(0, .3, g2 - g1) * (cid > .5) + c.fbm(110, k=5) * .5 * (cid <= .5)
    near = smooth(.19, .12, seamd) * smooth(.025, .05, seamd)
    phase = (c.u + c.v) * 26
    st = near * np.maximum(smooth(.14, .05, np.abs((phase % 1) - .5)), 0)
    st = st + near * smooth(.14, .05, np.abs(((c.u - c.v) * 26 % 1) - .5))
    st = np.clip(st, 0, 1)
    h = .45 + .08 * grain - .25 * seam + .25 * st + .05 * c.fbm(7, k=6) - .1 * smooth(.2, .03, seamd)
    pal = [(0, "3a2618"), (.3, "6a4526"), (.55, "4a3b2c"), (.8, "7a3a22"), (1, "54432a")]
    base = ramp((cid * 5.3) % 1, pal) * (1 + .3 * c.fbm(8, oct=5, k=7) + .08 * grain)[..., None]
    base = mix(base, rgb("1a1009"), seam)
    base = mix(base, rgb("c7b184"), st)
    return dict(height=h, base=np.clip(base, 0, 1), rough=.58 + .2 * (cid <= .5) + .2 * st, ids=cid)


# ------------------------------------------------------------------ METAL
def metal_scale_armor(c):
    def shape(lx, ly):
        return np.minimum((1 - np.clip((ly - .45) / .55, 0, 1) ** 2) * .5 - np.abs(lx), 1 - ly)
    m, lx, ly, idn = _shingles(c, 9, 10, shape, jitter=.05)
    rib = np.exp(-(lx / .07) ** 2) * smooth(.3, .45, ly)
    riv = _dome(np.sqrt((lx / .07) ** 2 + ((ly - .52) / .055) ** 2))
    edge = shape(lx, ly)
    h = .15 + m * (.2 + .5 * ly + .1 * _dome(lx / .6) + .08 * rib + .08 * riv)
    wear = smooth(.55, .95, ly) * smooth(.12, .0, edge) + rib * .6 + riv
    wear = np.clip(wear, 0, 1)
    base = ramp(idn, [(0, "77716a"), (1, "969089")]) * (1 + .12 * c.fbm(30, k=2))[..., None]
    base = mix(base, rgb("cbc6bd"), wear * .8)
    shade = smooth(.62, .45, ly) * m
    rust = smooth(0, .4, c.fbm(7, oct=5, k=3)) * shade
    base = mix(base, rgb("4c2c1a"), np.clip(rust + (~m) * 1.0, 0, 1))
    return dict(height=h + .02 * c.fbm(50, k=4), base=base, rough=.45 - .22 * wear + .35 * rust + .1 * c.fbm(12, k=5),
                metal=np.clip(1 - .85 * rust - (~m), 0, 1).astype(F), ids=idn * m)


def metal_bronze_verdigris(c):
    """Cast bronze with raised invented sunburst medallions; patina collects in recesses."""
    x, y = _wrap(c.u * 2), _wrap(c.v * 2)
    rad, ang = np.sqrt(x * x + y * y), np.arctan2(y, x)
    rays = smooth(-.1, .25, np.cos(ang * 16)) * smooth(.14, .17, rad) * smooth(.34 + .05 * np.cos(ang * 8), .31, rad)
    boss = _dome(rad / .11)
    ring = sum(_dome((rad - rr) / .018) for rr in (.135, .385, .43))
    bx, by = _wrap(c.u * 2 + .5), _wrap(c.v * 2 + .5)
    stud = _dome(np.sqrt(bx * bx + by * by) / .075)
    relief = np.clip(.8 * boss + .45 * rays + .5 * ring + .7 * stud, 0, 1)
    pits, _, pid, _, _ = c.worley(120, k=1)
    pit = smooth(.3, .1, pits) * (pid > .7)
    h = .3 + .42 * relief + .06 * c.fbm(8, oct=6, k=2) - .05 * pit
    low = smooth(.55, .36, h)
    pat = np.clip(low * 1.1 + c.fbm(9, oct=6, gain=.65, k=3) * .9 - .38, 0, 1)
    pat = smooth(.2, .55, pat)
    base = mix(_col(c, "a87a42"), rgb("dcb474"), smooth(.55, .8, h))
    green = ramp(np.clip(.5 + c.fbm(40, k=4), 0, 1), [(0, "2e6b58"), (1, "7fae97")])
    base = mix(base, green, pat)
    return dict(height=h, base=base, rough=.34 + .48 * pat + .1 * c.fbm(30, k=5) - .1 * smooth(.6, .8, h),
                metal=(1 - .92 * pat).astype(F), ids=pat)


def metal_gold_filigree(c):
    """Blackened silver-steel ground with soldered gold scrollwork and granulation."""
    segs = []
    def spiral(cx, cy, R, turns, a0, hand):
        pts = []
        for s in range(60):
            t = s / 59
            a = a0 + hand * turns * 2 * np.pi * t
            rr = R * (1 - .8 * t)
            pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
        for p, q in zip(pts, pts[1:]):
            segs.append((*p, *q, .0065, .0065, 1))
    for i in range(4):
        for j in range(4):
            cx, cy = (i + .5 * (j % 2)) / 4, j / 4
            hand = 1 if (i + j) % 2 == 0 else -1
            spiral(cx + .055, cy + .05, .07, 1.6, hand * 2.4, hand)
            spiral(cx - .055, cy + .12, .062, 1.4, -hand * .8, -hand)
    wire = c.strokes(segs)
    grains = np.zeros_like(c.u)
    for i in range(16):
        for j in range(16):
            x, y = (i + .5 * (j % 2)) / 16, (j + .5) / 16
            d = np.sqrt(_wrap(c.u - x) ** 2 + _wrap(c.v - y) ** 2)
            grains = np.maximum(grains, _dome(d / .008) * .55) if (i + j) % 3 == 0 else grains
    gold = np.maximum(wire, grains * (wire < .1))
    punch, _, _, _, _ = c.worley(90, k=1, jitter=.6)
    h = .3 + .04 * smooth(.45, .1, punch) + .45 * gold + .006 * c.noise(300, k=2) * (gold > 0)
    g = smooth(.03, .2, gold)
    polish = smooth(.75, 1, gold)
    base = mix(_col(c, "4a4a50") * (1 + .2 * c.fbm(9, k=3))[..., None], mix(_col(c, "b98a2e"), rgb("ffdf8c"), polish), g)
    return dict(height=h, base=base, rough=mix(.52 + .1 * c.fbm(20, k=4), .3 - .16 * polish, g),
                metal=mix(.55, 1.0, g).astype(F), ids=g)


def metal_copper_cookware(c):
    """Planished copper: regular small hammer facets in rows, soot and heat tint toward the base."""
    f1, f2, cid, dx, dy = c.worley(18, k=1, jitter=.28, offset_rows=.5)
    facet = np.clip(f1 / .62, 0, 1) ** 2
    h = .45 + .14 * facet + .02 * c.fbm(4, k=2)
    heat = smooth(.55, .95, c.v + .1 * c.fbm(6, k=3))
    soot = smooth(-.05, .35, c.fbm(8, oct=6, gain=.65, k=4)) * heat
    base = mix(_col(c, "c87a54"), rgb("e29a70"), smooth(.5, .9, facet))
    base = mix(base, rgb("6d3550"), smooth(.45, .75, c.v + .12 * c.fbm(5, k=5)) * .45)
    base = base * (1 + .08 * (cid - .5) + .1 * c.fbm(14, k=6))[..., None]
    base = mix(base, rgb("241c18"), soot)
    sc = c.scatter_scratches(500, .03, .0004, k=7)
    return dict(height=h - .008 * sc, base=np.clip(base, 0, 1), rough=.2 + .55 * soot + .14 * sc + .08 * heat,
                metal=(1 - .8 * soot).astype(F), ids=soot)


# ------------------------------------------------------------------ WEAPONS
def weapon_cord_grip(c):
    """Twisted hemp serving on a bow grip: tight coils, ply twist, hand polish."""
    turns = 22
    t = c.v * turns + c.u * 2 + .12 * c.fbm(3, 12, k=1)
    f = t % 1 - .5
    coil = _dome(f / .52)
    coord = c.u * 2 + c.v * turns
    ply = .5 + .5 * np.sin(2 * np.pi * (c.u * 90 + f * 2.2))
    fibre = c.fbm(160, 320, oct=2, k=2)
    hairs = c.scatter_scratches(2500, .018, .0004, angle=.5, spread=2, k=3)
    hand = np.exp(-((_wrap(c.v - .5)) / .2) ** 2) * smooth(-.35, .2, c.fbm(5, k=4))
    h = .15 + coil * (.55 + .18 * ply + .05 * fibre) + .08 * hairs * (1 - hand)
    base = ramp(np.clip(.4 + .5 * ply + .7 * fibre + .2 * c.fbm(30, 4, k=5), 0, 1), [(0, "6d5531"), (1, "bea272")])
    base = base * (.4 + .6 * coil)[..., None]
    base = mix(base, rgb("4a3218"), hand * smooth(.5, .9, coil) * .75)
    base = mix(base, rgb("cdb583"), hairs * (1 - hand) * .6)
    return dict(height=h, base=base, rough=.88 - .42 * hand * coil, ids=(np.floor(t) % 2) * 1.0)


def weapon_urushi_saya(c):
    """Lacquered scabbard: deep black lacquer, sprinkled metal flakes in a drifting band."""
    band = np.exp(-((_wrap(c.v - .5 - .16 * np.sin(2 * np.pi * c.u) - .05 * c.fbm(5, k=1))) / .14) ** 2)
    r = c.rng(2)
    a1, _, aid, _, _ = c.worley(170, k=3)
    flake = smooth(.5, .25, a1) * (aid < band * .8)
    b1, _, bid, dx, dy = c.worley(30, k=4)
    leaf = smooth(.3, .26, np.abs(dx) + np.abs(dy)) * (bid < band * .35)
    gold = np.clip(flake + leaf, 0, 1)
    peel = c.fbm(14, oct=4, k=5)                             # orange-peel of hand-applied coats
    sc = c.scatter_scratches(160, .05, .0004, angle=0.05, spread=.5, k=6)
    koi = smooth(.02, .0, np.abs(_wrap(c.v - .08)) - .012) + smooth(.02, .0, np.abs(_wrap(c.v - .92)) - .012)
    h = .5 + .03 * peel + .03 * gold + .12 * np.clip(koi, 0, 1)
    base = mix(_col(c, "261817"), rgb("481a13"), smooth(-.1, .5, c.fbm(3, oct=4, k=7)))
    base = mix(base, ramp(aid, [(0, "b8862f"), (1, "f1d58a")]), gold)
    base = mix(base, rgb("7a1a12"), np.clip(koi, 0, 1))
    base = mix(base, rgb("6a5a52"), sc * .5)
    return dict(height=h, base=base, rough=.07 + .03 * peel + .3 * sc + .14 * gold, metal=gold.astype(F), ids=gold)


def weapon_wire_grip(c):
    """Sword grip: leather over cord risers, spiral of twisted wire in the valleys."""
    n = 7
    t = c.v * n + c.u
    f = t % 1
    riser = _dome(np.abs(f - .62) / .42)
    wd = f - .12
    wire = _dome(wd / .075)
    twist = .5 + .5 * np.sin(2 * np.pi * (c.u * 70 + wd * 7))
    g1, g2, _, _, _ = c.worley(90, k=1)
    grain = smooth(0, .3, g2 - g1)
    hand = smooth(-.15, .35, c.fbm(3, 4, oct=4, k=2))
    h = .2 + .45 * riser + .03 * grain * (riser > 0) + wire * (.3 + .14 * twist)
    iswire = smooth(.05, .25, wire)
    base = ramp(np.clip(.5 + .7 * c.fbm(9, oct=5, k=3), 0, 1), [(0, "17100c"), (1, "33221a")])
    base = base * (.75 + .25 * grain)[..., None]
    base = mix(base, rgb("6a4630"), hand * smooth(.75, 1, riser))
    base = mix(base, mix(_col(c, "77726a"), rgb("d5d0c4"), twist), iswire)
    return dict(height=h, base=base, rough=mix(.66 - .28 * hand * riser, .42 - .2 * twist, iswire),
                metal=iswire.astype(F), ids=iswire)


# ------------------------------------------------------------------ WOOD
def wood_banded_shield(c):
    """Vertical oak planks, iron straps with nails, hacks from blows."""
    n = 6
    x = c.u * n + .5
    i = np.floor(x).astype(int) % n
    lx = x % 1
    r = c.rng(1)
    off = r.random(n).astype(F)[i]
    warp = .05 * c.fbm(5, 2, k=2)
    grain = (lx * 7 + warp * 30 + 3 * c.fbm(3, 2, k=3, v=c.v + off) + off * 9) % 1
    late = smooth(.55, .9, grain) * smooth(1, .93, grain)
    pores = smooth(.25, .5, c.noise(260, 34, k=4)) * smooth(.4, .1, grain)
    gap = smooth(.012, .028, np.minimum(lx, 1 - lx))
    hacks = c.strokes([(x0, y0, x0 + .12, y0 + d, .006, .0008, 1)
                       for x0, y0, d in zip(r.random(18), r.random(18), r.uniform(-.09, .09, 18))])
    band = np.zeros_like(c.u)
    nail = np.zeros_like(c.u)
    for by in (.2, .8):
        band = np.maximum(band, smooth(.062, .056, np.abs(c.v - by) + .004 * c.noise(30, 4, k=5)))
        for k in range(n * 2):
            d = np.sqrt(_wrap(c.u - (k + .5) / (n * 2)) ** 2 + (c.v - by) ** 2)
            nail = np.maximum(nail, _dome(d / .018))
    h = gap * (.42 + .06 * late - .05 * pores) - .22 * hacks * (1 - band) + band * .2 + nail * .2 - .03 * hacks * band
    wood = ramp(np.clip(.25 + .5 * off + .35 * c.fbm(14, 3, k=6), 0, 1), [(0, "4f3820"), (1, "87653c")])
    wood = wood * (1 - .35 * late - .35 * pores)[..., None]
    wood = mix(wood, rgb("c09a66"), smooth(.35, .8, hacks) * .8)
    wood = wood * (.3 + .7 * gap)[..., None]
    iron = ramp(np.clip(.5 + c.fbm(12, oct=5, k=7), 0, 1), [(0, "68625c"), (1, "8d867e")])
    rust = smooth(.05, .4, c.fbm(9, oct=6, k=8)) * (1 - nail * .7)
    iron = mix(iron, rgb("5e3018"), rust)
    iron = mix(iron, rgb("c4bfb5"), np.clip(smooth(.7, 1, nail) + hacks * .8, 0, 1) * .8)
    stain = smooth(.11, .06, np.abs(_wrap(c.v - .27))) * smooth(0, .4, c.fbm(20, 3, k=9)) * (1 - band)
    wood = mix(wood, rgb("4a2410"), stain * .6)
    m = np.clip(band + smooth(.1, .4, nail), 0, 1)
    return dict(height=h, base=mix(wood, iron, m), rough=mix(.74 + .1 * pores, .5 + .3 * rust, m),
                metal=(m * (1 - .85 * rust)).astype(F), ids=m)


def wood_carved_rosewood(c):
    """Dark ray-figured wood with a carved interlaced knot panel (archer-mage stave fitting)."""
    k = 4
    x, y = c.u * k, c.v * k
    lines = np.zeros_like(c.u)
    over = np.zeros_like(c.u)
    for ox, oy in ((0, 0), (.5, .5)):
        px, py = _wrap(x - ox), _wrap(y - oy)
        rr = np.sqrt(px * px + py * py)
        ring = _dome((rr - .40) / .075)
        lift = .5 + .5 * np.sin(np.arctan2(py, px) * 4 + (0 if ox == 0 else np.pi))
        z = ring * (.65 + .35 * lift)
        lines = np.maximum(lines, z)
    groove = smooth(.02, .2, lines)
    curve = c.fbm(2, 3, oct=4, k=1)
    g = (c.v * 30 + curve * 7 + .5 * c.fbm(12, k=2)) % 1
    dark = smooth(.6, .9, g) * smooth(1, .92, g)
    flake = smooth(.3, .6, c.noise(12, 190, k=3))
    tool = c.fbm(40, 40, oct=2, k=4) * (1 - groove)
    h = .3 + .5 * lines + .03 * tool - .02 * dark
    base = ramp(np.clip(.5 + .9 * curve, 0, 1), [(0, "32100c"), (.5, "562018"), (1, "7a3522")])
    base = base * (1 - .45 * dark)[..., None]
    base = mix(base, rgb("93492c"), flake * .35)
    base = mix(base, rgb("b0764a"), smooth(.78, .98, lines) * .7)
    recess = smooth(.02, .0, lines) * smooth(.0, .3, c.blur(groove, .01))
    base = mix(base, rgb("140705"), recess * .8)
    return dict(height=h, base=base, rough=.36 + .4 * recess - .14 * smooth(.7, 1, lines) + .08 * flake, ids=groove)


# ------------------------------------------------------------------ STONE
def stone_veined_marble(c):
    wu = c.u + .12 * c.fbm(2, oct=6, k=1)
    wv = c.v + .12 * c.fbm(2, oct=6, k=2)
    t1 = np.sin(2 * np.pi * (wu * 2 + wv * 1) + 4 * c.fbm(3, oct=6, k=3))
    big = smooth(.22, 0, np.abs(t1)) * smooth(-.4, .3, c.noise(3, k=4))
    fine = smooth(.07, 0, np.abs(c.fbm(5, oct=6, k=5, u=wu, v=wv))) * smooth(-.1, .3, c.noise(5, k=6))
    cloud = c.fbm(4, oct=7, gain=.6, k=7)
    slab = 2
    joint = smooth(.0035, .0015, np.minimum(np.abs(_wrap(c.u * slab - .5)), np.abs(_wrap(c.v * slab - .5))) / slab)
    base = ramp(np.clip(.6 + .8 * cloud, 0, 1), [(0, "bdb7ae"), (1, "e6e2d9")])
    base = mix(base, rgb("5f6470"), big * .75)
    base = mix(base, rgb("8a7458"), fine * .7)
    base = mix(base, rgb("3c382f"), joint)
    foot = smooth(0, .45, c.fbm(2, oct=4, k=8))              # polished path worn dull
    h = .6 - .01 * fine - .3 * joint + .004 * cloud
    return dict(height=h, base=base, rough=.1 + .28 * foot + .5 * joint + .05 * fine, sss=.3 * (1 - big), ids=np.clip(big + fine, 0, 1))


def stone_old_brick(c):
    rows, cols = 12, 4
    wv = c.v + .5 / rows + .003 * c.fbm(20, k=1)
    wu = c.u + .004 * c.fbm(20, k=2)
    j = np.floor(wv * rows).astype(int)
    x = wu * cols + .5 * (j % 2) + .25
    i = np.floor(x).astype(int)
    lx, ly = x % 1, (wv * rows) % 1
    r = c.rng(3)
    tone = r.random((rows, cols)).astype(F)[j % rows, i % cols]
    shift = r.random((rows, cols)).astype(F)[j % rows, i % cols]
    d = np.minimum(np.minimum(lx, 1 - lx) / cols, np.minimum(ly, 1 - ly) / rows) + .004 * c.fbm(28, oct=4, k=4)
    brick = smooth(.006, .009, d)
    spall = smooth(.18, .34, c.fbm(9, oct=6, k=5) + .25 * (tone - .5))
    sand, _, sid, _, _ = c.worley(160, k=6)
    h = brick * (.55 + .12 * (shift - .5) + .06 * c.fbm(24, oct=5, k=7) - .16 * spall) + (1 - brick) * (.34 + .08 * _dome(sand) * sid)
    base = ramp(tone, [(0, "6d2e1e"), (.4, "95452a"), (.75, "a8603a"), (1, "4a2a24")]) * (1 + .3 * c.fbm(30, oct=4, k=8))[..., None]
    base = mix(base, rgb("b4734e"), spall * .7)
    mortar = ramp(sid, [(0, "7d7566"), (1, "c2b9a4")])
    base = mix(mortar, base, brick)
    salt = smooth(.1, .5, c.fbm(5, oct=6, k=9)) * smooth(.3, .9, c.v)
    base = mix(base, rgb("cdc8bd"), salt * .5 * smooth(.02, .2, c.noise(60, k=10) + .3))
    return dict(height=h, base=np.clip(base, 0, 1), rough=.86 - .06 * brick + .05 * salt, ids=brick)


def stone_ritual_hex(c):
    """Hexagonal temple floor, every third tile carved with a concentric invented seal."""
    cols, rows = 4, 4
    f1, f2, cid, dx, dy = c.worley(cols, rows, k=1, jitter=0.0, offset_rows=.5)
    d = np.maximum(np.abs(dy) * .5 + np.abs(dx) * .866, np.abs(dx))
    joint = smooth(.455, .48, d)
    j = np.floor(c.v * rows).astype(int) % rows
    i = np.floor(c.u * cols - .5 * (j % 2) - dx * 0).astype(int) % cols
    carve = (cid > .62).astype(F)
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    seal = smooth(.022, .008, np.abs(rr - .31)) + smooth(.022, .008, np.abs(rr - .2))
    seal += smooth(.12, .05, np.abs(np.sin(ang * 6 + cid * 9))) * ((rr > .2) & (rr < .31))
    seal += smooth(.02, .008, np.abs(rr - .11 * (1 + .3 * np.cos(ang * 3 + cid * 7))))
    seal = np.clip(seal, 0, 1) * carve
    fos = c.fbm(16, oct=6, gain=.65, k=2)
    pit, _, pid, _, _ = c.worley(80, k=3)
    pits = smooth(.3, .1, pit) * (pid > .65)
    h = .55 + .08 * fos - .25 * joint - .12 * seal - .05 * pits + .06 * (dx * (cid - .5) + dy * ((cid * 7) % 1 - .5))
    base = ramp(np.clip(.25 + .5 * ((cid * 3.3) % 1) + .6 * fos, 0, 1), [(0, "776a54"), (1, "b8a884")])
    base = mix(base, rgb("4a3f30"), seal * .75)
    base = mix(base, rgb("2b261d"), joint)
    base = base * (1 - .2 * pits)[..., None]
    return dict(height=h, base=base, rough=.7 + .2 * joint - .2 * smooth(.3, 0, rr) * (1 - carve), ids=seal)


# ------------------------------------------------------------------ GROUND
def ground_meadow_grass(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((760, 2)):                          # tufts
        a0 = r.random() * 6.283
        hue = r.random()
        for _ in range(9):
            a = a0 + r.normal(0, .8)
            l = r.uniform(.018, .055)
            mx, my = x + np.cos(a) * l * .6, y + np.sin(a) * l * .6
            a2 = a + r.normal(0, .5)
            z = r.uniform(.3, 1)
            segs.append((x, y, mx, my, .0032, .0024, z * .85, hue))
            segs.append((mx, my, mx + np.cos(a2) * l * .5, my + np.sin(a2) * l * .5, .0024, .0004, z, hue))
    tag = np.zeros_like(c.u)
    h = c.strokes(segs, val=tag)
    soil = ramp(np.clip(.5 + c.fbm(30, oct=4, k=2), 0, 1), [(0, "1f170d"), (1, "4a3820")])
    blade = ramp(tag, [(0, "2f4a18"), (.4, "4d6b22"), (.75, "73862f"), (1, "a89650")])
    base = mix(soil, blade * (.45 + .65 * h)[..., None], smooth(.02, .2, h))
    fl, _, fid, fx, fy = c.worley(22, k=3)
    petals = smooth(.16, .12, fl * (1 + .35 * np.cos(np.arctan2(fy, fx) * 5))) * (fid > .93)
    base = mix(base, rgb("d9d3b8"), petals)
    base = mix(base, rgb("c99a22"), smooth(.05, .035, fl) * (fid > .93))
    return dict(height=np.maximum(h, petals * .95), base=np.clip(base, 0, 1), rough=.72 + .2 * (1 - h), sss=.5 * smooth(.02, .2, h), ids=tag)


def ground_dune_sand(c):
    wu = c.u + .05 * c.fbm(3, oct=4, k=1)
    wv = c.v + .05 * c.fbm(3, oct=4, k=2)
    phase = (wv * 11 + wu * 2 + .35 * c.fbm(4, k=3)) % 1
    ripple = np.where(phase < .72, smooth(0, .72, phase), 1 - smooth(.72, 1, phase))   # steep lee side
    g1, _, gid, _, _ = c.worley(256, k=4)
    grain = _dome(g1 / .7)
    sh, _, sid, dx, dy = c.worley(18, k=5)
    shells = smooth(.2, .15, np.sqrt((dx * 1.6) ** 2 + dy ** 2)) * (sid > .86)
    h = .25 + .45 * ripple + .03 * grain * gid + .12 * shells * (.6 + .4 * np.cos(np.arctan2(dy, dx) * 14))
    base = ramp(np.clip(.6 + .3 * (gid - .5) + .25 * c.fbm(3, k=6), 0, 1), [(0, "96774c"), (1, "d9bd8a")])
    base = mix(base, rgb("6b5436"), smooth(.35, 0, ripple) * smooth(.0, .5, c.noise(130, k=7)) * .8)   # heavy grains settle
    base = mix(base, rgb("4a3a28"), (gid > .97) * grain)
    base = mix(base, rgb("e8ddc8"), shells)
    return dict(height=h, base=base, rough=.93 - .4 * shells - .25 * (gid < .02), ids=shells)


def ground_mossy_roots(c):
    r = c.rng(1)
    segs = []
    for k in range(5):
        x, y, a = k / 5 + r.uniform(-.05, .05), r.random(), 1.57 + r.normal(0, .4)
        w = r.uniform(.028, .045)
        for s in range(46):
            nx, ny = x + np.cos(a) * .028, y + np.sin(a) * .028
            ww = w * (1 - s / 60)
            segs.append((x, y, nx, ny, ww, ww * .97, .9))
            if s % 13 == 7:
                bx, by, ba = x, y, a + r.choice([-1, 1]) * r.uniform(.8, 1.4)
                for t in range(12):
                    cx, cy = bx + np.cos(ba) * .022, by + np.sin(ba) * .022
                    segs.append((bx, by, cx, cy, ww * .5 * (1 - t / 14), ww * .45 * (1 - t / 14), .65))
                    bx, by, ba = cx, cy, ba + r.normal(0, .2)
            x, y, a = nx, ny, a + r.normal(0, .14)
    root = c.blur(c.strokes(segs), .0025)
    bark = (1 - np.abs(c.fbm(50, 9, oct=4, k=2))) ** 4
    m1, _, mid, _, _ = c.worley(90, k=3)
    clump = _dome(m1 / .8)
    moss_area = smooth(-.08, .18, c.fbm(4, oct=5, k=4) - .25 * (root > .5))
    h = np.maximum(.18 + .1 * c.fbm(14, oct=5, k=5), root * .85 - .06 * bark * (root > .1))
    h = h + moss_area * (.06 + .1 * clump * (.5 + mid))
    soil = ramp(np.clip(.5 + c.fbm(40, oct=4, k=6), 0, 1), [(0, "17100a"), (1, "3c2c1a")])
    wood = ramp(np.clip(.5 + .8 * c.fbm(12, 4, k=7), 0, 1), [(0, "4d3d2c"), (1, "857058")]) * (1 - .4 * bark)[..., None]
    base = mix(soil, wood, smooth(.05, .3, root))
    moss = ramp(np.clip(.2 + .6 * mid + .5 * c.fbm(8, k=8), 0, 1), [(0, "233512"), (.6, "4a6420"), (1, "80903a")])
    base = mix(base, moss * (.55 + .55 * clump)[..., None], moss_area)
    return dict(height=h, base=np.clip(base, 0, 1), rough=.82 + .12 * moss_area, ids=moss_area)


# ------------------------------------------------------------------ MAGIC
def magic_frost_rime(c):
    """Dendritic ice feathers growing from seeds over dark blue ice."""
    r = c.rng(1)
    segs = []
    for x, y in r.random((17, 2)):
        a0 = r.random() * 6.283
        for arm in range(6):
            a = a0 + arm * np.pi / 3
            L = r.uniform(.09, .17)
            for s in range(12):
                t0, t1 = s / 12, (s + 1) / 12
                p = (x + np.cos(a) * L * t0, y + np.sin(a) * L * t0)
                segs.append((*p, x + np.cos(a) * L * t1, y + np.sin(a) * L * t1, .0028 * (1 - .6 * t0), .0028 * (1 - .6 * t1), 1 - .3 * t0))
                for side in (-1, 1):
                    b = a + side * np.pi / 3
                    l = L * .34 * (1 - t0) * r.uniform(.6, 1.2)
                    segs.append((*p, p[0] + np.cos(b) * l, p[1] + np.sin(b) * l, .0018, .0004, .75 - .3 * t0))
    frost = c.strokes(segs)
    f1, f2, cid, _, _ = c.worley(4, k=2, u=c.u + .04 * c.fbm(6, k=3), v=c.v + .04 * c.fbm(6, k=4))
    crack = smooth(.025, 0, f2 - f1)
    haze = smooth(-.2, .5, c.fbm(7, oct=6, k=5))
    h = .35 + .4 * frost + .08 * haze - .1 * crack
    base = ramp(np.clip(.3 + .5 * c.fbm(3, k=6) + .3 * cid, 0, 1), [(0, "0c2036"), (1, "2b5872")])
    base = mix(base, rgb("7fa8c0"), haze * .35 + crack * .5)
    base = mix(base, rgb("e4f2fa"), smooth(.05, .7, frost))
    em = np.clip(crack * .7 + smooth(.8, 1, frost) * .5, 0, 1)
    return dict(height=h, base=base, rough=mix(.06 + .12 * haze, .5, smooth(.05, .5, frost)),
                emissive=rgb("8fe6ff") * em[..., None] * .7, sss=.7 * (1 - frost), ids=smooth(.05, .3, frost))


def magic_heartwood_veins(c):
    """Living bark split by glowing sap veins that branch upward."""
    r = c.rng(1)
    segs = []
    def grow(x, y, a, w, depth):
        for s in range(int(r.integers(7, 14))):
            nx, ny = x + np.cos(a) * .022, y + np.sin(a) * .022
            segs.append((x, y, nx, ny, w, w * .92, min(1, .45 + w * 80)))
            x, y, w = nx, ny, w * .92
            a += r.normal(0, .22) + (-1.57 - a) * .15
            if depth < 3 and r.random() < .17:
                grow(x, y, a + r.choice([-1, 1]) * r.uniform(.6, 1.1), w * .75, depth + 1)
    for i in range(7):
        grow((i + .5) / 7 + r.uniform(-.05, .05), r.random(), -1.57, .0085, 0)
        grow((i + .9) / 7, r.random(), -1.57, .005, 1)
    vein = c.strokes(segs)
    wu = c.u + .035 * c.fbm(8, 4, k=2)
    a1, a2, aid, _, _ = c.worley(16, 4, k=3, u=wu)
    plate = smooth(0, .32, a2 - a1)
    fib = c.fbm(120, 8, oct=3, k=4, u=wu)
    h = .15 + .5 * plate + .12 * fib - .22 * smooth(.05, .5, vein) + .06 * c.blur(vein, .006)
    base = ramp(np.clip(.3 + .5 * aid + .7 * fib, 0, 1), [(0, "2b2018"), (1, "6a543c")]) * (.4 + .6 * plate)[..., None]
    base = mix(base, rgb("2c4a1c"), smooth(.05, .3, c.blur(vein, .008)) * .6)
    base = mix(base, rgb("9fd860"), smooth(.1, .5, vein))
    pulse = .7 + .5 * c.noise(5, k=5)
    emissive = ramp(np.clip(vein * pulse, 0, 1), [(0, "000000"), (.3, "123c0c"), (.7, "57c21c"), (1, "e6ff9a")])
    return dict(height=h, base=base, rough=.85 - .6 * smooth(.1, .5, vein), emissive=emissive, ids=smooth(.1, .4, vein))


def magic_astral_cloth(c):
    """Night-dyed satin with embroidered constellations that shine, and a faint nebula."""
    w, _, tone = _weave(c, 180, 180, lambda i, j: (i + 3 * j) % 8 != 0, slub=.1, k=4, gap=1.15)
    r = c.rng(5)
    stars = [(x, y) for x, y in r.random((64, 2))]
    lines, dots = [], []
    used = set()
    for i, (x, y) in enumerate(stars):
        near = sorted((np.hypot(_wrap(x - a), _wrap(y - b)), j) for j, (a, b) in enumerate(stars) if j != i)
        for d, j in near[:1 + int(r.random() < .35)]:
            if d < .2 and (min(i, j), max(i, j)) not in used:
                used.add((min(i, j), max(i, j)))
                a, b = stars[j]
                lines.append((x, y, x + _wrap(a - x), y + _wrap(b - y), .0014, .0014, .6))
        s = .008 + .016 * r.random() ** 2
        for ang in (0, .785, 1.571, 2.356):
            ll = s * (1 if ang in (0, 1.571) else .55)
            dots.append((x - np.cos(ang) * ll, y - np.sin(ang) * ll, x, y, .0004, .003, 1))
            dots.append((x, y, x + np.cos(ang) * ll, y + np.sin(ang) * ll, .003, .0004, 1))
    ln, st = c.strokes(lines), c.strokes(dots)
    thread = np.clip(ln + st, 0, 1)
    neb = smooth(-.1, .5, c.fbm(3, oct=6, k=6, u=c.u + .1 * c.fbm(4, k=7)))
    h = .4 * w + .45 * thread
    base = mix(_col(c, "1b2050"), rgb("3a2a66"), neb) * (.75 + .25 * w)[..., None]
    base = mix(base, rgb("c8c6d8"), smooth(.03, .4, thread))
    tiny = (c.noise(380, k=8) > .72) * neb
    emissive = rgb("bcd4ff") * np.clip(st * 1.1 + ln * .45 + tiny * .6, 0, 1)[..., None]
    m = smooth(.03, .4, thread)
    return dict(height=h, base=np.clip(base, 0, 1), rough=mix(.42 + .2 * (1 - w), .3, m), metal=(m * .7).astype(F),
                emissive=emissive, ids=m)
