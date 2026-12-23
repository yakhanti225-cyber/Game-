"""Skin, hair/fur, fabric, leather. Each function is its own construction, not a recolour."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp


# ------------------------------------------------------------------ SKIN
def _skin_base(c, pore_n, pore_depth, tone, blush, line_amt):
    wu = c.u + .006 * c.fbm(18, oct=3, k=1)
    wv = c.v + .006 * c.fbm(18, oct=3, k=2)
    # micro relief: polygonal plates separated by fine furrows, pores at some junctions
    f1, f2, cid, _, _ = c.worley(pore_n, k=3, u=wu, v=wv)
    furrow = 1 - smooth(.0, .16, f2 - f1)
    p1, _, pid, _, _ = c.worley(int(pore_n * .72), k=4, u=wu, v=wv)
    pores = (1 - smooth(.04, .12 + .12 * pid, p1)) * (pid > .35)
    lumps = c.fbm(9, oct=4, k=5)
    h = .6 + .10 * lumps - furrow * line_amt - pores * pore_depth + .03 * c.fbm(90, oct=3, k=6)
    # colour: melanin mottling, haemoglobin zones, capillaries - independent fields
    base = np.broadcast_to(rgb(tone), (*c.u.shape, 3)).copy()
    base = mix(base, base * F([.86, .78, .72]), smooth(.05, .55, c.fbm(34, oct=5, k=8)) * .42)
    base = mix(base, rgb(blush), smooth(-.05, .6, c.fbm(3, oct=4, k=9)) * .36)
    veins = 1 - smooth(0, .09, np.abs(c.fbm(11, oct=4, k=10, u=wu + .02 * c.noise(7, k=11))))
    base = mix(base, base * F([1.0, .80, .84]), veins * smooth(0, .4, c.noise(5, k=12)) * .35)
    base = base * (1 - .07 * pores[..., None] - .035 * furrow[..., None])
    rough = .47 + .10 * furrow + .08 * pores + .07 * c.fbm(6, oct=4, k=13)
    return h, base, rough


def skin_youth_cheek(c):
    h, base, rough = _skin_base(c, 62, .12, "cf9478", "c06a5e", .045)
    sss = .75 + .15 * c.fbm(5, k=20)
    return dict(height=h, base=base, rough=rough, sss=sss, ids=np.zeros_like(h))


def skin_aged_brow(c):
    h, base, rough = _skin_base(c, 46, .15, "bd866c", "ad6255", .085)
    r = c.rng(30)
    segs = []
    for i, y in enumerate((.12, .31, .47, .66, .83)):       # expression lines follow one axis
        x, yy = -.05 + r.random() * .2, y + r.uniform(-.03, .03)
        for s in range(26):
            nx, ny = x + .05, yy + r.uniform(-.008, .008)
            if r.random() > .12:
                segs.append((x, yy, nx, ny, .0035 + .004 * r.random(), .003, .6 + .4 * r.random()))
            x, yy = nx, ny
    segs += [(x, y, x + r.uniform(.02, .07), y + r.uniform(-.02, .02), .0018, .0008, .55)
             for x, y in r.random((140, 2))]
    wr = c.blur(c.strokes(segs), .003)
    h = h - wr * .30 + c.blur(np.roll(wr, int(.012 * c.res), 0), .008) * .07
    a1, _, aid, _, _ = c.worley(17, k=31, u=c.u + .02 * c.fbm(24, k=32), v=c.v + .02 * c.fbm(24, k=33))
    spots = (1 - smooth(.10, .34, a1)) * (aid > .72)
    base = mix(base, rgb("8a5540"), spots * .55)
    base = base * (1 - .10 * wr[..., None])
    return dict(height=h, base=base, rough=rough + .08 * wr + .04 * spots,
                sss=.55 - .1 * spots, ids=(spots > .4) * 1.0)


def skin_fighter_knuckle(c):
    h, base, rough = _skin_base(c, 40, .08, "a8735a", "a4483f", .10)
    r = c.rng(40)
    # four knuckles in a row: callus sits on the striking surface only
    call = np.zeros_like(h)
    for i in range(4):
        du = np.abs((c.u - (i + .5) / 4 + .5) % 1 - .5) / .10
        dv = (c.v - .5) / .17
        call = np.maximum(call, 1 - smooth(.5, 1.25, np.sqrt(du * du + dv * dv) + .22 * c.fbm(16, k=41)))
    creases = []
    for i in range(4):
        for j in range(16):
            x = (i + .5) / 4 + r.uniform(-.09, .09)
            y = r.choice([.24, .76]) + r.uniform(-.07, .07)
            creases.append((x - .05, y, x + .05, y + r.uniform(-.015, .015), .003, .001, 1))
    cr = c.blur(c.strokes(creases), .002)
    # split skin and healed scars, only across the calluses
    scars = [(x, .5 + r.uniform(-.09, .09), x + r.uniform(-.05, .05), .5 + r.uniform(-.09, .09),
              .0045, .0015, 1) for x in (.11, .16, .37, .64, .69, .9)]
    sc = c.strokes(scars)
    cracks = (1 - smooth(0, .1, np.abs(c.fbm(30, oct=3, k=42)))) * smooth(.4, .9, call)
    h = h + .13 * call - .2 * cr + .06 * sc - .07 * cracks
    base = mix(base, rgb("b98560"), call * .5)
    base = mix(base, rgb("7f2f2a"), smooth(.55, 1, call) * smooth(0, .5, c.fbm(12, k=43)) * .4)
    base = mix(base, rgb("cf9a8e"), sc * .7)
    base = base * (1 - .22 * cracks[..., None])
    rough = rough + .18 * call - .2 * sc + .1 * cracks
    return dict(height=h, base=base, rough=rough, sss=.6 - .3 * call, ids=(sc > .3) * 1.0)


# ------------------------------------------------------------------ HAIR / FUR
def hair_card_strands(c):
    """Card atlas: 4 columns of strand clumps, root at top, with opacity."""
    r = c.rng(1)
    segs = []
    for col, (n, curl) in enumerate(((420, .004), (300, .012), (210, .022), (90, .034))):
        for _ in range(n):
            x = (col + .5) / 4 + r.normal(0, .032)
            y, ph, tag = .02 + r.random() * .06, r.random() * 6.28, r.random()
            end = .55 + r.random() * .42
            steps = 22
            px = x
            for s in range(steps):
                t0, t1 = s / steps, (s + 1) / steps
                nx = x + (x - (col + .5) / 4) * (-.45 * t1) + curl * np.sin(ph + t1 * 11) * t1
                segs.append((px, y + (end - y) * t0, nx, y + (end - y) * t1,
                             .0014 * (1 - .7 * t0), .0014 * (1 - .7 * t1), .45 + .55 * tag, tag))
                px = nx
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    op = smooth(.03, .3, s)
    base = ramp(np.clip(.15 + .7 * tag + .12 * c.noise(3, 40, k=2), 0, 1),
                [(0, "20140e"), (.45, "4a2e1c"), (.8, "7b5232"), (1, "a67a4c")])
    base = base * (.6 + .4 * smooth(.02, .5, c.v))[..., None]     # darker root
    return dict(height=s, base=base, rough=.38 + .2 * (1 - tag) + .1 * smooth(.6, 1, c.v),
                opacity=op, ids=tag)


def fur_wolf_pelt(c):
    r = c.rng(3)
    under, guard, tag = [], [], np.zeros_like(c.u)
    flow = lambda x, y: 1.5708 + .55 * np.sin(2 * np.pi * (x + .3 * np.sin(2 * np.pi * y))) * .8
    for x, y in r.random((5200, 2)):
        a = flow(x, y) + r.normal(0, .55)
        l = .02 + r.random() * .025
        under.append((x, y, x + np.cos(a) * l, y + np.sin(a) * l, .0018, .0004, .2 + .25 * r.random(), .2))
    for i in range(560):                          # guard hairs grow in locks
        x, y = r.random(2)
        a0 = flow(x, y) + r.normal(0, .18)
        t = r.random()
        for _ in range(9):
            ox, oy = r.normal(0, .009, 2)
            a = a0 + r.normal(0, .09)
            l = .06 + r.random() * .05
            guard.append((x + ox, y + oy, x + ox + np.cos(a) * l, y + oy + np.sin(a) * l,
                          .0019, .0003, .5 + .4 * r.random() + .1 * t, np.clip(t + r.normal(0, .08), 0, 1)))
    h = c.strokes(under, val=tag)
    h = c.strokes(guard, out=h, val=tag)
    patch = smooth(-.3, .4, c.fbm(3, oct=4, k=4))
    base = ramp(np.clip(tag * .75 + .25 * patch, 0, 1),
                [(0, "2b2622"), (.35, "57504a"), (.7, "8d867c"), (1, "c9c2b4")])
    base = base * (.45 + .55 * smooth(0, .75, h))[..., None]
    return dict(height=h, base=base, rough=.62 + .2 * (1 - h), opacity=smooth(.02, .22, h), ids=tag)


# ------------------------------------------------------------------ FABRIC
def _weave(c, nx, ny, pattern, slub=.35, k=0, gap=.92):
    """pattern(i,j) -> True where warp is on top. Returns height, warp_mask, thread tone."""
    r = c.rng(k + 5)
    wu = c.u + (.35 / nx) * c.fbm(6, 14, k=k + 1) + (.12 / nx) * c.noise(40, k=k + 2)
    wv = c.v + (.35 / ny) * c.fbm(14, 6, k=k + 3) + (.12 / ny) * c.noise(40, k=k + 4)
    x, y = wu * nx + .5, wv * ny + .5
    i, j = np.floor(x).astype(int) % nx, np.floor(y).astype(int) % ny
    fx, fy = x % 1 - .5, y % 1 - .5
    wt = (1 + slub * (r.random(nx) - .5) * 2).astype(F)
    ft = (1 + slub * (r.random(ny) - .5) * 2).astype(F)
    wwarp = gap * .5 * np.clip(wt[i] + slub * c.noise(nx // 2, 9, k=k + 8), .5, 1.25)
    wweft = gap * .5 * np.clip(ft[j] + slub * c.noise(9, ny // 2, k=k + 9), .5, 1.25)
    top = pattern(i, j)
    hw = np.sqrt(np.clip(1 - (fx / wwarp) ** 2, 0, 1))
    hf = np.sqrt(np.clip(1 - (fy / wweft) ** 2, 0, 1))
    # over/under crimp along each yarn
    up_w = top.astype(F)
    zw = hw * (.55 + .35 * up_w + .1 * np.cos(np.pi * fy) * up_w)
    zf = hf * (.55 + .35 * (1 - up_w) + .1 * np.cos(np.pi * fx) * (1 - up_w))
    warp_vis = zw >= zf
    h = np.maximum(zw, zf)
    twist = np.where(warp_vis, np.sin((fx * 2.2 + y * 3.1) * 6.283), np.sin((fy * 2.2 + x * 3.1) * 6.283))
    h = h * (1 + .07 * twist)
    tone = np.where(warp_vis, wt[i], ft[j])
    return h.astype(F), warp_vis, tone.astype(F)


def fabric_linen_plain(c):
    h, warp, tone = _weave(c, 88, 80, lambda i, j: (i + j) % 2 == 0, slub=.45)
    hairs = c.scatter_scratches(2600, .022, .0005, k=2)
    base = ramp(np.clip((tone - .5) + .15 * c.fbm(5, k=3), 0, 1),
                [(0, "8b7a5b"), (.5, "b3a27f"), (1, "c9ba98")])
    base = base * (.55 + .45 * smooth(0, .8, h))[..., None]
    base = mix(base, rgb("cdc0a0"), hairs * .5)
    return dict(height=h * .9 + .1 * hairs, base=base, rough=.86 + .08 * (1 - h),
                sss=np.full_like(h, .25), ids=warp * 1.0)


def fabric_wool_herringbone(c):
    def pat(i, j):
        d = np.where((i // 16) % 2 == 0, i + j, j - i)       # twill reverses every 16 ends
        return d % 4 < 2
    h, warp, tone = _weave(c, 96, 96, pat, slub=.25, k=20, gap=1.05)
    fuzz = c.scatter_scratches(7000, .02, .0006, k=21, strength=(.2, .8))
    base = np.where(warp[..., None], rgb("4b4a46"), rgb("77705f"))
    base = base * (.62 + .38 * h)[..., None] * (1 + .1 * c.fbm(4, k=22))[..., None]
    base = mix(base, rgb("8d877a"), fuzz * .35)
    pill, _, pid, _, _ = c.worley(30, k=23)
    pills = (1 - smooth(.05, .14, pill)) * (pid > .86)       # wool pills
    base = mix(base, rgb("8a8375"), pills * .7)
    return dict(height=c.blur(h, .0012) + .12 * fuzz + .2 * pills, base=base,
                rough=.93 - .05 * h, ids=warp * 1.0)


def fabric_silk_damask(c):
    """Satin ground with a woven ogee / quatrefoil motif (weft face), gold-toned."""
    u, v = c.u * 4, c.v * 4
    def motif(u, v):
        x, y = (u % 1) - .5, (v % 1) - .5
        r = np.sqrt(x * x + y * y)
        a = np.arctan2(y, x)
        flower = smooth(.012, -.012, r - (.17 + .09 * np.abs(np.cos(2 * a)) ** .6))
        eye = smooth(.012, -.012, r - .06)
        ring = smooth(.014, -.004, np.abs(r - .33 - .025 * np.cos(8 * a)) - .014)
        return np.clip(flower - eye + ring, 0, 1)
    m = np.maximum(motif(u, v), motif(u + .5, v + .5) * 1.0)
    satin = lambda i, j: (i + 2 * j) % 5 != 0
    hs, warp, tone = _weave(c, 200, 200, satin, slub=.12, k=30, gap=1.15)
    mi = np.floor(c.u * 200).astype(int)
    mj = np.floor(c.v * 200).astype(int)
    mw = m > .5
    hw, warp2, _ = _weave(c, 200, 200, lambda i, j: (i + 2 * j) % 5 == 0, slub=.12, k=31, gap=1.15)
    h = np.where(mw, hw * .8 + .2, hs * .7)
    ground = ramp(np.clip(.5 + .8 * c.fbm(30, 3, k=32), 0, 1), [(0, "27123a"), (1, "3d1f52")])
    gold = ramp(np.clip((tone - .7) * 1.6 + .3 * c.fbm(40, k=33), 0, 1), [(0, "8c6a2c"), (1, "c9a85a")])
    base = np.where(mw[..., None], gold, ground) * (.75 + .25 * h)[..., None]
    rough = np.where(mw, .34, .27) + .12 * (1 - h) + .06 * c.fbm(8, k=34)
    return dict(height=c.blur(h, .0008), base=base, rough=rough,
                metal=np.where(mw, .65, 0).astype(F), ids=mw * 1.0)


def fabric_handwrap_gauze(c):
    """Overlapping cloth bands of a fist wrap; grime and dried blood where knuckles hit."""
    bands = 5
    t = c.v * bands + c.u * 2 + .12 * c.fbm(3, k=40)        # diagonal, periodic
    idx = np.floor(t).astype(int) % bands
    f = t % 1
    hw, warp, tone = _weave(c, 130, 110, lambda i, j: (i + j) % 2 == 0, slub=.55, k=41, gap=.78)
    lap = smooth(0, .09, f) * (1 - .35 * f)
    folds = c.fbm(3, 28, oct=4, k=42)
    h = .45 * lap + .28 * hw + .12 * folds + .15
    frayed = c.scatter_scratches(900, .035, .0007, angle=1.15, spread=1.2, k=43)
    fray = frayed * (smooth(.12, 0, f) + smooth(.88, 1, f))
    base = ramp(np.clip(.6 + .5 * (tone - 1) + .2 * c.fbm(6, k=44), 0, 1),
                [(0, "968a74"), (1, "cfc6b0")])
    base = base * (.62 + .38 * smooth(0, .8, hw))[..., None] * (.6 + .4 * smooth(0, .25, f))[..., None]
    impact = smooth(.02, .45, c.fbm(3, oct=4, k=45)) * smooth(.3, .85, h)   # raised = contact
    base = mix(base, rgb("6e5a40"), impact * .6)
    stain = smooth(.26, .5, c.fbm(6, oct=5, k=46)) * impact
    base = mix(base, rgb("4d1c14"), np.clip(stain * 1.4, 0, 1))
    base = mix(base, rgb("d8d0bc"), fray * .7)
    return dict(height=h + .1 * fray, base=base, rough=.9 - .18 * stain, ids=idx / bands)


# ------------------------------------------------------------------ LEATHER
def leather_vegtan_grain(c):
    wu = c.u + .012 * c.fbm(12, k=1)
    wv = c.v + .012 * c.fbm(12, k=2)
    f1, f2, cid, _, _ = c.worley(46, k=3, u=wu, v=wv)
    grain = smooth(0, .3, f2 - f1)
    cr = 1 - smooth(0, .07, np.abs(c.fbm(4, 9, oct=4, k=4, u=wu)))       # flex creases
    crm = smooth(0, .45, c.noise(3, k=5))
    crease = c.blur(cr * crm, .002)
    pore, _, pid, _, _ = c.worley(130, k=6)
    pores = (1 - smooth(.08, .25, pore)) * (pid > .6)
    h = .35 + .3 * grain + .12 * c.fbm(7, k=7) - .25 * crease - .08 * pores
    sc = c.scatter_scratches(70, .12, .0009, k=8)
    wear = smooth(0, .4, c.fbm(3, oct=4, k=9)) * smooth(.42, .72, h)
    base = ramp(np.clip(.5 + .7 * c.fbm(6, oct=5, k=10) + .25 * (cid - .5), 0, 1),
                [(0, "4a2613"), (.5, "6d3b1d"), (1, "8a5129")])
    base = mix(base, rgb("a9713f"), wear * .7)
    base = base * (.84 + .16 * smooth(0, .8, grain) - .2 * crease)[..., None]
    base = mix(base, rgb("b58b62"), sc * .55)
    return dict(height=h - .06 * sc, base=base, rough=.55 - .22 * wear + .15 * crease + .2 * sc, ids=wear)


def leather_suede_rogue(c):
    nap = c.fbm(140, 170, oct=3, k=1)
    dirn = c.fbm(3, oct=3, k=2)                              # brushed patches change sheen
    fibres = c.scatter_scratches(9000, .012, .0006, angle=1.7, spread=1.6, k=3, strength=(.2, 1))
    folds = c.fbm(3, 5, oct=5, k=4, u=c.u + .08 * c.noise(4, k=5))
    ridge = (1 - np.abs(folds)) ** 3
    shine = smooth(.55, .92, ridge) * smooth(-.2, .3, c.noise(4, k=6))   # polished by rubbing
    h = .3 + .42 * ridge + .09 * nap + .07 * fibres * (1 - shine)
    base = ramp(np.clip(.5 + .9 * dirn + .25 * nap, 0, 1), [(0, "24231f"), (.5, "34322b"), (1, "46423a")])
    base = mix(base, rgb("524c41"), fibres * .3)
    base = mix(base, rgb("2a241d"), shine * .6)
    return dict(height=h, base=base, rough=.94 - .34 * shine, ids=shine)


def leather_tooled_trim(c):
    """Trim sheet: three horizontal strips (braid, stitched band, scale stamp)."""
    u, v = c.u, c.v
    f1, f2, cid, _, _ = c.worley(70, k=1)
    h = .5 + .08 * smooth(0, .3, f2 - f1) + .04 * c.fbm(8, k=2)
    cut = np.zeros_like(h)
    lines = [.015, .30, .36, .64, .70, .985]
    for y in lines:
        cut = np.maximum(cut, smooth(.006, .001, np.abs(v - y)))
    # strip A: two-strand braid
    a = (v > .03) & (v < .285)
    p = u * 8 * np.pi
    mid = .1575
    s1 = np.abs(v - (mid + .075 * np.sin(p)))
    s2 = np.abs(v - (mid - .075 * np.sin(p)))
    over = np.cos(p) > 0
    b1, b2 = smooth(.044, .036, s1), smooth(.044, .036, s2)
    br = np.where(over, np.where(b1 > 0, .5 + .5 * b1 - .3 * (s1 / .044) ** 2 * b1, b2 * .8),
                  np.where(b2 > 0, .5 + .5 * b2 - .3 * (s2 / .044) ** 2 * b2, b1 * .8))
    h = np.where(a, h - .14 + .3 * br, h)
    # strip B: saddle stitch in thread
    stitch = np.zeros_like(h)
    for y in (.405, .595):
        segs = [((i + .12) / 28, y + .008, (i + .72) / 28, y - .008, .0055, .0055, 1) for i in range(28)]
        stitch = c.strokes(segs, out=stitch)
    hole = np.zeros_like(h)
    for y in (.405, .595):
        hole = c.strokes([((i + .08) / 28, y, (i + .09) / 28, y, .009, .009, 1) for i in range(28)], out=hole)
    h = h - .16 * hole + .28 * stitch
    diam = np.abs((u * 6) % 1 - .5) + np.abs((v - .5) / .12)
    boss = smooth(.42, .3, diam) * ((v > .4) & (v < .6))
    h = h + .18 * boss - .1 * smooth(.04, 0, np.abs(diam - .5)) * ((v > .4) & (v < .6))
    # strip C: scale stamp
    cc = (v > .715) & (v < .97)
    row = np.floor((v - .715) / .085)
    sx = ((u * 14 + .5 * (row % 2)) % 1) - .5
    sy = ((v - .715) / .085) % 1
    d = np.sqrt(sx ** 2 + (sy * .55) ** 2)
    scale = smooth(.5, .42, d) * (.35 + .65 * sy)
    h = np.where(cc, h - .12 + .28 * scale, h)
    h = c.blur(h - .22 * cut, .0012)
    grime = smooth(.03, -.06, h - c.blur(h, .01))
    edge = smooth(.02, .08, h - c.blur(h, .012))
    base = ramp(np.clip(.5 + .7 * c.fbm(5, oct=5, k=3), 0, 1), [(0, "3c2012"), (1, "63371d")])
    base = mix(base, rgb("945f34"), edge * .8)
    base = mix(base, rgb("170d07"), np.clip(grime * .8 + cut * .6, 0, 1))
    base = mix(base, rgb("b9a477"), stitch * .95)
    return dict(height=h, base=base, rough=.52 + .25 * grime - .16 * edge + .3 * stitch, ids=stitch)
