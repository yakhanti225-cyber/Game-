"""Batch 03. New constructions only."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave, _skin_base


def _col(c, h):
    return np.broadcast_to(rgb(h), (*c.u.shape, 3)).copy()


def _wrap(d):
    return (d + .5) % 1 - .5


def _dome(d):
    return np.sqrt(np.clip(1 - d * d, 0, 1))


def _n01(c, f, k, fy=None, oct=5):
    return np.clip(.5 + .8 * c.fbm(f, fy, oct=oct, k=k), 0, 1)


# ------------------------------------------------------------------ SKIN
def skin_elder_palm(c):
    h, base, rough = _skin_base(c, 52, .07, "c28e74", "b35f55", .06)
    wu = c.u + .012 * c.fbm(8, k=20)
    wv = c.v + .012 * c.fbm(8, k=21)
    ridge = .5 + .5 * np.sin(2 * np.pi * (wv * 70 + 3.5 * c.fbm(3, oct=3, k=22)))   # friction ridges
    r = c.rng(23)
    segs = []
    def crease(x, y, a, bend, n, w):
        for s in range(n):
            nx, ny = x + np.cos(a) * .03, y + np.sin(a) * .03
            segs.append((x, y, nx, ny, w, w * .9, 1))
            x, y, a, w = nx, ny, a + bend + r.normal(0, .08), w * .97
    crease(.05, .34, .25, -.025, 24, .009)
    crease(.08, .5, .05, .012, 26, .008)
    crease(.3, .92, -1.15, -.075, 20, .009)
    for _ in range(70):
        x, y = r.random(2)
        crease(x, y, r.normal(.3, .8), r.normal(0, .05), int(r.integers(3, 9)), .0022)
    cr = c.blur(c.strokes(segs), .003)
    h = h + .07 * ridge - .34 * cr
    base = base * (1 - .2 * cr - .05 * (1 - ridge))[..., None]
    base = mix(base, rgb("b98d5e"), smooth(.0, .45, c.fbm(4, k=24)) * .35)          # work calluses
    return dict(height=h, base=base, rough=rough + .08 * cr, sss=.6 - .2 * cr, ids=smooth(.2, .6, cr))


def skin_frost_elf(c):
    h, base, rough = _skin_base(c, 70, .06, "a9b2c4", "8f8fb0", .03)
    wu = c.u + .05 * c.fbm(4, k=30)
    wv = c.v + .05 * c.fbm(4, k=31)
    mark = smooth(.05, .0, np.abs(c.fbm(4, oct=4, k=32, u=wu, v=wv))) * smooth(-.15, .25, c.noise(3, k=33))
    f1, _, cid, _, _ = c.worley(48, k=34)
    glints = smooth(.2, .08, f1) * (cid > .83) * smooth(-.1, .3, c.fbm(3, k=35))
    base = mix(base, rgb("5f6f9e"), mark * .7)
    base = mix(base, rgb("e4f0ff"), glints)
    return dict(height=h + .02 * mark, base=base, rough=rough - .2 * glints - .08 * mark, sss=np.full_like(h, .7), ids=np.clip(mark + glints, 0, 1))


# ------------------------------------------------------------------ HAIR / FUR
def hair_coils(c):
    r = c.rng(1)
    segs = []
    for cx, cy in r.random((330, 2)):
        rad, turns, a0 = r.uniform(.016, .03), r.uniform(1.6, 2.8), r.random() * 6.28
        d = r.normal(1.57, .5)
        hand = r.choice([-1, 1])
        for strand in range(3):
            prev, tag = None, r.random()
            off = r.normal(0, .0022, 2)
            for s in range(34):
                t = s / 33
                a = a0 + hand * t * turns * 6.283
                p = (cx + off[0] + rad * np.cos(a) + np.cos(d) * t * .06, cy + off[1] + rad * np.sin(a) * .8 + np.sin(d) * t * .06)
                if prev:
                    segs.append((*prev, *p, .0019, .0018, .3 + .5 * t + .2 * np.sin(a) ** 2, tag))
                prev = p
    tag = np.zeros_like(c.u)
    h = c.strokes(segs, val=tag)
    base = ramp(np.clip(.2 + .5 * tag + .4 * c.fbm(4, k=2), 0, 1), [(0, "281a12"), (.6, "4a2e1c"), (1, "7a5030")])
    base = base * (.5 + .7 * h)[..., None]
    base = np.where((h > .02)[..., None], base, rgb("3c2417"))    # bleed colour under cut-out, keeps mips clean
    return dict(height=h, base=np.clip(base, 0, 1), rough=.45 + .3 * (1 - h), opacity=smooth(.02, .2, h), ids=tag)


def hair_feathers(c):
    """Overlapping contour feathers with shaft and angled barbs (plumage and fletching)."""
    r = c.rng(1)
    segs = []
    rows, cols = 7, 6
    for j in range(rows):
        for i in range(cols):
            x = (i + .5 * (j % 2) + r.uniform(-.08, .08)) / cols
            y = j / rows + r.uniform(-.012, .012)
            L = .2 + r.uniform(-.02, .03)
            lean = r.normal(0, .09)
            bar = r.random()
            for s in range(44):
                t = s / 44
                px, py = x + lean * L * t, y + L * t
                w = .085 * np.sin(np.pi * min(.97, t * .85 + .12)) ** .8
                for side in (-1, 1):
                    band = .25 + .75 * ((int(t * 7 + bar * 3) % 2))
                    segs.append((px, py, px + side * w, py + w * .75, .0032, .0012, .25 + .5 * t + .15 * j / rows, band))
                segs.append((px, py, x + lean * L * (t + 1 / 44), y + L * (t + 1 / 44), .0032 * (1 - t * .6), .0032 * (1 - t * .6), .45 + .5 * t, .99))
    tag = np.zeros_like(c.u)
    h = c.strokes(segs, val=tag)
    base = ramp(tag, [(0, "2a1d14"), (.25, "3b2a1c"), (.95, "a68a66"), (1, "e5d9bf")])
    base = base * (.55 + .55 * h)[..., None] * (1 + .25 * c.fbm(5, k=2))[..., None]
    return dict(height=h, base=np.clip(base, 0, 1), rough=.5 + .25 * (1 - h), ids=tag)


# ------------------------------------------------------------------ FABRIC
def fabric_ikat(c):
    w, warp, tone = _weave(c, 120, 90, lambda i, j: (i + j) % 2 == 0, slub=.35, k=1)
    wi = np.floor(c.u * 120).astype(int) % 120
    off = (c.rng(9).random(120).astype(F) - .5)[wi] * .05          # each warp end shifts: ikat feathering
    y = (c.v + off) * 3
    x = c.u * 4
    d = np.abs(_wrap(x)) + np.abs(_wrap(y))
    motif = np.where(d < .18, 1, np.where(d < .34, 2, 0))
    motif = np.where((d > .46) & (d < .52), 1, motif)
    cols = np.stack([rgb("1b2f4e"), rgb("d8cba8"), rgb("9a4426")])
    base = cols[motif] * (.68 + .32 * w)[..., None] * (1 + .12 * c.fbm(6, k=2) + .1 * (tone - 1))[..., None]
    return dict(height=w * .9, base=np.clip(base, 0, 1), rough=.86 - .05 * w, ids=motif / 2)


def fabric_knit(c):
    n, m = 22, 26
    x, y = c.u * n + .15 * c.fbm(5, k=1), c.v * m + .15 * c.fbm(5, k=2)
    cable = (np.floor(c.u * n).astype(int) % n) // 1
    best = np.zeros_like(c.u)
    ply = np.zeros_like(c.u)
    for row in (-1, 0, 1):
        fy = (y % 1) - row
        fx = x % 1 - .5
        for side in (-1, 1):                                  # two legs of the V
            ax = fx - side * .2
            t = ax * np.cos(side * .5) + (fy - .5) * np.sin(side * .5)
            s = -ax * np.sin(side * .5) + (fy - .5) * np.cos(side * .5)
            d = np.sqrt((t / .23) ** 2 + (s / .72) ** 2)
            z = _dome(d) * (.8 + .2 * s)
            mm = z > best
            best = np.where(mm, z, best)
            ply = np.where(mm, np.sin(2 * np.pi * (s * 2.6 + side * t * 3.5)), ply)
    fuzz = c.scatter_scratches(5000, .018, .0005, k=3, strength=(.3, .9))
    h = best * .8 + .06 * ply * (best > 0) + .14 * fuzz
    base = ramp(_n01(c, 40, 4), [(0, "7d2f22"), (1, "a2452f")]) * (.35 + .65 * smooth(0, .8, best) + .07 * ply)[..., None]
    base = mix(base, rgb("b9775f"), fuzz * .3)
    return dict(height=h, base=np.clip(base, 0, 1), rough=np.full_like(h, .94), ids=(cable % 2) * 1.0)


def fabric_lace_veil(c):
    """Bobbin-style lace: hex net ground with scalloped flower medallions, cut-out opacity."""
    f1, f2, _, _, _ = c.worley(36, 42, k=1, jitter=0.0, offset_rows=.5)
    net = smooth(.16, .07, f2 - f1)
    x, y = _wrap(c.u * 4), _wrap(c.v * 4)
    x2, y2 = _wrap(c.u * 4 + .5), _wrap(c.v * 4 + .5)
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    petal = .22 + .1 * np.abs(np.cos(3 * a))
    flower = smooth(.02, -.01, r - petal) * smooth(-.01, .02, r - .06)
    flower = np.maximum(flower * (.55 + .45 * (((r * 40) % 1) < .6)), smooth(.035, .02, np.abs(r - petal)))
    r2 = np.sqrt(x2 * x2 + y2 * y2)
    ring = smooth(.03, .015, np.abs(r2 - .13)) + smooth(.05, .035, r2)
    m = np.clip(np.maximum(flower, ring), 0, 1)
    h = np.maximum(net * .4, m * (.7 + .25 * np.sin(2 * np.pi * (r * 30 + a))))
    base = ramp(_n01(c, 8, 2), [(0, "d9d3c6"), (1, "f0ece0")]) * (.75 + .25 * h)[..., None]
    return dict(height=h, base=np.clip(base, 0, 1), rough=np.full_like(h, .78), opacity=np.clip(np.maximum(net, m * 1.2), 0, 1), sss=np.full_like(h, .6), ids=m)


def fabric_plaid(c):
    """Clan sett: colour sequence woven in 2/2 twill on both warp and weft."""
    n = 128
    w, warp, tone = _weave(c, n, n, lambda i, j: (i + j) % 4 < 2, slub=.2, k=3, gap=1.05)
    sett = [(0, 22), (1, 6), (0, 4), (2, 18), (3, 2), (2, 8), (1, 4)]
    seq = np.concatenate([np.full(k, col) for col, k in sett])
    seq = np.concatenate([seq, seq[::-1]])
    seq = seq[np.arange(n) % len(seq)]
    i, j = np.floor(c.u * n).astype(int) % n, np.floor(c.v * n).astype(int) % n
    idx = np.where(warp, seq[i], seq[j])
    cols = np.stack([rgb("1f3b2d"), rgb("20263f"), rgb("6e2420"), rgb("c4a85c")])
    base = cols[idx] * (.62 + .38 * w)[..., None] * (1 + .12 * c.fbm(5, k=4))[..., None]
    return dict(height=w, base=np.clip(base, 0, 1), rough=.9 - .06 * w, ids=idx / 3)


def fabric_felt_applique(c):
    fib = c.scatter_scratches(14000, .014, .0006, k=1, strength=(.2, 1))
    x, y = _wrap(c.u * 3 + .21), _wrap(c.v * 3 + .17)
    a, r = np.arctan2(y, x), np.sqrt(x * x + y * y)
    leaf = smooth(.012, -.004, r - .3 * np.abs(np.cos(2 * a + np.pi / 4)) ** 1.6 - .04)
    dot = smooth(.085, .07, r)
    bx, by = _wrap(c.u * 3 + .71), _wrap(c.v * 3 + .67)
    dia = smooth(.11, .095, np.abs(bx) + np.abs(by))
    patch = np.clip(leaf + dia, 0, 1)
    d = c.edge_dist(patch > .5)
    stitch = ((d > .006) & (d < .011) & ((((c.u + c.v) * 90) % 1) < .6)) | ((d > .006) & (d < .011) & ((((c.u - c.v) * 90) % 1) < .3))
    h = .35 + .14 * fib + .25 * c.blur(patch.astype(F), .002) + .1 * dot - .12 * stitch
    base = ramp(_n01(c, 14, 2), [(0, "3a4a52"), (1, "4d6069")])
    base = mix(base, rgb("b06a32"), leaf)
    base = mix(base, rgb("8f2f3a"), dia)
    base = mix(base, rgb("d9b45a"), dot * leaf)
    base = base * (.82 + .36 * fib)[..., None]
    base = mix(base, rgb("e6dcc0"), stitch * 1.0)
    return dict(height=h, base=np.clip(base, 0, 1), rough=np.full_like(h, .96), ids=patch)


# ------------------------------------------------------------------ LEATHER
def leather_quill(c):
    f1, _, cid, dx, dy = c.worley(17, k=1, jitter=.85)
    on = cid > .38
    d = f1 / (.2 + .18 * cid)
    bump = _dome(d) * on
    hole = smooth(.09, .04, f1) * on
    g1, g2, _, _, _ = c.worley(80, k=2)
    grain = smooth(0, .35, g2 - g1)
    h = .3 + .12 * grain + .42 * bump - .2 * hole + .06 * c.fbm(7, k=3)
    base = ramp(_n01(c, 5, 4), [(0, "7c5230"), (1, "a9784a")]) * (.75 + .25 * grain)[..., None]
    base = mix(base, rgb("c49a68"), smooth(.3, .9, bump) * .6)
    base = mix(base, rgb("2e1b0d"), hole)
    return dict(height=h, base=base, rough=.52 - .15 * bump + .1 * (1 - grain), ids=bump)


def leather_brogue(c):
    g1, g2, _, _, _ = c.worley(75, k=1)
    grain = smooth(0, .3, g2 - g1)
    h = .5 + .05 * grain + .03 * c.fbm(6, k=2)
    holes = np.zeros_like(c.u)
    thread = np.zeros_like(c.u)
    for y0 in (.25, .75):
        wave = y0 + .08 * np.sin(2 * np.pi * c.u * 3)
        for off, n, rad in ((0, 36, .014), (.04, 72, .006), (-.04, 72, .006)):
            x = _wrap(c.u * n) / n
            holes = np.maximum(holes, smooth(rad, rad * .75, np.sqrt(x * x + (c.v - wave - off) ** 2)))
        for off in (.065, -.065):
            thread = np.maximum(thread, smooth(.0045, .002, np.abs(c.v - wave - off)) * (((c.u * 70) % 1) < .7))
    wing = smooth(.012, .002, np.abs(c.v - .5 - .03 * np.sin(2 * np.pi * c.u * 6)))
    h = c.blur(h - .35 * holes - .12 * wing, .0009) + .14 * thread
    creep = c.blur(holes, .004)
    base = ramp(_n01(c, 4, 3), [(0, "201512"), (1, "46281d")]) * (.85 + .15 * grain)[..., None]
    base = mix(base, rgb("6c3f28"), smooth(.0, .4, c.fbm(3, k=4)) * .6)
    base = mix(base, rgb("080503"), np.clip(holes + wing * .5 + creep * .4, 0, 1))
    base = mix(base, rgb("8d7452"), thread)
    return dict(height=h, base=base, rough=.3 + .4 * holes + .12 * (1 - grain), ids=np.clip(holes + thread, 0, 1))


def leather_rawhide_parchment(c):
    wu = c.u + .05 * c.fbm(4, k=1)
    fol, _, fid, _, _ = c.worley(70, k=2, u=wu)
    foll = smooth(.22, .08, fol) * (fid > .5) * smooth(-.2, .3, c.fbm(3, k=3))
    mott = c.fbm(3, oct=7, gain=.62, k=4)
    wrink = (1 - np.abs(c.fbm(4, 16, oct=5, k=5, u=wu))) ** 6
    scr = c.scatter_scratches(300, .06, .0004, angle=.2, spread=.5, k=6)          # scraper marks
    h = .45 + .12 * wrink + .05 * mott - .06 * foll - .03 * scr
    base = ramp(np.clip(.55 + .9 * mott, 0, 1), [(0, "a2804f"), (.5, "cbb183"), (1, "e2d0a6")])
    base = mix(base, rgb("6e5232"), foll * .7)
    base = mix(base, rgb("8a5f30"), smooth(.15, .5, c.fbm(5, oct=6, k=7)) * .5)
    base = mix(base, rgb("efe2c0"), scr * .4)
    return dict(height=h, base=base, rough=.5 + .2 * wrink + .1 * scr, sss=np.clip(.6 - .8 * mott, 0, 1), ids=foll)


# ------------------------------------------------------------------ METAL
def metal_brigandine(c):
    """Cloth coat over hidden plates: rivet trios show the plate rows; fabric sags between."""
    w, _, tone = _weave(c, 130, 130, lambda i, j: (i + 2 * j) % 3 != 0, slub=.3, k=1)
    cols, rows = 6, 6
    y = c.v * rows + .5
    j = np.floor(y).astype(int)
    x = c.u * cols + .5 * (j % 2) + .27
    lx, ly = x % 1 - .5, y % 1 - .5
    riv = np.zeros_like(c.u)
    for ox, oy in ((-.11, -.25), (.11, -.25), (0, -.06)):
        riv = np.maximum(riv, _dome(np.sqrt((lx - ox) ** 2 + (ly - oy) ** 2) / .085))
    plate = smooth(.0, .09, .5 - np.abs(lx)) * smooth(.0, .15, .5 - np.abs(ly))
    h = .2 + .2 * plate + .07 * w + .38 * riv + .05 * c.fbm(5, k=2)
    cloth = ramp(_n01(c, 5, 3), [(0, "4b1318"), (1, "70222a")]) * (.65 + .35 * w)[..., None]
    cloth = mix(cloth, rgb("8c4a46"), smooth(.6, 1, plate) * smooth(-.1, .4, c.fbm(7, k=4)) * .5)
    m = smooth(.05, .2, riv)
    brass = mix(_col(c, "9a7d45"), rgb("e0c47c"), smooth(.6, 1, riv))
    base = mix(cloth, brass, m)
    ring = smooth(.0, .5, c.blur(m, .006)) * (1 - m)
    base = base * (1 - .4 * ring)[..., None]
    return dict(height=h, base=base, rough=mix(.9, .3 + .2 * c.fbm(30, k=5), m), metal=m.astype(F), ids=m)


def metal_fluted_plate(c):
    """Fluted harness plate: fan of pressed ridges, rolled and roped border."""
    fan = (c.u * 3 % 1 - .5) / (1.1 - .55 * np.cos(2 * np.pi * c.v))
    flute = .5 + .5 * np.cos(2 * np.pi * fan * 8)
    env = smooth(.5, .3, np.abs(fan))
    band = np.abs(_wrap(c.v))
    roll = _dome((band - .0) / .07)
    rope = _dome(np.abs(((c.u * 36 + _wrap(c.v) * 14) % 1) - .5) / .5) * roll
    h = .3 + .22 * flute * env * smooth(.08, .16, band) + .4 * roll + .1 * rope
    low = smooth(.42, .3, h)
    dirt = low * smooth(-.3, .3, c.fbm(12, k=1))
    sc = c.scatter_scratches(350, .05, .0004, angle=1.5, spread=.9, k=2)
    base = _col(c, "b4b6b8") * (1 + .06 * c.fbm(3, 40, k=3))[..., None]
    base = mix(base, rgb("4d4438"), dirt * .85)
    base = mix(base, rgb("dfe0e2"), sc * .5)
    return dict(height=h - .006 * sc, base=base, rough=.17 + .45 * dirt + .14 * sc, metal=1 - .5 * dirt, ids=roll)


def metal_deep_rust(c):
    a = c.fbm(4, oct=7, gain=.65, k=1)
    b = c.fbm(9, oct=6, gain=.65, k=2)
    flake = smooth(.0, .08, a)                                    # lifted oxide layer
    flake2 = smooth(.12, .18, a + .4 * b)
    pit, _, pid, _, _ = c.worley(100, k=3)
    pits = smooth(.35, .1, pit) * (pid > .55)
    h = .3 + .18 * flake + .14 * flake2 + .08 * c.fbm(60, oct=3, k=4) - .09 * pits
    drip = smooth(.0, .5, c.fbm(20, 3, oct=5, k=5))
    base = ramp(np.clip(.5 + .9 * b, 0, 1), [(0, "3a1c10"), (.5, "7a3716"), (1, "b86a28")])
    base = mix(base, rgb("2f201a"), flake2 * .75)
    base = mix(base, rgb("cf8a3e"), drip * .45 * (1 - flake2))
    bare = smooth(-.18, -.3, a) * smooth(.0, .3, c.noise(11, k=6))
    base = mix(base, rgb("8b8580"), bare)
    base = base * (1 - .4 * pits)[..., None]
    return dict(height=h, base=base, rough=.88 - .5 * bare, metal=(.08 + .92 * bare).astype(F), ids=bare)


def metal_silver_repousse(c):
    """Hand-raised silver: scalloped lotus rings pushed from behind, chased outlines, tarnish."""
    x, y = _wrap(c.u * 2), _wrap(c.v * 2)
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    h = np.zeros_like(c.u)
    line = np.zeros_like(c.u)
    for rad, n, z, ph in ((.46, 16, .35, 0), (.33, 12, .55, .26), (.2, 8, .75, 0)):
        edge = rad * (.78 + .22 * np.abs(np.cos((a + ph) * n / 2)) ** .5)
        inside = smooth(.008, -.008, r - edge)
        petal = .65 + .35 * np.abs(np.cos((a + ph) * n / 2)) * smooth(edge * .5, edge, r)
        h = np.where(inside > .5, z * petal, h)
        line = np.maximum(line, smooth(.008, .002, np.abs(r - edge)))
    h = np.maximum(h, _dome(r / .09))
    punch, _, _, _, _ = c.worley(110, k=1, jitter=.5)
    bg = h < .05
    h = c.blur(h.astype(F), .0025) - .1 * line - .03 * smooth(.45, .15, punch) * bg
    h = h * .7 + .2
    tarn = np.clip(c.blur(line, .006) * 2 + bg * .7 + .4 * c.fbm(8, k=2), 0, 1)
    base = mix(_col(c, "e2dfd8"), rgb("6d6254"), tarn * .85)
    return dict(height=h, base=base, rough=.18 + .34 * tarn + .06 * c.fbm(40, k=3), metal=np.ones_like(c.u), ids=line)


# ------------------------------------------------------------------ WEAPONS
def weapon_arrow_shaft(c):
    """Tiles along V: ash shaft with silk whipping bands and cresting paint."""
    g = (c.u * 24 + 2.5 * c.fbm(2, 2, k=1) + .3 * c.fbm(20, 4, k=2)) % 1
    late = smooth(.6, .9, g) * smooth(1, .93, g)
    fig = c.fbm(160, 6, oct=3, k=3)
    wood = ramp(_n01(c, 6, 4, fy=2), [(0, "b08a58"), (1, "d9bc8a")]) * (1 - .3 * late + .1 * fig)[..., None]
    whip = ((np.abs(_wrap(c.v - .18)) < .085) | (np.abs(_wrap(c.v - .56)) < .035))
    thread = _dome(np.abs(((c.v * 130 + c.u * 2) % 1) - .5) / .55)
    crest = [(.68, .02, "7a1f1a"), (.73, .008, "d9b14a"), (.77, .03, "1f3a4a"), (.83, .008, "d9b14a")]
    base = wood
    paint = np.zeros_like(c.u)
    for y, w, col in crest:
        m = np.abs(_wrap(c.v - y)) < w + .002 * c.noise(30, 3, k=5)
        base = mix(base, rgb(col), m * 1.0)
        paint = np.maximum(paint, m * 1.0)
    base = mix(base, rgb("2e3b2a") * (.5 + .6 * thread)[..., None], whip * 1.0)
    grime = smooth(.0, .4, c.fbm(4, k=6))
    base = base * (1 - .2 * grime)[..., None]
    h = .45 + .03 * late + .02 * fig + whip * (.15 + .15 * thread) + .03 * paint
    return dict(height=h, base=np.clip(base, 0, 1), rough=mix(mix(.55, .24, paint), .62, whip * 1.0) + .1 * grime, ids=np.clip(whip * 1.0 + paint * .5, 0, 1))


def weapon_knapped_glass(c):
    """Pressure-flaked stone blade: two rows of scalloped scars meeting at a ridge."""
    wu = c.u + .02 * c.fbm(6, k=1)
    scars = np.zeros_like(c.u)
    ripple = np.zeros_like(c.u)
    r = c.rng(2)
    for side in (-1, 1):
        for i in range(17):
            x = (i + r.uniform(-.2, .2)) / 17 + (side > 0) / 34
            y0 = .5 + side * .5
            dx = _wrap(wu - x - (c.v - y0) * -side * .16)
            dy = np.abs(c.v - y0)
            d = np.sqrt((dx / .052) ** 2 + (dy / r.uniform(.42, .54)) ** 2)
            z = np.clip(d, 0, 1) ** 2 * (d < 1)
            deeper = (d < 1) & ((1 - z) > scars)
            scars = np.where(deeper, 1 - z, scars)
            ripple = np.where(deeper, np.sin(d * 34) * d, ripple)
    ridge = 1 - np.abs(c.v - .5) * 2
    nick = c.worley(60, k=3)[0]
    edge = smooth(.07, .0, np.minimum(c.v, 1 - c.v)) * smooth(.5, .2, nick)
    h = .2 + .6 * np.clip(ridge, 0, 1) - .14 * scars + .012 * ripple - .1 * edge
    band = c.fbm(3, 30, oct=4, k=4, v=c.v + .1 * c.fbm(3, k=5))
    base = ramp(np.clip(.5 + band, 0, 1), [(0, "101214"), (.55, "22272b"), (1, "56504a")])
    base = mix(base, rgb("6f767a"), smooth(.85, 1, scars) * .25 + edge * .6)
    return dict(height=h, base=base, rough=.06 + .06 * np.abs(ripple) + .35 * edge, sss=smooth(.12, 0, np.minimum(c.v, 1 - c.v)) * .6, ids=edge)


def weapon_bamboo_lacquer(c):
    """Spear shaft of laminated cane, rattan ties, thin red lacquer."""
    n = 4
    x = c.u * n
    i = np.floor(x).astype(int) % n
    lx = x % 1 - .5
    off = c.rng(1).random(n).astype(F)[i]
    nodes = _wrap(c.v * 2 - off)
    node = np.exp(-(nodes / .03) ** 2)
    fibre = c.fbm(180, 5, oct=3, k=2)
    seam = smooth(.47, .5, np.abs(lx))
    wrapm = np.abs(_wrap(c.v - .5)) < .06
    strip = _dome(np.abs(((c.v * 60 + c.u * 3) % 1) - .5) / .53)
    h = .35 + .2 * _dome(lx / .62) + .14 * node + .02 * fibre - .2 * seam + wrapm * (.12 + .16 * strip)
    base = ramp(np.clip(.5 + fibre + .3 * (off - .5), 0, 1), [(0, "6e1f12"), (1, "a8401f")])
    base = mix(base, rgb("2a0d07"), np.clip(seam + node * .6, 0, 1))
    rub = smooth(.05, .45, c.fbm(6, 3, k=3)) * smooth(-.1, .3, -np.abs(lx) + .3)
    base = mix(base, rgb("b98a48"), rub * .6)
    base = mix(base, rgb("c3a266") * (.5 + .55 * strip)[..., None], wrapm * 1.0)
    return dict(height=h, base=np.clip(base, 0, 1), rough=mix(.16 + .35 * rub + .2 * seam, .6 - .2 * strip, wrapm * 1.0), ids=wrapm * 1.0)


def weapon_openwork_guard(c):
    """Atlas of one openwork sword guard: pierced petals, inlaid rim (invented design)."""
    x, y = c.u - .5, c.v - .5
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    disc = smooth(.004, -.004, r - .45 * (1 + .03 * np.cos(8 * a)))
    petals = (np.abs(((a / (2 * np.pi) * 8 + (r - .25) * 1.4) % 1) - .5) < .28 * np.sin(np.pi * np.clip((r - .17) / .19, 0, 1))) & (r > .17) & (r < .36)
    slot = ((x / .028) ** 2 + (y / .11) ** 2) < 1
    side = (((np.abs(x) - .085) / .035) ** 2 + (y / .065) ** 2) < 1
    hole = petals | slot | side
    op = disc * (1 - hole)
    rim = _dome((r - .42) / .03)
    collar = smooth(.012, .003, np.abs(np.sqrt((x / .14) ** 2 + (y / .16) ** 2) - 1) * .15)
    d = c.edge_dist(op > .5)
    h = smooth(0, .018, d) * .4 + .3 * rim + .15 * collar
    f1, _, cid, _, _ = c.worley(70, k=1)
    iron = ramp(_n01(c, 20, 2), [(0, "7e776f"), (1, "a29a90")])
    inlay = np.clip(rim * (np.abs(((a * 24 / (2 * np.pi)) % 1) - .5) < .18) + collar, 0, 1)
    base = mix(iron, rgb("d8ae58"), inlay)
    base = mix(base, rgb("a8a299"), smooth(.012, .002, d) * (op > .5) * .7)
    base = base * (1 - .15 * smooth(.3, .1, f1))[..., None]
    return dict(height=h + .03 * smooth(.4, .1, f1) * (op > .5), base=base, rough=.5 - .25 * inlay, metal=np.ones_like(c.u), opacity=op, ids=inlay)


# ------------------------------------------------------------------ WOOD
def wood_bamboo_mat(c):
    """Woven split-cane panel (2 over 2 under)."""
    n = 16
    x, y = c.u * n, c.v * n
    i, j = np.floor(x).astype(int) % n, np.floor(y).astype(int) % n
    lx, ly = x % 1 - .5, y % 1 - .5
    top = (i + j) % 4 < 2
    tone = c.rng(1).random((2, n)).astype(F)
    hw = _dome(lx / .53) * np.where(top, 1, .45)
    hf = _dome(ly / .53) * np.where(~top, 1, .45)
    warp = hw > hf
    fibre = np.where(warp, c.fbm(220, 6, oct=2, k=2), c.fbm(6, 220, oct=2, k=3))
    node = np.where(warp, np.exp(-(_wrap(c.v * 3 + tone[0][i]) / .02) ** 2), np.exp(-(_wrap(c.u * 3 + tone[1][j]) / .02) ** 2))
    h = .15 + .65 * np.maximum(hw, hf) + .03 * fibre + .06 * node
    t = np.where(warp, tone[0][i], tone[1][j])
    base = ramp(np.clip(.2 + .6 * t + .8 * fibre, 0, 1), [(0, "8a6a30"), (1, "d2b56c")]) * (.45 + .55 * np.maximum(hw, hf))[..., None]
    base = mix(base, rgb("5a4018"), node * .7)
    return dict(height=h, base=np.clip(base, 0, 1), rough=.36 + .3 * (1 - np.maximum(hw, hf)) + .15 * node, ids=warp * 1.0)


def wood_birch_bark(c):
    peel = c.fbm(3, 7, oct=5, k=1)
    curl = smooth(.02, .06, peel)
    r = c.rng(2)
    segs = []
    for x, y in r.random((420, 2)):
        L = r.uniform(.008, .07) * (1 if r.random() > .92 else .5)
        segs.append((x - L / 2, y, x + L / 2, y + r.uniform(-.004, .004), .0042, .001, r.uniform(.5, 1)))
    lent = c.strokes(segs)
    knot = np.zeros_like(c.u)
    for x, y, s in ((.24, .3, .07), (.71, .74, .09)):
        ex, ey = _wrap(c.u - x), _wrap(c.v - y)
        knot = np.maximum(knot, smooth(1.1, .5, np.sqrt((ex / s) ** 2 + ((ey + .7 * np.abs(ex)) / (s * .34)) ** 2) + .4 * c.fbm(30, k=3)))
    lift = smooth(.016, .0, np.abs(peel - .02))
    h = .4 + .14 * curl - .1 * lent - .2 * knot + .1 * lift + .02 * c.fbm(8, 90, k=4)
    base = ramp(_n01(c, 3, 5, fy=14), [(0, "c9c2b2"), (1, "ebe7db")])
    base = mix(ramp(_n01(c, 8, 6, fy=40), [(0, "8a5a38"), (1, "b98a62")]), base, curl)
    base = mix(base, rgb("3a322a"), lent * .9)
    base = mix(base, rgb("17130f"), knot)
    base = mix(base, rgb("f4f0e4"), lift * .7)
    return dict(height=h, base=base, rough=.62 + .2 * knot + .1 * (1 - curl), ids=curl)


# ------------------------------------------------------------------ STONE
def stone_granite(c):
    wu = c.u + .006 * c.fbm(30, k=1)
    wv = c.v + .006 * c.fbm(30, k=2)
    a1, _, aid, _, _ = c.worley(90, k=3, u=wu, v=wv)
    b1, _, bid, _, _ = c.worley(52, k=4, u=wu, v=wv)
    mineral = np.where(aid > .86, 3, np.where(bid > .6, 1, np.where(aid > .45, 2, 0)))
    cols = np.stack([rgb("9a938b"), rgb("c8aa9a"), rgb("d4d0c8"), rgb("2b2a28")])
    base = cols[mineral] * (1 + .22 * (aid - .5) + .1 * c.fbm(4, k=5))[..., None]
    split = c.fbm(3, oct=7, gain=.6, k=6)
    h = .5 + .55 * split + .05 * _dome(a1) * (aid - .3)
    base = mix(base, rgb("6b6256"), smooth(.05, -.3, split) * .5)
    return dict(height=h, base=np.clip(base, 0, 1), rough=.6 + .2 * (mineral == 3) - .3 * (mineral == 2) * smooth(.3, .1, a1), ids=mineral / 3)


def stone_mosaic(c):
    """Small tesserae laid in concentric arcs around medallions."""
    x, y = _wrap(c.u * 2), _wrap(c.v * 2)
    r = np.sqrt(x * x + y * y)
    a = np.arctan2(y, x) / (2 * np.pi) % 1
    ring = np.floor(r * 26).astype(int)
    count = np.maximum(6, ((ring + .5) * 2 * np.pi).astype(int))
    pos = a * count + (ring * .37)
    k = np.floor(pos).astype(int) % count
    lr, la = (r * 26) % 1 - .5, pos % 1 - .5
    rnd = c.rng(1).random((40, 200)).astype(F)[ring % 40, k % 200]
    edge = np.minimum(.5 - np.abs(lr), .5 - np.abs(la)) + .09 * c.noise(60, k=2)
    tile = smooth(.07, .14, edge)
    group = np.where(r < .12, 0, np.where(r < .2, 1, np.where((r > .36) & (r < .44), 2, 3)))
    pal = np.stack([rgb("c49a3c"), rgb("27455c"), rgb("8c3426"), rgb("cfc3a6")])
    col = pal[group] * (.82 + .36 * rnd)[..., None] * (1 + .15 * c.fbm(30, k=3))[..., None]
    lost = (rnd > .965) & (group == 3)
    tile = tile * (1 - .8 * lost)
    h = .25 + tile * (.4 + .12 * (rnd - .5) + .1 * (lr * (rnd - .5) * 2))
    grout = ramp(_n01(c, 100, 4), [(0, "5d5446"), (1, "80745f")])
    base = mix(grout, np.clip(col, 0, 1), tile)
    return dict(height=h, base=base, rough=mix(.92, .25 + .3 * rnd, tile), ids=group / 3)


def stone_basalt_columns(c):
    wu = c.u + .012 * c.fbm(8, k=1)
    wv = c.v + .012 * c.fbm(8, k=2)
    f1, f2, cid, dx, dy = c.worley(5, 6, k=3, jitter=.45, u=wu, v=wv, offset_rows=.5)
    gap = f2 - f1
    col = smooth(.02, .09, gap)
    step = np.floor(cid * 5) / 5
    top = (1 - np.abs(c.fbm(9, oct=5, k=4))) ** 3
    ves, _, vid, _, _ = c.worley(80, k=5)
    pits = smooth(.3, .12, ves) * (vid > .7)
    h = col * (.3 + .55 * step + .06 * top + .05 * (dx * (cid - .5) + dy * .2)) - .05 * pits + .08 * (1 - col)
    base = ramp(np.clip(.2 + .5 * step + .6 * c.fbm(12, oct=5, k=6), 0, 1), [(0, "292b2d"), (1, "5a5c5c")])
    base = mix(base, rgb("7a6238"), smooth(.1, .45, c.fbm(4, oct=6, k=7)) * smooth(.25, .06, gap) * col)
    base = base * (.3 + .7 * col)[..., None] * (1 - .4 * pits)[..., None]
    return dict(height=h, base=base, rough=.72 + .15 * pits, ids=step)


# ------------------------------------------------------------------ GROUND
def ground_cart_track(c):
    """Two wheel ruts with standing water, hoof prints between. Tiles along V."""
    x = c.u + .02 * c.fbm(3, k=1)
    rut = np.exp(-((x - .24) / .075) ** 2) + np.exp(-((x - .76) / .075) ** 2)
    tread = .5 + .5 * np.sin(2 * np.pi * (c.v * 24 + np.abs(_wrap(x * 2 - .5)) * 3))
    clod1, _, cid, _, _ = c.worley(40, k=2)
    clods = _dome(clod1 / .6) * cid * (1 - np.clip(rut, 0, 1))
    hoof = np.zeros_like(c.u)
    for hx, hy in ((.46, .08), (.55, .27), (.45, .49), (.56, .7), (.47, .9)):
        ex, ey = _wrap(x - hx) / .04, _wrap(c.v - hy) / .05
        rr = np.sqrt(ex * ex + ey * ey)
        hoof = np.maximum(hoof, _dome((rr - .8) / .25) * (ey < .45))
    h = .55 - .34 * rut + .03 * tread * np.clip(rut, 0, 1) + .14 * clods + .12 * c.fbm(9, oct=6, k=3) - .14 * hoof
    level = .27 + .03 * c.fbm(2, k=4)
    water = smooth(.012, -.012, h - level)
    mud = ramp(np.clip(.3 + h * .6 + .4 * c.fbm(20, oct=4, k=5), 0, 1), [(0, "24180e"), (1, "7a5a3a")])
    mud = mix(mud, rgb("9c855c"), smooth(.55, .8, h) * .5)
    base = mix(mud, rgb("2f2a1d"), water)
    straw = c.scatter_scratches(260, .05, .001, angle=1.5, spread=1.4, k=6) * (1 - water)
    base = mix(base, rgb("a8904e"), straw * .8)
    wet = smooth(.1, .0, h - level)
    return dict(height=np.maximum(h, level * water) + .02 * straw, base=base, rough=mix(.9 - .55 * wet, .03, water), ids=water)


def ground_pine_needles(c):
    r = c.rng(1)
    segs = []
    for x, y in r.random((2600, 2)):
        a, L = r.random() * 6.283, r.uniform(.028, .05)
        z, tone = r.uniform(.2, 1), r.random()
        for d in (-.14, .14):
            segs.append((x, y, x + np.cos(a + d) * L, y + np.sin(a + d) * L, .0016, .0008, z, tone))
    tag = np.zeros_like(c.u)
    h = c.strokes(segs, val=tag)
    soil = ramp(_n01(c, 40, 2), [(0, "1a120b"), (1, "34261a")])
    needle = ramp(tag, [(0, "5a3a1c"), (.5, "8a5a28"), (.82, "a8803e"), (1, "59662c")])
    base = mix(soil, needle * (.45 + .65 * h)[..., None], smooth(.02, .2, h))
    f1, _, cid, dx, dy = c.worley(7, k=3, jitter=.8)
    cone_on = cid > .8
    d = np.sqrt(dx * dx + (dy * .65) ** 2) / .2
    cone = _dome(d) * cone_on
    scales = np.abs(np.sin((dx + dy) * 42) * np.sin((dx - dy) * 42))
    m = smooth(.02, .2, cone)
    base = mix(base, ramp(scales, [(0, "2a180c"), (1, "8a623c")]), m)
    h = np.maximum(h * .7, cone * (.8 + .2 * scales))
    return dict(height=h, base=np.clip(base, 0, 1), rough=.8 + .1 * (1 - h), ids=np.clip(m + tag * .4, 0, 1))


def ground_volcanic_cinder(c):
    a = c.worley(12, k=1, u=c.u + .03 * c.fbm(20, k=2), v=c.v + .03 * c.fbm(20, k=3))
    b = c.worley(34, k=4, u=c.u + .012 * c.fbm(40, k=5), v=c.v + .012 * c.fbm(40, k=6))
    big = _dome(a[0] / (.25 + .4 * a[2])) * (a[2] > .45)
    small = _dome(b[0] / .7) * b[2]
    ash = .18 + .1 * c.fbm(5, oct=6, k=7) + .03 * c.fbm(90, oct=2, k=8)
    rock = np.maximum(big * .7, small * .42)
    rough_surf = (1 - np.abs(c.fbm(30, oct=4, k=9))) ** 3
    h = np.maximum(ash, rock + .12 * rough_surf * (rock > .05))
    m = smooth(.0, .03, h - ash)
    ashc = ramp(_n01(c, 6, 10), [(0, "56514d"), (1, "827b74")])
    rockc = ramp(np.clip(.3 + .5 * rough_surf + .4 * (b[2] - .5), 0, 1), [(0, "120f0e"), (.7, "332a27"), (1, "6b4034")])
    base = mix(ashc, rockc, m)
    dust = smooth(.45, .75, h) * smooth(-.1, .4, c.fbm(8, k=11))
    base = mix(base, rgb("9a938a"), dust * .5)
    return dict(height=h, base=base, rough=.93 - .2 * m * rough_surf, ids=m)


# ------------------------------------------------------------------ MAGIC
def magic_seal_circle(c):
    """One ritual circle on dark stone (atlas): rings, star polygon, invented script."""
    x, y = c.u - .5, c.v - .5
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    line = np.zeros_like(c.u)
    for rad, w in ((.45, .006), (.4, .003), (.29, .004), (.13, .005)):
        line = np.maximum(line, smooth(w, w * .5, np.abs(r - rad)))
    segs = []
    pts = [(.5 + .29 * np.cos(2 * np.pi * i / 7 - 1.57), .5 + .29 * np.sin(2 * np.pi * i / 7 - 1.57)) for i in range(7)]
    for i in range(7):
        segs.append((*pts[i], *pts[(i + 3) % 7], .0035, .0035, 1))
    g = c.rng(1)
    for k in range(34):
        th = 2 * np.pi * k / 34
        def P(s, t):
            rr = .425 + t * .016
            tt = th + s * .045
            return .5 + rr * np.cos(tt), .5 + rr * np.sin(tt)
        cur = (g.integers(3) - 1, g.integers(3) - 1)
        for _ in range(int(g.integers(3, 6))):
            nxt = (g.integers(3) - 1, g.integers(3) - 1)
            segs.append((*P(cur[0] * .8, cur[1]), *P(nxt[0] * .8, nxt[1]), .0022, .0022, 1))
            cur = nxt
    glyph = np.clip(line + c.strokes(segs), 0, 1)
    grain = c.fbm(14, oct=6, gain=.65, k=2)
    crack = smooth(.02, .0, np.abs(c.fbm(4, oct=6, k=3))) * smooth(0, .3, c.noise(3, k=4))
    h = .6 + .1 * grain - .22 * c.blur(glyph, .0016) - .15 * crack
    base = ramp(np.clip(.5 + grain, 0, 1), [(0, "2b2a2e"), (1, "56545a")])
    base = mix(base, rgb("4a2a5e"), glyph)
    base = base * (1 - .5 * crack)[..., None]
    glow = np.clip(glyph + .5 * c.blur(glyph, .008), 0, 1) * (.75 + .5 * c.noise(5, k=5))
    return dict(height=h, base=base, rough=.8 - .5 * glyph, emissive=rgb("b45cff") * np.clip(glow, 0, 1)[..., None], ids=glyph)


def magic_soul_glass(c):
    """Smoke trapped in glass: domain-warped swirls with drifting motes."""
    q1 = c.fbm(3, oct=5, k=1)
    q2 = c.fbm(3, oct=5, k=2)
    s1 = c.fbm(3, oct=6, k=3, u=c.u + .35 * q1, v=c.v + .35 * q2)
    s2 = c.fbm(5, oct=6, k=4, u=c.u + .3 * s1 + .1 * q2, v=c.v + .3 * s1)
    wisp = smooth(.16, .0, np.abs(s2)) * smooth(-.2, .35, s1)
    r = c.rng(5)
    f1, _, cid, _, _ = c.worley(28, k=6)
    mote = smooth(.12, .02, f1) * (cid > .86)
    base = ramp(np.clip(.4 + s1, 0, 1), [(0, "06120f"), (.5, "0f2e2a"), (1, "2b5f56")])
    base = mix(base, rgb("8fd8c2"), wisp * .7)
    em = np.clip(wisp * .8 + mote, 0, 1)
    emissive = ramp(em, [(0, "000000"), (.4, "0a3c30"), (.75, "28b88c"), (1, "d8fff0")])
    return dict(height=.6 + .02 * s1, base=base, rough=.04 + .05 * smooth(.1, .5, c.fbm(7, k=7)), emissive=emissive, sss=np.full_like(c.u, .7), ids=wisp)
