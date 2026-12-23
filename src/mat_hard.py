"""Metal, weapons, wood, stone, ground, magic."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp


def _col(c, hexv):
    return np.broadcast_to(rgb(hexv), (*c.u.shape, 3)).copy()


# ------------------------------------------------------------------ METAL
def metal_forged_iron(c):
    wu = c.u + .03 * c.fbm(8, k=1)
    wv = c.v + .03 * c.fbm(8, k=2)
    f1, f2, cid, dx, dy = c.worley(7, k=3, jitter=.9, u=wu, v=wv)
    dimple = np.clip(f1 / .75, 0, 1) ** 2                      # hammer blows: concave facets
    h = .35 + .45 * dimple + .1 * c.fbm(5, k=4)
    scale = smooth(.02, .3, c.fbm(10, oct=6, gain=.62, k=5))   # mill scale survives in hollows
    scale = scale * smooth(.85, .45, dimple)
    pit, _, pid, _, _ = c.worley(90, k=6)
    pits = (1 - smooth(.1, .3, pit)) * (pid > .8)
    h = h + .035 * scale - .08 * pits
    polish = smooth(.55, .8, h)
    base = ramp(np.clip(.5 + .8 * c.fbm(6, k=7), 0, 1), [(0, "76726d"), (1, "928d86")])
    base = mix(base, rgb("a8a39c"), polish * .7)
    base = mix(base, rgb("4a4541"), scale * .8)
    base = base * (1 - .3 * pits[..., None])
    rough = .46 - .2 * polish + .26 * scale + .15 * pits + .08 * c.fbm(30, k=8)
    return dict(height=h, base=base, rough=rough, metal=np.where(scale > .6, .25, 1.0).astype(F), ids=scale)


def metal_polished_plate(c):
    h = .55 + .05 * c.fbm(3, oct=3, k=1)
    brush = c.fbm(3, 300, oct=2, k=2)                           # directional grinding
    sc = c.scatter_scratches(260, .09, .0006, angle=.55, spread=.7, k=3)
    sc2 = c.scatter_scratches(28, .24, .0012, angle=2.3, spread=.3, k=4, strength=(.6, 1))  # blade strikes
    d1, _, did, _, _ = c.worley(5, k=5)
    dent = (1 - smooth(0, .22, d1)) * (did > .7)
    h = h - .03 * sc - .12 * sc2 - .16 * dent + .006 * brush
    tarnish = smooth(.1, .5, c.fbm(5, oct=5, k=6))
    base = _col(c, "c3c2c0") * (1 + .035 * brush)[..., None]
    base = mix(base, rgb("8f8a7e"), tarnish * .45)
    base = mix(base, rgb("dddcd9"), sc2 * .6)
    rough = .2 + .05 * brush + .2 * tarnish + .12 * sc + .1 * sc2 + .08 * dent
    return dict(height=h, base=base, rough=rough, metal=np.ones_like(h), ids=sc2)


def metal_riveted_mail(c):
    """4-in-1 style rows of tilted rings, alternate rows lean opposite; every ring riveted."""
    n = c.res
    h = np.zeros((n, n), F)
    tag = np.zeros((n, n), F)
    cols, rows = 9, 16
    r = c.rng(2)
    for j in range(rows):
        lean = 1 if j % 2 == 0 else -1
        for i in range(cols):
            cx = (i + .5 * (j % 2) + r.uniform(-.03, .03)) / cols
            cy = (j + .5 + r.uniform(-.05, .05)) / rows
            R, w, ry = .60 / cols, .125 / cols, .74
            pad = int((R + w) * n) + 2
            xs = np.arange(int(cx * n) - pad, int(cx * n) + pad)
            ys = np.arange(int(cy * n) - pad, int(cy * n) + pad)
            X = ((xs + .5) / n - cx)[None, :]
            Y = ((ys + .5) / n - cy)[:, None]
            rad = np.sqrt(X * X + (Y / ry) ** 2)
            tube = np.clip(1 - ((rad - R) / w) ** 2, 0, 1)
            tilt = .5 + .34 * np.clip(lean * X / R, -1, 1) - .14 * np.clip(Y / R, -1, 1)
            riv = np.exp(-(((X - 0) ** 2 + (Y + R * ry) ** 2) / (w * .55) ** 2))
            z = np.where(tube > 0, tilt * .75 + .25 * np.sqrt(tube) + .12 * riv, 0).astype(F)
            ix = np.ix_(ys % n, xs % n)
            top = z > h[ix]
            h[ix] = np.where(top, z, h[ix])
            tag[ix] = np.where(top, r.random(), tag[ix])
    op = smooth(.02, .09, h)
    wear = smooth(.62, .9, h)
    base = ramp(tag, [(0, "77746f"), (1, "8e8a84")])
    base = mix(base, rgb("c0bcb4"), wear)
    rust = smooth(.05, .45, c.fbm(5, oct=5, k=3)) * smooth(.6, .25, h)    # rust hides in the lows
    base = mix(base, rgb("5a321c"), rust)
    rough = .48 - .24 * wear + .35 * rust + .08 * c.fbm(40, k=4)
    return dict(height=h + .03 * c.fbm(60, k=5), base=base, rough=rough,
                metal=(1 - .9 * rust).astype(F), opacity=op, ids=tag)


def metal_tank_blackened(c):
    """Thick blackened plate: impacts, a riveted repair patch, bare steel on edges."""
    h = .42 + .07 * c.fbm(6, oct=5, k=1)
    r = c.rng(2)
    hit = np.zeros_like(h)
    rimv = np.zeros_like(h)
    for x, y, s in [(.2, .25, .09), (.31, .33, .05), (.72, .2, .06), (.14, .72, .07), (.82, .86, .1), (.5, .93, .04)]:
        dx, dy = (c.u - x + .5) % 1 - .5, (c.v - y + .5) % 1 - .5
        d = np.sqrt(dx * dx + dy * dy) / s + .18 * c.noise(18, k=3)
        hit = np.maximum(hit, smooth(1, .1, d))
        rimv = np.maximum(rimv, smooth(.25, 0, np.abs(d - 1)))
    cuts = c.strokes([(x, y, x + l, y + l * (.55 + r.normal(0, .12)), .0035 * r.uniform(.5, 1.3), .0004, r.uniform(.45, 1))
                      for x, y, l in zip(r.normal(.3, .14, 26), r.normal(.3, .13, 26), r.uniform(.025, .13, 26))])
    cuts = cuts * smooth(-.35, .15, c.fbm(40, k=10))
    px = np.maximum(np.abs(c.u - .66) - .17, 0)
    py = np.maximum(np.abs(c.v - .58) - .13, 0)
    pd = np.sqrt(px * px + py * py) - .035 + .006 * c.noise(14, k=4)
    patch = smooth(.004, -.004, pd)
    weld = smooth(.012, .003, np.abs(pd)) * (.6 + .4 * c.noise(70, k=5))
    riv = np.zeros_like(h)
    for x, y in [(.51, .47), (.66, .46), (.81, .47), (.82, .58), (.81, .69), (.66, .70), (.51, .69), (.50, .58)]:
        d = np.sqrt((c.u - x) ** 2 + (c.v - y) ** 2) / .019
        riv = np.maximum(riv, np.sqrt(np.clip(1 - d * d, 0, 1)))
    h = h - .25 * hit + .07 * rimv - .1 * cuts + patch * .12 + .07 * weld + .14 * riv
    bare = np.clip(smooth(.3, .9, rimv) * smooth(.05, .4, c.fbm(30, k=6)) + cuts * .75 + riv * .7
                   + hit * smooth(.15, .45, c.fbm(24, oct=5, k=11)) * .6
                   + smooth(.011, 0, np.abs(pd + .012)) * .6, 0, 1)
    black = ramp(np.clip(.5 + .7 * c.fbm(9, oct=5, k=7), 0, 1), [(0, "1c1b1c"), (1, "312e2c")])
    black = mix(black, rgb("46403a"), patch * .6)
    steel = _col(c, "a5a099")
    base = mix(black, steel, bare)
    mud = smooth(.1, .5, c.fbm(8, oct=5, k=8)) * np.clip(hit + weld, 0, 1)
    base = mix(base, rgb("4a3826"), mud * .8)
    rough = .55 - .27 * bare + .3 * mud + .07 * c.fbm(40, k=9) - .1 * hit
    metal = np.clip(.35 + .65 * bare - .35 * mud, 0, 1)
    return dict(height=h, base=base, rough=rough, metal=metal.astype(F), ids=np.clip(patch * .5 + riv, 0, 1))


# ------------------------------------------------------------------ WEAPONS
def weapon_pattern_welded(c):
    """Folded-billet layers cut through by ladder notches (ladder pattern)."""
    warp = .065 * c.fbm(3, oct=5, k=1) + .012 * c.fbm(14, oct=3, k=2)
    ladder = .022 * np.sin(2 * np.pi * (c.u * 9 + .2 * c.fbm(4, k=3)))
    layers = (c.v + warp + ladder) * 34 + 1.3 * c.fbm(2, 11, oct=3, k=7)
    t = .5 + .5 * np.sin(2 * np.pi * layers)
    etch = smooth(.35, .65, t)                                 # acid etches one steel darker/lower
    hone = c.fbm(500, 5, oct=1, k=4)
    h = .45 + .14 * etch + .004 * hone
    sc = c.scatter_scratches(70, .12, .0006, angle=.05, spread=.15, k=5)
    base = mix(_col(c, "77746f"), rgb("c6c4bf"), etch) * (1 + .05 * c.fbm(20, k=6))[..., None]
    rough = .36 - .18 * etch + .04 * hone + .12 * sc
    return dict(height=h - .02 * sc, base=base, rough=rough, metal=np.ones_like(h), ids=etch)


def weapon_katana_hamon(c):
    """Tiles along the blade (U). V: spine -> shinogi ridge -> hamon -> edge."""
    v = c.v
    wave = .715 + .035 * np.sin(2 * np.pi * c.u * 5) + .02 * np.sin(2 * np.pi * (c.u * 13 + .3)) + .02 * c.fbm(16, 2, k=1)
    edge = smooth(-.008, .008, v - wave)
    nioi = np.exp(-((v - wave) / .016) ** 2)
    nie, _, nid, _, _ = c.worley(190, k=2)
    crystals = (1 - smooth(.1, .4, nie)) * np.exp(-((v - wave + .01) / .045) ** 2) * (nid > .45)
    ridge = 1 - np.clip(np.abs(v - .34) / .34, 0, 1)
    bevel = np.where(v < .34, .55 + .35 * ridge, .9 - .6 * np.clip((v - .34) / .66, 0, 1))
    h = bevel
    hada = c.fbm(5, 70, oct=4, k=3, v=c.v + .03 * c.fbm(4, k=4))   # wood-like grain of folded steel
    sori = c.scatter_scratches(500, .05, .0004, angle=1.45, spread=.12, k=5)
    base = _col(c, "a6a7a9") * (1 + .09 * hada * (1 - edge))[..., None]
    base = mix(base, rgb("c8c9ca"), edge)
    base = mix(base, rgb("eeeeea"), np.clip(nioi * .75 + crystals, 0, 1))
    base = mix(base, rgb("8d8f94"), smooth(.02, 0, np.abs(v - .34)) * .5)
    rough = .13 + .12 * edge + .24 * nioi + .15 * crystals + .04 * sori + .03 * hada
    return dict(height=h, base=base, rough=rough, metal=np.ones_like(h), ids=edge)


def weapon_tsuka_ito(c):
    """Crossed flat silk cords over ray skin, leaving diamond windows."""
    n = 4
    a = (c.u * n + c.v * n)
    b = (c.u * n - c.v * n)
    def band(x):
        f = x % 1 - .5
        return smooth(.335, .31, np.abs(f)), f / .33
    ma, fa = band(a)
    mb, fb = band(b)
    over_a = ((np.floor(a) + np.floor(b)) % 2 == 0)
    prof = lambda f: np.sqrt(np.clip(1 - f * f, 0, 1))
    rib = lambda t: .5 + .5 * np.sin(t * 2 * np.pi * 34)
    ha = ma * (.5 + .22 * prof(fa) + .03 * rib(c.u - c.v) * prof(fa) + .14 * over_a)
    hb = mb * (.5 + .22 * prof(fb) + .03 * rib(c.u + c.v) * prof(fb) + .14 * (~over_a))
    cord = np.maximum(ha, hb)
    top_a = ha >= hb
    s1, _, sid, _, _ = c.worley(52, k=1, jitter=.75)
    nodule = np.sqrt(np.clip(1 - (s1 / .62) ** 2, 0, 1))
    skin = .18 + .2 * nodule * (.7 + .3 * sid)
    iscord = cord > skin
    h = np.where(iscord, cord, skin)
    hand = smooth(-.1, .4, c.fbm(3, oct=4, k=2))               # palm polish + sweat
    silk = ramp(np.clip(.5 + .5 * c.noise(120, k=3) + .3 * c.fbm(5, k=4), 0, 1), [(0, "0d1526"), (1, "1d2c4a")])
    silk = silk * (.6 + .4 * np.where(top_a, prof(fa), prof(fb)))[..., None]
    silk = mix(silk, rgb("39455c"), hand * smooth(.75, .9, h) * .6)
    same = ramp(sid, [(0, "b9ac8c"), (1, "ded3b6")]) * (.55 + .45 * nodule)[..., None]
    same = mix(same, rgb("7b6641"), hand * .5)
    base = np.where(iscord[..., None], silk, same)
    rough = np.where(iscord, .52 - .2 * hand * smooth(.7, .9, h), .36 + .2 * (1 - nodule))
    return dict(height=h.astype(F), base=base, rough=rough, ids=iscord * 1.0)


# ------------------------------------------------------------------ WOOD
def wood_endgrain_chopping(c):
    """Glued end-grain blocks: annual rings, medullary rays, knife marks, food stains."""
    nx, ny = 3, 3
    r = c.rng(1)
    bi = np.floor(c.u * nx).astype(int) % nx
    bj = np.floor(c.v * ny).astype(int) % ny
    cx = r.uniform(-.9, 1.9, (ny, nx)).astype(F)
    cy = r.choice([-1, 1], (ny, nx)) * r.uniform(.3, 1.1, (ny, nx)) + .5
    tone = r.random((ny, nx)).astype(F)
    lx, ly = (c.u * nx) % 1, (c.v * ny) % 1
    dx, dy = lx - cx[bj, bi], ly - cy[bj, bi].astype(F)
    rad = np.sqrt(dx * dx + dy * dy) + .02 * c.fbm(10, k=2)
    ang = np.arctan2(dy, dx)
    ring = (rad * 17) % 1
    late = smooth(.55, .85, ring) * smooth(1.0, .93, ring)
    rays = smooth(.93, 1.0, np.sin(ang * 150 + 2 * c.noise(30, k=3))) * smooth(-.2, .3, c.noise(20, k=4))
    p1, _, pid, _, _ = c.worley(150, k=5)
    pores = (1 - smooth(.15, .4, p1)) * smooth(.45, .2, ring)    # ring-porous earlywood
    glue = np.minimum(np.abs(lx - .5), np.abs(ly - .5))
    seam = smooth(.488, .498, np.maximum(np.abs(lx - .5), np.abs(ly - .5)))
    cluster = np.exp(-(((c.u - .5) / .26) ** 2 + ((c.v - .5) / .3) ** 2))
    cuts = c.strokes([(x, y, x + np.cos(a) * l, y + np.sin(a) * l, .0014, .0004, 1)
                      for x, y, a, l in zip(np.clip(r.normal(.5, .17, 300), 0, 1), np.clip(r.normal(.5, .19, 300), 0, 1),
                                            r.normal(1.35, .22, 300), r.uniform(.03, .13, 300))])
    h = .55 + .06 * late - .09 * pores - .2 * cuts - .15 * seam - .07 * cluster
    base = ramp(np.clip(.25 + .5 * tone[bj, bi] + .4 * c.fbm(7, k=6), 0, 1), [(0, "8a5a30"), (1, "b98a55")])
    base = mix(base, rgb("5d3717"), late * .75)
    base = mix(base, rgb("d3ae7a"), rays * .5)
    base = base * (1 - .45 * pores - .55 * seam)[..., None]
    stain = smooth(.12, .5, c.fbm(5, oct=5, k=7)) * cluster
    base = mix(base, rgb("5a3418"), stain * .55)
    base = mix(base, rgb("6d1f16"), smooth(.3, .5, c.fbm(8, oct=5, k=8)) * cluster * .6)
    base = mix(base, rgb("d2b48a"), cuts * .4)
    grease = smooth(0, .4, c.fbm(4, k=9)) * cluster
    rough = .68 + .12 * pores - .28 * grease + .1 * cuts
    return dict(height=h, base=base, rough=rough, ids=seam)


def wood_yew_bowstave(c):
    """Longitudinal yew: pale sapwood back, red-brown heartwood belly, pin knots."""
    r = c.rng(1)
    du, dv = np.zeros_like(c.u), np.zeros_like(c.u)
    knot = np.zeros_like(c.u)
    for x, y, s in [(.2, .63, .03), (.57, .82, .022), (.83, .55, .016), (.41, .2, .012)]:
        ex, ey = (c.u - x + .5) % 1 - .5, (c.v - y + .5) % 1 - .5
        infl = np.exp(-((ex / (s * 5)) ** 2 + (ey / (s * 2.6)) ** 2))
        dv += np.sign(ey) * infl * s * .9                      # grain flows around knots
        knot = np.maximum(knot, smooth(1.15, .7, np.sqrt((ex / (s * 1.3)) ** 2 + (ey / s) ** 2)))
    v = c.v + .025 * c.fbm(2, 3, k=2) + .006 * c.fbm(6, 30, k=3) - dv
    ring = (v * 46 + .6 * c.noise(1, 9, k=4)) % 1
    late = smooth(.6, .95, ring) * smooth(1, .96, ring)
    sap = smooth(.012, -.012, c.v + .02 * c.fbm(3, 2, k=5) - .3) * smooth(0, .012, c.v - .012)
    fig = c.fbm(4, 220, oct=3, k=6, v=v)
    facets = c.fbm(2, 14, oct=2, k=7)                          # tiller scraper marks
    h = .5 + .09 * late + .05 * fig + .07 * facets - .12 * knot
    base = ramp(np.clip(.5 + .55 * c.fbm(2, 14, oct=4, k=8, v=v) + .2 * fig, 0, 1),
                [(0, "6b2f18"), (.5, "92451f"), (1, "b4652f")])
    pale = ramp(np.clip(.5 + .6 * fig, 0, 1), [(0, "c29a68"), (1, "e0c493")])
    base = mix(base, pale, sap)
    base = base * (1 - .42 * late)[..., None]
    base = mix(base, rgb("2b1208"), knot)
    grip = np.exp(-(((c.u - .5) / .14) ** 2))
    base = base * (1 - .28 * grip * smooth(-.3, .4, c.fbm(9, k=9)))[..., None]
    rough = .42 + .14 * late - .14 * grip + .08 * fig
    return dict(height=h, base=base, rough=rough, ids=sap)


# ------------------------------------------------------------------ STONE
def stone_ashlar_wall(c):
    r = c.rng(1)
    rows = 5
    wv = c.v + .004 * c.fbm(10, k=2)
    wu = c.u + .004 * c.fbm(10, k=3)
    wv = wv + .5 / rows
    row = np.floor(wv * rows).astype(int) % rows
    ly = (wv * rows) % 1
    dist_u = np.full_like(c.u, 1.0)
    tone = np.zeros_like(c.u)
    for j in range(rows):
        k = int(r.integers(2, 4))
        cuts = np.sort((np.arange(k) / k + r.uniform(-.09, .09, k) + r.random()) % 1)
        m = row == j
        x = wu[m]
        d = np.abs((x[:, None] - cuts[None, :] + .5) % 1 - .5)
        dist_u[m] = d.min(1)
        tones = r.random(k)
        tone[m] = tones[(np.searchsorted(cuts, x % 1)) % k]
    dist = np.minimum(dist_u, np.minimum(ly, 1 - ly) / rows)
    dist = dist + .006 * c.fbm(24, oct=4, k=4)                  # chipped arrises
    block = smooth(.006, .012, dist)
    bevel = smooth(.008, .04, dist)
    tool = c.fbm(90, 22, oct=3, k=5, u=c.u + c.v * 1.0)          # diagonal chisel tooling
    rock = c.fbm(7, oct=7, gain=.55, k=6)
    h = block * (.55 + .2 * bevel + .12 * rock + .04 * tool) + (1 - block) * (.3 + .06 * c.noise(120, k=7))
    stone = ramp(np.clip(.2 + .5 * tone + .7 * c.fbm(8, oct=6, k=8), 0, 1),
                 [(0, "5d5a55"), (.5, "7d786e"), (1, "989181")])
    mortar = ramp(np.clip(.5 + c.noise(150, k=9), 0, 1), [(0, "8c8474"), (1, "b0a794")])
    base = np.where((block > .5)[..., None], stone, mortar)
    drip = smooth(-.05, .45, c.fbm(16, 2, oct=5, k=10)) * smooth(.9, .1, ly)   # runs down from joints
    base = mix(base, rgb("35332c"), drip * .55)
    moss = smooth(.55, .95, ly) * smooth(-.05, .4, c.fbm(9, oct=6, k=11))
    base = mix(base, ramp(np.clip(.5 + c.noise(90, k=12), 0, 1), [(0, "2f3a19"), (1, "59662c")]), moss)
    return dict(height=h + .05 * moss, base=base, rough=.82 + .12 * (1 - block) - .08 * drip, ids=block)


def stone_cobble(c):
    wu = c.u + .02 * c.fbm(9, k=1)
    wv = c.v + .02 * c.fbm(9, k=2)
    f1, f2, cid, dx, dy = c.worley(6, 7, k=3, jitter=.75, u=wu, v=wv)
    gapd = f2 - f1 + .05 * c.fbm(30, k=4)
    stone = smooth(.05, .14, gapd)
    dome = smooth(.03, .75, gapd) ** .5
    tilt = dx * (cid - .5) * .35 + dy * ((cid * 7.3) % 1 - .5) * .35
    g1, _, gid, _, _ = c.worley(150, k=5)
    grit = np.sqrt(np.clip(1 - (g1 / .6) ** 2, 0, 1)) * gid
    h = stone * (.35 + .4 * dome + tilt + .09 * c.fbm(11, oct=5, k=6)) + (1 - stone) * (.1 + .16 * grit)
    col = ramp((cid * 3.7) % 1, [(0, "4c4d50"), (.35, "66625b"), (.7, "77695a"), (1, "807d74")])
    col = col * (1 + .25 * c.fbm(20, oct=5, k=7))[..., None]
    speck = (gid > .85) & (g1 < .3)
    col = mix(col, rgb("aaa394"), speck * .6)
    foot = smooth(.55, .78, h)                                  # traffic polishes crowns
    col = mix(col, col * 1.18, foot)
    dirt = ramp(np.clip(.4 + grit, 0, 1), [(0, "261d13"), (1, "5a4830")])
    base = np.where((stone > .5)[..., None], col, dirt)
    rough = np.where(stone > .5, .78 - .28 * foot, .95)
    return dict(height=h, base=base, rough=rough, ids=stone)


def stone_slate_roof(c):
    rows, cols = 6, 5
    r = c.rng(1)
    lows = np.zeros_like(c.u)
    y = c.v * rows
    j = np.floor(y).astype(int)
    fy = y % 1
    # each slate's ragged lower edge overlaps the course below
    def course(jj):
        x = c.u * cols + .5 * (jj % 2) + .05 * c.noise(9, 3, k=2)
        i = np.floor(x).astype(int) % cols
        return i, x % 1
    i, fx = course(j % rows)
    iu, fxu = course((j - 1) % rows)
    edge = r.random((rows, cols)).astype(F) * .16 + .06
    rag = .05 * c.fbm(22, 6, oct=4, k=3)
    over = fy < (edge[(j - 1) % rows, iu] + rag)
    ci = np.where(over, iu, i)
    cj = np.where(over, (j - 1) % rows, j % rows)
    cfx = np.where(over, fxu, fx)
    depth = np.where(over, 1 + fy, fy)
    tone = r.random((rows, cols)).astype(F)[cj, ci]
    clv = c.fbm(5, 9, oct=5, k=4, u=c.u + tone * .37, v=c.v + tone * .61)
    terr = np.floor(clv * 7) / 7                                # cleavage planes are stepped
    gap = smooth(.012, .032, np.minimum(cfx, 1 - cfx))
    h = (.2 + .42 * depth / 1.2 + .14 * terr + .02 * c.fbm(60, k=5)) * (.55 + .45 * gap)
    base = ramp(tone, [(0, "343c46"), (.5, "454a50"), (1, "4d4a55")]) * (1 + .22 * terr)[..., None]
    lichen, _, lid, _, _ = c.worley(9, k=6, u=c.u + .025 * c.fbm(20, k=7), v=c.v + .025 * c.fbm(20, k=8))
    lm = smooth(.34, .2, lichen + .12 * c.fbm(40, k=9)) * (lid > .6)
    base = mix(base, rgb("8d9270"), lm * .85)
    base = base * (.45 + .55 * gap)[..., None] * np.where(over, 1.0, .72 + .28 * smooth(0, .4, fy - .1))[..., None]
    return dict(height=h + .03 * lm, base=base, rough=.55 + .1 * terr + .35 * lm, ids=tone)


# ------------------------------------------------------------------ GROUND
def ground_leaf_litter(c):
    n = c.res
    r = c.rng(1)
    soil = c.fbm(12, oct=6, gain=.65, k=2)
    h = (.12 + .1 * soil).astype(F)
    base = ramp(np.clip(.5 + soil, 0, 1), [(0, "1b140d"), (1, "3a2c1c")])
    ids = np.zeros_like(h)
    pal = ["6e4420", "8a5a24", "5a3418", "7a6428", "4d3a20", "9a6b30", "3f2c18"]
    for li in range(430):                                       # leaves stack in drop order
        cx, cy, a = r.random(), r.random(), r.random() * 6.283
        L, W = r.uniform(.04, .075), r.uniform(.017, .032)
        pad = int(L * n) + 2
        xs = np.arange(int(cx * n) - pad, int(cx * n) + pad)
        ys = np.arange(int(cy * n) - pad, int(cy * n) + pad)
        X = ((xs + .5) / n - cx)[None, :]
        Y = ((ys + .5) / n - cy)[:, None]
        s = (X * np.cos(a) + Y * np.sin(a)) / L
        t = (-X * np.sin(a) + Y * np.cos(a)) / W
        outline = (1 - s * s) * (1 - .12 * np.abs(np.sin(s * 14))) - np.abs(t)
        m = (outline > 0) & (np.abs(s) < 1)
        if not m.any():
            continue
        mid = np.exp(-(t * 9) ** 2)
        side = np.exp(-(((s * 5 - np.abs(t) * 2.2) % 1 - .5) * 8) ** 2) * (np.abs(t) < .8)
        curl = .1 * t * t + .05 * s * s
        z = .2 + .65 * li / 430 + curl + .025 * mid + .012 * side
        col = rgb(pal[r.integers(len(pal))]) * (.82 + .3 * np.clip(outline, 0, 1))[..., None]
        col = col * (1 + .3 * mid + .16 * side - .15 * (t > 0))[..., None]
        ix = np.ix_(ys % n, xs % n)
        shade = np.zeros((n, n), bool)
        h[ix] = np.where(m, z, h[ix])
        base[ix] = np.where(m[..., None], col, base[ix])
        ids[ix] = np.where(m, .2 + .8 * r.random(), ids[ix])
    twigs = c.strokes([(x, y, x + np.cos(a) * .09, y + np.sin(a) * .09, .0035, .0015, .95)
                       for x, y, a in zip(r.random(60), r.random(60), r.random(60) * 6.3)])
    tw = twigs > .2
    base = np.where(tw[..., None], rgb("3b2a1c") * (.7 + .5 * twigs)[..., None], base)
    h = np.where(tw, np.maximum(h, twigs), h)
    base = base * (1 + .18 * c.fbm(60, oct=3, k=3))[..., None] * (.6 + .4 * smooth(.15, .75, h))[..., None]
    wet = smooth(0, .4, c.fbm(4, k=4)) * smooth(.6, .25, h)
    return dict(height=h, base=base, rough=.82 - .4 * wet + .08 * c.noise(80, k=5), ids=ids)


def ground_cracked_clay(c):
    wu = c.u + .035 * c.fbm(5, oct=4, k=1)
    wv = c.v + .035 * c.fbm(5, oct=4, k=2)
    f1, f2, cid, _, _ = c.worley(6, k=3, u=wu, v=wv)
    g1, g2, _, _, _ = c.worley(17, k=4, u=wu, v=wv)
    big = f2 - f1 + .03 * c.fbm(40, k=5)
    fine = (g2 - g1) + .5 * smooth(.0, .25, c.noise(5, k=6))
    crack = np.maximum(smooth(.09, .015, big), smooth(.07, .01, fine) * .55)
    curl = smooth(.3, .07, big)                                 # drying plates lift at edges
    st, _, sid, _, _ = c.worley(60, k=7)
    stones = np.sqrt(np.clip(1 - (st / (.18 + .28 * sid)) ** 2, 0, 1)) * (sid > .8)
    h = .55 + .14 * curl * (1 - crack) - .45 * crack + .07 * c.fbm(20, oct=5, k=8) + .2 * stones
    base = ramp(np.clip(.5 + .7 * c.fbm(7, oct=6, k=9) + .3 * (cid - .5), 0, 1), [(0, "7a5c40"), (1, "a9896a")])
    base = mix(base, rgb("bfa582"), curl * .45)
    base = mix(base, rgb("36271a"), crack * .9)
    base = mix(base, ramp(sid, [(0, "5f594f"), (1, "a59d8c")]), (stones > .15) * 1.0)
    return dict(height=h, base=base, rough=.92 - .2 * (stones > .15), ids=crack)


def ground_snow_gravel(c):
    g1, g2, gid, dx, dy = c.worley(24, k=1, u=c.u + .01 * c.fbm(30, k=2), v=c.v + .01 * c.fbm(30, k=3))
    peb = np.sqrt(np.clip(1 - (g1 / .68) ** 2, 0, 1)) * (.4 + .6 * gid)
    gh = .12 + .42 * peb + .05 * c.fbm(50, k=4)
    drift = .36 + .3 * c.fbm(3, oct=5, k=5) + .05 * c.fbm(30, oct=4, k=6)
    steps = np.zeros_like(c.u)
    for x, y, a in [(.28, .2, 1.45), (.46, .44, 1.7), (.33, .7, 1.5), (.5, .93, 1.65)]:  # boot prints
        ex, ey = (c.u - x + .5) % 1 - .5, (c.v - y + .5) % 1 - .5
        s = ex * np.cos(a) + ey * np.sin(a)
        t = -ex * np.sin(a) + ey * np.cos(a)
        sole = smooth(1.1, .85, np.sqrt((s / .085) ** 2 + (t / .04) ** 2) + .1 * c.noise(40, k=7))
        steps = np.maximum(steps, sole)
    drift = drift - .14 * steps
    snow = smooth(-.015, .025, drift - gh)
    h = np.maximum(gh, drift * snow)
    stone = ramp(gid, [(0, "34332f"), (.5, "55504a"), (1, "776d61")]) * (.55 + .45 * peb)[..., None]
    sn = _col(c, "dfe5ec") * (1 + .04 * c.fbm(60, k=8))[..., None]
    sn = mix(sn, rgb("b4bfce"), steps * .7)
    sn = mix(sn, rgb("8f8a80"), steps * smooth(.1, .4, c.fbm(20, k=9)) * .7)
    stone = stone * (1 - .45 * smooth(.09, 0, gh - drift))[..., None]
    base = mix(stone, sn, snow)
    base = base * (1 - .22 * smooth(.02, -.05, h - c.blur(h, .008)))[..., None]
    spark = (c.noise(330, k=10) > .55) * snow
    rough = mix(.62 + .2 * (1 - peb), .72, snow) - .5 * spark
    return dict(height=h, base=base, rough=rough, sss=.6 * snow, ids=snow)


# ------------------------------------------------------------------ MAGIC
def magic_mana_crystal(c):
    wu = c.u + .012 * c.noise(7, k=1)
    wv = c.v + .012 * c.noise(7, k=2)
    f1, f2, cid, dx, dy = c.worley(5, 4, k=3, u=wu, v=wv)
    ang = cid * 6.283 * 3
    facet = np.abs(dx * np.cos(ang) + dy * np.sin(ang))
    facet2 = np.abs(dx * np.cos(ang + 1.05) + dy * np.sin(ang + 1.05))
    face = np.maximum(facet, facet2)
    border = smooth(.02, .09, f2 - f1)
    h = .15 + border * (.75 - .65 * face + .15 * cid)
    g1, g2, _, _, _ = c.worley(14, k=4, u=wu + .03, v=wv)
    inner = smooth(.07, 0, g2 - g1) * smooth(-.1, .4, c.noise(6, k=5))        # internal fractures
    core = smooth(.85, .0, f1) * (.5 + .5 * cid) + .35 * c.fbm(6, k=6)
    base = ramp(np.clip(.25 + .5 * cid - .45 * face, 0, 1), [(0, "0d2340"), (.5, "1d5d86"), (1, "69c3d6")])
    base = base * (1.05 + .35 * np.sin(ang + np.arctan2(dy, dx) // 1.047 * 1.9))[..., None]
    base = mix(rgb("14161c") + 0 * base, np.clip(base, 0, 1), border)
    em = np.clip(core * border + inner * .7 * border, 0, 1)
    emissive = ramp(em, [(0, "000000"), (.35, "062a55"), (.7, "1793c9"), (1, "c6fbff")])
    rough = np.where(border > .5, .1 + .1 * face + .1 * inner, .8)
    return dict(height=h, base=base, rough=rough, emissive=emissive, sss=border * .8, ids=border)


def magic_rune_alloy(c):
    """Mage-blade alloy with inlaid angular script; original invented glyphs."""
    r = c.rng(1)
    h = .6 + .03 * c.fbm(5, k=2)
    segs = []
    pts = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3)]
    for row in (0, 1):
        for g in range(8):
            ox, oy = (g + .22) / 8, .30 + row * .27
            cur = r.integers(12)
            for _ in range(int(r.integers(4, 7))):
                p = pts[cur]
                near = [i for i, q in enumerate(pts) if 0 < max(abs(q[0] - p[0]), abs(q[1] - p[1])) <= 1 or
                        (q[0] == p[0] and q[1] != p[1])]
                nxt = int(r.choice(near))
                q = pts[nxt]
                segs.append((ox + p[0] * .033, oy + p[1] * .047, ox + q[0] * .033, oy + q[1] * .047, .0045, .0045, 1))
                cur = nxt
    glyph = c.strokes(segs)
    lines = np.zeros_like(h)
    for y in (.215, .785):
        lines = np.maximum(lines, smooth(.005, .003, np.abs(c.v - y)))
    for y in (.17, .83):
        tri = np.abs((c.u * 24) % 1 - .5) * .035
        lines = np.maximum(lines, smooth(.0045, .0025, np.abs(c.v - y - tri * (1 if y < .5 else -1))))
    groove = np.clip(glyph + lines, 0, 1)
    damasc = c.fbm(3, 24, oct=5, k=3, v=c.v + .12 * c.fbm(3, oct=4, k=4))
    sc = c.scatter_scratches(120, .1, .0006, k=5)
    h = h - .3 * c.blur(groove, .0018) + .02 * damasc - .02 * sc
    base = mix(_col(c, "777c90"), rgb("aeb1c2"), smooth(-.3, .4, damasc))
    base = mix(base, rgb("2a6f8c"), groove)
    pulse = .65 + .35 * c.noise(6, k=6)
    emissive = rgb("35d8ff") * (np.clip(glyph, 0, 1) * pulse + lines * .35)[..., None]
    rough = .3 + .1 * damasc + .15 * sc - .15 * groove
    return dict(height=h, base=base, rough=rough, metal=(1 - .6 * groove).astype(F), emissive=emissive, ids=groove)


def magic_ember_obsidian(c):
    """Conchoidal glassy rock split by branching molten veins."""
    wu = c.u + .09 * c.fbm(4, oct=5, k=1)
    wv = c.v + .09 * c.fbm(4, oct=5, k=2)
    f1, f2, cid, dx, dy = c.worley(3, k=3, u=wu, v=wv)
    gap = f2 - f1
    v1 = smooth(.11, 0, gap)
    g1, g2, _, _, _ = c.worley(9, k=4, u=wu, v=wv)
    v2 = smooth(.06, 0, g2 - g1) * smooth(.55, .1, gap)         # side branches near main veins
    vein = np.clip(v1 + v2 * .7, 0, 1)
    conch = np.sin((f1 + .15 * c.fbm(9, k=5)) * 34) * smooth(.15, .5, c.noise(5, k=6))
    h = .55 + .25 * (dx * (cid - .5) + dy * (.5 - cid)) + .03 * conch - .4 * vein + .03 * c.fbm(12, k=7)
    base = ramp(np.clip(.5 + .8 * c.fbm(8, oct=5, k=8), 0, 1), [(0, "1a171d"), (1, "322b39")])
    base = mix(base, rgb("3b1206"), smooth(.3, .02, gap))
    heat = np.clip(vein * (.65 + .6 * c.fbm(10, k=9)), 0, 1)
    emissive = ramp(heat, [(0, "000000"), (.3, "5a0b00"), (.65, "e2520a"), (1, "ffd36b")])
    rough = .07 + .6 * smooth(.05, .5, vein) + .1 * smooth(.2, .5, c.fbm(7, k=10))
    return dict(height=h, base=base, rough=rough, emissive=emissive, ids=(vein > .3) * 1.0)
