"""Batch 04. New constructions only."""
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


def _cl(a):
    return np.clip(a, 0, 1)


# ---------------- skin / hair
def skin_heel(c):
    """Thick sole skin: deep fissures, peeling callus, ground-in dirt."""
    h, base, rough = _skin_base(c, 34, .05, "b98468", "a4604c", .09)
    wu = c.u + .03 * c.fbm(6, k=20)
    fis = smooth(.05, .0, np.abs(c.fbm(14, 3, oct=4, k=21, u=wu))) * smooth(-.15, .25, c.noise(3, 5, k=22))
    fis = c.blur(fis, .0018)
    peel = c.fbm(9, oct=6, k=23)
    flake = smooth(.14, .17, peel)
    lift = smooth(.02, .0, np.abs(peel - .15))
    h = h - .4 * fis + .06 * flake + .08 * lift
    base = mix(base, rgb("cfa47a"), flake * .65)
    base = mix(base, rgb("e3cfae"), lift * .6)
    base = mix(base, rgb("5a3b28"), _cl(fis * 1.6) * .8 + smooth(.0, .45, c.fbm(5, k=24)) * .3)
    return dict(height=h, base=base, rough=_cl(rough + .25 * flake + .15 * fis), sss=.35 - .2 * flake, ids=flake)


def skin_burn_scar(c):
    """Healed burn: glossy stretched tissue with web-like bands bordered by normal skin."""
    h, base, rough = _skin_base(c, 56, .11, "b8826a", "a6574a", .05)
    area = smooth(-.03, .03, c.fbm(3, oct=5, k=20) + .03)
    wu = c.u + .08 * c.fbm(5, k=21)
    wv = c.v + .08 * c.fbm(5, k=22)
    f1, f2, cid, _, _ = c.worley(9, 14, k=23, u=wu, v=wv)
    band = smooth(.22, .0, f2 - f1)
    scar_h = .55 + .14 * c.blur(band, .006) + .07 * c.fbm(12, 40, oct=3, k=24, u=wu)
    h = mix(h, scar_h, area)
    tone = ramp(_n01(c, 7, 25), [(0, "a8605a"), (.5, "c68a7c"), (1, "e0b7a4")])
    base = mix(base, tone, area)
    base = mix(base, rgb("e8c8b8"), band * area * .4)
    return dict(height=h, base=base, rough=mix(rough, .24 + .1 * cid, area), sss=mix(.6, .8, area), ids=area)


def hair_locs(c):
    """Rope-like locs: matted coiled fibre tubes with flyaways."""
    n = 9
    x = c.u * n + .9 * c.fbm(2, 5, k=1) * .35
    i = np.floor(x).astype(int) % n
    off = c.rng(2).random(n).astype(F)[i]
    lx = x % 1 - .5 + .09 * np.sin(2 * np.pi * (c.v * 2 + off))
    rad = .4 * (1 + .14 * c.noise(n, 26, k=3))
    tube = _dome(lx / rad)
    matted = c.fbm(90, 60, oct=3, k=4)
    coil = .5 + .5 * np.sin(2 * np.pi * (c.v * 40 + lx * 1.6 + off + 1.5 * c.noise(30, k=5)))
    fly = c.scatter_scratches(2600, .025, .0005, angle=1.57, spread=2.6, k=6)
    h = _cl(tube * (.65 + .14 * coil + .2 * matted) + .25 * fly)
    op = smooth(.04, .2, h)
    base = ramp(_cl(.25 + .25 * coil + .9 * matted + .4 * fly), [(0, "2a1a10"), (.5, "4d3220"), (1, "8a6440")])
    base = base * (.45 + .55 * smooth(0, .8, tube + fly))[..., None]
    base = np.where((op > .1)[..., None], base, rgb("3a2618"))
    return dict(height=h, base=base, rough=.72 - .12 * coil, opacity=op, ids=off)


# ---------------- fabric
def fabric_corduroy(c):
    n = 24
    x = c.u * n + .12 * c.fbm(4, k=1)
    wale = _dome((x % 1 - .5) / .43)
    pile = c.scatter_scratches(16000, .012, .0007, angle=1.57, spread=.9, k=2, strength=(.2, 1))
    bend = c.fbm(3, 4, oct=5, k=3)
    crease = (1 - np.abs(bend)) ** 6
    crush = smooth(.45, .9, crease) * wale
    h = .15 + wale * (.55 + .2 * pile) + .12 * crease
    base = ramp(_n01(c, 6, 4), [(0, "4a3015"), (1, "6e4a22")]) * (.35 + .65 * wale + .22 * (pile - .4))[..., None]
    base = mix(base, rgb("b08a54"), crush * .55)
    return dict(height=h, base=_cl(base), rough=.95 - .3 * crush, ids=wale)


def fabric_pleated(c):
    """Knife pleats pressed into fine linen; edges rubbed pale."""
    w, _, tone = _weave(c, 170, 170, lambda i, j: (i + j) % 2 == 0, slub=.3, k=2)
    n = 9
    p = (c.u * n + .25 * c.fbm(2, 3, k=1) * c.v * (1 - c.v) * 4 + .3) % 1
    pleat = np.where(p < .82, p / .82, smooth(1, .82, p))
    edge = np.exp(-((p - .82) / .03) ** 2)
    h = .1 + .75 * pleat + .06 * w
    base = ramp(_n01(c, 4, 3), [(0, "27465a"), (1, "3a6278")]) * (.75 + .25 * w)[..., None]
    base = base * (.55 + .45 * smooth(0, .4, p))[..., None]
    base = mix(base, rgb("93aebc"), edge * smooth(-.2, .4, c.fbm(8, k=4)) * .75)
    return dict(height=h, base=_cl(base), rough=.82 - .2 * edge, ids=(np.floor(c.u * n) % 2) * 1.0)


def fabric_sackcloth(c):
    """Open jute weave: gaps show through, snapped yarns, one darned patch."""
    w, warp, tone = _weave(c, 46, 42, lambda i, j: (i + j) % 2 == 0, slub=.55, k=3, gap=.68)
    w2, warp2, _ = _weave(c, 68, 68, lambda i, j: (i // 3 + j) % 2 == 0, slub=.3, k=4, gap=1.0)
    d = np.sqrt(_wrap(c.u - .66) ** 2 + _wrap(c.v - .4) ** 2 * 1.6) + .02 * c.noise(20, k=5)
    darn = smooth(.19, .17, d)
    holes = smooth(.3, .36, c.fbm(6, oct=4, k=6)) * (1 - darn)
    hair = c.scatter_scratches(3500, .03, .0005, k=7)
    op = _cl(smooth(.05, .25, w) * (1 - holes) + darn + hair * .9)
    h = mix(w * .7, .35 + .65 * w2, darn) + .15 * hair
    base = ramp(_cl(.5 + .7 * (tone - 1) + .4 * c.fbm(5, k=8)), [(0, "6d5326"), (1, "b4945c")]) * (.5 + .5 * smooth(0, .8, w))[..., None]
    base = mix(base, rgb("7c6a50") * (.55 + .45 * w2)[..., None], darn)
    base = mix(base, rgb("c8ab74"), hair * .5)
    base = np.where((op > .2)[..., None], base, rgb("8a6c3c"))
    return dict(height=h, base=base, rough=np.full_like(c.u, .95), opacity=op, ids=darn)


def fabric_paisley_brocade(c):
    """Jacquard teardrop motifs with metallic weft outlines."""
    w, warp, tone = _weave(c, 190, 190, lambda i, j: (i + 2 * j) % 5 != 0, slub=.1, k=5, gap=1.15)
    m = np.zeros_like(c.u)
    inner = np.zeros_like(c.u)
    for k, (ox, oy, rot) in enumerate(((0, 0, .5), (.5, .5, 3.6))):
        x, y = _wrap(c.u * 3 - ox), _wrap(c.v * 3 - oy)
        xr = x * np.cos(rot) - y * np.sin(rot)
        yr = x * np.sin(rot) + y * np.cos(rot)
        t = _cl((yr + .22) / .52)
        xr = xr - .16 * t ** 2.2
        wid = .2 * np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) * (1.15 - .85 * t)
        sd = np.abs(xr) - wid
        body = (sd < 0) & (yr > -.22) & (yr < .3)
        m = np.maximum(m, smooth(.018, .006, np.abs(sd)) * ((yr > -.22) & (yr < .3)))
        dots = smooth(.022, .012, np.sqrt(_wrap(x * 11) ** 2 + _wrap(y * 11) ** 2) / 11 * 3)
        inner = np.maximum(inner, body * np.maximum(smooth(.02, .008, np.abs(sd + .05)), dots))
    ground = ramp(_n01(c, 30, 6, fy=4), [(0, "0c3a36"), (1, "145049")])
    base = mix(ground, rgb("b0563a"), inner)
    base = mix(base, rgb("cdb06a") * (.75 + .5 * (tone - .7))[..., None], m)
    base = base * (.72 + .28 * w)[..., None]
    h = .45 * w + .3 * m + .18 * inner
    return dict(height=h, base=_cl(base), rough=_cl(.4 - .12 * m + .15 * (1 - w)), metal=(m * .75).astype(F), ids=_cl(m + inner * .5))


def fabric_tablet_band(c):
    """Trim sheet: four tablet-woven straps, twisted-pair cells forming chevrons."""
    strips = 4
    y = c.v * strips
    s = np.floor(y).astype(int) % strips
    ly = y % 1
    tab, picks = 14, 96
    row = np.floor((ly - .06) / .88 * tab).astype(int)
    on = (ly > .06) & (ly < .94)
    cx = c.u * picks
    lx = cx % 1 - .5
    lr = ((ly - .06) / .88 * tab) % 1 - .5
    lean = np.where(row < tab // 2, 1, -1)
    cell = _dome(np.sqrt(((lx + lean * lr * .6) / .42) ** 2 + (lr / .62) ** 2))
    col = np.floor(cx + lean * lr * .6 + .5).astype(int)
    fold = np.abs(row - (tab - 1) / 2).astype(int)
    pat = np.choose(s, [(col + fold) % 8 < 3, ((col + fold) % 12 < 2) | ((col - fold) % 12 < 2), ((col // 3 + fold // 2) % 2) == 0, (np.abs(col % 16 - 8) + fold) % 7 < 3])
    pairs = [("7a2420", "d8c28a"), ("1f3552", "c9a046"), ("2e4a2a", "d9d0b6"), ("2a1a2e", "b86a34")]
    a = np.stack([rgb(p[0]) for p in pairs])[s]
    b = np.stack([rgb(p[1]) for p in pairs])[s]
    edge = (row < 1) | (row >= tab - 1)
    base = np.where((pat & ~edge)[..., None], b, a) * (.4 + .6 * cell)[..., None] * (1 + .2 * c.fbm(30, k=7))[..., None]
    base = np.where(on[..., None], base, rgb("14100c"))
    h = np.where(on, .3 + .55 * cell, .08)
    return dict(height=h.astype(F), base=_cl(base), rough=np.full_like(c.u, .8), ids=(pat & on) * 1.0)


# ---------------- leather
def leather_flat_plait(c):
    """Four-strand flat braid of leather thongs, repeated across."""
    k = 5
    a, b = (c.u + c.v) * k * 2, (c.u - c.v) * k * 2
    fa, fb = a % 1 - .5, b % 1 - .5
    over = (np.floor(a).astype(int) + np.floor(b).astype(int)) % 2 == 0
    za = _dome(fa / .5) * np.where(over, 1, .5) * (1 - .12 * fb ** 2 * 4)
    zb = _dome(fb / .5) * np.where(~over, 1, .5) * (1 - .12 * fa ** 2 * 4)
    top = za > zb
    g1, g2, _, _, _ = c.worley(120, k=1)
    grain = smooth(0, .3, g2 - g1)
    z = np.maximum(za, zb)
    across = np.where(top, fa, fb)
    cutedge = smooth(.36, .46, np.abs(across))
    h = .1 + .7 * z + .05 * grain
    base = ramp(_n01(c, 8, 2), [(0, "54301a"), (1, "804c28")]) * (.5 + .5 * z)[..., None] * (.85 + .15 * grain)[..., None]
    base = mix(base, rgb("b4824e"), smooth(.8, 1, z) * smooth(-.2, .35, c.fbm(4, k=3)) * .7)
    base = mix(base, rgb("200f07"), cutedge * .7)
    return dict(height=h, base=_cl(base), rough=.6 - .25 * smooth(.8, 1, z) + .2 * cutedge, ids=top * 1.0)


def leather_laced_eyelets(c):
    """Two lace-up panels: punched eyelets with iron rings and criss-cross thong."""
    g1, g2, _, _, _ = c.worley(85, k=1)
    grain = smooth(0, .3, g2 - g1)
    n = 8
    ring = np.zeros_like(c.u)
    hole = np.zeros_like(c.u)
    lace = []
    for cx in (.25, .75):
        for i in range(n):
            y = (i + .5) / n
            for x in (cx - .09, cx + .09):
                d = np.sqrt((c.u - x) ** 2 + _wrap(c.v - y) ** 2)
                ring = np.maximum(ring, _dome((d - .022) / .009))
                hole = np.maximum(hole, smooth(.017, .014, d))
            lace.append((cx - .09, y, cx + .09, y + 1 / n, .0085, .0085, .85))
            lace.append((cx + .09, y, cx - .09, y + 1 / n, .0085, .0085, 1))
    th = c.strokes(lace)
    slit = smooth(.012, .006, np.minimum(np.abs(c.u - .25), np.abs(c.u - .75)))
    h = .4 + .06 * grain + .05 * c.fbm(5, 9, k=2) - .3 * slit - .2 * hole + .25 * ring
    h = np.maximum(h, th * .95)
    base = ramp(_n01(c, 5, 3), [(0, "3b2416"), (1, "6a4128")]) * (.82 + .18 * grain)[..., None]
    base = mix(base, rgb("0c0705"), _cl(slit + hole))
    m = smooth(.05, .3, ring)
    rust = smooth(.0, .4, c.fbm(25, k=4))
    base = mix(base, mix(_col(c, "8d877e"), rgb("6a3a1c"), rust), m)
    t = smooth(.05, .25, th)
    base = mix(base, rgb("b08a5a") * (.45 + .6 * th)[..., None], t)
    return dict(height=h, base=_cl(base), rough=mix(mix(.55, .4 + .4 * rust, m), .7, t), metal=(m * (1 - .8 * rust) * (1 - t)).astype(F), ids=_cl(m + t * .5))


def leather_old_saddle(c):
    """Aged saddle leather: polished seat, finish crackled into islands where it flexes."""
    wu = c.u + .02 * c.fbm(9, k=1)
    wv = c.v + .02 * c.fbm(9, k=2)
    a1, a2, aid, _, _ = c.worley(22, 30, k=3, u=wu, v=wv)
    b1, b2, _, _, _ = c.worley(64, k=4, u=wu, v=wv)
    flex = smooth(-.15, .25, c.fbm(3, oct=4, k=5))
    crack = _cl(smooth(.07, .0, a2 - a1) * flex + smooth(.06, .0, b2 - b1) * flex * .5)
    seat = np.exp(-(((c.u - .5) / .28) ** 2 + ((c.v - .5) / .28) ** 2))
    crack = crack * (1 - .8 * seat)
    h = .55 + .09 * c.fbm(4, oct=5, k=6) - .24 * crack + .03 * aid
    base = ramp(_n01(c, 4, 7, oct=6), [(0, "2e160a"), (1, "62331a")])
    base = mix(base, rgb("8c4f26"), seat * .7)
    base = mix(base, rgb("c29a6c"), crack * .65)
    scuff = c.scatter_scratches(220, .08, .0007, angle=.4, spread=1.2, k=8)
    base = mix(base, rgb("a87a50"), scuff * .5 * (1 - seat * .5))
    return dict(height=h - .02 * scuff, base=_cl(base), rough=_cl(.5 - .3 * seat + .35 * crack + .2 * scuff), ids=crack)


# ---------------- metal
def metal_studded_door(c):
    """Iron-sheathed gate: overlapping straps and rows of domed, hand-headed nails."""
    plate = .35 + .06 * c.fbm(6, oct=5, k=1)
    strapx = smooth(.075, .068, np.abs(_wrap(c.u * 2 - .5)) / 2)
    strapy = smooth(.075, .068, np.abs(_wrap(c.v * 2 - .5)) / 2)
    strap = np.maximum(strapx, strapy)
    n = 8
    x, y = _wrap(c.u * n) / n, _wrap(c.v * n) / n
    d = np.sqrt(x * x + y * y)
    ix = np.round(c.u * n).astype(int) % n
    iy = np.round(c.v * n).astype(int) % n
    on = ((ix % 4 == 2) | (iy % 4 == 2))
    nail = _dome(d / .03) * on
    ang = np.arctan2(y, x)
    facet = .06 * np.cos(ang * 5 + ix * 2.1 + iy) * (nail > 0)
    h = plate + .16 * strap + .34 * nail + facet * nail
    base = ramp(_n01(c, 10, 2), [(0, "7b7875"), (1, "99948e")])
    m = smooth(.05, .3, nail)
    base = mix(base, rgb("8f8a84"), strap * .4)
    base = mix(base, rgb("b9b4ab"), smooth(.75, 1, nail))
    wet = smooth(.0, .45, c.fbm(14, 3, oct=5, k=3))
    around = smooth(.0, .5, c.blur(m, .012)) * (1 - m)
    rust = _cl(around * 1.3 + wet * .6 * (1 - m))
    base = mix(base, rgb("62321a"), rust * .85)
    return dict(height=h, base=base, rough=_cl(.48 - .2 * smooth(.75, 1, nail) + .35 * rust), metal=(1 - .8 * rust).astype(F), ids=_cl(strap * .5 + m))


def metal_mirror_plates(c):
    """Hexagonal polished plates linked by rings (eastern-style invented harness)."""
    f1, f2, cid, dx, dy = c.worley(5, 6, k=1, jitter=0.0, offset_rows=.5)
    d = np.maximum(np.abs(dy) * .5 + np.abs(dx) * .866, np.abs(dx))
    plate = smooth(.44, .42, d)
    bevel = smooth(.42, .3, d)
    boss = _dome(np.sqrt(dx * dx + dy * dy) / .13)
    rim = _dome((d - .36) / .025)
    link = np.zeros_like(c.u)
    r = np.sqrt(dx * dx + dy * dy)
    link = _dome((np.abs(f2 - f1) - .09) / .05) * (1 - plate) * (f1 < .62)
    h = .1 + plate * (.35 + .2 * bevel + .2 * boss + .06 * rim) + link * .25
    sc = c.scatter_scratches(400, .04, .0004, k=2)
    tar = smooth(-.1, .45, c.fbm(6, oct=6, k=3)) * (1 - boss)
    low = smooth(.36, .42, d) * plate
    base = mix(_col(c, "bdb8ac"), rgb("7d7258"), _cl(tar * .7 + low))
    base = mix(base, rgb("d9a94e"), _cl(smooth(.1, .5, boss) + rim))
    base = mix(rgb("2a2620") + 0 * base, base, _cl(plate + link))
    metal = _cl(plate + link)
    return dict(height=h - .01 * sc, base=base, rough=_cl(.15 + .3 * tar + .15 * sc + .5 * (1 - metal) + .2 * link), metal=metal.astype(F), ids=_cl(boss + link * .5))


def metal_heavy_chain(c):
    """Forged anchor chain laid in rows: alternate face-on and edge-on links."""
    n = c.res
    h = np.full((n, n), 0, F)
    rows, per = 4, 4
    for j in range(rows):
        y = (j + .5) / rows
        dy = _wrap(c.v - y)
        for i in range(per):
            x = (i + .5 * (j % 2)) / per
            dx = _wrap(c.u - x)
            qx = np.maximum(np.abs(dx) - .045, 0)
            d = np.abs(np.sqrt(qx * qx + dy * dy) - .06)
            h = np.maximum(h, .65 * _dome(d / .022))
            ex = _wrap(c.u - x - .5 / per)
            d2 = np.sqrt((np.maximum(np.abs(ex) - .065, 0)) ** 2 + dy * dy)
            h = np.maximum(h, _dome(d2 / .022) * (.82 + .18 * _cl(1 - (ex / .085) ** 2)))
    hammer, _, hid, _, _ = c.worley(60, k=1)
    h = h + .03 * _cl(hammer) * (h > 0)
    op = smooth(.02, .12, h)
    wear = smooth(.75, 1, h)
    rust = smooth(-.05, .35, c.fbm(9, oct=6, k=2)) * (1 - wear)
    base = mix(_col(c, "89847d"), rgb("cbc6bd"), wear)
    base = mix(base, rgb("5a2e18"), rust)
    base = base * (.55 + .45 * smooth(0, .5, h))[..., None]
    base = np.where((op > .1)[..., None], base, rgb("4a3a2e"))
    return dict(height=_cl(h), base=base, rough=_cl(.42 - .2 * wear + .4 * rust), metal=((1 - .85 * rust) * (op > .1)).astype(F), opacity=op, ids=wear)


def metal_cast_pewter(c):
    """Sand-cast pewter: grainy skin, gas pinholes, soft dents, rubbed high spots."""
    lump = c.fbm(3, oct=4, k=1)
    grain = c.fbm(150, oct=2, k=2)
    p, _, pid, _, _ = c.worley(44, k=3)
    pin = smooth(.26, .1, p) * (pid > .72)
    dent, _, did, _, _ = c.worley(7, k=4)
    soft = _cl(1 - dent / .4) ** 2 * (did > .55)
    seam = np.exp(-(_wrap(c.u - .5 + .01 * c.fbm(5, k=5)) / .006) ** 2)      # mould line
    h = .55 + .2 * lump + .025 * grain - .14 * pin - .12 * soft + .06 * seam
    rub = smooth(.55, .72, h)
    ox = smooth(-.1, .4, c.fbm(8, oct=6, k=6)) * (1 - rub)
    base = mix(_col(c, "a3a5a3"), rgb("6e7170"), ox)
    base = mix(base, rgb("c9ccca"), rub * .8)
    base = base * (1 - .45 * pin)[..., None]
    return dict(height=h, base=base, rough=_cl(.5 - .28 * rub + .18 * ox + .08 * grain), metal=np.ones_like(c.u), ids=pin)


# ---------------- weapons
def weapon_knurled_grip(c):
    """Steel haft with diamond knurling between plain collars. Tiles along U."""
    k = 30
    a, b = (c.u + c.v) * k, (c.u - c.v) * k
    pyr = np.minimum(1 - 2 * np.abs(a % 1 - .5), 1 - 2 * np.abs(b % 1 - .5))
    zone = smooth(.005, -.005, np.abs(c.v - .5) - .3)
    collar = _dome((np.abs(c.v - .5) - .37) / .035)
    groove = smooth(.008, .002, np.abs(np.abs(c.v - .5) - .37))
    turn = c.fbm(3, 300, oct=2, k=1)
    h = .4 + .3 * np.clip(pyr * 1.3, 0, 1) * zone + .3 * collar - .1 * groove + .006 * turn
    grime = _cl((1 - np.clip(pyr * 2, 0, 1)) * zone + groove)
    hand = smooth(-.1, .35, c.fbm(3, k=2))
    base = mix(_col(c, "9c9a96") * (1 + .07 * turn)[..., None], rgb("2f2820"), grime * .8)
    base = mix(base, rgb("cfccc6"), smooth(.8, 1, pyr) * zone * hand)
    return dict(height=h, base=base, rough=_cl(.34 + .3 * grime - .16 * hand * zone + .05 * turn), metal=(1 - .5 * grime).astype(F), ids=zone)


def weapon_engraved_fuller(c):
    """Broad blade: central fuller with engraved running vine, ground bevels. Tiles along U."""
    d = np.abs(c.v - .5)
    fuller = smooth(.17, .12, d)
    profile = .75 - .5 * smooth(.3, .5, d) - .28 * _dome(d / .17)
    segs = []
    for i in range(240):
        a, b = i / 240, (i + 1) / 240
        segs.append((a, .5 + .055 * np.sin(a * 12 * np.pi), b, .5 + .055 * np.sin(b * 12 * np.pi), .0032, .0032, 1))
    for k in range(12):
        x0 = (k + .5) / 12
        s = 1 if k % 2 == 0 else -1
        px, py = x0, .5 + .055 * np.sin(x0 * 12 * np.pi)
        for t in range(30):
            ang = -s * 1.2 + s * t * .19
            step = .0085 * (1 - t / 36)
            nx, ny = px + np.cos(ang) * step, py + np.sin(ang) * step
            segs.append((px, py, nx, ny, .0026, .0022, 1))
            px, py = nx, ny
    eng = c.strokes(segs)
    for y in (.33, .67):
        eng = np.maximum(eng, smooth(.0035, .0015, np.abs(c.v - y)))
    grind = c.fbm(2, 340, oct=2, k=1)
    nicks = c.scatter_scratches(60, .02, .0012, angle=1.57, spread=.5, k=2) * smooth(.38, .46, d)
    h = profile - .09 * eng + .004 * grind - .08 * nicks
    base = _col(c, "b9bbbe") * (1 + .05 * grind)[..., None]
    base = mix(base, rgb("9396a0"), fuller)
    base = mix(base, rgb("26211c"), eng * .9)
    base = mix(base, rgb("e6e7e8"), smooth(.45, .5, d))
    return dict(height=h, base=base, rough=_cl(.2 + .08 * grind + .35 * eng + .1 * fuller), metal=(1 - .6 * eng).astype(F), ids=eng)


def weapon_composite_horn(c):
    """Composite bow: horn belly laminae, sinew back, glued seams. Tiles along U."""
    horn = smooth(.566, .56, c.v)
    seam = np.exp(-((c.v - .563) / .008) ** 2) + np.exp(-(_wrap(c.v) / .008) ** 2)
    wu = c.u + .02 * c.fbm(3, k=1)
    band = c.fbm(2, 24, oct=5, k=2, u=wu, v=c.v + .05 * c.fbm(4, 2, k=3))
    sinew = c.fbm(3, 190, oct=3, k=4, v=c.v + .012 * c.fbm(5, k=5))
    clump = c.fbm(4, 30, oct=4, k=6)
    h = .5 + horn * (.2 * _dome((c.v - .28) / .3) + .01 * band) + (1 - horn) * (.09 * sinew + .08 * clump) - .15 * _cl(seam)
    hb = ramp(_cl(.45 + 1.1 * band), [(0, "120d09"), (.45, "3a2614"), (.75, "8a6a38"), (1, "d0b478")])
    sb = ramp(_cl(.5 + .9 * sinew + .4 * clump), [(0, "8a6a3c"), (1, "d9bd8c")])
    base = mix(sb, hb, horn)
    base = mix(base, rgb("2a1a0c"), _cl(seam) * .8)
    return dict(height=h, base=base, rough=_cl(mix(.55 + .15 * sinew, .14 + .06 * band, horn) + .2 * _cl(seam)), sss=_cl(.5 * smooth(.0, .5, band) * horn), ids=horn)


def weapon_studded_club(c):
    """Knotted hardwood club bound with iron studs; dents and old stains."""
    wu = c.u + .05 * c.fbm(3, 2, k=1)
    fur = (1 - np.abs(c.fbm(16, 2, oct=4, k=2, u=wu))) ** 3
    knots = np.zeros_like(c.u)
    for x, y, s in ((.2, .3, .07), (.66, .72, .09), (.83, .22, .05)):
        d = np.sqrt(_wrap(c.u - x) ** 2 + (_wrap(c.v - y) * .7) ** 2) / s
        knots = np.maximum(knots, _dome(d))
    r = c.rng(3)
    stud = np.zeros_like(c.u)
    for i in range(5):
        for j in range(5):
            x, y = (i + .5 * (j % 2) + r.uniform(-.1, .1)) / 5, (j + r.uniform(-.1, .1)) / 5
            ax, ay = _wrap(c.u - x), _wrap(c.v - y)
            stud = np.maximum(stud, _cl(1 - (np.abs(ax) + np.abs(ay)) / .048))
    dents = c.blur(c.strokes([(x, y, x + .05, y + .01, .009, .002, 1) for x, y in r.random((26, 2))]), .003)
    m = smooth(.0, .12, stud)
    h = .35 + .12 * fur + .22 * knots + .45 * stud - .12 * dents * (1 - m)
    wood = ramp(_n01(c, 9, 4, fy=2), [(0, "332012"), (1, "6f4a2a")]) * (1 - .35 * fur)[..., None]
    wood = mix(wood, rgb("20130a"), knots * .6)
    wood = mix(wood, rgb("b08a5c"), dents * .55)
    wood = mix(wood, rgb("3c0f0a"), smooth(.18, .45, c.fbm(6, oct=5, k=5)) * .6)
    iron = mix(_col(c, "8c857c"), rgb("ccc6bc"), smooth(.4, .9, stud))
    base = mix(wood, iron, m)
    return dict(height=h, base=base, rough=mix(.65 - .1 * knots, .46 - .2 * smooth(.4, .9, stud), m), metal=m.astype(F), ids=m)


# ---------------- wood
def wood_herringbone_parquet(c):
    """Herringbone floor built on a 4x1 block lattice; each block keeps its own grain."""
    n, L = 16, 4
    x, y = c.u * n, c.v * n
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    m = (i - j) % (2 * L)
    horiz = m < L
    si = np.where(horiz, i - m, i)                    # block start cell
    sj = np.where(horiz, j, j - (2 * L - 1 - m))
    along = np.where(horiz, x - si, y - sj)
    across = np.where(horiz, y - j, x - i)
    rnd = c.rng(1).random((n, n)).astype(F)[sj % n, si % n]
    edge = np.minimum(np.minimum(along, L - along), np.minimum(across, 1 - across))
    gap = smooth(.02, .06, edge)
    grain = (across * 5 + 2.5 * c.fbm(5, k=2) + rnd * 9 + .25 * along) % 1
    late = smooth(.55, .9, grain) * smooth(1, .93, grain)
    h = .2 + gap * (.5 + .03 * (rnd - .5) - .04 * late)
    base = ramp(_cl(.1 + .7 * rnd + .5 * c.fbm(30, k=3)), [(0, "5a3a1e"), (1, "a87a44")]) * (1 - .3 * late)[..., None]
    base = base * (.35 + .65 * gap)[..., None]
    walk = smooth(-.1, .4, c.fbm(2, oct=5, k=4))
    base = mix(base, base * 1.22, walk * .5)
    return dict(height=h, base=_cl(base), rough=_cl(.3 + .3 * walk + .4 * (1 - gap) + .08 * late), ids=horiz * 1.0)


def wood_charred(c):
    """Alligator char: blistered black cells with glowing-dead ash in the splits."""
    wu = c.u + .02 * c.fbm(8, k=1)
    wv = c.v + .012 * c.fbm(8, k=2)
    f1, f2, cid, dx, dy = c.worley(7, 17, k=3, jitter=.75, u=wu, v=wv)
    split = smooth(.14, .0, f2 - f1)
    pillow = _cl((f2 - f1) / .6) ** .5
    fine = c.fbm(14, 90, oct=3, k=4)
    h = .15 + .65 * pillow + .08 * fine + .08 * dy * (cid - .5)
    burnt = smooth(-.25, .1, c.fbm(2, oct=5, k=5))
    wood = ramp(_n01(c, 3, 6, fy=40), [(0, "5a3a22"), (1, "9a6c42")])
    char = ramp(_cl(.4 + fine + .3 * cid), [(0, "1b1a1c"), (1, "3c393b")])
    char = mix(char, rgb("7a756e"), smooth(.75, 1, pillow) * smooth(.0, .4, c.fbm(20, k=7)) * .6)
    char = mix(char, rgb("100c0b"), split)
    area = _cl(burnt * 1.2)
    base = mix(wood, char, area)
    h = mix(.6 + .1 * fine, h, area)
    return dict(height=h, base=base, rough=mix(.7, .52 + .35 * split - .15 * smooth(.6, 1, pillow), area), ids=area)


def wood_barrel_staves(c):
    """Bowed staves with willow hoops, bung, and wine stains."""
    n = 9
    x = c.u * n + .31
    i = np.floor(x).astype(int) % n
    lx = x % 1 - .5
    rnd = c.rng(1).random(n).astype(F)[i]
    grain = (lx * 9 + 2.2 * c.fbm(9, 3, k=2) + rnd * 7) % 1
    late = smooth(.5, .9, grain) * smooth(1, .93, grain)
    gap = smooth(.0, .03, .5 - np.abs(lx))
    stave = gap * (.3 + .2 * _dome(lx / .58) - .03 * late)
    hoop = np.zeros_like(c.u)
    wr = np.zeros_like(c.u)
    for hy in (.14, .22, .78, .86):
        d = (c.v - hy) / .032
        z = _dome(d)
        hoop = np.maximum(hoop, z)
        wr = np.where(z > 0, .5 + .5 * np.sin(2 * np.pi * (c.u * 44 + d * 1.6)), wr)
    bung = np.sqrt(_wrap(c.u - .5) ** 2 + (c.v - .5) ** 2)
    plug = smooth(.052, .048, bung)
    ring = smooth(.008, .003, np.abs(bung - .058))
    h = stave + .34 * hoop * (.8 + .2 * wr) + .12 * plug - .08 * ring + .05
    base = ramp(_cl(.2 + .6 * rnd + .4 * c.fbm(20, 4, k=3)), [(0, "4a2c16"), (1, "8c5e32")]) * (1 - .35 * late)[..., None]
    base = base * (.3 + .7 * gap)[..., None]
    wine = smooth(.05, .4, c.fbm(4, oct=6, k=4)) * np.exp(-((c.v - .58) / .2) ** 2)
    base = mix(base, rgb("3e0d18"), wine * .75)
    base = mix(base, rgb("a9895a") * (.4 + .6 * wr)[..., None], smooth(.02, .2, hoop))
    base = mix(base, rgb("6e4a2a"), plug)
    base = mix(base, rgb("1c0f08"), ring)
    return dict(height=h, base=_cl(base), rough=_cl(.6 - .3 * wine + .2 * hoop), ids=_cl(smooth(.02, .2, hoop) + plug * .5))


# ---------------- stone
def stone_sandstone_strata(c):
    warp = .09 * c.fbm(2, oct=5, k=1) + .02 * c.fbm(9, oct=4, k=2)
    y = c.v + warp
    r = c.rng(3)
    bands = 26
    idx = np.floor(y * bands).astype(int) % bands
    hard = r.random(bands).astype(F)[idx]
    tint = r.random(bands).astype(F)[idx]
    erode = c.fbm(10, 18, oct=5, k=4)
    pock, _, pid, _, _ = c.worley(34, 60, k=5, v=y)
    holes = smooth(.4, .1, pock) * (pid > .68) * (hard < .45)
    sand = c.fbm(220, oct=2, k=6)
    h = c.blur(hard.astype(F), .004) * .4 + .25 + .2 * erode + .02 * sand - .15 * holes
    base = ramp(tint, [(0, "8a4a2c"), (.35, "b4703e"), (.7, "d09a5e"), (1, "e2c08a")])
    base = base * (1 + .12 * sand + .16 * c.fbm(20, 60, k=7))[..., None] * (1 - .35 * holes)[..., None]
    base = mix(base, rgb("6e4030"), smooth(.15, .5, c.fbm(14, 2, oct=5, k=8)) * .4)
    return dict(height=h, base=_cl(base), rough=np.full_like(c.u, .9), ids=hard)


def stone_terracotta_tiles(c):
    """Barrel roof tiles: alternating cover and pan courses, lichen and chips."""
    cols, rows = 6, 5
    x = c.u * cols + .25
    y = c.v * rows + .41
    i = np.floor(x).astype(int) % cols
    j = np.floor(y).astype(int) % rows
    lx, ly = x % 1, y % 1
    cover = lx < .56
    arch = np.where(cover, _dome((lx - .28) / .31), -.55 * _dome((lx - .78) / .25) + .35)
    lip = ly
    h = .12 + .36 * np.maximum(arch, 0) + .3 * lip + np.where(cover, .05, 0)
    rnd = c.rng(1).random((2, rows, cols)).astype(F)[cover.astype(int), j, i]
    chip = smooth(.28, .36, c.fbm(14, oct=5, k=2)) * smooth(.75, .98, ly)
    h = h - .16 * chip + .03 * c.fbm(40, oct=3, k=3)
    base = ramp(_cl(.15 + .65 * rnd + .6 * c.fbm(10, oct=5, k=4)), [(0, "6e2a1a"), (.5, "a84a2a"), (1, "cf7a48")])
    base = base * (.5 + .5 * smooth(.0, .3, ly))[..., None]
    base = base * np.where(cover, 1.0, .72)[..., None]
    base = mix(base, rgb("d89a6a"), chip * .8)
    li, _, lid, _, _ = c.worley(20, k=5, u=c.u + .02 * c.fbm(30, k=6), v=c.v + .02 * c.fbm(30, k=7))
    lichen = smooth(.34, .18, li + .15 * c.fbm(50, k=8)) * (lid > .72)
    base = mix(base, rgb("8a9470"), lichen)
    return dict(height=h + .03 * lichen, base=_cl(base), rough=_cl(.75 + .18 * lichen), ids=cover * 1.0)


def stone_peeling_plaster(c):
    """Limewashed plaster broken away to show rubble core; hairline cracks."""
    shape = c.fbm(3, oct=6, gain=.6, k=1)
    plaster = smooth(-.015, .015, shape + .08)
    f1, f2, cid, _, _ = c.worley(9, 12, k=2, u=c.u + .02 * c.fbm(12, k=3), v=c.v + .02 * c.fbm(12, k=4))
    rub = smooth(.04, .2, f2 - f1)
    inner = .1 + rub * (.22 + .12 * cid + .05 * c.fbm(30, k=5))
    crack = smooth(.014, .0, np.abs(c.fbm(5, oct=6, k=6))) * smooth(-.1, .25, c.noise(4, k=7)) * plaster
    skin = .68 + .06 * c.fbm(5, oct=5, k=8) + .015 * c.fbm(90, oct=2, k=9) - .1 * crack
    h = mix(inner, skin, plaster)
    core = mix(_col(c, "7a6a54"), ramp(cid, [(0, "6a5848"), (.5, "8a6e52"), (1, "9a8a74")]), rub)
    white = ramp(_n01(c, 4, 10, oct=6), [(0, "bfb6a2"), (1, "e4ddca")])
    drip = smooth(.0, .45, c.fbm(18, 2, oct=5, k=11))
    white = mix(white, rgb("8f8468"), drip * .45)
    base = mix(core, white, plaster)
    base = mix(base, rgb("5a5244"), crack * .85)
    rim = plaster * (1 - smooth(.0, .05, shape + .06))
    base = mix(base, rgb("efe8d6"), rim * .5)
    return dict(height=h, base=base, rough=np.full_like(c.u, .9), ids=plaster)


# ---------------- ground
def ground_lily_pond(c):
    rip = c.fbm(7, oct=4, k=1)
    water_h = .2 + .025 * rip
    base = ramp(_n01(c, 3, 2), [(0, "0a1a16"), (1, "1c362a")])
    h = water_h.astype(F)
    pads = np.zeros_like(c.u)
    r = c.rng(3)
    for x, y, rad in zip(r.random(26), r.random(26), r.uniform(.05, .11, 26)):
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        d = np.sqrt(dx * dx + dy * dy) / rad
        a = np.arctan2(dy, dx)
        notch = np.abs(_wrap((a - r.random() * 6.28) / (2 * np.pi))) < .035
        m = (d < 1) & ~(notch & (d > .12))
        vein = np.exp(-(_wrap(a * 11 / (2 * np.pi)) / .07) ** 2) * (d > .1)
        col = rgb(["3f6a2a", "58822e", "6d7a2c", "335a30"][r.integers(4)]) * (.8 + .3 * d + .18 * vein)[..., None]
        col = np.where((d > .88)[..., None], col * 1.15, col)
        base = np.where(m[..., None], col, base)
        h = np.where(m, .34 + .04 * vein + .05 * d * d + .05 * r.random(), h)
        pads = np.where(m, 1.0, pads)
    for x, y in r.random((5, 2)):
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        rr, a = np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx)
        for rad, ph, col in ((.055, 0, "e8d4dc"), (.035, .4, "f6ecf0"), (.014, 0, "d9a522")):
            m = rr < rad * (.45 + .55 * np.abs(np.cos((a + ph) * 4)) ** .5 if rad > .02 else 1)
            base = np.where(m[..., None], rgb(col), base)
            h = np.where(m, h + .1, h)
            pads = np.where(m, 1.0, pads)
    speck = (c.noise(260, k=4) > .72) * (1 - pads) * smooth(.0, .35, c.fbm(5, k=5))
    base = mix(base, rgb("7a9a3a"), speck * .8)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.04 + .5 * pads + .4 * speck), ids=pads.astype(F))


def ground_wheat_stubble(c):
    """Cut field: rows of hollow stalk ends, loose straw, dry soil."""
    r = c.rng(1)
    soil = c.fbm(14, oct=6, gain=.65, k=2)
    segs = []
    for x, y in r.random((650, 2)):
        a, L = r.normal(0, .9), r.uniform(.03, .11)
        segs.append((x, y, x + np.cos(a) * L, y + np.sin(a) * L, .0032, .0024, r.uniform(.25, .55), r.uniform(.3, 1)))
    rows = 9
    for j in range(rows):
        for i in range(34):
            x, y = (i + r.uniform(-.3, .3)) / 34, (j + .5) / rows + r.normal(0, .009)
            for _ in range(4):
                ox, oy = r.normal(0, .007, 2)
                lx, ly = r.normal(0, .008), -r.uniform(.008, .028)
                segs.append((x + ox, y + oy, x + ox + lx, y + oy + ly, .0042, .0036, r.uniform(.65, 1), r.random()))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    h = np.maximum(.15 + .12 * soil, s)
    ground = ramp(_cl(.5 + soil), [(0, "3a2a1a"), (1, "7a6040")])
    straw = ramp(tag, [(0, "8a6a30"), (.5, "c4a458"), (1, "e2cc8a")]) * (.5 + .6 * s)[..., None]
    base = mix(ground, straw, smooth(.02, .2, s))
    return dict(height=_cl(h), base=_cl(base), rough=.85 - .2 * smooth(.6, 1, s), ids=smooth(.02, .2, s))


def ground_lake_ice(c):
    """Clear lake ice: deep white fracture planes, trapped bubble columns, snow drifts."""
    wu = c.u + .025 * c.fbm(5, oct=5, k=1)
    wv = c.v + .025 * c.fbm(5, oct=5, k=2)
    f1, f2, cid, _, _ = c.worley(3, k=3, u=wu, v=wv)
    g1, g2, _, _, _ = c.worley(8, k=4, u=wu, v=wv)
    crack = smooth(.018, .0, f2 - f1)
    fine = smooth(.025, .0, g2 - g1) * smooth(.0, .35, c.noise(5, k=5))
    glow = c.blur(smooth(.02, .0, f2 - f1), .012) * 2.2
    b, _, bid, _, _ = c.worley(36, k=6)
    bub = (smooth(.2, .14, b) * (bid > .62) * smooth(-.15, .25, c.fbm(4, k=7)))
    snow = smooth(.08, .3, c.fbm(3, oct=7, gain=.62, k=8))
    base = ramp(_n01(c, 3, 9), [(0, "0d2632"), (1, "2c5668")])
    base = mix(base, rgb("7fa9b8"), _cl(glow) * .6)
    base = mix(base, rgb("d4e8ee"), _cl(crack + fine * .7))
    base = mix(base, rgb("b9d6de"), bub)
    base = mix(base, rgb("dfe6ec"), snow)
    h = .5 - .04 * crack - .015 * fine + .1 * snow + .02 * c.fbm(60, oct=2, k=10) * snow
    return dict(height=h, base=base, rough=_cl(.05 + .2 * _cl(crack + fine) + .65 * snow), sss=_cl(.5 * (1 - snow)), ids=snow)


# ---------------- magic
def magic_hex_ward(c):
    """Barrier lattice: glowing hex frame, pulses, mostly see-through cells."""
    f1, f2, cid, dx, dy = c.worley(8, 10, k=1, jitter=0.0, offset_rows=.5)
    d = np.maximum(np.abs(dy) * .5 + np.abs(dx) * .866, np.abs(dx))
    frame = smooth(.43, .47, d)
    inner = smooth(.025, .008, np.abs(d - .34))
    rip = .5 + .5 * np.sin(2 * np.pi * (np.sqrt(_wrap(c.u - .5) ** 2 + _wrap(c.v - .5) ** 2) * 7 + .4 * c.fbm(4, k=2)))
    live = (cid > .72).astype(F)
    em = _cl(frame * (.45 + .7 * rip) + inner * live + .25 * live * _cl(1 - d / .4))
    base = ramp(em, [(0, "101a3a"), (.5, "2c62b8"), (1, "d8ecff")])
    op = _cl(.16 + frame + inner * live + .5 * em)
    return dict(height=.45 + .25 * frame + .08 * inner * live, base=base, rough=np.full_like(c.u, .12),
                emissive=rgb("4aa8ff") * em[..., None], opacity=np.maximum(op, (op > .1) * .0), ids=_cl(frame + live * .4))


def magic_star_iron(c):
    """Meteoric iron etched: interlocking crystal lamellae at three angles, glowing inclusions."""
    wu = c.u + .006 * c.noise(9, k=1)
    wv = c.v + .006 * c.noise(9, k=2)
    lam = np.zeros_like(c.u)
    top = np.zeros_like(c.u)
    r = c.rng(3)
    segs = []
    base_angles = (.2, 1.3, 2.45)
    for _ in range(900):
        x, y = r.random(2)
        a = base_angles[r.integers(3)] + r.normal(0, .025)
        L = r.uniform(.03, .2)
        w = r.uniform(.002, .0065)
        tone = r.random()
        segs.append((x, y, x + np.cos(a) * L, y + np.sin(a) * L, w, w * .25, r.uniform(.3, 1), tone))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    p, _, pid, _, _ = c.worley(9, k=4, u=wu, v=wv)
    inc = smooth(.2, .1, p + .1 * c.fbm(30, k=5)) * (pid > .55)
    m = smooth(.05, .4, s)
    base = mix(_col(c, "7e7e88"), ramp(tag, [(0, "9e9da4"), (1, "d4d2cc")]), m)
    base = mix(base, rgb("2a1c3a"), inc)
    h = .45 + .12 * s - .15 * inc + .01 * c.fbm(120, oct=2, k=6)
    emissive = rgb("7a5cff") * (inc * (.6 + .6 * c.noise(6, k=7)))[..., None]
    return dict(height=h, base=base, rough=_cl(.42 - .24 * m + .2 * inc), metal=(1 - .7 * inc).astype(F), emissive=_cl(emissive), ids=m)
