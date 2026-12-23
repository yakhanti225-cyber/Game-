"""Batch 10: completes Character Skin (30) and Hair and Fur (20)."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _skin_base
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b6 import _disc
from mat_b7 import _cell, _grain
from mat_b8 import _polar


def _warp(c, f, a, k):
    return c.u + a * c.fbm(f, k=k), c.v + a * c.fbm(f, k=k + 1)


def _net(c, n, k, wu, wv, w):
    f1, f2, cid, _, _ = c.worley(n, k=k, u=wu, v=wv)
    return smooth(w, 0, f2 - f1), cid


# ---------------- skin
def skin_drowned(c):
    """Waterlogged skin: soaked pruney folds, slipping epidermis, green veins."""
    h, base, rough = _skin_base(c, 44, .05, "9aa494", "7c8a86", .05)
    wu, wv = _warp(c, 5, .06, 30)
    f = c.fbm(9, 5, oct=3, k=32, u=wu, v=wv)
    prune = np.abs(np.sin(f * 13 + 2 * np.pi * 3 * c.v)) ** .6
    vein, _ = _net(c, 5, 34, *_warp(c, 9, .04, 35), .07)
    vein2, _ = _net(c, 12, 37, *_warp(c, 16, .02, 38), .07)
    vein = _cl(c.blur(vein, .003) + .5 * c.blur(vein2, .002) * smooth(0, .3, c.noise(4, k=40)))
    slip = smooth(.2, .22, c.fbm(4, oct=6, k=41))
    lip = np.exp(-((c.fbm(4, oct=6, k=41) - .2) / .012) ** 2)
    base = mix(base, rgb("3e5a4a"), vein * .6)
    base = mix(base, rgb("b8a89a"), (1 - prune) * .25)
    base = mix(base, rgb("8c5a54"), slip * .65)
    base = mix(base, rgb("d4d4c0"), lip * .7)
    return dict(height=_cl(h * .5 + .35 * prune - .12 * slip + .12 * lip + .03 * vein), base=_cl(base), rough=_cl(.24 + .2 * (1 - prune) - .08 * slip), sss=_cl(.6 - .3 * vein), ids=slip)


def skin_vampire_marbled(c):
    """Bloodless skin with livedo: closed violet net under a waxy surface."""
    h, base, rough = _skin_base(c, 74, .06, "cfc4c0", "b8a0a8", .03)
    wu, wv = _warp(c, 7, .05, 30)
    f1, f2, cid, _, _ = c.worley(7, k=32, u=wu, v=wv)
    net = c.blur(smooth(.2, .0, f2 - f1), .006)
    fine, _ = _net(c, 22, 33, *_warp(c, 20, .015, 34), .1)
    capil = c.blur(fine, .001) * smooth(.0, .35, c.fbm(4, k=36))
    base = mix(base, rgb("7a5878"), net * .6)
    base = mix(base, rgb("94485a"), capil * .5)
    base = mix(base, rgb("e6dcd4"), smooth(.4, .8, f2 - f1) * .4)
    return dict(height=_cl(h - .04 * net), base=_cl(base), rough=_cl(rough - .16), sss=_cl(.85 - .3 * net), ids=net)


def skin_troll_stone(c):
    """Troll hide calcified into plates, soft creased skin between, lichen on top."""
    wu, wv = _warp(c, 6, .05, 1)
    f1, f2, cid, _, _ = c.worley(7, k=3, u=wu, v=wv)
    e = f2 - f1
    plate = smooth(.12, .26, e)
    rock = c.fbm(12, oct=6, gain=.6, k=4)
    chip = smooth(.1, .0, c.worley(30, k=5)[1] - c.worley(30, k=5)[0]) * smooth(0, .3, rock)
    crease = np.abs(np.sin(e * 60 + 5 * c.fbm(20, k=6)))
    lf = c.worley(13, k=7, u=wu, v=wv)
    lich = smooth(.0, -.08, lf[0] - .3 * lf[2] + .15 * c.fbm(30, k=8)) * plate * (lf[2] > .5)
    ring = lich * (.6 + .4 * np.sin(lf[0] * 70))
    h = mix(.2 + .07 * crease, .5 + .16 * cid + .2 * rock - .08 * chip, plate) + .05 * ring
    base = mix(rgb("6c5a50") * (.8 + .3 * crease)[..., None], _tone(c, "6e7068", "9a988a", 9) * (.85 + .25 * rock + .15 * cid)[..., None], plate)
    base = mix(base, np.where((lf[2] > .75)[..., None], rgb("a8a45c"), rgb("9cb0a0")), ring * .85)
    base = base * (1 - .3 * chip)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.5, .85, plate)), sss=(1 - plate) * .3, ids=plate)


def skin_tattoo_knot(c):
    """Hand-poked interlace band and dot rows, ink spread under the skin."""
    h, base, rough = _skin_base(c, 58, .1, "c08a6c", "a8604e", .05)
    ink = np.zeros_like(c.u)
    y = _wrap(c.v * 2 + .1)
    gap = np.zeros_like(c.u)
    for s in range(3):                                      # three-strand plait
        ph = 2 * np.pi * (c.u * 4 + s / 3)
        yy = .2 * np.sin(ph)
        z = np.cos(ph * 2 + .6)
        d = np.abs(y - yy) / np.sqrt(1 + (.2 * 4 * 6.28 * np.cos(ph) / 6) ** 2)
        band = smooth(.055, .05, d)
        edge = smooth(.012, .006, np.abs(d - .05))
        top = band * (z > gap - 2)
        ink = np.where(d < .07, 0, ink) * 1.0 + edge + smooth(.008, .004, d) * .8
    for yo in (.32, .36):
        ink = np.maximum(ink, smooth(.007, .003, np.abs(np.abs(y) - yo)))
    dx = _wrap(c.u * 36)
    dots = smooth(.3, .2, np.sqrt(dx ** 2 + ((np.abs(y) - .42) * 18) ** 2))
    tri = (np.abs(y) > .36) * (np.abs(y) < .36 + .045 * (1 - 2 * np.abs(_wrap(c.u * 18))))
    ink = _cl(np.maximum(np.maximum(ink, dots), tri))
    spread = c.blur(ink, .0018)
    poke = .75 + .25 * smooth(.35, .1, c.worley(150, k=30)[0])
    fade = _cl(.75 + .5 * c.fbm(6, oct=5, k=31))
    t = _cl(spread * poke * fade * 1.05)
    base = mix(base, rgb("2c3c44"), t * .85)
    return dict(height=_cl(h + .025 * spread), base=_cl(base), rough=_cl(rough), sss=_cl(.6 - .35 * t), ids=ink)


def skin_striae(c):
    """Stretch marks over muscle: shiny sunken bands with crosswise crinkle."""
    h, base, rough = _skin_base(c, 60, .1, "b98062", "a65a4a", .05)
    r = c.rng(30)
    segs = []
    for _ in range(95):
        x, y = r.random(2)
        a = .35 + r.normal(0, .09)
        w = r.uniform(.003, .008)
        n = r.integers(4, 9)
        for q in range(n):
            t0, t1 = np.sin(np.pi * q / n), np.sin(np.pi * (q + 1) / n)
            nx, ny = x + np.cos(a) * .028, y + np.sin(a) * .028
            segs.append((x, y, nx, ny, w * t0 + .0004, w * t1 + .0004, r.uniform(.8, 1)))
            x, y = nx, ny
            a += r.normal(0, .09)
    s = c.blur(smooth(.15, .7, c.strokes(segs)), .0012)
    crin = np.sin((c.u * 1 + c.v * 0) * 2 * np.pi * 190 + 6 * c.fbm(24, k=31)) * s
    new = smooth(-.1, .25, c.fbm(3, k=32))
    base = mix(base, mix(rgb("d8b098"), rgb("a45a5c"), new), s * .7)
    return dict(height=_cl(h - .13 * s + .025 * crin), base=_cl(base), rough=_cl(rough - .15 * s), sss=_cl(.65 + .1 * s), ids=s)


def skin_toad(c):
    """Toad-folk back: glossy glands with pores, granular ground, dark blotches."""
    wu, wv = _warp(c, 10, .02, 1)
    out, tint = np.zeros_like(c.u), np.zeros_like(c.u)
    pore = np.zeros_like(c.u)
    for n, thr, k, a in ((8, .45, 3, 1.), (19, .4, 4, .5), (42, .2, 5, .24)):
        f1, _, cid, _, _ = c.worley(n, k=k, u=wu, v=wv)
        R = .22 + .24 * cid
        b = _dome(f1 / R) * (cid > thr) * a
        pore = np.where(b > out, smooth(.2, .1, f1 / R) * (a > .4), pore)
        out = np.maximum(out, b)
    gran = _dome(c.worley(110, k=6)[0] / .5)
    blot = smooth(.02, .09, c.fbm(4, oct=5, k=7))
    base = _tone(c, "6a6a3a", "9c8e58", 7)
    base = mix(base, rgb("38341e"), blot * .75)
    base = mix(base, rgb("d8c890"), np.exp(-((c.fbm(4, oct=5, k=7) - .03) / .02) ** 2) * .6)
    base = mix(base, rgb("a85a38"), smooth(.35, .9, out) * .6)
    base = base * (.75 + .3 * gran)[..., None]
    base = mix(base, rgb("241a10"), pore * .8)
    return dict(height=_cl(.2 + .6 * out + .07 * gran - .12 * pore), base=_cl(base), rough=_cl(.38 - .12 * out + .1 * (1 - gran)), sss=_cl(.3 + .3 * out), ids=blot)


def skin_merfolk(c):
    """Deep-embedded cycloid scales with growth rings and a pored lateral line."""
    nx, ny = 22, 30
    y0 = c.v * ny + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    rnd = r.random((ny, nx)).astype(F)
    h, tag, ring = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    rim = np.zeros_like(c.u)
    for dj in (1, 0, -1):
        j = bj + dj
        X = c.u * nx + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % nx
        dx, dy = X % 1 - .5, y0 - j
        d = np.sqrt((dx / .58) ** 2 + ((dy - .35) / 1.05) ** 2)
        m = (d < 1) & (dy > -.7)
        h = np.where(m, .3 + .3 * _cl((dy + .5) / 2) + .12 * _dome(d), h)
        ring = np.where(m, .5 + .5 * np.sin(d * 34), ring)
        rim = np.where(m, smooth(.82, 1, d), rim)
        tag = np.where(m, rnd[j % ny, i], tag)
    yl = _wrap(c.v - .5 + .02 * np.sin(2 * np.pi * c.u))
    line = smooth(.02, .008, np.abs(yl))
    por = smooth(.3, .2, np.sqrt(_wrap(c.u * 22) ** 2 + (yl * 40) ** 2))
    skin = c.fbm(30, k=3)
    back = .5 + .2 * np.cos(2 * np.pi * c.v) + .9 * c.fbm(4, 6, oct=4, k=6)
    base = ramp(_cl(back * .8 + .2 * tag + .15 * c.fbm(5, k=4)), [(0, "c8d4c8"), (.45, "7ca8a4"), (1, "2c5664")])
    irid = ramp(_cl(.5 + .5 * np.sin(6 * tag + 9 * c.fbm(3, k=5))), [(0, "9c7cb4"), (.5, "68b4b0"), (1, "d8c088")])
    base = mix(base, irid, .28 * (1 - rim))
    base = base * (.82 + .14 * ring + .1 * skin)[..., None] * (1 - .35 * rim)[..., None]
    base = mix(base, rgb("d0c494"), line * .5)
    base = mix(base, rgb("1c3038"), por)
    return dict(height=_cl(h + .02 * ring + .06 * line - .12 * por), base=_cl(base), rough=_cl(.2 + .2 * rim + .05 * ring), sss=np.full_like(c.u, .35), ids=tag)


def skin_dryad(c):
    """Skin turning to bark: lens-shaped plates breaking through, moss in clefts."""
    h0, skin, rough = _skin_base(c, 56, .08, "a08c6c", "7c8a58", .06)
    wu = c.u + .035 * c.fbm(5, k=30)
    f1, f2, cid, dx, dy = c.worley(12, 4, k=31, u=wu, v=c.v + .03 * c.fbm(5, k=32))
    e = f2 - f1
    turn = smooth(-.16, .1, c.fbm(3, oct=5, k=33))
    edge = .55 - .5 * turn
    bark = smooth(edge, edge + .05, e)
    fib = c.fbm(80, 7, oct=4, k=34, u=wu)
    crack = smooth(.08, .0, np.abs(c.fbm(26, 5, oct=3, k=35, u=wu))) * bark
    h = mix(h0 * .5, .45 + .3 * _cl(e) + .16 * fib, bark) - .12 * crack
    b = _tone(c, "5c4630", "8a7050", 8) * (.95 + .5 * fib)[..., None] * (1 - .5 * crack)[..., None]
    base = mix(skin, b, bark)
    halo = np.exp(-np.maximum(edge - e, 0) / .05) * (1 - bark)
    base = mix(base, rgb("6a5038"), halo * .55)
    vein, _ = _net(c, 9, 36, *_warp(c, 12, .03, 37), .05)
    base = mix(base, rgb("5a8a3c"), c.blur(vein, .002) * (1 - bark) * .55)
    moss = smooth(.1, .3, c.fbm(8, oct=6, k=39)) * smooth(.4, .1, e) * turn
    base = mix(base, rgb("6c8438") * (.7 + .5 * c.noise(180, k=40))[..., None], moss * .8)
    return dict(height=_cl(h + .1 * moss), base=_cl(base), rough=_cl(mix(rough, .86, _cl(bark + moss))), sss=(1 - bark) * .5, ids=bark)


def skin_sunburn_peel(c):
    """Freckled, sun-scorched shoulder with papery flakes lifting at the rims."""
    h, base, rough = _skin_base(c, 54, .1, "c87c62", "b84a3c", .05)
    wu, wv = _warp(c, 9, .035, 30)
    n = c.fbm(6, oct=6, gain=.58, k=32, u=wu, v=wv)
    raw = smooth(.13, .145, n)
    lift = np.exp(-_cl((.14 - n) / .11) * 2) * (1 - raw)
    flap = smooth(.4, .8, lift) * smooth(-.35, .1, c.noise(11, k=36))
    fk = c.worley(40, k=33, u=wu, v=wv)
    freck = smooth(.0, -.12, fk[0] - .16 - .24 * fk[2]) * (fk[2] > .5) * smooth(-.3, .2, c.fbm(3, k=34))
    crinkle = c.fbm(70, oct=3, k=35)
    base = mix(base, rgb("7a4028"), freck * .6)
    base = mix(base, rgb("d87868"), raw * .7)
    base = mix(base, rgb("ecd8c4"), flap * (.7 + .3 * crinkle))
    return dict(height=_cl(h * .7 + .2 * lift * (.8 + .4 * crinkle) - .1 * raw), base=_cl(base), rough=_cl(rough + .25 * flap - .12 * raw), sss=_cl(.6 + .2 * raw - .3 * flap), ids=raw)


def skin_stubble(c):
    """Jaw skin: follicles, short angled bristles, shadow of hair under the skin, a nick."""
    h, base, rough = _skin_base(c, 50, .12, "c49074", "b0604e", .05)
    r = c.rng(30)
    f = c.fbm(3, k=31)
    segs, bumps = [], np.zeros_like(c.u)
    pts = r.random((5200, 2))
    n = c.res
    for x, y in pts:
        d = f[int(y * n) % n, int(x * n) % n]
        if r.random() > .72 + 1.2 * d:
            continue
        a = 1.45 + .8 * d + r.normal(0, .28)
        L = r.uniform(.004, .011)
        segs.append((x, y, x + np.cos(a) * L, y + np.sin(a) * L, .0011, .0006, r.uniform(.6, 1), r.random()))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    shade = _cl(c.blur(s, .012) * 3)
    base = mix(base, rgb("6c6468"), shade * .4)
    col = ramp(tag, [(0, "2c1e18"), (.8, "54382a"), (1, "a89c94")])
    hs = smooth(.15, .5, s)
    base = mix(base, col, hs * .95)
    red = smooth(.3, .05, c.worley(17, k=33)[0]) * (c.worley(17, k=33)[2] > .7)
    base = mix(base, rgb("c05a4c"), red * .5)
    cut = c.strokes([(.32, .6, .37, .64, .002, .0025, 1), (.37, .64, .41, .66, .0025, .0008, 1)])
    base = mix(base, rgb("6c1c18"), smooth(.1, .5, cut))
    return dict(height=_cl(h * .75 + .2 * hs + .06 * red), base=_cl(base), rough=_cl(rough + .05 * hs - .25 * cut), sss=_cl(.65 - .4 * hs), ids=hs)


def skin_frostbite(c):
    """Frostbitten: blackened dry areas, purple halo, taut fluid blisters."""
    h, base, rough = _skin_base(c, 48, .08, "c49c90", "a06878", .06)
    n = c.fbm(3, oct=6, k=30)
    dead = smooth(.14, .2, n)
    halo = smooth(-.08, .14, n)
    wr = np.abs(np.sin(c.fbm(16, 8, oct=3, k=31) * 14)) * dead
    ck = smooth(.05, 0, c.worley(16, k=32, u=c.u + .02 * c.fbm(14, k=33))[1] - c.worley(16, k=32, u=c.u + .02 * c.fbm(14, k=33))[0]) * dead
    f = c.worley(11, k=34)
    bl = _dome(f[0] / (.2 + .26 * f[2])) * (f[2] > .45) * smooth(-.08, .02, n) * smooth(.16, .1, n)
    fro = smooth(.25, .5, c.noise(220, k=35) + .4 * c.fbm(10, k=36)) * dead
    base = mix(base, rgb("7c4868"), halo * .75)
    base = mix(base, rgb("34282c") * (.9 + .4 * wr)[..., None], dead * .95)
    base = mix(base, rgb("7c2c28"), ck * .7)
    base = mix(base, rgb("d8a878"), smooth(.05, .4, bl) * .75)
    base = mix(base, rgb("c8d4dc"), fro * .7)
    return dict(height=_cl(h * .7 + .3 * bl + .1 * wr - .15 * ck - .06 * dead), base=_cl(base), rough=_cl(mix(rough, .8, dead) - .35 * smooth(.05, .4, bl)), sss=_cl(.6 - .55 * dead + .3 * bl), ids=dead)


def skin_infernal(c):
    """Demon hide: overlapping charred folds, heat glowing out of deep fissures."""
    wu, wv = _warp(c, 4, .07, 1)
    f1, f2, cid, _, _ = c.worley(6, 9, k=3, u=wu, v=wv)
    g1, g2, gid, _, _ = c.worley(26, k=4, u=wu, v=wv)
    e = f2 - f1
    fis = smooth(.13, .02, e + .06 * c.fbm(24, k=5))
    small = smooth(.1, 0, g2 - g1) * smooth(.5, .1, e)
    peb = _dome(g1 / .75)
    heat = _cl(.55 + 1.1 * c.fbm(3, oct=3, k=6))
    fold = _cl(e) ** .5
    base = _tone(c, "4c2420", "7a3a30", 7) * (.65 + .5 * peb)[..., None]
    base = mix(base, rgb("2c1c1c"), smooth(.45, .1, e) * .7)
    base = mix(base, rgb("a8685c"), smooth(.6, 1, peb) * smooth(.4, .8, e) * .35)
    glow = _cl(fis * heat + .45 * small * heat)
    col = ramp(glow, [(0, "801404"), (.5, "f05010"), (1, "ffd070")])
    base = mix(base, col, smooth(.1, .6, glow))
    em = col * (smooth(.08, .9, glow) + .06 * smooth(.35, .1, e) * heat)[..., None]
    return dict(height=_cl(.1 + .5 * fold + .16 * peb - .15 * fis), base=_cl(base), rough=_cl(.6 - .14 * peb + .15 * fis), emissive=_cl(em), sss=np.full_like(c.u, .2), ids=fis)


def skin_whip_scars(c):
    """Old lash scars crossing a back: raised ropes with pale cores and pitted edges."""
    h, base, rough = _skin_base(c, 56, .1, "a87258", "954c40", .05)
    r = c.rng(30)
    s, fresh = np.zeros_like(c.u), np.zeros_like(c.u)
    for k in range(17):
        x, y = r.random(2)
        a = r.choice([.45, -.5], p=[.7, .3]) + r.normal(0, .12)
        w0 = r.uniform(.004, .009)
        n = r.integers(12, 24)
        seg = []
        for q in range(n):
            w = w0 * (np.sin(np.pi * (q + .5) / n) ** .4) * r.uniform(.7, 1.25)
            nx, ny = x + np.cos(a) * .03, y + np.sin(a) * .03
            seg.append((x, y, nx, ny, w, w, 1))
            x, y = nx, ny
            a += r.normal(0, .035)
        t = c.strokes(seg)
        s = np.maximum(s, t)
        fresh = np.maximum(fresh, t * (k % 4 == 0))
    sm = c.blur(s, .0018)
    halo = c.blur(s, .01)
    lump = c.fbm(45, 45, oct=3, k=31)
    base = mix(base, rgb("8a4a40"), _cl(halo * 1.6) * .5)
    base = mix(base, rgb("dcb49c"), smooth(.3, .85, sm) * .8)
    base = mix(base, rgb("a0403c"), smooth(.3, .8, fresh) * .55)
    return dict(height=_cl(h * .65 + .3 * sm * (1 + .35 * lump) - .07 * _cl(halo - sm)), base=_cl(base), rough=_cl(rough - .14 * smooth(.3, .8, sm)), sss=_cl(.55 + .1 * sm), ids=sm)


def skin_flesh_golem(c):
    """Patches of different skins sewn together with waxed twine."""
    wu, wv = _warp(c, 4, .05, 30)
    f1, f2, cid, dx, dy = c.worley(3, k=32, jitter=.6, u=wu, v=wv)
    h, base, rough = _skin_base(c, 50, .1, "b09078", "8c5a50", .06)
    tint = ramp(cid, [(0, "c8a48c"), (.3, "8c9478"), (.55, "7a5444"), (.8, "a8a0a4"), (1, "b88a6c")])
    base = base / rgb("b09078") * tint
    e = f2 - f1
    gx, gy = (np.roll(e, -2, 1) - np.roll(e, 2, 1)) * c.res / 4, (np.roll(e, -2, 0) - np.roll(e, 2, 0)) * c.res / 4
    e = np.minimum(e / (np.sqrt(gx * gx + gy * gy) + .6) * 5.2, 1)     # true distance to the seam
    seam = smooth(.05, .0, e)
    puck = np.exp(-(e / .13)) * (.5 + .5 * np.cos(np.arctan2(dy, dx) * 26))
    red = np.exp(-(e / .1))
    st = smooth(.13, .12, e) * smooth(.2, .33, .5 * np.cos(np.arctan2(dy, dx) * 26) + 0)
    r = c.rng(33)
    base = mix(base, rgb("7c302c"), red * .6)
    base = mix(base, rgb("34181a"), seam * .85)
    tw = .5 + .5 * np.sin((c.u + c.v) * 2 * np.pi * 120)
    base = mix(base, rgb("3a3028") * (.8 + .6 * tw)[..., None], st)
    hole = np.exp(-((e - .13) / .02) ** 2) * smooth(.2, .4, .5 * np.cos(np.arctan2(dy, dx) * 26))
    base = mix(base, rgb("50201c"), hole * .6)
    return dict(height=_cl(h * .6 + .1 * puck - .2 * seam + .2 * st + .06 * cid), base=_cl(base), rough=_cl(rough + .2 * st - .1 * seam), sss=_cl(.5 - .4 * st), ids=cid)


def skin_mummy(c):
    """Desiccated skin shrunk over sinew: long taut cords, splits, resin stains."""
    wu = c.u + .05 * c.fbm(3, k=1)
    sin_ = c.fbm(9, 1, oct=3, k=2, u=wu)
    cord = (1 - np.abs(sin_)) ** 4
    wr = 1 - np.abs(c.fbm(8, 40, oct=4, k=3, u=wu, v=c.v + .02 * c.fbm(8, k=4)))
    wr = wr ** 3 * (1 - cord * .6)
    split = smooth(.17, .2, c.fbm(12, 4, oct=5, k=5, u=wu))
    lip = np.exp(-((c.fbm(12, 4, oct=5, k=5, u=wu) - .175) / .015) ** 2)
    fib = c.fbm(160, 6, oct=3, k=6, u=wu)
    pore = _grain(c, 90, 7)
    h = .25 + .35 * cord + .18 * wr + .04 * pore - .22 * split + .08 * lip
    base = _tone(c, "5c4028", "8c6844", 6) * (.75 + .3 * cord + .2 * wr)[..., None]
    base = mix(base, rgb("241810"), smooth(.05, .4, c.fbm(4, oct=6, k=8)) * .5)
    base = mix(base, rgb("7a4c34") * (.7 + .7 * fib)[..., None], split)
    base = mix(base, rgb("b89c74"), lip * .5)
    dust = smooth(.35, .8, 1 - cord) * smooth(-.1, .3, c.fbm(9, oct=5, k=9))
    base = mix(base, rgb("b0a080"), dust * .3)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.6 - .15 * cord + .25 * dust), sss=np.full_like(c.u, .1), ids=split)


def skin_mana_blight(c):
    """Crystal infection: shards erupting from swollen skin, glowing vessels."""
    h, base, rough = _skin_base(c, 54, .08, "b89484", "8a5c80", .05)
    r = c.rng(30)
    H, face, sw = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    for k in range(9):
        cx, cy = r.random(2)
        for q in range(r.integers(3, 8)):
            x, y = cx + r.normal(0, .035), cy + r.normal(0, .035)
            a, L, w = r.random() * 6.28, r.uniform(.03, .075), r.uniform(.009, .02)
            dx, dy = _wrap(c.u - x), _wrap(c.v - y)
            p, s = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
            t = p / L
            half = w * np.minimum(1, (1 - t) * 3)
            m = (t > -.15) & (t < 1) & (np.abs(s) < half)
            fz = np.where(s > .25 * w, .55, np.where(s > -.4 * w, 1., .75))
            z = (.5 + .5 * _cl(t)) * (1 - .35 * np.abs(s) / w)
            up = m & (z > H)
            face = np.where(up, fz, face)
            H = np.where(up, z, H)
        sw = np.maximum(sw, np.exp(-_disc(c, cx, cy, .11) ** 2))
    cr = H > 0
    vein, _ = _net(c, 9, 31, *_warp(c, 10, .04, 32), .06)
    vein = c.blur(vein, .0015) * smooth(.05, .6, sw + .25 * c.fbm(5, k=34))
    base = mix(base, rgb("7a4884"), sw * .55)
    base = mix(base, rgb("70b8f0"), _cl(vein) * .7)
    cry = ramp(_cl(face * .7 + .3 * H), [(0, "2c3c8c"), (.6, "5c98dc"), (1, "d0f0ff")])
    base = np.where(cr[..., None], cry, base)
    em = rgb("4ca8ff") * (_cl(vein) * .55 + cr * .28 * face)[..., None]
    return dict(height=_cl(h * .35 + .2 * sw + np.where(cr, .5 * H, 0) + .03 * vein), base=_cl(base), rough=_cl(np.where(cr, .1, rough)), emissive=_cl(em), sss=_cl(.5 + .3 * cr), ids=cr * 1.0)


# ---------------- hair and fur
def _coat(c, count, L, w, ang, k, jit=.15, cols=None, steps=3):
    """Combed strands following an angle field; returns height, tag, tip position."""
    r = c.rng(k)
    n = c.res
    segs = []
    P = r.random((count, 2))
    P = P[np.argsort(P[:, 1])]
    for i, (x, y) in enumerate(P):
        t, l, a0 = r.random(), L * r.uniform(.6, 1.3) / steps, r.normal(0, jit)
        lift = r.uniform(.45, 1)
        for q in range(steps):
            a = ang[int(y * n) % n, int(x * n) % n] + a0
            nx, ny = x + np.cos(a) * l, y + np.sin(a) * l
            segs.append((x, y, nx, ny, w * (1 - .75 * q / steps), w * (1 - .75 * (q + 1) / steps), lift * (.6 + .4 * (q + 1) / steps), t))
            x, y = nx, ny
    tag = np.zeros_like(c.u)
    return c.strokes(segs, val=tag), tag


def hair_bear(c):
    """Bear coat: thick tapered clumps in layers, pale frosted tips."""
    ang = 1.57 + .9 * c.fbm(3, oct=2, k=1)
    under = c.fbm(150, 60, oct=3, k=2)
    cl, ct = _coat(c, 900, .13, .010, ang, 3, .25)
    s, t = _coat(c, 9000, .07, .0014, ang, 4, .22)
    h = .1 + .06 * under + .5 * cl + .3 * s
    base = ramp(_cl(.5 * ct + .5 * t), [(0, "2c1c12"), (.5, "54361e"), (1, "7c5430")]) * (.45 + .4 * cl + .4 * s)[..., None]
    base = mix(base, rgb("b89468"), smooth(.62, .95, s) * smooth(.35, .9, t) * .7)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.68 - .14 * s), ids=ct)


def hair_long_sleek(c):
    """Combed long hair: sheets of fine strands, a few crossing flyaways."""
    wu = c.u + .025 * np.sin(2 * np.pi * (c.v + .3 * c.noise(2, 1, k=1))) + .012 * c.noise(5, 2, k=2)
    lock = c.fbm(16, 1, oct=3, k=3, u=wu)
    f = c.fbm(150, 1, oct=3, gain=.8, k=4, u=wu)
    part = smooth(.07, .0, np.abs(c.fbm(13, 1, oct=2, k=5, u=wu)))
    r = c.rng(6)
    segs = []
    for _ in range(150):
        x, y, a = r.random(), r.random(), 1.57 + r.normal(0, .2)
        for q in range(9):
            nx, ny = x + np.cos(a) * .035, y + np.sin(a) * .035
            segs.append((x, y, nx, ny, .0008, .0008, .9))
            x, y = nx, ny
            a += r.normal(0, .06)
    fly = c.strokes(segs)
    h = .4 + .3 * lock + .16 * f - .22 * part + .2 * fly
    base = ramp(_cl(.5 + .75 * f + .5 * lock), [(0, "3a2014"), (.45, "7a4a2a"), (.8, "a87444"), (1, "d0a068")])
    base = mix(base, rgb("28160e"), part * .6)
    base = mix(base, rgb("b8844e"), smooth(.2, .6, fly) * .6)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.34 - .06 * f + .2 * part), ids=_cl(.5 + lock))


def hair_fishtail(c):
    """Fishtail plaits: thin strands folding from both sides to a centre line."""
    n, m = 5, 9
    x = c.u * n + .37
    col = np.floor(x)
    fx = x % 1 - .5
    ax = np.abs(fx)
    side = (fx > 0).astype(F)
    ph = c.v * m + 1.1 * ax + .5 * side
    fp = ph % 1 - .5
    row, col = np.floor(ph) % m, col % n
    body = _dome(ax / .44)
    seg = _dome(fp / .52)
    str_ = c.fbm(20, oct=1, k=1) * 0 + np.sin((fp * 1.0 + .35 * ax) * 58 + 7 * np.sin(row * 2.4 + col) + 2 * c.noise(40, k=2))
    fine = np.sin(fp * 170 + ax * 50 + 5 * c.noise(24, k=3))
    m_ = smooth(.46, .43, ax)
    bgf = c.fbm(180, 2, oct=3, k=4)
    centre = smooth(.05, .0, ax)
    h = mix(.12 + .1 * bgf, .3 + .32 * body + .22 * seg + .03 * str_ + .02 * fine - .1 * centre, m_)
    t = _cl(.5 + .22 * str_ + .16 * fine + .2 * c.fbm(12, k=5))
    base = ramp(t, [(0, "7a5a2c"), (.5, "c09a58"), (1, "ecd49c")]) * (.4 + .4 * seg + .28 * body)[..., None]
    base = mix(_col(c, "6a4c26") * (.6 + .5 * bgf)[..., None], base, m_)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.42 + .2 * (1 - seg)), ids=side)


def hair_wavy(c):
    """Loose waves: S-bent ribbons that cross and split into finer strands."""
    H, T = np.zeros_like(c.u), np.zeros_like(c.u)
    r = c.rng(1)
    segs = []
    for k in range(420):
        x, y, ph, amp = r.random(), r.random(), r.random() * 6.28, r.uniform(.022, .034)
        w, z, t = r.uniform(.004, .011), r.uniform(.35, 1), r.random()
        N, L = 28, r.uniform(.4, .8)
        base_ph = 2 * np.pi * 3
        px = None
        for q in range(N + 1):
            yy = y + L * q / N
            xx = x + amp * np.sin(base_ph * yy + ph * .18) + .01 * np.sin(q * .2 + ph)
            if px is not None:
                taper = np.sin(np.pi * (q - .5) / N) ** .5
                segs.append((px, py, xx, yy, w * taper + .0006, w * taper + .0006, z * (.85 + .15 * np.sin(base_ph * yy + ph)), t))
            px, py = xx, yy
    H = c.strokes(segs, val=T)
    wx = c.u - .028 * np.sin(2 * np.pi * 3 * c.v)
    f = c.fbm(170, 2, oct=3, gain=.8, k=2, u=wx + .004 * T)
    base = ramp(_cl(.35 * T + .3 + .6 * f + .25 * H), [(0, "3c140c"), (.45, "843018"), (.8, "b85428"), (1, "e08c50")]) * (.4 + .65 * H)[..., None]
    return dict(height=_cl(.1 + .7 * H + .12 * f), base=_cl(base), rough=_cl(.38 + .1 * (1 - H)), ids=T)


def hair_wet(c):
    """Rain-soaked hair plastered into pointed clumps on skin, water beads on strands."""
    h0, skin, sr = _skin_base(c, 60, .08, "b48870", "9a5c50", .04)
    ang = 1.57 + .5 * c.fbm(2, oct=2, k=30)
    r = c.rng(31)
    n = c.res
    segs = []
    for _ in range(300):
        x, y, w, t, z = r.random(), r.random(), r.uniform(.006, .017), r.random(), r.uniform(.5, 1)
        N = r.integers(9, 17)
        for q in range(N):
            a = ang[int(y * n) % n, int(x * n) % n] + .25 * np.sin(q * .5 + t * 9)
            nx, ny = x + np.cos(a) * .026, y + np.sin(a) * .026
            segs.append((x, y, nx, ny, w * (1 - q / N) + .0006, w * (1 - (q + 1) / N) + .0006, z, t))
            x, y = nx, ny
    T = np.zeros_like(c.u)
    cl = c.strokes(segs, val=T)
    m = smooth(.12, .3, cl)
    f = c.fbm(190, 5, oct=3, gain=.7, k=32, u=c.u + .02 * c.noise(4, k=33) + .02 * T)
    d = c.worley(24, k=34)
    bead = _dome(d[0] / (.1 + .16 * d[2])) * (d[2] > .55)
    base = mix(skin * .88, ramp(_cl(.5 + .8 * f), [(0, "1c1412"), (1, "4a342a")]) * (.7 + .5 * cl)[..., None], m)
    base = base * (1 + .25 * smooth(.5, 1, bead))[..., None]
    return dict(height=_cl(h0 * .2 + .5 * cl + .06 * f * m + .2 * bead), base=_cl(base), rough=_cl(mix(.22, .16 + .1 * _cl(f), m) - .1 * bead), sss=(1 - m) * .5, ids=m)


def hair_tiger(c):
    """Short dense striped pelt; stripes break up along the lie of the hair."""
    ang = 1.57 + .5 * c.fbm(3, oct=2, k=1)
    s, t = _coat(c, 15000, .035, .0013, ang, 2, .16, steps=2)
    jag = .02 * (t - .5)
    x, y = c.u + .035 * c.fbm(4, oct=3, k=3), c.v + jag * 1.6 + .045 * c.fbm(3, oct=3, k=4)
    q = _wrap(y * 7 + .35 * np.sin(2 * np.pi * x) + .5 * c.noise(3, k=5))
    wid = .17 * _cl(.62 + 1.5 * c.noise(5, 9, k=6))
    st = smooth(wid + .035, wid - .035, np.abs(q))
    belly = smooth(.15, .4, c.fbm(2, oct=3, k=7))
    coat = ramp(t, [(0, "a85c20"), (.5, "c87c34"), (1, "e0a058")])
    coat = mix(coat, rgb("e8dcc4"), belly * .7)
    base = mix(coat, ramp(t, [(0, "1c1614"), (1, "3a2c26")]), st) * (.5 + .6 * s)[..., None]
    return dict(height=_cl(.2 + .6 * s + .1 * c.fbm(8, k=8)), base=_cl(base), rough=_cl(.6 - .12 * s), ids=st)


def hair_peacock(c):
    """Overlapping eye feathers with barbs, bronze ring, blue heart."""
    nx, rows = 5, 8
    y0 = c.v * rows + .37
    bj = np.floor(y0).astype(int)
    r = c.rng(1)
    lean = r.normal(0, .1, (rows, nx)).astype(F)
    H = np.full_like(c.u, .08)
    base = _col(c, "1c3c2c")
    M, eye = np.zeros_like(c.u), np.zeros_like(c.u)
    for dj in (0, -1, -2):
        j = bj + dj
        X = c.u * nx + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % nx
        dx, dy = X % 1 - .5, (y0 - j) * nx / rows * 1.0 - .55
        a = lean[j % rows, i]
        px, py = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        rr, th = _polar(px, py + .35)
        barb = .5 + .5 * np.sin(th * 95 + 6 * np.sin(rr * 9 + i))
        d = np.sqrt((px / .47) ** 2 + ((py) / .68) ** 2) + .05 * (barb - .5)
        m = (d < 1) & (dy > -.55)
        e = np.sqrt((px / .23) ** 2 + ((py - .27) / .24) ** 2) + .03 * (barb - .5)
        notch = np.sqrt((px / .1) ** 2 + ((py - .36) / .11) ** 2)
        shaft = smooth(.018, .008, np.abs(px)) * (py < .15)
        col = ramp(_cl(d), [(0, "4c7c30"), (.6, "3c8050"), (1, "a08c38")])
        col = mix(col, rgb("c08c3c"), smooth(1.45, 1.35, e))
        col = mix(col, rgb("1c98a0"), smooth(1.0, .92, e))
        col = mix(col, rgb("242c80"), smooth(.62, .54, e))
        col = mix(col, rgb("1c98a0"), smooth(1.05, .9, notch) * (e < .62))
        col = col * (.62 + .5 * barb)[..., None]
        col = mix(col, rgb("d8cc98"), shaft)
        z = .25 + .3 * _cl((dy + .5) / 1.2) + .1 * _dome(px / .5) + .05 * barb + .1 * shaft
        base = np.where(m[..., None], col, base * (1 - .5 * smooth(1.15, 1, d) * (dy > -.55))[..., None])
        H = np.where(m, z, H)
        eye = np.where(m, e < 1, eye)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(.42 - .14 * eye), ids=eye.astype(F))


def hair_down(c):
    """Loose down: airy plumules radiating soft barbs from small quills."""
    r = c.rng(1)
    segs = []
    order = 520
    for k in range(order):
        x, y, a = r.random(), r.random(), r.random() * 6.28
        z, t, L = .35 + .65 * k / order, r.random(), r.uniform(.035, .06)
        for q in range(26):
            b = a + r.normal(0, .95)
            l, bend = L * r.uniform(.5, 1), r.normal(0, .5)
            mx, my = x + np.cos(b) * l * .5, y + np.sin(b) * l * .5
            segs.append((x, y, mx, my, .0012, .0009, z, t))
            segs.append((mx, my, mx + np.cos(b + bend) * l * .5, my + np.sin(b + bend) * l * .5, .0009, .0004, z * .9, t))
        segs.append((x - np.cos(a) * .008, y - np.sin(a) * .008, x + np.cos(a) * .01, y + np.sin(a) * .01, .0022, .001, z * 1.02, 2.))
    T = np.zeros_like(c.u)
    s = c.strokes(segs, val=T)
    soft = c.blur(s, .005)
    q = (T > 1.5) & (s > .2)
    base = ramp(_cl(np.minimum(T, 1)), [(0, "b8b0a4"), (.6, "dcd6cc"), (1, "f0ece4")]) * (.52 + .32 * soft + .22 * s)[..., None]
    base = np.where(q[..., None], rgb("c8a878"), base)
    return dict(height=_cl(.1 + .4 * s + .45 * soft), base=_cl(base), rough=np.full_like(c.u, .9), sss=np.full_like(c.u, .4), ids=_cl(T))


def hair_quills(c):
    """Porcupine: banded hollow quills lying over coarse black fur."""
    ang = 1.57 + .5 * c.fbm(2, oct=2, k=1)
    f, ft = _coat(c, 6000, .05, .0013, ang, 2, .4, steps=2)
    r = c.rng(3)
    H, base = .05 + .22 * f, ramp(ft, [(0, "241e1a"), (1, "4a3e34")]) * (.6 + .6 * f)[..., None]
    Q = np.zeros_like(c.u)
    n = c.res
    P = r.random((330, 2))
    for k, (x, y) in enumerate(P[np.argsort(P[:, 1])]):
        a = ang[int(y * n) % n, int(x * n) % n] + r.normal(0, .3)
        L, w = r.uniform(.13, .22), r.uniform(.0036, .0058)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        p, s = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        s = s - .25 * p * p * r.normal(0, 1)
        t = p / L
        half = w * np.interp(t, [0, .08, .5, .85, 1], [.45, .9, 1, .5, .02]).astype(F)
        m = (t > 0) & (t < 1) & (np.abs(s) < half)
        band = np.interp(t, [0, .18, .22, .4, .44, .62, .66, .84, .88, 1], [1, 1, 0, 0, 1, 1, 0, 0, 1, 1]).astype(F)
        col = mix(rgb("6a4830"), rgb("e8d8b4"), band) * (.6 + .5 * _dome(s / (half + 1e-6)))[..., None]
        z = .35 + .3 * t + .2 * _dome(s / (half + 1e-6))
        sh = (t > 0) & (t < 1) & (np.abs(s - .002) < half * 1.7) & ~m
        base = np.where(m[..., None], col, np.where(sh[..., None], base * .72, base))
        H = np.where(m, z, H)
        Q = np.where(m, 1, Q)
    return dict(height=_cl(H), base=_cl(base), rough=_cl(np.where(Q > 0, .3, .7)), ids=Q.astype(F))


def hair_cornrows(c):
    """Cornrows on scalp: tight three-strand ridges, clean partings, gold cuffs."""
    h0, skin, sr = _skin_base(c, 70, .08, "7a5240", "6a3a30", .04)
    n = 8
    x = c.u * n + .37 + .22 * np.sin(2 * np.pi * c.v)
    col = np.floor(x).astype(int)
    fx = x % 1 - .5
    r = c.rng(30)
    m = 14
    z, tw = np.zeros_like(c.u), np.zeros_like(c.u)
    for s in range(3):
        ph = 2 * np.pi * (c.v * m + s / 3 + col * .21)
        cx, zz = .13 * np.sin(ph), .5 + .5 * np.cos(2 * ph)
        t = _dome((fx - cx) / .16) * (.7 + .3 * zz)
        tw = np.where(t > z, np.sin((fx - cx) * 110 + ph * 1.5 + 2 * c.noise(60, k=31)), tw)
        z = np.maximum(z, t)
    hm = smooth(.1, .3, z)
    pull = smooth(.44, .3, np.abs(fx)) * (1 - hm)
    str_ = smooth(.1, .5, np.sin(c.v * 2 * np.pi * 150 + np.abs(fx) * 24 + 3 * c.noise(30, k=32)))
    rootm = _cl(pull * str_ + smooth(.32, .25, np.abs(fx)) * .6)
    slot = r.random((3, n)).astype(F)
    yy = c.v * 3 + .3
    j = np.floor(yy).astype(int) % 3
    cuff = smooth(.075, .068, np.abs(yy % 1 - .5)) * smooth(.3, .28, np.abs(fx)) * (slot[j, col % n] > .62)
    cd = _dome(fx / .31)
    eng = smooth(.3, .6, np.abs(np.sin((yy % 1) * 90)))
    base = mix(skin, rgb("241812"), rootm * .85)
    base = mix(base, ramp(_cl(.5 + .4 * tw), [(0, "1c1410"), (1, "4c382c")]) * (.55 + .55 * z)[..., None], hm)
    base = mix(base, rgb("e0b050") * (.75 + .25 * eng)[..., None], cuff)
    h = h0 * .2 + .55 * z + .03 * tw * hm + .03 * rootm
    h = mix(h, .35 + .5 * cd + .03 * eng, cuff)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(sr, .48, _cl(hm + rootm)), .22, cuff)), metal=(cuff > .5).astype(F), sss=(1 - _cl(hm + rootm)) * .5, ids=_cl(hm * .5 + cuff))
