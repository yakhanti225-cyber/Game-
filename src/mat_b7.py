"""Batch 07: weapons. Two-dimensional layouts (not horizontal strips) so each reads on its own."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b6 import _disc


def _cell(c, nx, ny, ox=.37, oy=.37, stagger=False):
    """Local coords (cell units, -.5..5) plus cell index."""
    y = c.v * ny + oy
    j = np.floor(y).astype(int)
    x = c.u * nx + ox + (.5 * (j % 2) if stagger else 0)
    i = np.floor(x).astype(int)
    return x % 1 - .5, y % 1 - .5, i % nx, j % ny


def _grain(c, f=80, k=60):
    g1, g2, _, _, _ = c.worley(f, k=k)
    return smooth(0, .3, g2 - g1)


# ---------------- mage
def wpn_grimoire(c):
    x, y, i, j = _cell(c, 2, 2)
    gr = _grain(c, 90, 1)
    ax, ay = np.abs(x), np.abs(y)
    book = smooth(.47, .455, np.maximum(ax, ay))
    corner = smooth(-.01, .01, (ax + ay) - .7) * book
    frame = smooth(.012, .006, np.abs(np.maximum(ax, ay) - .36))
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    star = smooth(.01, .006, np.abs(r - (.17 + .06 * np.cos(a * 8))))
    bez = _dome((r - .085) / .022)
    gem = _dome(r / .066)
    rivet = _dome(np.sqrt((ax - .41) ** 2 + (ay - .41) ** 2) / .028)
    clasp = smooth(.06, .05, ay) * smooth(.3, .32, x)
    metal = _cl(corner + smooth(.05, .3, bez) + clasp * book + smooth(.05, .3, rivet))
    tool = _cl(frame + star) * (1 - metal)
    h = .15 + book * (.3 + .04 * gr) - .06 * tool + metal * .2 + .25 * bez + .35 * gem + .2 * rivet
    base = _tone(c, "3a1830", "582848", 5) * (.82 + .2 * gr)[..., None]
    base = mix(base, rgb("b48c48"), tool * .85)
    base = mix(base, _tone(c, "a8884c", "d0b070", 14, 61), metal)
    g = smooth(.05, .3, gem)
    base = mix(base, rgb("38c8b8") * (.5 + .7 * gem)[..., None], g)
    base = mix(rgb("1c100c") + 0 * base, base, book)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.6, .36, metal), .06, g)), metal=(metal * (1 - g)).astype(F), emissive=_cl(rgb("30d8c0") * (g * gem * .7)[..., None]), ids=_cl(metal * .6 + g))


def wpn_nebula_orb(c):
    wu = c.u + .12 * c.fbm(3, oct=5, k=1)
    wv = c.v + .12 * c.fbm(3, oct=5, k=2)
    cloud = c.fbm(3, oct=6, k=3, u=wu, v=wv)
    veil = (1 - np.abs(c.fbm(5, oct=5, k=4, u=wv, v=wu))) ** 6
    stars = smooth(.16, .05, c.worley(36, k=5)[0]) * (c.noise(8, k=6) > .05)
    e = _cl(.25 + 1.5 * cloud + .6 * veil)
    base = ramp(e, [(0, "121a40"), (.35, "28408a"), (.65, "8a48a8"), (1, "f0b8c8")])
    base = mix(base, rgb("fff4e0"), stars)
    bubble = smooth(.14, .08, c.worley(14, k=7)[0])
    base = mix(base, rgb("c8e0f0"), bubble * .35)
    return dict(height=.5 + .03 * cloud, base=_cl(base), rough=np.full_like(c.u, .03), emissive=_cl(base * (.5 * e ** 2 + stars)[..., None]), sss=np.full_like(c.u, .7), ids=stars)


def wpn_rune_staff(c):
    r = c.rng(1)
    pts = [(x, y) for x in (0, .5, 1) for y in (0, .33, .66, 1)]
    segs = []
    for col in range(4):
        for row in range(6):
            x0, y0 = (col + .34) / 4, (row + .2) / 6
            p = pts[r.integers(12)]
            segs.append((x0 + .04, y0, x0 + .04, y0 + .1, .0055, .0055, 1))
            for _ in range(3):
                q = pts[r.integers(12)]
                segs.append((x0 + p[0] * .08, y0 + p[1] * .1, x0 + q[0] * .08, y0 + q[1] * .1, .005, .0045, 1))
                p = q
    g = c.strokes(segs)
    cut = smooth(.05, .5, g)
    wu = c.u + .03 * c.fbm(3, k=2)
    grain = c.fbm(40, 3, oct=5, k=3, u=wu)
    knife = c.worley(22, 6, k=4, u=wu)
    facet = knife[2] * .06 + .04 * knife[3]
    groove = smooth(.03, .012, np.abs(_wrap(c.u * 4 + .06 * c.noise(5, k=5))) )
    h = .7 + .05 * grain + facet - .35 * cut - .16 * groove
    base = _tone(c, "2e1c12", "5a3a22", 4) * (1 + .7 * grain + 1.5 * facet)[..., None]
    base = mix(base, rgb("180c06"), _cl(groove + smooth(.0, .3, g) * .8))
    glow = smooth(.45, .9, g)
    base = mix(base, rgb("58b8e8"), glow)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.55 - .25 * glow), emissive=_cl(rgb("40c0ff") * glow[..., None]), ids=cut)


def wpn_gem_setting(c):
    x, y, i, j = _cell(c, 4, 4, stagger=True)
    pick = c.rng(1).integers(0, 4, (4, 4))[j, i]
    r = np.sqrt((x / (1 - .18 * (pick % 2))) ** 2 + y ** 2)
    gem = _dome(r / .27)
    bez = _dome((r - .31) / .05)
    a = np.arctan2(y, x)
    bead = _dome((r - .39) / .035) * _dome(_wrap(a * 16 / 6.2832) / .42)
    prong = _dome((r - .27) / .06) * smooth(.9, .98, np.cos(a * 4 + .8))
    scroll = smooth(.6, .95, np.sin(c.fbm(7, oct=4, k=2) * 30)) * (r > .43)
    incl = c.fbm(30, oct=4, k=3)
    pal = np.stack([rgb(k) for k in ("b01838", "1850b0", "108858", "7828a0")])
    stone = pal[pick] * (.55 + .65 * gem + .5 * incl)[..., None]
    stone = mix(stone, rgb("ffffff"), smooth(.09, .03, np.sqrt((x + .08) ** 2 + (y + .09) ** 2)) * .6)
    g = smooth(.04, .25, gem) * (1 - smooth(.05, .3, prong))
    gold = _tone(c, "b48c40", "e0bc6c", 9) * (.85 + .2 * bez + .2 * bead - .28 * scroll)[..., None]
    base = mix(gold, stone, g)
    h = .2 - .06 * scroll + .3 * bez + .22 * bead + .55 * gem * g + .4 * prong
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.3 + .2 * scroll, .04, g)), metal=(1 - g).astype(F), sss=_cl(g * .6), ids=g)


def wpn_talisman(c):
    w = c.fbm(90, 14, oct=4, k=1)
    r = c.rng(2)
    h = .2 + .03 * w
    base = _col(c, "2a1c14") * (1 + c.fbm(20, oct=4, k=3))[..., None]
    paper_m = np.zeros_like(c.u)
    zt = np.zeros_like(c.u) + h
    ink_all = []
    for k in range(13):
        cx, cy, a = r.random(), r.random(), r.normal(0, .5)
        ca, sa = np.cos(a), np.sin(a)
        dx, dy = _wrap(c.u - cx), _wrap(c.v - cy)
        px, py = dx * ca + dy * sa, -dx * sa + dy * ca
        m = (np.abs(px) < .075 + .003 * c.noise(40, k=4)) & (np.abs(py) < .2 + .005 * c.noise(30, k=5))
        segs = []
        y = -.14
        while y < .14:
            for _ in range(2):
                x1, x2 = r.uniform(-.045, .045, 2)
                y1, y2 = y + r.uniform(0, .04, 2)
                segs.append((x1, y1, x2, y2, .0052, .002, 1))
            y += .055
        ink = np.zeros_like(c.u)
        for x1, y1, x2, y2, w0, *_ in segs:
            vx, vy = x2 - x1, y2 - y1
            t = np.clip(((px - x1) * vx + (py - y1) * vy) / (vx * vx + vy * vy + 1e-9), 0, 1)
            d = np.sqrt((px - x1 - t * vx) ** 2 + (py - y1 - t * vy) ** 2)
            ink = np.maximum(ink, smooth(w0, w0 * .5, d * (.6 + .7 * t)))
        seal = smooth(.034, .031, np.maximum(np.abs(px), np.abs(py - .155)))
        paper = ramp(_cl(.6 + .8 * w), [(0, "b89c58"), (1, "e6d49a")])
        paper = mix(paper, rgb("181008"), ink * .92)
        paper = mix(paper, rgb("a82818"), seal * (.7 + .3 * (ink < .5)))
        z = .3 + .045 * k + .02 * np.sin(px * 30 + k)
        shadow = (np.abs(px) < .09) & (np.abs(py) < .215) & ~m
        base = np.where(shadow[..., None], base * .72, base)
        base = np.where(m[..., None], paper, base)
        zt = np.where(m, z + .008 * w, zt)
        paper_m = np.where(m, 1.0, paper_m)
    return dict(height=_cl(zt), base=_cl(base), rough=np.full_like(c.u, .85), sss=_cl(paper_m * .35), ids=paper_m.astype(F))


# ---------------- healer
def wpn_prayer_bell(c):
    x, y, i, j = _cell(c, 4, 4, stagger=True)
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    h = np.full_like(c.u, .35)
    lines = np.zeros_like(c.u)
    for n, R, ph, z in ((16, .47, 0, .12), (12, .34, .26, .25), (8, .22, 0, .38)):
        lobe = R * (.62 + .38 * np.abs(np.cos((a + ph) * n / 2)) ** .6)
        inside = smooth(lobe, lobe - .012, r)
        h = mix(h, .35 + z + .12 * _cl(r / (lobe + 1e-6)) ** 3, inside)
        lines = np.maximum(lines, smooth(.012, .005, np.abs(r - lobe + .03)))
    boss = _dome(r / .1)
    seeds = smooth(.2, .1, c.worley(70, k=1)[0]) * (r < .09)
    h = h + .25 * boss + .08 * seeds - .09 * lines
    punch = smooth(.3, .1, c.worley(90, k=2)[0]) * (r > .47)
    tar = _cl(lines + punch + smooth(.0, .4, c.fbm(5, oct=6, k=3)) * .35)
    base = mix(_tone(c, "bcc0c4", "dcdee0", 6), rgb("7c6c50"), tar)
    base = mix(base, rgb("d8ac58"), smooth(.1, .5, boss))
    return dict(height=_cl(h - .04 * punch), base=_cl(base), rough=_cl(.22 + .35 * tar), metal=np.ones_like(c.u), ids=smooth(.1, .5, boss))


def wpn_nacre_mosaic(c):
    wu = c.u + .01 * c.fbm(9, k=1)
    f1, f2, cid, dx, dy = c.worley(7, k=2, jitter=.85, u=wu)
    joint = smooth(.09, .05, f2 - f1)
    ang = cid * 6.2832
    proj = dx * np.cos(ang) + dy * np.sin(ang)
    flow = c.fbm(6, oct=5, k=3)
    band = .5 + .5 * np.sin(proj * 22 + flow * 14 + cid * 20)
    hue = (cid * 3 + proj * 1.2 + flow * 2) % 1
    irid = ramp(hue, [(0, "d8ecec"), (.25, "a8d8c8"), (.5, "b8b8e8"), (.75, "eac4dc"), (1, "d8ecec")])
    base = irid * (.74 + .3 * band)[..., None]
    base = mix(base, rgb("4a3826"), joint)
    pin = _dome(np.sqrt((_wrap(c.u * 4 - .5) / 4) ** 2 + (_wrap(c.v * 4 - .5) / 4) ** 2) / .022)
    m = smooth(.05, .3, pin)
    base = mix(base, rgb("d8b470") * (.6 + .5 * pin)[..., None], m)
    h = .55 + .025 * band - .2 * joint + .3 * pin
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.08 + .02 * band + .6 * joint + .2 * m), metal=m.astype(F), sss=_cl((1 - joint) * .35), ids=cid)


def wpn_censer(c):
    x, y, i, j = _cell(c, 5, 5)
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    petal = smooth(.012, -.012, r - (.14 + .27 * np.abs(np.cos(a * 2 + .785)) ** 3)) * (r > .13)
    ex, ey = _wrap(c.u * 5 + .87), _wrap(c.v * 5 + .87)
    round_ = smooth(.17, .155, np.sqrt(ex * ex + ey * ey))
    hole = _cl(petal + round_)
    edge = _cl(c.blur(hole.astype(F), .006) * 2) * (1 - hole)
    boss = _dome(r / .1)
    soot = smooth(-.1, .4, c.fbm(5, oct=6, k=1))
    h = .55 + .12 * edge + .25 * boss - .45 * hole
    base = _tone(c, "a87c3c", "d0a85c", 8)
    base = mix(base, rgb("4c3418"), soot * .6 * (1 - edge) * (1 - boss))
    base = mix(base, rgb("eccc84"), edge * .6 + boss * .5)
    ember = smooth(.0, .4, c.fbm(8, oct=5, k=2)) * hole
    base = mix(base, rgb("3a2014"), hole)
    base = mix(base, rgb("e86820"), ember * .8)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.3 + .3 * soot + .4 * hole), metal=(1 - hole).astype(F), emissive=_cl(rgb("ff7820") * ember[..., None]), ids=hole)


def wpn_blossom_staff(c):
    wu = c.u + .05 * c.fbm(3, k=1)
    bark = (1 - np.abs(c.fbm(22, 4, oct=4, k=2, u=wu))) ** 3
    h = .2 + .2 * bark
    base = _tone(c, "8a7458", "b49c78", 5) * (1 - .4 * bark)[..., None]
    r = c.rng(3)
    stems = []
    for x, y in r.random((16, 2)):
        a = r.random() * 6.28
        for _ in range(8):
            a += r.normal(0, .35)
            nx, ny = x + np.cos(a) * .028, y + np.sin(a) * .028
            stems.append((x, y, nx, ny, .006, .0045, 1))
            x, y = nx, ny
    s = c.strokes(stems)
    m = smooth(.05, .4, s)
    base = mix(base, rgb("47602a") * (.6 + .5 * s)[..., None], m)
    h = np.maximum(h, .35 + .25 * s * m)
    for k, (x, y) in enumerate(r.random((46, 2))):
        leaf = k % 2 == 0
        if leaf:
            d = _disc(c, x, y, .04, .017, r.random() * 3.14)
            mm = d < 1
            col = rgb("6a9434") * (.65 + .45 * _dome(d))[..., None]
        else:
            dx, dy = _wrap(c.u - x), _wrap(c.v - y)
            R = r.uniform(.026, .044)
            d = np.sqrt(dx * dx + dy * dy) / (R * (.55 + .45 * np.abs(np.cos(np.arctan2(dy, dx) * 2.5 + k)) ** .5))
            mm = d < 1
            col = mix(_col(c, "f4e4ea"), rgb("d8789c"), _cl(d * 1.1))
            col = mix(col, rgb("e8b020"), smooth(.3, .2, d))
        base = np.where(mm[..., None], col, base)
        h = np.where(mm, .65 + .2 * _dome(np.minimum(d, 1)), h)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .65), sss=_cl(smooth(.6, .7, h) * .5), ids=m)


# ---------------- chef
def wpn_cast_iron(c):
    x, y, i, j = _cell(c, 2, 2, .5, .5)
    r = np.sqrt(x * x + y * y)
    pan = smooth(.49, .475, r)
    wall = _dome((r - .43) / .05)
    milled = .5 + .5 * np.sin(r * 2 * np.pi * 46)
    pebble = c.fbm(110, oct=3, k=1)
    h = .15 + pan * (.3 + .012 * milled + .02 * pebble) + .4 * wall
    oil = smooth(-.15, .35, c.fbm(4, oct=6, k=2))
    crust = smooth(.1, .22, c.fbm(9, oct=6, k=3)) * pan * smooth(.4, .2, r)
    scrape = c.scatter_scratches(260, .09, .0007, angle=.7, spread=.5, k=4) * pan
    iron = mix(_col(c, "7c7670"), rgb("96908a"), milled * .5)
    base = mix(iron, rgb("2c2014"), oil * .55)
    base = mix(base, rgb("c8c4bc"), scrape * .7)
    base = mix(base, rgb("241408"), crust * .85)
    rust = smooth(.0, .3, c.fbm(12, oct=6, k=5)) * (1 - pan)
    base = mix(base * (.7 + .3 * pan)[..., None], rgb("7a4020"), rust)
    base = mix(base, rgb("b4aea4"), smooth(.75, 1, wall) * .7)
    metal = (1 - _cl(crust + rust))
    return dict(height=_cl(h + .05 * crust), base=_cl(base), rough=_cl(.55 - .35 * oil + .3 * crust + .2 * rust), metal=metal.astype(F), ids=pan)


def wpn_tenderizer(c):
    x, y, i, j = _cell(c, 7, 7)
    pyr = _cl((.44 - np.maximum(np.abs(x), np.abs(y))) / .34)
    facet = np.where(np.abs(x) > np.abs(y), np.sign(x) * .5, np.sign(y))
    worn = smooth(.75, 1, pyr)
    ham = c.worley(34, k=1)[0]
    h = .2 + .6 * pyr - .03 * _cl(1 - ham)
    gunk = smooth(.25, .0, pyr) * smooth(-.2, .3, c.fbm(8, oct=5, k=2))
    base = _tone(c, "989ca0", "b4b6b8", 6) * (1 + .12 * facet * (pyr > 0) * (pyr < .99))[..., None]
    base = mix(base, rgb("e0e2e4"), worn)
    base = mix(base, rgb("5a3820"), gunk * .85)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.34 - .2 * worn + .45 * gunk), metal=(1 - gunk).astype(F), ids=worn)


def wpn_enamelware(c):
    speck = smooth(.34, .22, c.worley(46, k=1)[0]) * (c.noise(20, k=2) > -.1)
    fine = smooth(.3, .2, c.worley(130, k=3)[0])
    chip_n = c.fbm(5, oct=7, gain=.62, k=4)
    chip = smooth(.2, .215, chip_n)
    halo = smooth(.14, .2, chip_n) * (1 - chip)
    rust = smooth(-.1, .3, c.fbm(18, oct=5, k=5))
    wav = c.fbm(7, oct=3, k=6)
    enamel = _tone(c, "1e3a64", "2c5486", 3)
    enamel = mix(enamel, rgb("e4e8ec"), _cl(speck + fine * .6))
    enamel = mix(enamel, rgb("14100e"), halo)
    iron = mix(_col(c, "7a7672"), rgb("7a3c1c"), rust)
    base = np.where((chip > .5)[..., None], iron, enamel)
    h = .55 + .03 * wav + .02 * halo - .14 * chip + .02 * rust * chip
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.1 + .2 * halo, .55, chip)), metal=(chip * (1 - .7 * rust)).astype(F), ids=chip)


def wpn_stabilised_handle(c):
    wu = c.u + .09 * c.fbm(4, oct=5, k=1)
    wv = c.v + .09 * c.fbm(4, oct=5, k=2)
    f1, f2, cid, _, _ = c.worley(8, k=3, u=wu, v=wv)
    fig = c.fbm(9, oct=5, k=4, u=wu, v=wv)
    resin = smooth(-.02, .06, c.fbm(3, oct=6, k=5) - .06)
    wood = ramp(_cl(.5 + fig + .4 * (cid - .5)), [(0, "3a1e08"), (.5, "9a6024"), (1, "e0b468")])
    wood = mix(wood, rgb("241004"), smooth(.12, .0, f2 - f1) * .7)
    swirl = c.fbm(3, oct=5, k=6, u=wv, v=wu)
    blue = ramp(_cl(.5 + 1.4 * swirl), [(0, "0a2a3a"), (.5, "167884"), (1, "88e0d8")])
    base = mix(wood, blue, resin)
    pin = np.zeros_like(c.u)
    inner = np.zeros_like(c.u)
    for x, y in ((.25, .25), (.75, .75), (.25, .75), (.75, .25)):
        d = _disc(c, x, y, .055)
        pin = np.maximum(pin, smooth(1.02, .96, d))
        a = np.arctan2(_wrap(c.v - y), _wrap(c.u - x))
        inner = np.maximum(inner, smooth(.03, -.03, d - (.35 + .3 * np.abs(np.cos(3 * a)))) + smooth(.06, .03, np.abs(d - .8)))
    base = mix(base, _col(c, "1c1410"), pin)
    brass = _cl(inner) * pin
    base = mix(base, rgb("d8b468"), brass)
    h = .55 + .006 * fig + .01 * pin
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.12 + .1 * pin), metal=brass.astype(F), sss=_cl(resin * .5), ids=_cl(resin * .5 + pin))


# ---------------- rogue
def wpn_etched_scales(c):
    n = 13
    y = c.v * 18
    j0 = np.floor(y).astype(int)
    line = np.zeros_like(c.u)
    h = np.zeros_like(c.u)
    for dj in (1, 0, -1):
        j = j0 + dj
        x = c.u * n + .5 * (j % 2)
        dx, dy = x % 1 - .5, (y - j - .2) / 1.4
        d = np.sqrt((dx / .56) ** 2 + (dy / .8) ** 2)
        m = (d < 1) & (dy > -.15)
        line = np.where(m, smooth(.2, .06, 1 - d) + smooth(.05, .02, np.abs(dx)) * smooth(.75, .45, d), line)
        h = np.where(m, .3 + .2 * _cl(dy + .3), h)
    line = _cl(line)
    heat = c.fbm(2, oct=5, k=1)
    frost = c.fbm(160, oct=2, k=2)
    steel = ramp(_cl(.5 + 1.2 * heat), [(0, "484c5c"), (.5, "6c7088"), (1, "8a7c90")])
    base = mix(steel, rgb("c4c6cc"), line)
    base = base * (1 + .08 * frost * (1 - line))[..., None]
    oil = c.scatter_scratches(90, .12, .0006, angle=1.1, spread=.6, k=3)
    base = mix(base, rgb("d8d8dc"), oil * .5)
    return dict(height=_cl(.4 + .1 * h + .04 * line - .01 * oil), base=_cl(base), rough=_cl(.3 + .2 * line + .06 * frost), metal=np.ones_like(c.u), ids=line)


def wpn_shuriken(c):
    gr = _grain(c, 60, 1)
    base = _tone(c, "241a14", "3a2a1e", 8) * (.8 + .3 * gr)[..., None]
    h = .15 + .05 * gr
    metal = np.zeros_like(c.u)
    r = c.rng(2)
    for i in range(3):
        for j in range(3):
            x, y = (i + .5 * (j % 2) + .22) / 3, (j + .5) / 3
            dx, dy = _wrap(c.u - x), _wrap(c.v - y)
            d, a = np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx) + r.random() * 6.28
            pts = 4 if (i + j) % 2 else 6
            t = np.abs(((a * pts / 6.2832) % 1) - .5) * 2
            R = .05 + .105 * t ** 2.4
            m = (d < R) & (d > .022)
            edge = smooth(R - .022, R - .002, d)
            ridge = smooth(.14, .0, np.abs(t - 1)) * (d > .04)
            base = base * (1 - .4 * smooth(R * 1.3 + .012, R, d) * ~m)[..., None]
            col = mix(_col(c, "7c7c80"), rgb("d4d4d6"), _cl(edge + ridge * .5))
            col = mix(col, rgb("5a5a62"), smooth(.036, .03, d))
            base = np.where(m[..., None], col, base)
            h = np.where(m, .55 + .15 * ridge - .2 * edge, h)
            metal = np.where(m, 1.0, metal)
    sc = c.scatter_scratches(500, .025, .0004, k=3) * metal
    base = mix(base, rgb("e8e8e8"), sc * .5)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.8, .3, metal) + .1 * sc), metal=metal.astype(F), ids=metal.astype(F))


def wpn_bandolier(c):
    gr = _grain(c, 80, 1)
    a = (c.u + c.v) * 4
    fa = _wrap(a)
    b = (c.u - c.v) * 2 + .25
    fb = b % 1 - .5
    strap = smooth(.36, .34, np.abs(fa))
    stitch = strap * smooth(.012, .007, np.abs(np.abs(fa) - .3)) * ((b * 18) % 1 < .6)
    blade = strap * smooth(.0, -.02, np.abs(fa) - .17 * _cl((fb + .42) / .3)) * (fb < .1) * (fb > -.42)
    handle = strap * smooth(.085, .07, np.abs(fa)) * (fb >= .1) * (fb < .34)
    ring = _dome((np.sqrt(fa ** 2 + (fb * 2 - .8) ** 2) - .065) / .028) * strap
    loop = strap * smooth(.26, .24, np.abs(fa)) * smooth(.045, .038, np.abs(fb + .02))
    wrap_ = .5 + .5 * np.sin(2 * np.pi * (b * 14 + fa * 2))
    w, _, _ = _weave(c, 150, 150, lambda i, j: (i + j) % 2 == 0, slub=.3, k=2)
    base = _tone(c, "1c241c", "303c2c", 6) * (.6 + .5 * w)[..., None]
    leather = _tone(c, "4a2814", "70421f", 7, 61) * (.8 + .25 * gr)[..., None]
    base = mix(base, leather, strap)
    base = mix(base, rgb("c8a470"), stitch)
    ridge = _cl(1 - np.abs(fa) / .05)
    base = mix(base, mix(_col(c, "a8acb0"), rgb("dcdee0"), ridge), blade)
    base = mix(base, rgb("202020") * (.7 + .9 * wrap_)[..., None], handle)
    rm = smooth(.05, .3, ring)
    base = mix(base, rgb("b8babc"), rm)
    base = mix(base, rgb("32180a") * (.8 + .4 * gr)[..., None], loop)
    h = .15 + .05 * w + strap * .2 + blade * (.12 + .15 * ridge) + handle * (.2 + .05 * wrap_) + .3 * ring + .3 * loop - .05 * stitch
    metal = _cl(blade + rm) * (1 - loop)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.75 - .1 * strap, .28, metal)), metal=metal.astype(F), ids=_cl(metal + loop * .5))


def wpn_fire_pot(c):
    x, y, i, j = _cell(c, 2, 2, .5, .5)
    r = np.sqrt(x * x + y * y)
    glaze_n = c.fbm(5, oct=6, k=1)
    crackle = c.worley(34, k=2)
    cr = smooth(.07, .0, crackle[1] - crackle[0])
    a, b = (c.u + c.v) * 7 + .37, (c.u - c.v) * 7 + .37
    net = np.maximum(_dome(_wrap(a) / .085), _dome(_wrap(b) / .085))
    knot = _dome(np.sqrt(_wrap(a) ** 2 + _wrap(b) ** 2) / .15)
    cap = smooth(.17, .155, r)
    fuse = c.strokes([(x0, y0, x0 + .08, y0 + .1, .017, .01, 1) for x0 in (0, .5) for y0 in (0, .5)])
    clay = ramp(_cl(.5 + glaze_n), [(0, "5c2c1c"), (.5, "8a4428"), (1, "b06a3c")])
    clay = mix(clay, rgb("2a140c"), cr * .7)
    cord = _tone(c, "8a7448", "c4ac74", 9, 62) * (.55 + .5 * net + .3 * c.noise(200, k=3))[..., None]
    nm = smooth(.02, .25, np.maximum(net, knot))
    base = mix(clay, cord, nm)
    base = mix(base, rgb("4a4a46") * (.8 + .8 * c.fbm(30, k=4))[..., None], cap)
    fm = smooth(.05, .3, fuse)
    base = mix(base, rgb("d8ccaa") * (.6 + .5 * fuse)[..., None], fm)
    h = .2 + .25 * _dome(r / .7) - .04 * cr + .2 * net + .1 * knot + cap * .2 + .25 * fuse
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.2, .9, nm), .7, cap)), ids=_cl(nm * .5 + fm))


def wpn_glass_toothed(c):
    """Flat hardwood club with knapped black-glass teeth set in rows."""
    grain = c.fbm(34, 4, oct=5, k=1, u=c.u + .03 * c.fbm(4, k=2))
    x, y, i, j = _cell(c, 4, 6, stagger=True)
    skew = x + .28 * y
    tooth = smooth(.02, -.02, np.abs(skew) / .34 + np.abs(y) / .4 - 1)
    cup = c.worley(17, k=3)
    scal = .5 + .5 * np.sin(cup[0] * 14)
    pitch = smooth(.02, -.02, np.abs(skew) / .42 + np.abs(y) / .48 - 1) * (1 - tooth)
    carve = smooth(.03, .012, np.abs(np.abs(_wrap(c.u * 4 + .12)) - .08))
    h = .4 + .05 * grain - .1 * carve + .12 * pitch + tooth * (.25 + .25 * _cl(1 - np.abs(skew) / .34) + .06 * scal)
    base = _tone(c, "5a2e16", "8c522a", 5) * (1 + .8 * grain)[..., None]
    base = mix(base, rgb("c49050"), carve * .6)
    base = mix(base, rgb("1a0e08"), pitch)
    glass = ramp(_cl(.3 * scal + .4 * cup[2]), [(0, "14181c"), (1, "56626c")])
    glass = mix(glass, rgb("aab8c0"), smooth(.2, .02, 1 - np.abs(skew) / .34 - np.abs(y) / .4) * tooth * .6)
    base = mix(base, glass, tooth)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(mix(.6, .85, pitch), .05, tooth)), ids=tooth)


# ---------------- fist / knight / katana / tank / archer
def wpn_knuckle_plates(c):
    x, y, i, j = _cell(c, 4, 3, .37, .37)
    gr = _grain(c, 85, 1)
    plate = smooth(.02, -.02, (np.abs(x) / .42) ** 4 + (np.abs(y) / .36) ** 4 - 1)
    dome = _cl(1 - (x / .45) ** 2 - (y / .42) ** 2)
    spike = _cl(1 - np.sqrt(x * x + y * y) / .2)
    riv = np.zeros_like(c.u)
    for sx in (-.3, .3):
        for sy in (-.25, .25):
            riv = np.maximum(riv, _dome(np.sqrt((x - sx) ** 2 + (y - sy) ** 2) / .055))
    sc = c.scatter_scratches(700, .02, .0004, k=2) * plate
    h = .15 + .05 * gr + plate * (.25 + .18 * dome + .35 * spike + .12 * riv)
    base = _tone(c, "2a1810", "4a2a1a", 6) * (.8 + .3 * gr)[..., None]
    brass = _tone(c, "a07c3c", "c8a45c", 10, 61)
    tar = smooth(.5, .1, dome) * .7
    brass = mix(brass, rgb("4a3818"), tar)
    brass = mix(brass, rgb("f0dca0"), _cl(smooth(.3, 1, spike) + sc * .6))
    base = mix(base, brass, plate)
    base = mix(base, rgb("8c8c90") * (.6 + .6 * riv)[..., None], smooth(.05, .3, riv) * plate)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.7, .34 - .16 * spike + .3 * tar, plate)), metal=plate.astype(F), ids=plate)


def wpn_lance_paint(c):
    s = c.u * 2 + c.v * 3 + .006 * c.noise(30, k=1)
    band = np.floor(s * 2 + .37).astype(int)
    red = band % 2 == 0
    e = np.abs(_wrap(s * 2 + .37 - .5))
    gild = smooth(.075, .055, e)
    brush = c.fbm(3, 110, oct=3, k=2, v=(c.v + c.u * .66666))
    wood_g = c.fbm(44, 4, oct=5, k=3)
    loss = smooth(.17, .2, c.fbm(8, oct=7, gain=.66, k=4))
    dents = c.blur(c.scatter_scratches(34, .05, .006, k=5), .004)
    paint = np.where(red[..., None], rgb("9a1c1c"), rgb("e4dcc4")) * (1 + .22 * brush)[..., None]
    paint = mix(paint, rgb("d4a840"), gild)
    wood = _tone(c, "8a6438", "b48c58", 5) * (1 + .7 * wood_g)[..., None]
    base = mix(paint, wood, loss)
    base = base * (1 - .3 * dents)[..., None]
    h = .55 + .03 * gild - .1 * loss + .05 * wood_g * loss - .2 * dents + .006 * brush
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.3, .7, loss) - .08 * gild * (1 - loss)), metal=(gild * (1 - loss)).astype(F), ids=_cl(red * .5 + gild * .5))


def wpn_wave_inlay(c):
    """Blackened iron with soft-metal wave crests (tsuba work)."""
    n = 7
    y = c.v * n * 2 + .37
    j0 = np.floor(y).astype(int)
    lines = np.zeros_like(c.u)
    cover = np.zeros(c.u.shape, bool)
    gold = np.zeros_like(c.u)
    for dj in (1, 0, -1):
        j = j0 + dj
        x = c.u * n + .37 + .5 * (j % 2)
        dx, dy = x % 1 - .5, (y - j) / 2
        d = np.sqrt(dx ** 2 + dy ** 2)
        m = (d < .54) & (dy <= .02) & ~cover
        ln = np.zeros_like(c.u)
        for R in (.5, .36, .22):
            ln = np.maximum(ln, smooth(.032, .018, np.abs(d - R)))
        lines = np.where(m, ln, lines)
        gold = np.where(m, smooth(.11, .09, d), gold)
        cover |= m
    ham = c.worley(52, k=1)[0]
    patina = c.fbm(6, oct=6, k=2)
    iron = ramp(_cl(.5 + patina), [(0, "3c3836"), (1, "6a625c")])
    base = mix(iron, rgb("c8ccd0"), lines)
    base = mix(base, rgb("d8ac4c"), gold)
    inlay = _cl(lines + gold)
    h = .4 + .08 * inlay - .05 * _cl(ham) * (1 - inlay)
    metal_base = mix(_col(c, "807a74") * (1 + patina)[..., None], base, _cl(inlay))
    return dict(height=_cl(h), base=_cl(metal_base), rough=_cl(mix(.55 - .15 * patina, .24, inlay)), metal=np.ones_like(c.u), ids=inlay)


def wpn_shield_boss(c):
    x, y, i, j = _cell(c, 2, 2, .5, .5)
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    boss = _dome(r / .17)
    rib = _dome(np.sin(a * 6) / .22) * (r > .17) * smooth(.47, .42, r)
    ring = _dome((r - .2) / .03) + _dome((r - .445) / .03)
    riv = _dome((r - .445) / .022) * 0 + _dome(np.sqrt((r - .32) ** 2 + (_wrap(a * 12 / 6.2832 + .5) * 6.2832 / 12 * r) ** 2) / .025)
    plank = c.fbm(40, 3, oct=5, k=1)
    seam = smooth(.02, .008, np.abs(_wrap(c.u * 12 + .37)))
    disc = smooth(.48, .465, r)
    dents = c.blur(c.scatter_scratches(70, .06, .004, k=2), .003)
    h = .12 + .03 * plank - .05 * seam + disc * (.16 + .08 * rib + .12 * ring + .5 * boss + .15 * riv) - .12 * dents
    paint = _tone(c, "1e3c2c", "30563e", 4) * (1 + .6 * plank - .4 * seam)[..., None]
    steel = _tone(c, "8c8e90", "aaacae", 7, 61)
    steel = mix(steel, rgb("e0e0e0"), _cl(smooth(.6, 1, boss) + dents))
    rust = smooth(.0, .35, c.fbm(10, oct=6, k=3)) * (1 - smooth(.5, .9, boss))
    steel = mix(steel, rgb("6a3418"), rust * .75)
    m = _cl(boss * 4 + rib * 4 + ring * 4 + riv * 4) * disc
    base = mix(paint, steel, m)
    base = mix(base, rgb("d8c48c"), smooth(.012, .006, np.abs(r - .385)) * (1 - m))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.6, .34 + .4 * rust, m)), metal=(m * (1 - .7 * rust)).astype(F), ids=m)


def wpn_quiver_nocks(c):
    """Looking down into a packed quiver: fletching vanes around painted nocks."""
    h = np.full_like(c.u, .05)
    base = _col(c, "4c301a")
    r = c.rng(1)
    pts = [((i + .5 * (j % 2) + r.normal(0, .08)) / 10, (j + r.normal(0, .08)) / 10) for j in range(10) for i in range(10)]
    barb = .5 + .5 * np.sin(2 * np.pi * (c.u * 90 + c.v * 55))
    for k in r.permutation(100):
        x, y = pts[k]
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        d, a = np.sqrt(dx * dx + dy * dy), np.arctan2(dy, dx) + r.random() * 6.28
        ang = _wrap(a * 3 / 6.2832) * 6.2832 / 3
        across, along = d * np.sin(ang), d * np.cos(ang)
        half = .017 * _dome((along - .052) / .052)
        vane = (np.abs(across) < half) & (along > 0)
        col = rgb(["d8d0c0", "8a2018", "c8a040", "3c5a6c"][r.integers(4)]) * (.6 + .3 * barb + 4 * d)[..., None]
        col = mix(col, rgb("2a2018"), smooth(.003, .001, np.abs(across)))
        base = np.where(vane[..., None], col, base)
        h = np.where(vane, .25 + .003 * k + .05 * barb, h)
        shaft = d < .021
        wood = rgb("b08450") * (.8 + .2 * np.sin(d * 900))[..., None]
        slot = (np.abs(dx * np.cos(k) + dy * np.sin(k)) < .005) & shaft
        base = np.where(shaft[..., None], wood, base)
        base = np.where(slot[..., None], rgb("1c1008"), base)
        h = np.where(shaft, .7, h)
        h = np.where(slot, .45, h)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .7), ids=smooth(.5, .7, h))
