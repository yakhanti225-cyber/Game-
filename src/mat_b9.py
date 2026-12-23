"""Batch 09: cloth and armour, part 2 (completes both categories). New constructions only."""
import numpy as np
from ffcore import F, smooth, mix, rgb, ramp
from mat_organic import _weave
from mat_b4 import _col, _wrap, _dome, _n01, _cl
from mat_b5 import _tone, _segs_circle
from mat_b6 import _disc
from mat_b7 import _cell, _grain
from mat_b8 import _polar, PLAIN


def _cloth(c, n=150, k=90, slub=.3):
    return _weave(c, n, n, PLAIN, slub=slub, k=k)[0]


# ---------------- cloth
def fab_drawn_thread(c):
    """Whitework: withdrawn-thread windows with needle-woven bars and spider wheels."""
    x, y, i, j = _cell(c, 4, 4)
    win = smooth(.012, -.012, np.maximum(np.abs(x), np.abs(y)) - .36)
    r, a = _polar(x, y)
    w = _cloth(c, 170, 1)
    web = np.zeros_like(c.u)
    for k in range(4):
        q = k * np.pi / 4
        web = np.maximum(web, _dome((x * np.sin(q) - y * np.cos(q)) / .012))
    for R in (.07, .1, .13, .28):
        web = np.maximum(web, _dome((r - R * (1 + .06 * np.cos(a * 8))) / .013))
    web = np.maximum(web, _dome(r / .05))
    m = np.maximum(np.abs(x), np.abs(y))
    sat = smooth(.35, .37, m) * smooth(.44, .42, m)
    run = np.where(np.abs(x) > np.abs(y), y, x)
    st = .5 + .5 * np.cos(run * 2 * np.pi * 34)
    h = mix(.35 + .15 * w + sat * (.18 + .12 * st), .75 * web, win)
    op = _cl(1 - win + smooth(.05, .3, web))
    base = _tone(c, "d0c6ae", "ece4d0", 5) * (.72 + .22 * w)[..., None]
    base = mix(base, rgb("f6f0e2") * (.72 + .3 * st)[..., None], sat)
    base = mix(base, rgb("eee6d4") * (.5 + .5 * web)[..., None], win)
    base = np.where((op > .1)[..., None], base, rgb("b8ae98"))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .88), opacity=op, ids=win)


def fab_log_cabin_quilt(c):
    """Patchwork: strips spiralling round a red centre, quilted through wadding."""
    x, y, i, j = _cell(c, 3, 3)
    m = np.maximum(np.abs(x), np.abs(y))
    ring = np.minimum(np.floor(m * 10), 4).astype(int)
    side = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 0, 2), np.where(y > 0, 1, 3))
    pid = (ring * 4 + side + (i * 5 + j * 3) * 7)
    t = c.rng(1).random(400).astype(F)[pid % 400]
    light = (side == 0) | (side == 1)
    run = np.where(np.abs(x) > np.abs(y), y, x)
    fr = (m * 10) % 1
    seam = np.minimum(np.minimum(fr, 1 - fr) / 10, np.abs(np.abs(x) - np.abs(y)) * .7)
    seam = np.where(ring == 0, 1 - (fr * 0 + 1) + np.abs(.1 - m), seam)
    puff = smooth(.0, .035, seam) ** .6
    w = _cloth(c, 170, 2)
    prnt = smooth(.32, .2, c.worley(66, k=3)[0]) * (t % .3 > .15)
    stripe = smooth(.2, .8, .5 + .5 * np.sin(run * 180)) * (t % .5 > .38)
    warm = ramp(t, [(0, "c8a878"), (.35, "e0d0a8"), (.7, "c8906a"), (1, "d8bc60")])
    cool = ramp(t, [(0, "2c4860"), (.35, "4c6a50"), (.7, "5a3444"), (1, "3a3a58")])
    col = np.where(light[..., None], warm, cool)
    col = np.where((ring == 0)[..., None], rgb("a82c24"), col)
    col = mix(col, col * .55 + .25, _cl(prnt + stripe) * .6)
    base = col * (.5 + .35 * puff + .2 * w)[..., None]
    fade = smooth(.0, .4, c.fbm(3, oct=5, k=4))
    base = mix(base, rgb("c4b8a0"), fade * .22)
    wr = (1 - np.abs(c.fbm(20, k=5))) ** 5 * (1 - puff)
    return dict(height=_cl(.15 + .55 * puff + .08 * w + .1 * wr), base=_cl(base), rough=np.full_like(c.u, .9), ids=t)


def fab_slashed_doublet(c):
    """Slits cut on the bias, contrasting silk pulled through."""
    a, b = (c.u + c.v) * 6, (c.u - c.v) * 6
    ja = np.floor(a + .37).astype(int)
    fa = (a + .37) % 1 - .5
    fb = (b + .37 + .5 * (ja % 2)) % 1 - .5
    half = .2 * np.sqrt(np.clip(1 - (fb / .38) ** 2, 0, 1))
    slit = smooth(.012, -.012, np.abs(fa) - half) * (np.abs(fb) < .38)
    d = np.abs(fa) - half
    bind = np.exp(-((d - .035) / .022) ** 2) * (np.abs(fb) < .42)
    silk_f = c.fbm(26, 26, oct=3, k=1)
    folds = .5 + .5 * np.sin(fb * 34 + 8 * silk_f + fa * 6)
    puff = _dome(fa / (half + 1e-3)) * slit
    w = _weave(c, 150, 150, lambda i, j: (i + j) % 4 < 2, slub=.2, k=2)[0]
    st = .5 + .5 * np.sin(2 * np.pi * b * 26)
    h = mix(.35 + .1 * w + .14 * bind * (.7 + .3 * st), .28 + .5 * puff + .1 * folds, slit)
    wool = _tone(c, "243c34", "38584a", 5) * (.7 + .35 * w)[..., None]
    wool = mix(wool, rgb("c89c48") * (.65 + .4 * st)[..., None], smooth(.3, .7, bind))
    silk = ramp(folds, [(0, "b87838"), (.5, "e0a858"), (1, "f4d490")]) * (.55 + .5 * puff)[..., None]
    return dict(height=_cl(h), base=_cl(mix(wool, silk, slit)), rough=_cl(mix(.86, .34, slit)), ids=slit)


def fab_tent_canvas(c):
    """Heavy duck canvas, taped seams, roped grommets and rain staining."""
    w = _weave(c, 120, 120, PLAIN, slub=.4, k=1)[0]
    x, y, i, j = _cell(c, 2, 2)
    dseam = np.minimum(np.abs(np.abs(x) - .5), 9) / 2
    tape = smooth(.05, .047, dseam)
    st = (np.abs(dseam - .038) < .003) * (np.abs(((c.v * 70) % 1) - .5) < .32)
    gy = _wrap(c.v * 6 + .2) / 6
    r = np.sqrt(dseam ** 2 + gy ** 2)
    ring = _dome((r - .021) / .008)
    hole = smooth(.015, .013, r)
    strain = np.exp(-(r / .07)) * (.5 + .5 * np.cos(np.arctan2(gy, dseam) * 12))
    sag = c.fbm(3, oct=4, k=2)
    tide = c.fbm(3, oct=6, k=3)
    line = np.exp(-((tide - .08) / .012) ** 2) + .6 * np.exp(-((tide - .19) / .01) ** 2)
    base = _tone(c, "8c7a58", "b0a078", 4) * (.7 + .35 * w)[..., None]
    base = mix(base, rgb("5a4c34"), smooth(.08, .3, tide) * .4 + _cl(line) * .4)
    base = mix(base, base * .86, tape)
    base = mix(base, rgb("d8c8a0"), st * .9)
    mild = smooth(.25, .1, c.worley(50, k=4)[0]) * smooth(.1, .35, c.fbm(4, k=5))
    base = mix(base, rgb("38362c"), mild * .7)
    m = smooth(.05, .3, ring)
    base = mix(base, rgb("b89858") * (.6 + .5 * ring)[..., None], m)
    base = mix(base, rgb("201a12"), hole)
    h = .35 + .08 * sag + .1 * w + .1 * tape + .04 * st + .06 * strain + .22 * ring - .25 * hole
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.92 - .5 * m), metal=m.astype(F), ids=_cl(tape * .5 + m))


def fab_moth_eaten(c):
    """Felted old cloak: pills, thin patches, grazed holes with bare threads."""
    n = c.fbm(5, oct=5, k=1)
    f1, _, cid, _, _ = c.worley(8, k=2, u=c.u + .02 * c.fbm(14, k=3), v=c.v + .02 * c.fbm(14, k=4))
    R = .16 + .24 * cid
    hole = smooth(.02, -.02, f1 - R) * (cid > .5)
    graze = smooth(.16, .0, f1 - R) * (cid > .5)
    w = _weave(c, 100, 100, PLAIN, slub=.4, k=5, gap=.7)[0]
    nap = c.scatter_scratches(15000, .014, .0006, k=6)
    p = c.worley(44, k=7)
    pill = _dome(p[0] / (.2 + .16 * p[2])) * (p[2] > .74) * (1 - graze)
    bare = _cl(graze - hole)
    strands = c.scatter_scratches(3000, .05, .0008, angle=0, spread=.15, k=8) * hole * (f1 > R * .45)
    h = .3 + .12 * n + .15 * nap * (1 - bare) - .1 * bare + .1 * w * bare + .3 * pill - .25 * hole + .25 * strands
    op = _cl(1 - hole * (1 - smooth(.1, .4, strands)))
    op = np.where((bare > .3) & (w < .12), .35, op)
    base = _tone(c, "3a3640", "5c5460", 5) * (.75 + .5 * nap)[..., None]
    base = mix(base, rgb("887c78") * (.6 + .5 * w)[..., None], bare * .8)
    base = mix(base, rgb("847a80"), pill * .6)
    dust = smooth(.05, .45, c.fbm(3, oct=6, k=9))
    base = mix(base, rgb("8a7c64"), dust * .35)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .96), opacity=op, ids=_cl(graze))


def fab_kilim(c):
    """Slit tapestry: stepped medallions, weft-faced ribs, real slits at colour steps."""
    n = 48
    gx, gy = np.floor(c.u * n).astype(int), np.floor(c.v * n * 2).astype(int) // 2
    a, b = np.abs(gx % 24 - 11.5), np.abs(gy % 24 - 11.5)
    A, B_ = np.floor(a / 2), np.floor(b / 2)
    d = A + B_
    idx = np.select([d < 2, d < 4, d < 5, d == 7, (d > 8) & ((A + B_) % 2 == 0)], [1, 2, 3, 4, 3], 0).astype(int)
    left = np.roll(idx, 1, 1)
    slit = c.blur(((idx != left) * (np.roll(gx, 1, 1) != gx)).astype(F), .0012) * 5
    warp = _dome(((c.u * n * 2) % 1 - .5) / .62)
    pick = _dome(((c.v * n * 5) % 1 - .5) / .6)
    bump = .55 + .45 * np.cos(np.pi * (np.floor(c.v * n * 5) % 2 + c.u * n * 4))
    rib = warp * .55 + pick * bump * .4
    pal = np.stack([rgb(k) for k in ("8a2a20", "e0cfa4", "20405a", "c8883a", "3c5a3c")])
    abr = c.rng(1).uniform(.84, 1.12, (n * 5, 5)).astype(F)[np.floor(c.v * n * 5).astype(int), idx]
    base = pal[idx] * (abr * (.42 + .62 * rib) + .1 * c.noise(260, k=2))[..., None]
    base = mix(base, rgb("241810"), _cl(slit) * .85)
    base = mix(base, rgb("a89878"), smooth(.05, .45, c.fbm(3, oct=6, k=3)) * .3)
    return dict(height=_cl(.15 + .65 * rib - .3 * _cl(slit)), base=_cl(base), rough=np.full_like(c.u, .94), ids=idx / 4)


def fab_boro(c):
    """Layered indigo mending: many small rags under rows of running stitch."""
    r = c.rng(1)
    h = .15 + .08 * _cloth(c, 130, 2)
    base = _col(c, "26324c") * (.7 + .4 * _cloth(c, 130, 2))[..., None]
    pal = ["1c2844", "34486c", "54708e", "8898a0", "2c3a40", "6c5c48", "b0aa98"]
    st_all = np.zeros_like(c.u)
    w = [_cloth(c, q, 3 + k) for k, q in enumerate((110, 150, 190))]
    for k in range(34):
        x, y, a = r.random(), r.random(), r.normal(0, .13)
        W, H = r.uniform(.06, .17), r.uniform(.06, .17)
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        px, py = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        ed = np.minimum(W - np.abs(px), H - np.abs(py)) + .003 * c.noise(70, k=20)
        m = ed > 0
        ww = w[k % 3]
        col = rgb(pal[r.integers(7)]) * (.62 + .45 * ww)[..., None]
        kind = r.integers(4)
        if kind == 0:
            col = mix(col, rgb("c0c0b4"), (np.abs(_wrap(px * 40)) < .13) * .6)
        elif kind == 1:
            col = mix(col, rgb("c4c4b8"), ((np.abs(_wrap(px * 34)) < .1) | (np.abs(_wrap(py * 34)) < .1)) * .5)
        if r.random() < .75:
            p, q = (px, py) if r.random() < .5 else (py, px)
            row = np.round(p * 62)
            s = (np.abs(p * 62 - row) < .13) * (np.abs(_wrap(q * 38 + .5 * (row % 2))) < .27)
        else:
            s = (np.abs(ed - .009) < .0016) * (np.abs(_wrap((px + py) * 40)) < .3)
        fray = smooth(.006, .0, ed)
        base = np.where(m[..., None], mix(col, rgb("9aa0a0"), fray * .5), base * (1 - .3 * smooth(-.012, 0, ed))[..., None])
        h = np.where(m, .2 + .014 * k + .07 * ww + .03 * smooth(0, .01, ed), h)
        st_all = np.where(m, s, st_all)
    base = mix(base, rgb("dcd8cc"), st_all * .9)
    return dict(height=_cl(h + .05 * st_all), base=_cl(base), rough=np.full_like(c.u, .92), ids=st_all.astype(F))


def fab_leno_mesh(c):
    """Leno gauze: twisted warp pairs locking open hexagonal holes."""
    n = 26
    ph = 2 * np.pi * c.v * n
    x = c.u * n + .37
    col = np.floor(x)
    fx = x % 1 - .5
    sway = .23 * np.cos(ph / 1 + np.pi * (col % 2))
    h = np.zeros_like(c.u)
    for s in (-1, 1):
        d = fx - s * (.5 - np.abs(sway) * .9)
        h = np.maximum(h, _dome(d / .1) * .75)
    tw = _dome((fx - .26 * np.sin(ph)) / .085) * .7
    tw2 = _dome((fx + .26 * np.sin(ph)) / .085) * (.62 + .3 * np.cos(ph))
    h = np.maximum(h, np.maximum(tw, tw2))
    weft = _dome(_wrap(c.v * n + .25) / .1) * .5
    h = np.maximum(h, weft)
    op = smooth(.03, .25, h)
    ply = .5 + .5 * np.sin(2 * np.pi * (c.u * 200 + c.v * 160))
    base = _tone(c, "8c9aa4", "c4ccd0", 4) * (.5 + .5 * h + .1 * ply)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("8a949a"))
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .72), opacity=op * .92, ids=weft)


def fab_burnt(c):
    """Cloth burnt through: char rim, brown scorch halo, ember line."""
    n = c.fbm(3, oct=7, gain=.6, k=1)
    w, _, tone = _weave(c, 125, 125, PLAIN, slub=.4, k=2)
    hole = smooth(.2, .212, n)
    char = smooth(.1, .19, n)
    scorch = smooth(-.12, .12, n)
    ember = np.exp(-((n - .195) / .008) ** 2) * smooth(-.1, .3, c.fbm(12, k=3))
    shrink = c.fbm(30, oct=3, k=4)
    base = _tone(c, "8a8468", "b4ac8a", 5) * (.7 + .35 * w)[..., None]
    base = mix(base, rgb("6a4220") * (.7 + .35 * w)[..., None], scorch * .85)
    base = mix(base, rgb("1c1614") * (.8 + .5 * w)[..., None], char)
    ash = smooth(.1, .4, shrink) * char
    base = mix(base, rgb("8c8680"), ash * .5)
    base = mix(base, rgb("f08028"), _cl(ember))
    base = np.where((hole > .9)[..., None], rgb("3a2a20"), base)
    h = .45 + .12 * w + char * (.12 * shrink + .06) - .3 * hole
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.88 + .08 * char), opacity=1 - hole, emissive=_cl(rgb("ff6a14") * _cl(ember)[..., None]), ids=char)


def fab_frozen(c):
    """Soaked wool frozen stiff: rime crust, clear ice in folds, icicle beads."""
    w = _weave(c, 100, 100, lambda i, j: (i + j) % 4 < 2, slub=.35, k=1)[0]
    fold = c.fbm(4, 2, oct=5, k=2)
    ridge = (1 - np.abs(fold)) ** 5
    ice = smooth(.02, .14, c.fbm(4, oct=6, k=3) - .25 * ridge + .06)
    r = c.rng(4)
    segs = []
    for x, y in r.random((420, 2)):                       # rime needles growing from the ridges
        a = r.random() * 6.28
        for q in range(5):
            segs.append((x, y, x + np.cos(a + q * 1.2566) * .016, y + np.sin(a + q * 1.2566) * .016, .0022, .0004, r.uniform(.5, 1)))
    rime = c.strokes(segs) * smooth(.3, .8, ridge + .5 * c.noise(5, k=5) + .2)
    frac = c.worley(9, k=6, u=c.u + .02 * c.fbm(9, k=7))
    fr = smooth(.035, .0, frac[1] - frac[0]) * ice
    drop = _dome(c.worley(26, k=8)[0] / .24) * (c.worley(26, k=8)[2] > .72)
    h = .3 + .3 * ridge + .1 * w * (1 - ice) + .1 * ice + .2 * rime + .2 * drop
    base = _tone(c, "44506a", "66748e", 5) * (.6 + .45 * w)[..., None]
    base = mix(base, rgb("a8c4d4"), ice * .55)
    base = mix(base, rgb("e8f2f8"), _cl(fr * .8 + smooth(.1, .5, rime)))
    base = mix(base, rgb("c8dce8"), smooth(.1, .5, drop) * .6)
    wet = _cl(np.maximum(ice, smooth(.05, .3, drop)))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.9, .1, wet) + .5 * smooth(.1, .5, rime)), sss=_cl(ice * .4), ids=ice)


def fab_straw_cape(c):
    """Rain cape of rush stems knotted in tiers."""
    rows = 4
    r = c.rng(1)
    segs = []
    for row in range(rows):
        for x in r.random(420):
            L = r.uniform(.85, 1.25) / rows
            y0 = (row + .3) / rows
            lean = r.normal(0, .02)
            segs.append((x, y0, x + lean, y0 + L, .0028, .0016, r.uniform(.35, 1), r.random()))
    tag = np.zeros_like(c.u)
    s = c.strokes(segs, val=tag)
    fy = (c.v * rows - .3) % 1
    x, y = _wrap(c.u * 30), (fy - .035) / .05
    knot = _dome(np.sqrt((x / .46) ** 2 + y ** 2))
    cord = _dome((fy - .035) / .02)
    ply = .5 + .5 * np.sin(2 * np.pi * (c.u * 150 + fy * 14))
    h = np.maximum(.1 + .35 * smooth(0, 1, fy) + .4 * s, .55 * cord + .0)
    h = np.maximum(h, .95 * knot)
    base = ramp(_cl(.7 * tag + .3 * _n01(c, 6, 2)), [(0, "6a6030"), (.5, "b0a05a"), (1, "dccf90")]) * (.35 + .3 * smooth(.0, .3, fy) + .45 * s)[..., None]
    k = smooth(.05, .3, np.maximum(knot, cord))
    base = mix(base, rgb("8a5c34") * (.55 + .35 * np.maximum(knot, cord) + .2 * ply)[..., None], k)
    return dict(height=_cl(h), base=_cl(base), rough=np.full_like(c.u, .84), ids=k)


def fab_tassels(c):
    """Dense tassel trim: bound heads on a braid, skirts of loose silk."""
    nx, ny = 9, 3
    x, y, i, j = _cell(c, nx, ny, .37, .37, False)
    fy = y + .5
    sw = .05 * np.sin(2 * np.pi * (c.rng(1).random((ny, nx)).astype(F)[j, i] + fy * .6)) * fy
    px = x - sw
    half = np.interp(fy, [0, .1, .13, .2, .24, .3, .5, .96, 1], [.02, .03, .2, .23, .13, .24, .36, .42, .4]).astype(F)
    body = smooth(.03, -.02, np.abs(px) - half) * (fy > .1) * (fy < .97 + .03 * c.noise(120, 6, k=2))
    fib = c.fbm(230, 4, oct=3, k=3)
    neck = smooth(.045, .03, np.abs(fy - .24))
    dome = _dome(px / (half + .02))
    braid = smooth(.085, .075, fy) + smooth(.985, .995, fy)
    br = .5 + .5 * np.sin(2 * np.pi * (c.u * 60)) * np.sin(2 * np.pi * (fy * 24))
    bg = _cloth(c, 150, 4)
    h = .1 + .06 * bg + body * (.2 + .5 * dome + .1 * fib) + _cl(braid) * (.4 + .2 * br)
    col = np.stack([rgb("7c1f2c"), rgb("24486a"), rgb("4c6430")])[(i + j) % 3]
    base = _tone(c, "3a2c28", "54423a", 6) * (.7 + .35 * bg)[..., None]
    base = mix(base, col * (.5 + .5 * dome + .4 * fib)[..., None], body)
    base = mix(base, rgb("d8ac54") * (.6 + .3 * dome + .2 * np.sin(fy * 500))[..., None], neck * body)
    base = mix(base, rgb("c89c4c") * (.45 + .6 * br)[..., None], _cl(braid))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.6 - .15 * neck), ids=_cl(body * .5 + braid))


def fab_oilskin(c):
    """Oiled cloth crushed into hard facets, cracked at the creases, beaded rain."""
    wu, wv = c.u + .02 * c.fbm(6, k=1), c.v + .02 * c.fbm(6, k=2)
    h = np.zeros_like(c.u)
    cr = np.zeros_like(c.u)
    for k, n in enumerate((4, 9, 19)):
        f1, f2, cid, dx, dy = c.worley(n, k=3 + k, u=wu, v=wv)
        h = h + (dx * np.cos(cid * 6.28) + dy * np.sin(cid * 6.28)) * (.5, .22, .1)[k]
        cr = np.maximum(cr, smooth((.05, .06, .07)[k], .0, f2 - f1) * (1, .7, .4)[k])
    wear = cr * smooth(-.2, .25, c.fbm(4, oct=5, k=8))
    f = c.worley(34, k=9)
    bead = _dome(f[0] / (.12 + .2 * f[2])) * (f[2] > .55) * smooth(-.05, .2, c.fbm(3, k=10))
    w = _cloth(c, 190, 11)
    H = .42 + .32 * h + .06 * cr + .02 * w + .14 * bead
    base = _tone(c, "4c4420", "70642e", 4) * (.9 + .5 * h + .08 * w)[..., None]
    base = mix(base, rgb("b8a468"), wear * .75)
    base = base * (1 - .15 * smooth(.0, .2, bead) + .25 * smooth(.7, 1, bead))[..., None]
    return dict(height=_cl(H), base=_cl(base), rough=_cl(.26 + .45 * wear - .2 * smooth(.05, .2, bead)), ids=cr)


def fab_star_organza(c):
    """Sheer organza with foil constellations and hair-thin linking lines."""
    r = c.rng(1)
    p = r.random((64, 2))
    foil = np.zeros_like(c.u)
    for k, (x, y) in enumerate(p):
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        d, a = _polar(dx, dy)
        R = r.choice([.009, .014, .024], p=[.5, .35, .15])
        pts = 4 if R < .02 else 8
        star = R * (.28 + .72 * np.abs(np.cos((a + k) * pts / 2)) ** 5)
        foil = np.maximum(foil, smooth(.001, -.001, d - star))
    segs = []
    for k in range(64):
        d = _wrap(p - p[k])
        for q in np.argsort((d ** 2).sum(1))[1:2 + k % 2]:
            segs.append((p[k][0], p[k][1], p[k][0] + d[q][0], p[k][1] + d[q][1], .0012, .0012, .7))
    foil = _cl(foil + smooth(.1, .4, c.strokes(segs)) * .75)
    dust = smooth(.17, .1, c.worley(60, k=2)[0]) * (c.noise(7, k=3) > .1)
    foil = _cl(foil + dust * .8)
    lost = smooth(.25, .3, c.fbm(24, oct=4, k=4))
    foil = foil * (1 - lost)
    w = _weave(c, 180, 180, PLAIN, slub=.08, k=5, gap=.65)[0]
    crisp = (1 - np.abs(c.fbm(3, oct=3, k=6))) ** 14
    base = ramp(_cl(.5 + c.fbm(2, oct=4, k=7)), [(0, "26244e"), (1, "4c3c78")]) * (.75 + .3 * w + .3 * crisp)[..., None]
    base = mix(base, rgb("e8d8a0"), foil)
    return dict(height=_cl(.4 + .1 * w + .2 * crisp + .06 * foil), base=_cl(base), rough=_cl(.46 - .28 * foil), metal=foil.astype(F), opacity=_cl(.42 + .2 * w + .3 * crisp + foil), ids=foil)


def fab_trapunto(c):
    """Corded quilting: raised scroll channels over close stippled ground."""
    field = c.fbm(3, oct=2, k=1)
    lines = np.abs(_wrap(field * 7))
    cord = _dome(lines / .3)
    st = smooth(.035, .015, np.abs(lines - .34))
    ang = c.fbm(3, oct=2, k=2)
    dash = np.abs(_wrap(ang * 60)) < .33
    x, y, i, j = _cell(c, 70, 70, stagger=True)
    stip = _dome(np.sqrt(x * x + y * y) / .42)
    grd = smooth(.3, .42, lines)
    w = _cloth(c, 210, 3)
    h = .2 + .5 * cord - .1 * st + grd * .14 * stip + .04 * w
    base = _tone(c, "9c8296", "c0a8b8", 4) * (.62 + .3 * cord + .12 * stip * grd + .08 * w - .14 * st)[..., None]
    base = mix(base, rgb("f0e4dc"), st * dash * .7)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.5 + .2 * grd), ids=cord)


# ---------------- armour and metal
def met_sunburst(c):
    """Embossed breastplate suns with alternating straight and wavy rays."""
    x, y, i, j = _cell(c, 2, 2, stagger=True)
    r, a = _polar(x, y)
    n = 16
    t = a * n / 6.2832
    k = np.floor(t + .5).astype(int) % n
    wavy = (k % 2 == 0)
    f = _wrap(t + np.where(wavy, .16 * np.sin(r * 44), 0))
    L = np.where(wavy, .46, .39)
    half = .46 * np.clip(1 - (r - .15) / (L - .15), 0, 1) ** .8
    ray = (r > .15) * smooth(.04, -.04, np.abs(f) - half) * _cl(1 - np.abs(f) / (half + .05))
    disc = smooth(.15, .145, r)
    face = _dome(r / .19) * disc
    ring = _dome((r - .15) / .014)
    swirl = smooth(.35, .1, np.abs(np.sin(a * 3 + r * 60))) * disc * smooth(.03, .05, r)
    mat = c.worley(110, k=1)[0]
    bg = (1 - disc) * (1 - smooth(.0, .15, ray))
    h = .25 + .4 * ray + .45 * face + .2 * ring - .05 * swirl - .04 * bg * smooth(.4, .1, mat)
    tar = _cl(bg * .55 + swirl * .5 + smooth(.1, .4, c.fbm(6, oct=6, k=2)) * .3)
    base = _tone(c, "c0923e", "e4bc68", 7)
    base = mix(base, rgb("6e4a24"), tar * .8)
    base = mix(base, rgb("f8e2a4"), _cl(smooth(.55, 1, ray) + smooth(.6, 1, ring)) * .8)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.24 + .35 * tar), metal=np.ones_like(c.u), ids=_cl(ray * 3 + disc))


def met_gothic_tracery(c):
    """Pierced plate of pointed arches and quatrefoils laid over red velvet."""
    x, y, i, j = _cell(c, 4, 3, stagger=False)
    d = np.full_like(c.u, 9.)
    ax = np.abs(x)
    # lancet pair
    for cx in (-.23, .23):
        px, py = np.abs(x - cx), y + .02
        arch = np.where(py > 0, px - .17, np.sqrt((px + .17) ** 2 + (py * .95) ** 2) - .34)
        arch = np.maximum(arch, py - .43)
        d = np.minimum(d, arch)
    qx, qy = ax, y + .36
    quat = np.minimum(np.sqrt((qx - .055) ** 2 + qy ** 2), np.sqrt(qx ** 2 + (np.abs(qy) - .05) ** 2)) - .062
    d = np.minimum(d, quat)
    ex, ey = _wrap(c.u * 4 + .87), y + .4
    d = np.minimum(d, np.sqrt(ex ** 2 + ey ** 2) - .06)
    hole = smooth(.006, -.006, d)
    mould = _dome((d - .035) / .022) * (1 - hole)
    bar = _dome((np.abs(np.abs(y) - .49)) / .03)
    velvet = c.noise(300, k=1)
    fold = c.fbm(4, oct=4, k=2)
    h = mix(.5 + .16 * mould + .14 * bar, .12 + .06 * fold + .03 * velvet, hole)
    grime = smooth(.03, .0, d) * (1 - hole) * .5 + smooth(.05, .4, c.fbm(7, oct=5, k=3)) * .35
    base = _tone(c, "a4a4a8", "cacacc", 6)
    base = mix(base, rgb("5a544c"), _cl(grime))
    base = mix(base, rgb("ececec"), mould * .5 + bar * .3)
    base = mix(base, rgb("7a1a24") * (.75 + .5 * fold + .25 * velvet)[..., None], hole)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.28 + .3 * grime, .92, hole)), metal=(1 - hole).astype(F), ids=hole)


def met_buckled_straps(c):
    """Armour closure sheet: tongued straps, buckles and keeper loops over plate."""
    x, y, i, j = _cell(c, 2, 4)
    gr = _grain(c, 90, 1)
    strap = smooth(.24, .23, np.abs(y))
    stitch = strap * (np.abs(np.abs(y) - .19) < .012) * (np.abs(_wrap(x * 30)) < .3)
    bx, by = np.abs(x + .1), np.abs(y)
    out = np.maximum(bx / .13, by / .36)
    q = (np.clip(bx / .13, 0, 2) ** 5 + np.clip(by / .36, 0, 2) ** 5) ** .2
    buckle = _dome((q - .84) / .16)
    tongue = _dome((y) / .035) * (x > -.21) * (x < .02) * 1.0
    keep = smooth(.035, .03, np.abs(x - .2)) * smooth(.3, .29, np.abs(y))
    holes = np.zeros_like(c.u)
    for hx in (.09, .29, .37):
        holes = np.maximum(holes, smooth(1.1, .8, np.sqrt(((x - hx) / .013) ** 2 + (y / .032) ** 2)))
    riv = _dome(np.sqrt(((x + .36) / .022) ** 2 + (y / .05) ** 2))
    plate_br = c.fbm(3, 200, oct=2, k=2)
    scuff = c.scatter_scratches(300, .05, .0005, k=3)
    sh = smooth(.29, .23, np.abs(y)) * (1 - strap)
    base = _tone(c, "8e949c", "b2b6ba", 4) * (1 + .06 * plate_br - .35 * sh)[..., None]
    base = mix(base, rgb("dcdee0"), scuff * .5)
    lea = _tone(c, "4c2c18", "744628", 7, 61) * (.8 + .25 * gr)[..., None]
    base = mix(base, lea, strap)
    base = mix(base, rgb("ccaa74"), stitch * .9)
    base = mix(base, rgb("1a0e08"), holes * strap)
    base = mix(base, lea * .7, keep)
    m = np.maximum.reduce([smooth(.05, .3, buckle) * (q < 1.02), smooth(.05, .3, tongue), smooth(.05, .3, riv)])
    base = mix(base, _tone(c, "b08c48", "dcb870", 11, 62), m)
    h = .2 + .005 * plate_br + strap * (.15 + .03 * gr) - .1 * holes * strap + .2 * keep + .35 * buckle * (q < 1.02) + .38 * tongue + .25 * riv
    metal = _cl((1 - np.maximum(strap, keep)) + m)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.6, .28 + .1 * scuff, metal)), metal=metal.astype(F), ids=_cl(strap * .5 + m))


def met_roped_borders(c):
    """Turned and roped edges stacked as concentric rounded frames."""
    x, y, i, j = _cell(c, 3, 3, stagger=False)
    q = (np.abs(x) ** 3.2 + np.abs(y) ** 3.2) ** (1 / 3.2)
    a = np.arctan2(y, x)
    rope = np.zeros_like(c.u)
    tw = np.zeros_like(c.u)
    for k, (R, w_, n) in enumerate(((.46, .034, 44), (.33, .03, 32), (.19, .026, 20))):
        t = _dome((q - R) / w_)
        s = .5 + .5 * np.sin(a * n + (q - R) / w_ * 1.7)
        tw = np.where(t > rope, s, tw)
        rope = np.maximum(rope, t)
    fl = np.zeros_like(c.u)
    for R in (.4, .265):
        fl = np.maximum(fl, _dome((q - R) / .022))
    boss = _dome(q / .13)
    brush = c.fbm(3, 160, oct=2, k=1)
    h = .28 + rope * (.35 + .16 * tw) - .12 * fl + .35 * boss
    dirt = _cl(fl * .7 + rope * smooth(.35, .0, tw) * .8)
    base = _tone(c, "8c8c94", "b0b0b6", 5) * (1 + .06 * brush)[..., None]
    base = mix(base, rgb("40382e"), dirt * .75)
    base = mix(base, rgb("e6e4e0"), _cl(rope * smooth(.6, 1, tw) + smooth(.7, 1, boss)) * .7)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.28 + .4 * dirt), metal=(1 - .6 * dirt).astype(F), ids=smooth(.1, .4, rope))


def met_leafmail(c):
    """Elven-style plate: overlapping veined leaves, pale alloy."""
    r = c.rng(1)
    h = np.full_like(c.u, .08)
    vein, tag, rim = np.zeros_like(c.u), np.zeros_like(c.u), np.zeros_like(c.u)
    n, rows = 7, 10
    order = [(j, i) for j in range(rows) for i in range(n)]
    y0 = c.v * rows + .37
    base_j = np.floor(y0).astype(int)
    rnd = r.random((rows, n)).astype(F)
    lean = r.normal(0, .16, (rows, n)).astype(F)
    for dj in (1, 0, -1, -2):
        j = base_j + dj
        X = c.u * n + .37 + .5 * (j % 2)
        i = np.floor(X).astype(int) % n
        dx, dy = X % 1 - .5, (y0 - j) / 2.35 - .1
        dx = dx - lean[j % rows, i] * (dy - .3) * .8
        t = np.clip(dy, 0, 1)
        half = .5 * np.sin(np.pi * t ** .62) ** .85 * (1 - .25 * t)
        m = (np.abs(dx) < half) & (dy > 0) & (dy < 1)
        if dj > 0:
            m &= dy > 0
        v = np.maximum(smooth(.025, .01, np.abs(dx)), .8 * smooth(.14, .05, np.abs(_wrap((dy - np.abs(dx) * .75) * 9))))
        z = .25 + .38 * t + .22 * _cl(1 - np.abs(dx) / (half + 1e-6)) ** .7
        h = np.where(m, z, h)
        vein = np.where(m, v, vein)
        rim = np.where(m, smooth(.05, .015, half - np.abs(dx)), rim)
        tag = np.where(m, rnd[j % rows, i], tag)
    base = ramp(tag, [(0, "a8bcb4"), (.5, "c0d0c8"), (1, "d0d4c4")])
    base = mix(base, rgb("6e8a80"), vein * .6)
    base = mix(base, rgb("f4f8f0"), rim * .7)
    base = base * (.6 + .42 * smooth(.2, .65, h))[..., None]
    return dict(height=_cl(h - .04 * vein), base=_cl(base), rough=_cl(.2 + .18 * vein), metal=np.ones_like(c.u), ids=tag)


def met_spiked_plate(c):
    """Blackened plate with screwed-in spikes on hex washers."""
    x, y, i, j = _cell(c, 5, 6, stagger=True)
    y = y * 5 / 6
    lean = c.rng(1).normal(0, .06, (2, 6, 5)).astype(F)
    px, py = x - lean[0][j, i], y - lean[1][j, i]
    r, a = _polar(x, y)
    hexd = np.maximum(np.abs(x) * .866 + np.abs(y) * .5, np.abs(y))
    wash = smooth(.25, .235, hexd)
    r2 = np.sqrt(px ** 2 + py ** 2)
    spike = _cl(1 - r2 / .185)
    flat = .5 + .5 * np.cos(np.arctan2(py, px) * 4)
    ham = c.worley(28, k=2)[0]
    sc = c.scatter_scratches(700, .05, .0005, k=3)
    h = .18 + .06 * (ham - .4) + .08 * wash + .72 * spike ** .85
    plate = _tone(c, "76767c", "8a8a90", 6)
    plate = mix(plate, rgb("c8c8cc"), sc * .7)
    rust = smooth(.24, .3, hexd) * smooth(.42, .28, hexd) * smooth(-.1, .3, c.fbm(12, oct=5, k=4))
    plate = mix(plate, rgb("78402a"), rust * .8)
    base = mix(plate, rgb("a89478"), wash)
    s = smooth(.0, .1, spike)
    base = mix(base, mix(_col(c, "8e8e94"), rgb("f0f0f0"), smooth(.5, 1, spike)) * (.88 + .16 * flat)[..., None], s)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.5 + .3 * rust, .2, s)), metal=(1 - .8 * rust).astype(F), ids=_cl(wash * .5 + s))


def met_frosted_steel(c):
    """Cold steel with branching frost ferns and frozen condensation."""
    r = c.rng(1)
    segs = []
    def fern(x, y, a, L, w_, depth):
        n = max(4, int(L / .011))
        for k in range(n):
            nx, ny = x + np.cos(a) * L / n, y + np.sin(a) * L / n
            segs.append((x, y, nx, ny, w_ * (1 - .7 * k / n), w_ * (1 - .7 * (k + 1) / n), 1 - .5 * k / n))
            if depth and k > 0:
                for s in (-1, 1):
                    fern(nx, ny, a + s * 1.0, L * .42 * (1 - k / n) + .006, w_ * .6, depth - 1)
            x, y = nx, ny
            a += r.normal(0, .05)
    for x, y in r.random((26, 2)):
        a = r.random() * 6.28
        for _ in range(r.integers(1, 4)):
            fern(x, y, a, r.uniform(.09, .2), .0026, 2)
            a += r.uniform(.8, 1.6)
    f = c.strokes(segs)
    bloom = _cl(c.blur(f, .008) * 1.7)
    grains = smooth(.4, .15, c.worley(150, k=2)[0])
    frost = _cl(smooth(.05, .5, f) + bloom * (.35 + .5 * grains))
    brush = c.fbm(170, 4, oct=3, k=3)
    steel = _tone(c, "7e8a98", "a0acb8", 4) * (1 + .1 * brush)[..., None]
    base = mix(steel, rgb("e4eef6"), frost * .9)
    return dict(height=_cl(.4 + .22 * f + .08 * bloom * grains + .01 * brush), base=_cl(base), rough=_cl(.2 + .05 * brush + .55 * frost), metal=_cl(1 - 1.0 * frost), sss=_cl(frost * .4), ids=frost)


def met_blackened_silver(c):
    """Deep tarnish: iridescent sulphide blooms, fingerprints wiped bright."""
    n = c.fbm(4, oct=7, gain=.58, k=1)
    t = _cl(.5 + 1.25 * n)
    f = c.worley(15, k=2, u=c.u + .03 * c.fbm(9, k=3), v=c.v + .03 * c.fbm(9, k=4))
    spot = smooth(.4, .1, f[0]) * (f[2] > .45)
    t = _cl(t + .3 * spot)
    r = c.rng(5)
    wipe = np.zeros_like(c.u)
    ridge = np.zeros_like(c.u)
    for k in range(9):
        x, y, a = r.random(), r.random(), r.random() * 3.14
        d = _disc(c, x, y, .055, .038, a)
        m = smooth(1.05, .75, d + .12 * c.noise(24, k=6))
        dx, dy = _wrap(c.u - x), _wrap(c.v - y)
        q = np.sqrt((dx * 1.0) ** 2 + (dy + .015) ** 2) + .004 * c.noise(18, k=7)
        ridge = np.where(m > wipe, .5 + .5 * np.sin(q * 900), ridge)
        wipe = np.maximum(wipe, m)
    rub = c.scatter_scratches(1400, .06, .0005, angle=.5, spread=.7, k=8) * smooth(-.1, .3, c.fbm(3, k=9))
    t2 = _cl(t - wipe * (.35 + .35 * ridge) - .3 * rub)
    base = ramp(t2, [(0, "e4e4e0"), (.25, "d8c8a0"), (.42, "b48c6c"), (.56, "8c7c94"), (.7, "747c94"), (1, "606066")])
    return dict(height=_cl(.5 + .02 * t - .01 * rub), base=_cl(base), rough=_cl(.12 + .42 * t2), metal=np.ones_like(c.u), ids=wipe)


def met_twisted_torque(c):
    """Bundled torque rods, each of twisted square wire, crossing in a lattice weave."""
    n = 6
    a, b = (c.u + c.v) * n / 2 + .37, (c.u - c.v) * n / 2 + .12
    fa, fb = a % 1 - .5, b % 1 - .5
    ia, ib = np.floor(a).astype(int), np.floor(b).astype(int)
    over = (ia + ib) % 2 == 0
    def rod(across, along):
        body = _dome(across / .3)
        tw = np.abs(np.sin(np.pi * (along * 7 + across * 2.4)))
        return body * (.72 + .28 * tw), tw
    ra, ta = rod(fa, b)
    rb, tb = rod(fb, a)
    za = ra * (.62 + np.where(over, 1, -1) * .26 * np.cos(np.pi * fb))
    zb = rb * (.62 - np.where(over, 1, -1) * .26 * np.cos(np.pi * fa))
    top = za > zb
    h, tw = np.maximum(za, zb), np.where(top, ta, tb)
    op = smooth(.03, .15, h)
    dirt = smooth(.4, .05, tw) * op
    base = np.where(top[..., None], _tone(c, "d0a04c", "f0cc80", 6), _tone(c, "c4b8a8", "e4dccc", 6, 61))
    base = mix(base, rgb("7a5830"), dirt * .6) * (.6 + .45 * h)[..., None]
    base = np.where((op > .1)[..., None], base, rgb("a88c5c"))
    return dict(height=_cl(h), base=_cl(base), rough=_cl(.2 + .3 * dirt), metal=(op > .1).astype(F), opacity=op, ids=top * 1.0)


def met_tortoise_plates(c):
    """Hexagonal iron plates quilted between cloth and tied with crossed cord."""
    f1, f2, cid, dx, dy = c.worley(6, 6, k=1, jitter=0.0, offset_rows=.5)
    e = f2 - f1
    plate = smooth(.12, .18, e)
    dome = _cl(e / .95) ** .55
    groove = np.exp(-((e - .42) / .035) ** 2)
    r = np.sqrt(dx ** 2 + dy ** 2)
    cross = np.maximum(_dome((dx - dy) / .06), _dome((dx + dy) / .06)) * smooth(.24, .22, r)
    ply = .5 + .5 * np.sin((dx + dy) * 110)
    w = _weave(c, 140, 140, lambda i, j: (i + j) % 4 < 2, slub=.2, k=2)[0]
    st = smooth(.03, .015, np.abs(e - .07)) * (np.abs(_wrap(np.arctan2(dy, dx) * 5)) < .3)
    rust = smooth(.0, .35, c.fbm(9, oct=6, k=3)) * plate
    ham = c.worley(44, k=4)[0]
    h = mix(.15 + .1 * w + .05 * st, .3 + .35 * dome - .07 * groove - .02 * _cl(1 - ham), plate) + .25 * cross
    iron = ramp(cid, [(0, "7e7a78"), (1, "9c9894")])
    iron = mix(iron, rgb("6e3c22"), rust * .6)
    iron = mix(iron, rgb("ccc8c2"), smooth(.17, .2, e) * smooth(.27, .2, e) * .7)
    base = mix(_col(c, "2c3a58") * (.7 + .5 * w)[..., None], iron, plate)
    base = mix(base, rgb("d8d0b8"), st * (1 - plate))
    cm = smooth(.05, .3, cross)
    base = mix(base, rgb("c03c28") * (.6 + .3 * cross + .25 * ply)[..., None], cm)
    metal = plate * (1 - cm) * (1 - .7 * rust)
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.88, .42 + .3 * rust, plate * (1 - cm))), metal=metal.astype(F), ids=_cl(plate * .5 + cm))


def met_punched_tin(c):
    """Lantern tin: punched star and slot pattern, burrs, candle glow behind."""
    x, y, i, j = _cell(c, 3, 3)
    r, a = _polar(x, y)
    d = np.full_like(c.u, 9.)
    for R, n, s, ph in ((.12, 8, .018, 0), (.22, 16, .015, .2), (.4, 28, .013, 0)):
        q = (a + ph) * n / 6.2832
        da = (_wrap(q)) * 6.2832 / n * R
        d = np.minimum(d, np.sqrt((r - R) ** 2 + da ** 2) - s)
    q = _wrap(a * 8 / 6.2832 + .5) * 6.2832 / 8
    lx, ly = r * np.cos(q) - .31, r * np.sin(q)
    d = np.minimum(d, np.maximum(np.abs(ly) * 2.6, np.abs(lx)) - .045)
    d = np.minimum(d, r - .035)
    ex, ey = _wrap(c.u * 3 + .87), _wrap(c.v * 3 + .87)
    d = np.minimum(d, np.abs(ex) + np.abs(ey) - .07)
    hole = smooth(.004, -.004, d)
    burr = np.exp(-((d - .012) / .008) ** 2) * (1 - hole)
    dimple = np.exp(-(np.maximum(d, 0) / .03)) * (1 - hole)
    f = c.worley(8, k=1, u=c.u + .05 * c.fbm(6, k=2), v=c.v + .05 * c.fbm(6, k=3))
    spangle = f[2]
    rust = smooth(.1, .35, c.fbm(7, oct=6, k=4) + .12 * dimple)
    flick = _cl(.65 + .6 * c.fbm(3, oct=3, k=5))
    base = ramp(spangle, [(0, "9ca0a2"), (.5, "b2b6b8"), (1, "c8caca")])
    base = mix(base, rgb("7a4428"), rust * .8)
    base = mix(base, rgb("e4e6e6"), burr * .6)
    base = mix(base, rgb("f0a840"), hole)
    h = .5 - .1 * dimple + .2 * burr - .35 * hole
    em = rgb("ffa030") * (hole * flick + .1 * burr)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.26 + .12 * spangle + .4 * rust, .6, hole)), metal=((1 - hole) * (1 - .8 * rust)).astype(F), emissive=_cl(em), ids=hole)


def met_crucible_crust(c):
    """Metal just skinning over: wrinkled dross rafts on a still-glowing melt."""
    wu, wv = c.u + .08 * c.fbm(3, oct=4, k=1), c.v + .08 * c.fbm(3, oct=4, k=2)
    f1, f2, cid, dx, dy = c.worley(5, k=3, u=wu, v=wv)
    raft = smooth(.05, .16, f2 - f1 + .06 * c.fbm(20, k=4))
    wr = np.sin((dx * np.cos(cid * 6.28) + dy * np.sin(cid * 6.28)) * 60 + 9 * c.fbm(6, oct=3, k=5))
    dross = smooth(.1, .3, c.fbm(11, oct=6, k=6)) * raft
    heat = _cl(1 - (f2 - f1) / .3) ** 2
    melt = _cl(.7 + .6 * c.fbm(5, oct=4, k=7, u=wv, v=wu))
    skin = _tone(c, "8a8480", "aca6a0", 6) * (1 + .1 * wr)[..., None]
    skin = mix(skin, rgb("a8705c"), heat * .6)
    skin = mix(skin, rgb("6a5c50"), dross * .7)
    hot = ramp(melt, [(0, "d8461a"), (.5, "f89030"), (1, "ffe89a")])
    base = mix(hot, skin, raft)
    h = .2 + raft * (.3 + .05 * wr + .12 * dross) + .02 * melt
    em = hot * ((1 - raft) * (.7 + .4 * melt) + raft * heat * .16)[..., None]
    return dict(height=_cl(h), base=_cl(base), rough=_cl(mix(.12, .4 + .35 * dross, raft)), metal=(raft * (1 - .7 * dross)).astype(F), emissive=_cl(em), ids=raft)
