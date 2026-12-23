#!/usr/bin/env python3
"""Small-detail library: decals (colour+alpha and matching DirectX normal) and tiling detail normals.
Not counted as base materials."""
import os
import numpy as np
from PIL import Image
from ffcore import Ctx, F, smooth, rgb, mix, normal_map

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 512


def wrap(d):
    return (d + .5) % 1 - .5


def dome(d):
    return np.sqrt(np.clip(1 - d * d, 0, 1))


def col(c, a, b, k, f=14):
    return mix(np.broadcast_to(rgb(a), (N, N, 3)).copy(), rgb(b), np.clip(.5 + c.fbm(f, oct=4, k=k), 0, 1))


def stitches(c):
    line = [((i + .15) / 16, y + .014, (i + .75) / 16, y - .014, .011, .011, 1) for i in range(16) for y in (.4, .6)]
    s = c.strokes(line)
    holes = c.strokes([(x, y, x, y, .014, .014, 1) for i in range(16) for y in (.4, .6) for x in ((i + .12) / 16, (i + .78) / 16)])
    a = np.clip(smooth(.05, .3, s) + holes * .8, 0, 1)
    return col(c, "a58c62", "d2bd8e", 1) * (.4 + .6 * np.maximum(s, .15))[..., None], a, .5 + .4 * s - .3 * holes


def rivets(c):
    d = np.sqrt((wrap(c.u * 8) / 8) ** 2 + (c.v - .5) ** 2)
    z = dome(d / .038)
    ring = smooth(.008, .003, np.abs(d - .045))
    return col(c, "6c665e", "bfb8aa", 2) * (.5 + .5 * z)[..., None], np.clip(smooth(.02, .1, z) + ring * .6, 0, 1), .4 + .5 * z - .15 * ring


def cracks(c):
    r = c.rng(3)
    segs = []
    def grow(x, y, a, w, n):
        for s in range(n):
            nx, ny = x + np.cos(a) * .025, y + np.sin(a) * .025
            segs.append((x, y, nx, ny, w, w * .9, 1))
            x, y, w = nx, ny, w * .91
            a += r.normal(0, .45)
            if r.random() < .12 and n > 6:
                grow(x, y, a + r.choice([-1, 1]) * 1.1, w * .7, n // 2)
    for k in range(5):
        grow(.5, .5, k * 1.257 + r.normal(0, .3), .0075, 17)
    s = c.strokes(segs)
    return col(c, "0c0906", "2a2018", 3), smooth(.05, .5, s), .6 - .5 * s


def scratches(c):
    s = c.scatter_scratches(90, .22, .0022, angle=.6, spread=.45, k=4)
    zone = smooth(.48, .16, np.sqrt((c.u - .5) ** 2 + (c.v - .5) ** 2) + .15 * c.fbm(5, k=5))
    a = smooth(.1, .5, s) * zone
    return col(c, "b7b2a8", "e8e4da", 6), a, .6 - .25 * a


def chips(c):
    f1, _, cid, _, _ = c.worley(13, k=7, u=c.u + .025 * c.fbm(20, k=8), v=c.v + .025 * c.fbm(20, k=9))
    zone = smooth(.45, .1, np.sqrt((c.u - .5) ** 2 + (c.v - .5) ** 2) + .2 * c.fbm(4, k=10))
    a = smooth(.42, .34, f1) * (cid > .5) * zone
    return col(c, "6e675c", "a29a8c", 11), a, .65 - .3 * c.blur(a.astype(F), .003)


def rust_streaks(c):
    r = c.rng(12)
    a = np.zeros_like(c.u)
    for x, y, L, w in zip(r.uniform(.1, .9, 14), r.uniform(.06, .25, 14), r.uniform(.25, .7, 14), r.uniform(.012, .035, 14)):
        t = np.clip((c.v - y) / L, 0, 1)
        dx = c.u - x - .012 * c.noise(3, 14, k=13)
        head = np.exp(-((dx / .022) ** 2 + ((c.v - y) / .016) ** 2))
        tail = np.exp(-(dx / (w * (1 - .6 * t))) ** 2) * (c.v > y) * (1 - t)
        a = np.maximum(a, np.maximum(head, tail * .85))
    return col(c, "4a200c", "a8581e", 14, 30), a * (.75 + .3 * c.fbm(40, 8, k=15)), .5 + .03 * a


def soot(c):
    x, y = c.u - .5, c.v - .62
    d = np.sqrt((x * 1.4) ** 2 + (y * np.where(y < 0, .75, 1.6)) ** 2)
    a = smooth(.46, .05, d + .22 * c.fbm(6, 4, oct=6, k=16))
    return col(c, "070605", "241c16", 17), a * .95, np.full_like(c.u, .5)


def moss(c):
    f1, _, cid, _, _ = c.worley(46, k=18)
    zone = smooth(.02, .16, c.fbm(4, oct=6, gain=.65, k=19) + .2 - 1.1 * np.maximum(np.abs(c.u - .5), np.abs(c.v - .5)) + .25)
    tuft = dome(f1 / .75)
    a = np.clip(zone * (.55 + tuft), 0, 1)
    return col(c, "24370f", "73892e", 20, 22) * (.5 + .6 * tuft)[..., None], a, .35 + .4 * tuft * zone


def wax_seal(c):
    x, y = c.u - .5, c.v - .5
    r, a = np.sqrt(x * x + y * y), np.arctan2(y, x)
    edge = .34 + .03 * c.noise(7, k=21) + .012 * np.cos(a * 5)
    body = smooth(.006, -.006, r - edge)
    rim = dome((r - .27) / .06)
    star = smooth(.006, -.006, r - .14 * (.55 + .45 * np.abs(np.cos(3 * a)) ** 3))
    h = body * (.35 + .35 * rim + .22 * star)
    return col(c, "5c0d10", "8e1c1c", 22, 8) * (.8 + .3 * h)[..., None], body, c.blur(h.astype(F), .003)


def splatter(c):
    r = c.rng(23)
    a = np.zeros_like(c.u)
    for i in range(170):
        ang, dist = r.random() * 6.283, abs(r.normal(0, .17))
        x, y = .5 + np.cos(ang) * dist, .5 + np.sin(ang) * dist
        rad = .006 + .05 * r.random() ** 3 * (1 - dist)
        d = np.sqrt((c.u - x) ** 2 + (c.v - y) ** 2) / rad + .3 * c.noise(40, k=24)
        a = np.maximum(a, smooth(1.1, .85, d))
    return col(c, "3a0605", "66100c", 25), a * .95, .5 + .08 * c.blur(a.astype(F), .004)


def buttons(c):
    h, a = np.zeros_like(c.u), np.zeros_like(c.u)
    base = col(c, "7a5a2c", "b89250", 26)
    thread = np.zeros_like(c.u)
    for x, y in ((.3, .3), (.7, .3), (.3, .7), (.7, .7)):
        d = np.sqrt((c.u - x) ** 2 + (c.v - y) ** 2)
        body = smooth(.135, .128, d)
        z = body * (.45 + .35 * dome((d - .105) / .03))
        holes = np.zeros_like(c.u)
        for ox in (-.032, .032):
            for oy in (-.032, .032):
                holes = np.maximum(holes, smooth(.018, .013, np.sqrt((c.u - x - ox) ** 2 + (c.v - y - oy) ** 2)))
        t = c.strokes([(x - .032, y - .032, x + .032, y + .032, .009, .009, .8), (x + .032, y - .032, x - .032, y + .032, .009, .009, .9)])
        h = np.maximum(h, np.maximum(z * (1 - .8 * holes), t))
        a = np.maximum(a, body)
        thread = np.maximum(thread, t)
    base = mix(base, rgb("d8cba6"), smooth(.05, .3, thread))
    return base * (.6 + .5 * h)[..., None], a, h


DECALS = [stitches, rivets, cracks, scratches, chips, rust_streaks, soot, moss, wax_seal, splatter, buttons]


def detail_normals():
    c = Ctx(N, 888)
    g1, g2, _, _, _ = c.worley(36, k=1)
    h1, _, _, _, _ = c.worley(14, k=2, jitter=.3, offset_rows=.5)
    p, _, pid, _, _ = c.worley(48, k=3)
    return dict(
        LeatherGrain=smooth(0, .35, g2 - g1),
        WoodGrain=np.clip(.5 + c.fbm(64, 4, oct=4, k=4), 0, 1),
        RustPit=np.clip(.6 + c.fbm(20, oct=6, gain=.7, k=5) - .5 * smooth(.3, .1, p) * (pid > .5), 0, 1),
        Hammered=np.clip(h1 / .7, 0, 1) ** 2,
        Sand=np.clip(.5 + c.noise(200, k=6), 0, 1),
        Fibre=c.scatter_scratches(3000, .03, .0012, angle=1.57, spread=.4, k=7),
        Scale=np.clip(dome(h1 / .68), 0, 1),
        Scratch=1 - .6 * c.scatter_scratches(500, .1, .0014, k=8),
    )


def main():
    out, shared = os.path.join(ROOT, "textures", "_decals"), os.path.join(ROOT, "textures", "_shared")
    for i, fn in enumerate(DECALS):
        name = "".join(w.title() for w in fn.__name__.split("_"))
        c = Ctx(N, 700 + i)
        base, a, h = fn(c)
        a = np.clip(a, 0, 1)
        rgba = (np.dstack([np.clip(base, 0, 1), a]) * 255 + .5).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(os.path.join(out, f"D_FF_{name}.png"))
        nm = normal_map(np.clip(h, 0, 1).astype(F), 100, 1.5)
        Image.fromarray((nm * 255 + .5).astype(np.uint8)).save(os.path.join(out, f"D_FF_{name}_Normal_DX.png"))
        Image.fromarray(rgba, "RGBA").save(os.path.join(ROOT, "preview", "t", f"decal_{name}.png"))
    for name, h in detail_normals().items():
        nm = normal_map(np.clip(h, 0, 1).astype(F), 20, .15)
        Image.fromarray((nm * 255 + .5).astype(np.uint8)).save(os.path.join(shared, f"T_FF_Detail_{name}_Normal_DX.png"))
    print(len(DECALS), "decals,", len(detail_normals()), "detail normals")


if __name__ == "__main__":
    main()
