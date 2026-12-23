#!/usr/bin/env python3
"""Character overlay layers (RGBA, any skin, any body type). Not counted as base materials."""
import os, json
import numpy as np
from PIL import Image
from ffcore import Ctx, F, smooth, rgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 1024


def save(name, color, alpha):
    a = np.clip(alpha, 0, 1)
    col = np.broadcast_to(color, (N, N, 3)) if np.ndim(color) == 1 else color
    im = Image.fromarray((np.dstack([col, a]) * 255 + .5).astype(np.uint8), "RGBA")
    im.save(os.path.join(ROOT, "textures", "_decals", f"D_FF_{name}.png"))
    im.resize((512, 512), Image.LANCZOS).save(os.path.join(ROOT, "preview", "t", f"decal_{name}.png"))


def main():
    os.makedirs(os.path.join(ROOT, "textures", "_decals"), exist_ok=True)
    c = Ctx(N, 5150)
    r = c.rng(1)

    f1, _, cid, _, _ = c.worley(64, k=2, u=c.u + .006 * c.fbm(50, k=3), v=c.v + .006 * c.fbm(50, k=4))
    zone = np.exp(-((c.v - .5) / .22) ** 2)                     # sun-exposed band
    save("Freckles", rgb("7a4126"), smooth(.3, .12, f1) * (cid > .45) * zone * (.4 + .5 * cid))

    mole = np.zeros_like(c.u)
    for x, y, s in [(.23, .41, .012), (.68, .63, .008), (.55, .28, .005), (.81, .37, .006), (.37, .74, .004)]:
        d = np.sqrt((c.u - x) ** 2 + (c.v - y) ** 2) / s + .25 * c.noise(90, k=5)
        mole = np.maximum(mole, smooth(1.15, .75, d))
    save("Moles", rgb("3d2116"), mole * .92)

    path = [(.3, .3), (.36, .37), (.43, .42), (.5, .5), (.55, .58), (.6, .66)]
    segs = [(*path[i], *path[i + 1], .004 + .003 * (i in (1, 2, 3)), .004, 1) for i in range(5)]
    for x, y in path[1:-1]:                                     # old stitch marks cross the cut
        segs.append((x - .024, y + .018, x + .022, y - .017, .0022, .0012, .7))
    s = c.blur(c.strokes(segs), .0016)
    save("HealedScar", rgb("d8a096"), s * (.65 + .3 * c.fbm(40, k=6)))

    hairs = []
    for x, y in r.random((5200, 2)):
        if y > .45 and r.random() < smooth(.45, .62, y):
            a = 1.57 + (x - .5) * .8 + r.normal(0, .25)
            l = r.uniform(.003, .009)
            hairs.append((x, y, x + np.cos(a) * l, y + np.sin(a) * l, .0011, .0006, r.uniform(.5, 1)))
    st = c.strokes(hairs)
    shadow = smooth(.45, .66, c.v) * .16
    save("Stubble", rgb("241a16"), np.maximum(st * .9, shadow))

    # invented tidal-knot band: three phase-shifted strands with over/under gaps
    ink = np.zeros_like(c.u)
    for k in range(3):
        y = .5 + .085 * np.sin(2 * np.pi * (4 * c.u + k / 3))
        d = np.abs(c.v - y)
        ink = ink * (1 - smooth(.026, .018, d) * (((np.floor(c.u * 24) + k) % 3) == 0))
        ink = np.maximum(ink, smooth(.013, .009, d))
    for y in (.36, .64):
        ink = np.maximum(ink, smooth(.008, .005, np.abs(c.v - y)))
        tri = np.abs((c.u * 32) % 1 - .5)
        ink = np.maximum(ink, ((np.abs(c.v - y - np.sign(y - .5) * .03) < .025 * (1 - 2 * tri))) * 1.0)
    save("Tattoo", rgb("22333c"), c.blur(ink.astype(F), .001) * (.72 + .18 * c.fbm(70, k=7)))

    paint = np.zeros_like(c.u)
    for i, x in enumerate((.36, .47, .58)):                     # three finger drags
        for j in range(26):
            ox = x + r.normal(0, .014)
            paint = c.strokes([(ox, .2 + r.random() * .05 + .03 * i, ox + .09 + r.normal(0, .006),
                                .72 + r.random() * .12, .006, .002, r.uniform(.55, 1))], out=paint)
    paint *= smooth(-.5, .1, c.fbm(60, oct=4, k=8))
    save("WarPaint", rgb("7d1f18"), paint)

    # make-up layers: placed in UV, repositionable on any face, not tied to body type
    lx = (c.u * 2) % 1 - .5
    upper = .5 - .07 * np.cos(np.pi * np.clip(lx / .34, -1, 1) / 2) - .05 * np.clip(lx, 0, None)
    thick = .006 + .018 * smooth(-.2, .34, lx)
    line = smooth(1, .6, np.abs(c.v - upper) / thick) * (np.abs(lx) < .36)
    save("Kohl", rgb("14100f"), line * (.85 + .15 * c.fbm(90, k=9)))
    dx, dy = (c.u * 2) % 1 - .5, c.v - .55
    glow = np.exp(-((dx / .2) ** 2 + (dy / .1) ** 2))
    save("Blush", rgb("b4434a"), glow * .5 * (.85 + .3 * c.fbm(120, k=10)))


if __name__ == "__main__":
    main()
