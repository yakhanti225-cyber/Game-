"""Batch 01: one Common-tier starter weapon per class (12). Each has its own
construction; nothing is a recolour or rescale of another."""
import math
from ffkit import *

PI = math.pi


def _thin(parts, **fill):
    """Mass factors: distal taper, fullers and tang bores the solid mesh ignores."""
    for p in parts:
        p.fill = fill.get(p.name, 1.0)
    return parts


def pommel_wheel(z, r, mat="MET01"):
    """Disc pommel on the flat of the hilt (axis = Y), with raised centre."""
    prof = [(-0.0150, 0.004), (-0.0140, r*0.45), (-0.0095, r*0.52), (-0.0090, r*0.95),
            (-0.0050, r), (0.0050, r), (0.0090, r*0.95), (0.0095, r*0.52),
            (0.0140, r*0.45), (0.0150, 0.004)]

    def ring(u):
        i = min(int(u), len(prof)-2)
        t = u - i
        y = prof[i][0]*(1-t) + prof[i+1][0]*t
        rr = prof[i][1]*(1-t) + prof[i+1][1]*t
        return [(rr*math.cos(2*PI*k/24), y, z + rr*math.sin(2*PI*k/24)) for k in range(24)]
    return Part("pommel", mat, list(range(len(prof))), ring, disp=hammered(0.0003, 90), sub=(3, 3))


def cross(z, span, h, t, droop=0.0, flare=1.25, mat="MET01", name="guard"):
    """Cross-guard: loft along X, thick at the centre, flared tips."""
    def ring(x):
        s = abs(x)/(span/2)
        k = 1 - 0.45*math.sin(PI*min(s, 1)*0.9)
        if s > 0.9:
            k *= flare
        if s < 0.18:
            k = 1.35
        hh, tt, zc = h*k/2, t*k/2, z - droop*s*s
        c = 0.35
        return [(x, tt, zc - hh*c), (x, tt, zc + hh*c), (x, tt*c, zc + hh),
                (x, -tt*c, zc + hh), (x, -tt, zc + hh*c), (x, -tt, zc - hh*c),
                (x, -tt*c, zc - hh), (x, tt*c, zc - hh)]
    xs = [-1, -0.97, -0.9, -0.75, -0.55, -0.35, -0.18, -0.15, 0, 0.15, 0.18,
          0.35, 0.55, 0.75, 0.9, 0.97, 1]
    return Part(name, mat, [x*span/2 for x in xs], ring, disp=hammered(0.0004, 80), sub=(4, 4))


def collar(name, z0, z1, rx, ry, mat="MET01", cx=0.0):
    def ring(z):
        e = 1.0 if z0 + 0.002 < z < z1 - 0.002 else 0.9
        return ellipse(cx, 0, z, rx*e, ry*e, 20)
    return Part(name, mat, [z0, z0+0.0025, z1-0.0025, z1], ring, sub=(3, 3),
                disp=hammered(0.00025, 120))


def arming_sword():
    g = 0.062
    return _thin([blade("blade", "MET01", [(g, -.028, .028, .0035), (.20, -.0255, .0255, .0032),
                  (.50, -.022, .022, .0027), (.68, -.018, .018, .0022), (.76, -.010, .010, .0016),
                  (.80, -.0004, .0004, .0004)], fuller=(g+.01, .52, .55), disp=hammered(.00018, 45)),
            cross(.055, .17, .020, .018),
            grip("grip", "LEA01", -.050, .047, .0150, .0125, waist=.07, pattern=wrap(.011)),
            collar("ferrule", -.058, -.047, .0165, .0140),
            pommel_wheel(-.085, .028)], blade=.72, pommel=.55)


def falchion_longsword():
    """European: two-hand longsword, diamond section, long ricasso, waisted grip."""
    g = .150
    return _thin([blade("blade", "MET02", [(g, -.022, .022, .0042), (.24, -.022, .022, .0042),
                  (.26, -.027, .027, .0040), (.60, -.022, .022, .0034), (.92, -.014, .014, .0028),
                  (1.04, -.006, .006, .0020), (1.08, -.0004, .0004, .0004)]),
            cross(.138, .25, .022, .020, droop=.012, flare=1.45),
            collar("collar_hi", .112, .126, .0165, .0138, "MET01"),
            grip("grip_upper", "LEA01", .010, .112, .0150, .0124, swell=.10, pattern=wrap(.010)),
            collar("riser", -.004, .010, .0172, .0145),
            grip("grip_lower", "LEA01", -.095, -.004, .0128, .0108, swell=.16, pattern=wrap(.014, .0008, -1)),
            lathe("pommel", "MET01", [(-.155, .006), (-.150, .017), (-.132, .025), (-.112, .019),
                  (-.098, .012), (-.094, .014)], n=8, sq=.72, disp=hammered(.0003, 90))], blade=.68, pommel=.7)


def rune_sword():
    """Spellblade: leaf blade, forked guard cradling a small mana shard."""
    g = .075
    parts = [blade("blade", "MET01", [(g, -.017, .017, .0050), (.16, -.015, .015, .0044),
                   (.34, -.027, .027, .0038), (.46, -.031, .031, .0032), (.58, -.022, .022, .0026),
                   (.68, -.0004, .0004, .0004)], fuller=(.10, .50, .75), disp=hammered(.00015, 50)),
             lathe("rune_inlay", "MAG02", [(.095, .0006), (.11, .0062), (.44, .0045), (.47, .0006)],
                   n=8, sq=.30),
             grip("grip", "LEA02", -.055, .040, .0148, .0122, waist=.10, pattern=wrap(.009, .0009)),
             collar("ferrule_lo", -.064, -.052, .0165, .0138),
             collar("ferrule_hi", .037, .048, .0170, .0145),
             lathe("shard", "MAG01", [(.047, .002), (.057, .0095), (.066, .0098), (.078, .003)],
                   n=6, sq=.8),
             lathe("pommel", "MET01", [(-.108, .002), (-.096, .011), (-.082, .017), (-.070, .010),
                   (-.062, .013)], n=6, sq=.75, disp=hammered(.0003, 90))]
    for s in (-1, 1):
        parts.append(tube("prong%d" % s, "MET01",
                     lambda t, s=s: (s*(.008 + .050*math.sin(t*PI*.62)), 0, .046 + .062*t*t),
                     lambda t: .0085*(1-t) + .0018, n=8, stations=14, squash=.75,
                     disp=hammered(.0003, 90), sub=(3, 3)))
    return parts


def katana():
    """Uchigatana-like: curved single edge, mokko guard, cross-braided grip."""
    g = .140

    def bend(z):
        return -.020*((z - .42)/.42)**2 + .016     # sori, bows toward the back

    zs = [g, .25, .35, .45, .55, .65, .74, .80, .835, .858, .870]
    keys = []
    for z in zs:
        t = (z - g)/(.87 - g)
        w = .031 - .009*t
        th = .0036 - .0014*t
        edge = bend(z) + w/2
        back = bend(z) - w/2
        if z == .835:
            edge = back + w*.80
        if z == .858:
            edge = back + w*.48
        if z == .870:
            edge = back + .0006
            th = .0004
        keys.append((z, back, edge, th))

    def hamon_uv(u, p, along):       # texture v=0 at the cutting edge
        back, edge, _ = interp(keys, p.z)
        t = (p.x - back)/max(edge - back, 1e-5)
        return (p.z, (1 - t)*0.075 + 0.004)

    def tsuba_ring(y):
        out = []
        k = 1.0 if abs(y) < .0025 else .9
        for i in range(32):
            a = 2*PI*i/32
            r = (.038 + .0035*math.cos(4*a))*k
            out.append((r*math.cos(a) + bend(g), r*.93*math.sin(a), .132 + y))
        return out
    return _thin([blade("blade", "WPN02", keys, ridge=.42, tex=hamon_uv),
            Part("tsuba", "MET01", [-.004, -.0025, .0025, .004], tsuba_ring, sub=(3, 3),
                 disp=hammered(.0004, 100)),
            collar("habaki", .136, .165, .0185, .0062, "MET01", cx=bend(.15)),
            collar("fuchi", .113, .128, .0185, .0138, cx=bend(g)*.8),
            grip("tsuka", "WPN03", -.105, .113, .0168, .0122, waist=.05, pattern=crosswrap(),
                 cx=lambda z: bend(g)*.8*(z+.105)/.218),
            lathe("kashira", "MET01", [(-.122, .004), (-.119, .0155), (-.104, .0178)], sq=.74)], blade=.8, tsuba=.7)


def rogue_dagger():
    """Baselard-like: single edge, stepped spine, bare tang with riveted scales."""
    g = .050
    parts = [blade("blade", "MET01", [(g, -.014, .022, .0032), (.12, -.012, .021, .0030),
                   (.18, -.012, .025, .0028), (.215, -.012, .027, .0026), (.222, -.004, .027, .0024),
                   (.26, -.001, .022, .0018), (.295, .0106, .0112, .0004)], ridge=.38,
                   disp=hammered(.0003, 55)),
             cross(.046, .066, .010, .015, droop=-.004, flare=1.1),
             grip("grip", "LEA02", -.055, .042, .0140, .0095, waist=.12, pattern=wrap(.008, .0007)),
             tube("ring_pommel", "MET01",
                  lambda t: (.015*math.sin(2*PI*t), 0, -.074 + .016*math.cos(2*PI*t)),
                  lambda t: .0042, n=8, stations=20, disp=hammered(.0002, 130), sub=(3, 3), cap=False)]
    return parts


def mage_staff():
    """Knotted rootwood staff; three roots grow round an uncut crystal."""
    def shaft(t):
        z = -.80 + 1.38*t
        return (.010*math.sin(z*5.1) + .004*math.sin(z*13), .008*math.sin(z*4.0 + 1), z)

    def radius(t):
        knot = sum(.0055*math.exp(-((t - c)/.018)**2) for c in (.21, .47, .78))
        return .0135 + .0055*t + knot
    parts = [tube("shaft", "WOD02", shaft, radius, n=12, stations=60, disp=grain(.0009, 150)),
             lathe("ferrule", "MET01", [(-.865, .003), (-.845, .010), (-.800, .0158), (-.780, .0158)],
                   disp=hammered(.0004, 80)),
             grip("handwrap", "LEA01", -.070, .075, .0188, .0188, waist=.03, pattern=wrap(.016, .0012),
                  cx=lambda z: .010*math.sin(z*5.1) + .004*math.sin(z*13)),
             lathe("crystal", "MAG01", [(.630, .002), (.665, .027), (.720, .031), (.790, .002)], n=6)]
    top = V(shaft(1.0))
    for i, (h, reach) in enumerate(((.225, .060), (.185, .052), (.140, .047))):
        a = 2*PI*i/3 + .4

        def path(t, a=a, h=h, reach=reach):
            r = reach*math.sin(PI*min(t*.95, 1)) + .012*(1 - t)
            return (top.x*(1-t) + r*math.cos(a + .7*t), top.y*(1-t) + r*math.sin(a + .7*t),
                    .555 + h*t)
        parts.append(tube("root%d" % i, "WOD02", path, lambda t: .0125*(1-t)**.8 + .0022, n=9,
                          stations=24, disp=grain(.0007, 200), sub=(4, 4)))
    parts.append(tube("binding", "LEA01",
                      lambda t: (top.x + .0215*math.cos(t*PI*7), top.y + .0215*math.sin(t*PI*7),
                                 .530 + .040*t), lambda t: .0032, n=6, stations=60, sub=(2, 2)))
    return parts


def healer_scepter():
    """Ash rod with an open iron loop and three small chime rings, no blade."""
    parts = [lathe("rod", "WOD02", [(-.190, .0105), (-.10, .0122), (.0, .0128), (.16, .0110),
                   (.255, .0120)], n=14, disp=grain(.0005, 220), sub=(8, 3)),
             grip("wrap", "FAB01", -.060, .060, .0142, .0142, pattern=wrap(.013, .0008)),
             lathe("cap", "MET01", [(-.212, .003), (-.203, .0145), (-.188, .0135), (-.180, .0112)]),
             lathe("socket", "MET01", [(.240, .0128), (.252, .0165), (.268, .0120), (.292, .0085)],
                   disp=hammered(.0003, 110)),
             tube("loop", "MET01",
                  lambda t: (.062*math.sin(2*PI*t), 0, .352 - .064*math.cos(2*PI*t)*(1 + .12*math.cos(2*PI*t))),
                  lambda t: .0062 + .0018*math.cos(4*PI*t), n=10, stations=40,
                  disp=hammered(.0003, 100), sub=(4, 3), cap=False),
             lathe("seed", "MAG01", [(.335, .001), (.348, .012), (.362, .012), (.378, .001)], n=8),
             tube("stem", "MET01", lambda t: (0, 0, .29 + .048*t), lambda t: .0032, n=6, stations=4)]
    for i, x in enumerate((-.034, 0.0, .034)):
        zc = .398 if x == 0 else .384
        parts.append(tube("chime%d" % i, "MET01",
                          lambda t, x=x, zc=zc: (x + .0125*math.sin(2*PI*t), .0062*math.cos(2*PI*t)*0,
                                                 zc + .0125*math.cos(2*PI*t)),
                          lambda t: .0024, n=6, stations=18, sub=(2, 2), cap=False))
    return parts


def chef_cleaver():
    """Kitchen cleaver: rectangular blade, hanging hole boss, wooden scales."""
    g = .060
    return [blade("blade", "MET01", [(g, -.010, .016, .0022), (.085, -.016, .062, .0026),
                  (.11, -.018, .078, .0026), (.20, -.019, .083, .0025), (.245, -.017, .080, .0022),
                  (.258, -.008, .070, .0012)], ridge=.22, disp=hammered(.0002, 70)),
            collar("bolster", .047, .064, .0155, .0105),
            grip("handle", "WOD01", -.062, .047, .0158, .0105, waist=.06, swell=.08,
                 pattern=grain(.0003, 300)),
            lathe("butt", "MET01", [(-.078, .004), (-.072, .0135), (-.060, .0150)], sq=.68),
            rivet("pin_a", "MET01", (0, .0102, -.035), (0, 1, 0), .0042),
            rivet("pin_b", "MET01", (0, .0102, .022), (0, 1, 0), .0042),
            rivet("pin_c", "MET01", (0, -.0102, -.035), (0, -1, 0), .0042),
            rivet("pin_d", "MET01", (0, -.0102, .022), (0, -1, 0), .0042),
            tube("hang_eye", "MET01",
                 lambda t: (.058 + .009*math.cos(2*PI*t), 0, .232 + .009*math.sin(2*PI*t)),
                 lambda t: .0030, n=6, stations=16, sub=(2, 2), cap=False)]


def _bow(prefix, half, belly, recurve, width, thick):
    """Limb centreline in the X/Z plane; string lies on the +X side."""
    def limb(t):               # t 0..1 from lower tip to upper tip
        s = 2*t - 1
        z = half*s
        x = belly*(abs(s)**1.8) - recurve*max(0.0, (abs(s) - .72)/.28)**2
        return (x, 0, z)

    def rad(t):
        s = abs(2*t - 1)
        return width*(1 - .62*s**1.5)

    def back_belly(u, p, along):   # sapwood on the back (-X), heartwood on belly
        x = limb((p.z/half + 1)/2)[0]
        return (p.z, .19 - (p.x - x + thick)*2.6)
    return limb, rad, back_belly


def hunter_bow():
    """Yew self-bow: D section, horn-free wooden nocks bound with cord."""
    limb, rad, bb = _bow("b", .78, .150, 0.0, .0185, .012)
    tip = limb(.012)[0]
    parts = [tube("limbs", "WOD02", limb, rad, n=14, stations=64, squash=.66, tex=bb,
                  disp=grain(.00045, 200), sub=(4, 4)),
             grip("handle", "LEA01", -.065, .065, .0155, .0215, waist=.06, pattern=wrap(.011)),
             tube("string", "FAB01", lambda t: (tip + .002, 0, -.762 + 1.524*t),
                  lambda t: .0017 + .0006*(abs(t - .5) < .045), n=6, stations=40, sub=(2, 2))]
    for s in (-1, 1):
        parts.append(tube("nock%d" % s, "LEA02", lambda t, s=s: limb(.5 + s*(.468 + .022*t)),
                          lambda t: .0105 - .001*t, n=10, stations=6, squash=.8, disp=wrap(.004, .0006),
                          sub=(5, 3)))
    return parts


def arcane_bow():
    """Recurve with iron riser and two set crystals."""
    limb, rad, bb = _bow("a", .64, .140, .115, .0235, .010)
    tip = limb(.040)[0]
    parts = [tube("limbs", "WOD02", limb, rad, n=10, stations=72, squash=.45, tex=bb,
                  disp=grain(.0003, 260), sub=(4, 4)),
             grip("handle", "LEA02", -.060, .060, .0165, .0200, waist=.10, pattern=wrap(.009, .0008)),
             tube("string", "FAB01", lambda t: (tip + .010, 0, -.60 + 1.20*t),
                  lambda t: .0015, n=6, stations=40, sub=(2, 2))]
    for s in (-1, 1):
        parts += [tube("riser%d" % s, "MET01", lambda t, s=s: limb(.5 + s*(.044 + .060*t)),
                       lambda t: .0250 - .006*t + .003*math.sin(PI*t*3)**2, n=8, stations=12,
                       squash=.62, disp=hammered(.0004, 90), sub=(4, 4)),
                  lathe("gem%d" % s, "MAG01", [(-.016, .001), (-.006, .0085), (.006, .0085), (.016, .001)],
                        n=6, z0=s*.105, sq=2.3),
                  tube("tipbind%d" % s, "MET01", lambda t, s=s: limb(.5 + s*(.452 + .020*t)),
                       lambda t: .0110, n=8, stations=4, squash=.6, sub=(3, 3))]
        parts[-2].ring = (lambda f, dx: (lambda u: [(x + dx, y, z) for x, y, z in f(u)]))(
            parts[-2].ring, limb(.5 + s*.082)[0])
    for p in parts:
        if p.name.startswith("riser"):
            p.fill = .35
    return parts


def knuckles():
    """Brawler: forged bar over four fingers, palm swell, leather-wrapped."""
    def bar_path(t):
        x = -.052 + .104*t
        return (x, 0, .034 + .006*math.sin(PI*t))
    parts = [tube("palm_bar", "LEA01",
                  lambda t: (-.044 + .088*t, 0, -.020 - .008*math.sin(PI*t)),
                  lambda t: .0105 + .0025*math.sin(PI*t), n=12, stations=24, squash=.8,
                  disp=wrap(.009, .0009), sub=(6, 4)),
             tube("end_l", "MET01", lambda t: (-.050 - .010*math.sin(PI*t), 0, -.022 + .056*t),
                  lambda t: .0078, n=10, stations=16, disp=hammered(.0004, 100), sub=(4, 3)),
             tube("end_r", "MET01", lambda t: (.050 + .010*math.sin(PI*t), 0, -.022 + .056*t),
                  lambda t: .0078, n=10, stations=16, disp=hammered(.0004, 100), sub=(4, 3)),
             tube("palm_core", "MET01", lambda t: (-.052 + .104*t, 0, -.022), lambda t: .006,
                  n=8, stations=8, sub=(3, 3))]
    centres = [-.0375, -.0125, .0125, .0375]
    for i, x in enumerate(centres):
        parts.append(tube("ring%d" % i, "MET01",
                          lambda t, x=x: (x + .0135*math.cos(2*PI*t), 0, .020 + .0135*math.sin(2*PI*t)),
                          lambda t: .0050 + .0016*max(0.0, math.sin(2*PI*t))**4, n=8, stations=24,
                          side=(0, 1, 0), disp=hammered(.0003, 130), sub=(3, 3), cap=False))
    return parts


def heater_shield():
    """Tank: curved plank heater shield, iron rim, boss, rivets, arm straps.
    Face is +Y. Origin = hand grip behind the face."""
    top, bot, hw = .36, -.46, .29

    def half_w(z):
        if z > .02:
            return hw*(1 - .03*((z - .02)/(top - .02))**2)
        t = (.02 - z)/(.02 - bot)
        return max(.004, hw*(1 - t**1.9))

    def face_y(x):
        return .085 - .95*x*x

    def board(x_extra, zc):
        return face_y(x_extra)

    def board(i):
        """One plank, clipped to the heater outline, with a narrow open joint."""
        x0, x1 = -hw + i*2*hw/5 + .0012, -hw + (i + 1)*2*hw/5 - .0012
        inner = 0.0 if x0 < 0 < x1 else min(abs(x0), abs(x1))
        lo = bot
        while half_w(lo) < inner + .012:
            lo += .002

        def ring(z):
            w = half_w(z)
            a, b = max(x0, -w), min(x1, w)
            xs = [a + (b - a)*k/3 for k in range(4)]
            front = [(x, face_y(x), z) for x in xs]
            return front + [(x, y - .018, z) for x, y, z in front[::-1]]
        zs = [lo + (top - lo)*k/22 for k in range(23)]
        return Part("board%d" % i, "WOD02", zs, ring, disp=grain(.0009, 90), sub=(8, 8),
                    tex=lambda u, p, al, x0=x0, i=i: (p.z + .083*i, .012 + (p.x - x0)*.8 + .006*(i % 3)))
    parts = [board(i) for i in range(5)]

    def outline(t):
        if t < .5:
            z = top + (bot - top)*(t*2)
            x = half_w(z)
        else:
            z = bot + (top - bot)*((t - .5)*2)
            x = -half_w(z)
        return (x, face_y(x) - .009, z)
    for name, a, b in (("rim_r", 0.0, .5), ("rim_l", .5, 1.0)):
        parts.append(tube(name, "MET04", lambda t, a=a, b=b: outline(a + (b - a)*t), lambda t: .0135,
                          n=10, stations=44, squash=.8, side=(0, 1, 0),
                          disp=hammered(.0009, 45), sub=(3, 3)))
    parts.append(tube("rim_top", "MET04", lambda t: (-half_w(top) + 2*half_w(top)*t,
                      face_y(-half_w(top) + 2*half_w(top)*t) - .009, top), lambda t: .0135,
                      n=10, stations=28, squash=.8, side=(0, 0, 1), disp=hammered(.0009, 45), sub=(3, 3)))

    def boss_ring(u):
        prof = [(0, .082), (.006, .080), (.007, .060), (.030, .050), (.046, .030), (.052, .003)]
        i = min(int(u), len(prof) - 2)
        t = u - i
        d = prof[i][0]*(1-t) + prof[i+1][0]*t
        r = prof[i][1]*(1-t) + prof[i+1][1]*t
        out = []
        for k in range(24):
            x, z = r*math.cos(2*PI*k/24), r*math.sin(2*PI*k/24)
            out.append((x, face_y(x) + d - .001, z + .03))
        return out
    parts.append(Part("boss", "MET04", [0, 1, 2, 3, 4, 5], boss_ring, sub=(4, 3), disp=hammered(.0007, 50)))
    parts[-1].fill = .12
    for p in parts:
        if p.name.startswith("rim"):
            p.fill = .15
    pts = [(.071*math.cos(2*PI*k/6 + .5), .03 + .071*math.sin(2*PI*k/6 + .5)) for k in range(6)]
    pts += [(s*.225, z) for s in (-1, 1) for z in (.30, .17, .04)] + [(0, .325), (0, -.36), (-.11, -.22), (.11, -.22)]
    for i, (x, z) in enumerate(pts):
        lift = .006 if i < 6 else 0.0
        parts.append(rivet("rivet%02d" % i, "MET01", (x, face_y(x) + lift, z), (1.9*x, 1, 0), .0095))
    back = lambda x: face_y(x) - .018
    parts.append(tube("handgrip", "LEA01", lambda t: (-.075 + .15*t, back(-.075 + .15*t) - .004 - .040*math.sin(PI*t), 0.0),
                      lambda t: .013, n=10, stations=20, squash=.75, side=(0, 0, 1), disp=wrap(.012), sub=(5, 3)))
    parts.append(tube("armstrap", "LEA01", lambda t: (-.19 + .20*t, back(-.19 + .20*t) - .004 - .055*math.sin(PI*t), .17),
                      lambda t: .022, n=10, stations=20, squash=.18, side=(0, 0, 1), sub=(3, 3)))
    return parts


# id, key, builder, class (Thai), name, pivot note, tip/socket points, budget tris
ASSETS = [
    ("FF_WPN_001", "Knuckle", knuckles, "นักสู้หมัด", "สนับมือเหล็กตี", 6000),
    ("FF_WPN_002", "ArmingSword", arming_sword, "นักดาบ", "ดาบมือเดียว", 6000),
    ("FF_WPN_003", "RuneSword", rune_sword, "นักดาบเวท", "ดาบเวทใบใบไม้", 6000),
    ("FF_WPN_004", "Katana", katana, "นักดาบคาตานะ", "คาตานะด้ามพัน", 6000),
    ("FF_WPN_005", "Longsword", falchion_longsword, "นักดาบยุโรป", "ดาบยาวสองมือ", 6000),
    ("FF_WPN_006", "Dagger", rogue_dagger, "โจรดาบสั้น", "ดาบสั้นสันบาก", 6000),
    ("FF_WPN_007", "MageStaff", mage_staff, "นักเวท", "คทารากไม้อุ้มผลึก", 9000),
    ("FF_WPN_008", "HealerScepter", healer_scepter, "ฮีลเลอร์", "คทาห่วงกังวาน", 8000),
    ("FF_WPN_009", "Cleaver", chef_cleaver, "เชฟ", "มีดอีโต้ครัว", 5000),
    ("FF_WPN_010", "HunterBow", hunter_bow, "นักธนู", "ธนูยาวไม้ยิว", 7000),
    ("FF_WPN_011", "ArcaneBow", arcane_bow, "นักธนูเวท", "ธนูโค้งกลับฝังผลึก", 8000),
    ("FF_SHD_001", "HeaterShield", heater_shield, "แทงค์", "โล่ไม้หุ้มเหล็ก", 10000),
]
