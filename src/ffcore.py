"""Procedural toolkit. Everything works in tile UV space [0,1) and wraps, so maps tile
by construction and the same recipe renders at 512, 1K, 2K or 4K."""
import numpy as np
from scipy import ndimage

F = np.float32


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    a, b, t = np.asarray(a, F), np.asarray(b, F), np.asarray(t, F)
    if t.ndim == 2 and (a.ndim == 3 or a.shape == (3,) or b.shape == (3,) or b.ndim == 3):
        t = t[..., None]
    return a + (b - a) * t


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], F)


def ramp(x, stops):
    """stops: [(position, 'rrggbb'), ...] applied to a 0..1 field."""
    pos = [p for p, _ in stops]
    cols = np.stack([rgb(c) for _, c in stops])
    return np.stack([np.interp(x, pos, cols[:, i]).astype(F) for i in range(3)], -1)


class Ctx:
    def __init__(self, res, seed):
        self.res, self.seed = res, seed
        a = (np.arange(res, dtype=F) + 0.5) / res
        self.u, self.v = np.meshgrid(a, a)

    def rng(self, k=0):
        return np.random.default_rng(self.seed * 1009 + k)

    # ---- noise ----
    def noise(self, fx, fy=None, k=0, u=None, v=None):
        """Periodic gradient noise, about -1..1."""
        fy = fx if fy is None else fy
        fx, fy = max(1, int(round(fx))), max(1, int(round(fy)))
        ang = self.rng(k + 7).random((fy, fx)).astype(F) * 2 * np.pi
        gx, gy = np.cos(ang), np.sin(ang)
        x = (self.u if u is None else u) * fx
        y = (self.v if v is None else v) * fy
        xi, yi = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        xf, yf = (x - xi).astype(F), (y - yi).astype(F)

        def dot(ox, oy):
            ix, iy = (xi + ox) % fx, (yi + oy) % fy
            return gx[iy, ix] * (xf - ox) + gy[iy, ix] * (yf - oy)

        sx = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
        sy = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        a = dot(0, 0) + (dot(1, 0) - dot(0, 0)) * sx
        b = dot(0, 1) + (dot(1, 1) - dot(0, 1)) * sx
        return ((a + (b - a) * sy) * 1.5).astype(F)

    def fbm(self, fx, fy=None, oct=5, gain=0.5, k=0, u=None, v=None):
        fy = fx if fy is None else fy
        out, amp, tot = 0, 1.0, 0.0
        for o in range(oct):
            if max(fx, fy) * 2 ** o > self.res / 2:
                break
            out = out + amp * self.noise(fx * 2 ** o, fy * 2 ** o, k + o * 31, u, v)
            tot += amp
            amp *= gain
        return (out / tot).astype(F)

    def worley(self, nx, ny=None, k=0, jitter=1.0, u=None, v=None, offset_rows=0.0):
        """Returns f1, f2 (cell units), per-cell random 0..1, dx, dy to the nearest site."""
        ny = nx if ny is None else ny
        r = self.rng(k + 101)
        px = 0.5 + (r.random((ny, nx)) - 0.5) * jitter
        py = 0.5 + (r.random((ny, nx)) - 0.5) * jitter
        ids = r.random((ny, nx)).astype(F)
        x = (self.u if u is None else u) * nx
        y = (self.v if v is None else v) * ny
        yi = np.floor(y).astype(np.int32)
        f1 = np.full(x.shape, 1e9, F)
        f2 = f1.copy()
        cid = np.zeros(x.shape, F)
        bx, by = f1 * 0, f1 * 0
        for oy in (-1, 0, 1):
            cy = yi + oy
            shift = offset_rows * (cy % 2)
            xi = np.floor(x - shift).astype(np.int32)
            for ox in (-1, 0, 1):
                cx = xi + ox
                iy, ix = cy % ny, cx % nx
                dx = (x - (cx + px[iy, ix] + shift)).astype(F)
                dy = (y - (cy + py[iy, ix])).astype(F)
                d = np.sqrt(dx * dx + dy * dy)
                m = d < f1
                f2 = np.where(m, f1, np.minimum(f2, d))
                f1 = np.where(m, d, f1)
                cid = np.where(m, ids[iy, ix], cid)
                bx = np.where(m, dx, bx)
                by = np.where(m, dy, by)
        return f1, f2, cid, bx, by

    # ---- strokes (hair, scratches, fibres, blades of straw) ----
    def strokes(self, segs, out=None, val=None):
        """segs: iterable of (x0,y0,x1,y1,w0,w1,value) in UV. Writes a rounded ridge,
        max-blended. If val (array) is given it receives the per-stroke tag of the top one."""
        n = self.res
        out = np.zeros((n, n), F) if out is None else out
        for s in segs:
            x0, y0, x1, y1, w0, w1, h = s[:7]
            X0, Y0, X1, Y1, W0, W1 = x0 * n, y0 * n, x1 * n, y1 * n, max(w0 * n, .45), max(w1 * n, .35)
            pad = max(W0, W1) + 1
            xs = np.arange(int(min(X0, X1) - pad), int(max(X0, X1) + pad) + 1)
            ys = np.arange(int(min(Y0, Y1) - pad), int(max(Y0, Y1) + pad) + 1)
            xs, ys = xs[:n], ys[:n]
            px = (xs + .5 - X0)[None, :]
            py = (ys + .5 - Y0)[:, None]
            dx, dy = X1 - X0, Y1 - Y0
            t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
            d = np.sqrt((px - t * dx) ** 2 + (py - t * dy) ** 2)
            w = W0 + (W1 - W0) * t
            cov = np.clip(w - d + .5, 0, 1)
            prof = (h * cov * (0.55 + 0.45 * np.sqrt(np.clip(1 - (d / w) ** 2, 0, 1)))).astype(F)
            ix = np.ix_(ys % n, xs % n)
            cur = out[ix]
            top = prof > cur
            out[ix] = np.where(top, prof, cur)
            if val is not None:
                val[ix] = np.where(top, s[7], val[ix])
        return out

    def scatter_scratches(self, count, length, width, angle=None, spread=3.14, k=0, strength=(.3, 1)):
        r = self.rng(k + 55)
        segs = []
        for _ in range(count):
            x, y = r.random(2)
            a = r.random() * 6.283 if angle is None else angle + (r.random() - .5) * spread
            l = length * (0.25 + r.random() ** 2)
            segs.append((x, y, x + np.cos(a) * l, y + np.sin(a) * l,
                         width * (.5 + r.random()), width * .2, strength[0] + r.random() * (strength[1] - strength[0])))
        return self.strokes(segs)

    # ---- filters ----
    def blur(self, a, sigma_uv):
        return ndimage.gaussian_filter(a, max(sigma_uv * self.res, .01), mode="wrap")

    def edge_dist(self, mask):
        """Distance (UV units) inside mask to its border, wrap aware."""
        p = self.res // 4
        m = np.pad(mask, p, mode="wrap")
        return (ndimage.distance_transform_edt(m)[p:-p, p:-p] / self.res).astype(F)


def normal_map(h, tile_mm, height_mm, directx=True):
    n = h.shape[0]
    z = h.astype(F) * height_mm
    step = tile_mm / n
    dx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * step)
    dy = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / (2 * step)   # +row = down
    nx, ny = -dx, dy                                          # OpenGL: green = up
    if directx:
        ny = -ny
    v = np.stack([nx, ny, np.ones_like(nx)], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v * .5 + .5


def ambient_occlusion(ctx, h, tile_mm, height_mm):
    occ = np.zeros_like(h)
    for sigma, weight in ((.004, .5), (.015, .3), (.05, .2)):
        depth = np.maximum(ctx.blur(h, sigma) - h, 0) * height_mm / (tile_mm * sigma * 2)
        occ += weight * depth / (1 + depth)
    return np.clip(1 - occ * 1.6, .15, 1)


def cavity(ctx, h):
    d = h - ctx.blur(h, .006)
    s = np.percentile(np.abs(d), 98) + 1e-6
    return np.clip(.5 + d / s * .5, 0, 1)
