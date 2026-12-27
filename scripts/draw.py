"""Draws one frame of the reel: framed picture, person, flying cards, rolling year."""
import functools
import json
import math
from pathlib import Path

import cv2
import numpy as np

import media as m

F_FRAME, F_FULL, F_LIVE, F_END = 7, 160, 178, 392          # the frame pops in, fills the screen, the clip takes over, last day of the year
PLATE = [(7, 40.2), (12, 40.8), (30, 44.05), (60, 53.3), (90, 66), (135, 88.7), (160, 100), (195, 110), (270, 119), (330, 129), (399, 139)]
FLASH = [(7, 100), (8, 100), (9, 20), (10, 87), (11, 64), (12, 48), (13, 30), (14, 15), (16, 0)]


def ramp(keys, n): return float(np.interp(n, [k[0] for k in keys], [k[1] for k in keys]))


def spline(keys, n):
    """smooth curve through the keys"""
    t, v = zip(*keys)
    if n <= t[0]: return v[0]
    if n >= t[-1]: return v[-1]
    i = max(j for j in range(len(t)) if t[j] <= n)
    sl = lambda j: (v[min(j + 1, len(t) - 1)] - v[max(j - 1, 0)]) / (t[min(j + 1, len(t) - 1)] - t[max(j - 1, 0)])
    d = t[i + 1] - t[i]
    u = (n - t[i]) / d
    return (2 * u**3 - 3 * u * u + 1) * v[i] + (u**3 - 2 * u * u + u) * d * sl(i) + (3 * u * u - 2 * u**3) * v[i + 1] + (u**3 - u * u) * d * sl(i + 1)


def plate_scale(n): return spline(PLATE, n) / 100


def cover(a, b, p, q):
    """how much of every pixel p..q lies between a and b"""
    i = np.arange(p, q, dtype=np.float32)
    return np.clip(np.minimum(i + 1, b) - np.maximum(i, a), 0, 1)


def soft(a, b, s, p, q):
    """the same for blurred edges"""
    i = np.arange(p, q, dtype=np.float64) + .5
    g = lambda z: .5 * (1 + np.sign(z) * np.sqrt(1 - np.exp(-z * z * (4 / math.pi + .147 * z * z) / (1 + .147 * z * z))))
    k = s * math.sqrt(2)
    return (g((i - a) / k) - g((i - b) / k)).astype(np.float32)


def blurred(q, s):
    f = 1
    while s / f > 5: f *= 2
    if f == 1: return cv2.GaussianBlur(q, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
    h, w = q.shape[:2]
    p = cv2.resize(q, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(p, (0, 0), s / f, borderType=cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_LINEAR)


def smaller(im, w):
    while im.shape[1] > 2 * w and im.shape[1] > 8 and im.shape[0] > 8: im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return im


def place(cv, im, x, y, w, h, op=1.0, blur=0.0, flash=0.0):
    """picture into the rectangle x, y, w, h with sub-pixel edges, so slow zooms do not tremble"""
    H, W = cv.shape[:2]
    p = math.ceil(blur * 3) + 1 if blur > .3 else 1
    a, b, c, d = max(0, math.floor(x) - p), max(0, math.floor(y) - p), min(W, math.ceil(x + w) + p), min(H, math.ceil(y + h) + p)
    if c <= a or d <= b or op <= 0: return
    if im is None: q = np.full((d - b, c - a, 3), 255, np.uint8)
    else:
        im = smaller(im, w)
        sx, sy = w / im.shape[1], h / im.shape[0]
        q = cv2.warpAffine(im, np.float64([[sx, 0, x - a + .5 * sx - .5], [0, sy, y - b + .5 * sy - .5]]), (c - a, d - b), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if flash > 0: q = cv2.addWeighted(q, 1 - flash, q, 0, 255 * flash)
    if blur > .3: q, u, v = blurred(q, blur), soft(x, x + w, blur, a, c), soft(y, y + h, blur, b, d)
    else: u, v = cover(x, x + w, a, c), cover(y, y + h, b, d)
    k = np.outer(v, u).astype(np.float32) * op
    r = cv[b:d, a:c]
    r[:] = q if k.min() >= 1 else cv2.blendLinear(q, r, k, 1 - k)


def shade(cv, x, y, w, h, s, op):
    """soft shadow of a rectangle"""
    H, W = cv.shape[:2]
    p = math.ceil(3 * s) + 1
    a, b, c, d = max(0, math.floor(x) - p), max(0, math.floor(y) - p), min(W, math.ceil(x + w) + p), min(H, math.ceil(y + h) + p)
    if c <= a or d <= b: return
    k = np.outer(soft(y, y + h, s, b, d), soft(x, x + w, s, a, c))
    k = (255 * (1 - op * k) + .5).astype(np.uint8)
    r = cv[b:d, a:c]
    r[:] = cv2.multiply(r, cv2.merge([k, k, k]), scale=1 / 255)


class Year:
    """day counter, year with the rolling digits, line below"""
    SS = 4                                                  # letters are drawn four times larger and reduced

    def __init__(self, W, H, cap, frm="2026", to="2027", subtitle="A NEW BEGINNING", days=365):
        from PIL import ImageFont
        self.F = lambda name, size: ImageFont.truetype(str(m.ASSETS / name), max(4, round(size)))
        S, R = self.SS, math.sqrt(W * H)
        k = cap / (.097 * R)
        frm, to, i = str(frm), str(to), 0
        while i < min(len(frm), len(to)) - 1 and frm[i] == to[i]: i += 1
        self.W, self.H, self.cap, self.days, self.R = W, H, cap, int(days), R
        f = self.font("7", cap)
        top = H / 2 - .0088 * R - cap / 2
        gap = .0112 * R * k if i else 0
        pb, db = self.box(f, frm[:i]), self.box(f, frm[i:])
        full = (pb[2] - pb[0]) + gap + (db[2] - db[0])
        self.left = W / 2 - full / 2
        self.dx = self.left + (pb[2] - pb[0]) + gap
        self.base = top + cap
        # the part of the frame the letters can touch
        self.x0, self.x1 = max(0, int(self.left - .1 * R)), min(W, int(max(self.dx + db[2] - db[0], self.left + full) + .1 * R + max(0, self.box(f, to[i:])[2] - db[2])))
        self.y0, self.y1 = max(0, int(top - .55 * cap - .1 * R)), min(H, int(self.base + .62 * cap + .1 * R))
        self.w, self.h = self.x1 - self.x0, self.y1 - self.y0
        big = np.zeros((self.h * S, self.w * S), np.uint8)
        self.ink(big, f, frm[:i], self.left - pb[0], self.base)
        text = str(subtitle or "").upper()
        if text.strip():
            sc = .01764 * R * k
            name = "Anton-Regular.ttf" if all(self.known(c) for c in text) else "SofiaSansExtraCondensed-Black.ttf"
            sf, want = self.font("H", sc, name), .985 * ((pb[2] - pb[0]) if i else .14 * W)
            w0, tr = self.width(sf, text, 0), 0
            if len(text) > 1 and w0 < want: tr = min(.22 * sf.size / S, (want - w0) / (len(text) - 1))
            s = max(.55, min(1, want / .985 / max(1, self.width(sf, text, tr))))
            if s < 1: sf, tr = self.F(name, sf.size * s), tr * s
            self.ink(big, sf, text, self.left - self.box(sf, text[0])[0], self.base + .0144 * R * k + sc, tr)
        self.still = cv2.resize(big, (self.w, self.h), interpolation=cv2.INTER_AREA)
        # counter
        self.cf = self.font("7", .0249 * R * k)
        q = self.box(self.cf, f"{self.days}/{self.days}")
        self.cx, self.cy = self.left + q[2], top - .0072 * R * k
        # rolling digits, each on its own strip
        self.step, fe, ed = cap * 1.1736, .909 * cap, .463 * cap
        self.rx0, self.rx1 = int(self.dx) - 6, int(self.dx + max(db[2] - db[0], self.box(f, to[i:])[2] - self.box(f, to[i:])[0])) + 8
        self.dig = []
        for t in (frm[i:], to[i:]):
            z = np.zeros((int(cap * 1.4) * S, (self.rx1 - self.rx0) * S), np.uint8)
            self.ink(z, f, t, self.dx - self.box(f, t)[0] - self.rx0, cap * 1.2, area=True)
            self.dig.append(z)
        ss = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
        y = np.arange(self.y0, self.y1) + .5
        self.win = np.minimum(ss((y - (self.base - cap - ed)) / fe + .5), ss((self.base + ed - y) / fe + .5)).astype(np.float32)[:, None]

    def font(self, sample, height, name="Anton-Regular.ttf"):
        """size at which the sample letter is exactly this tall"""
        f = self.F(name, 800)
        b = f.getbbox(sample, anchor="ls")
        return self.F(name, 800 * height * self.SS / (b[3] - b[1]))

    @functools.lru_cache(None)
    def cmap(self):
        f = self.F("Anton-Regular.ttf", 40)
        return f, f.getmask("\uffff").getbbox(), bytes(f.getmask("\uffff"))

    def known(self, c):
        f, b, d = self.cmap()
        return c.isspace() or (bytes(f.getmask(c)) != d and f.getmask(c).getbbox() is not None)

    def box(self, f, t):
        return [v / self.SS for v in f.getbbox(t, anchor="ls")] if t else [0, 0, 0, 0]

    def pen(self, f, t, track):
        x, out = 0.0, []
        for i, c in enumerate(t):
            out.append((c, x))
            x += (f.getlength(t[i:i + 2]) - f.getlength(t[i + 1:i + 2])) + track * self.SS
        return out, x - track * self.SS

    def width(self, f, t, track):
        p, _ = self.pen(f, t, track)
        return (p[-1][1] + f.getbbox(t[-1], anchor="ls")[2] - f.getbbox(t[0], anchor="ls")[0]) / self.SS

    def ink(self, big, f, t, x, y, track=0.0, area=False):
        from PIL import Image, ImageDraw
        if not t: return
        im = Image.fromarray(big)
        d = ImageDraw.Draw(im)
        ox, oy = (0, 0) if area else (self.x0, self.y0)
        for c, p in self.pen(f, t, track)[0]: d.text((round((x - ox) * self.SS + p), round((y - oy) * self.SS)), c, font=f, fill=255, anchor="ls")
        big[:] = np.asarray(im)

    @functools.lru_cache(8)
    def counter(self, day):
        t = f"{day}/{self.days}"
        h, w = int(self.cf.size / self.SS * 1.5) + 4, int(self.cf.getlength(t) / self.SS) + 8
        x, y = int(self.cx - w + 4), int(self.cy) - h + 6
        z = np.zeros((h * self.SS, w * self.SS), np.uint8)
        ink = self.box(self.cf, t)
        self.ink(z, self.cf, t, self.cx - ink[2] - x, self.cy - y, area=True)
        return cv2.resize(z, (w, h), interpolation=cv2.INTER_AREA), x - self.x0, y - self.y0

    def draw(self, cv, n):
        A, S = self.still.copy(), self.SS
        c, x, y = self.counter(min(self.days, int(self.days * n / F_END + 1e-3)))
        A[y:y + c.shape[0], x:x + c.shape[1]] = np.maximum(A[y:y + c.shape[0], x:x + c.shape[1]], c)
        b = self.base + np.interp(n, [0, F_END], [-.025 * self.cap, -self.step])
        for d, off, op in ((self.dig[0], 0, np.interp(n, [321, 389], [1, 0])), (self.dig[1], self.step, 1)):
            if op <= 0: continue
            t = (b + off) - self.cap * 1.2 - self.y0          # top of the strip inside the text area
            q = round(t * S)
            r = q // S
            z = cv2.resize(cv2.copyMakeBorder(d, q - r * S, S - (q - r * S), 0, 0, cv2.BORDER_CONSTANT), (d.shape[1] // S, d.shape[0] // S + 1), interpolation=cv2.INTER_AREA)
            u, v = max(0, r), min(self.h, r + z.shape[0])
            if v <= u: continue
            p = (z[u - r:v - r] * self.win[u:v] * op).astype(np.uint8)
            i, j = self.rx0 - self.x0, self.rx1 - self.x0
            A[u:v, i:j] = np.maximum(A[u:v, i:j], p)
        r = cv[self.y0:self.y1, self.x0:self.x1]
        o = np.interp(n, [8, 12], [0, .6])                   # a soft shade keeps the white year readable over a bright picture
        if o > 0:
            k = (255 - blurred(A, .045 * self.R / 4) * o).astype(np.uint8)
            r[:] = cv2.multiply(r, cv2.merge([k, k, k]), scale=1 / 255)
        g = float(np.interp(n, [8, 10], [17, 255]))
        a = A.astype(np.float32) / 255
        r[:] = cv2.blendLinear(np.full_like(r, round(g)), r, a, 1 - a)


class Scene:
    def __init__(self, work):
        self.dir = Path(work)
        s = self.s = json.loads((self.dir / "scene.json").read_text(encoding="utf8"))
        L = s["layout"]
        self.W, self.H, self.cards = L["W"], L["H"], L["cards"]
        self.R = math.sqrt(self.W * self.H)
        self.pics = {(p["card"], p["k"]): p for p in s["pictures"]}
        self.year = Year(self.W, self.H, L["cap"], s["from"], s["to"], s["subtitle"], s["days"])
        self.path, self.walker = s.get("path"), s.get("person", 0)
        self.stills = {}

    def move(self, n):
        """the person starts at the edge of the picture and is in his own place when it fills the screen"""
        if not self.path or n >= F_FULL: return 1.0, 0.0, 0.0
        e = n / F_FULL
        e = e * e * (3 - 2 * e)
        s0, tx, ty, low = self.path
        s = s0 + (1 - s0) * e
        return s, tx * (1 - e), max(ty * (1 - e), self.H * (1 - s) + 2) if low else ty * (1 - e)

    def pic(self, i, d):
        c = self.cards[i]
        k = sum(1 for q in c[8] if q <= d)
        p = self.pics.get((i, k))
        if not p: return None
        if p["still"]:
            if p["id"] not in self.stills: self.stills[p["id"]] = m.load(self.dir / "cards" / f"{p['id']}.jpg")
            return self.stills[p["id"]]
        a = ([0] + c[8])[k]
        return m.load(self.dir / "cards" / p["id"] / f"{min(d - a, p['frames'] - 1):03d}.jpg")

    def card(self, cv, i, n):
        c = self.cards[i]
        d = n - c[0]
        g = c[6] / (c[6] - d)                                # perspective: the camera flies towards the cards
        w = c[4] * g
        h = w / c[5]
        x, y = self.W / 2 + c[2] * g - w / 2, self.H / 2 + c[3] * g - h / 2
        s = w / (1200 if c[5] >= 1 else 800)
        b = float(np.interp((c[6] - d) / m.FPS, [1.2, 2.5], [60, 0])) * .3 * s
        shade(cv, x, y + 18 * s, w, h, math.hypot(30 * s, b), .38)
        place(cv, self.pic(i, d), x, y, w, h, 1, b, float(np.interp(d, [0, 3, 6], [1, .58, 0])))

    def whole(self, cv, im, s, op=1.0):
        W, H = self.W, self.H
        place(cv, im, W / 2 - W * s / 2, H / 2 - H * s / 2, W * s, H * s, op)

    def person(self, cv, n, s):
        q = m.load(self.dir / "person" / f"{n:04d}.png", cv2.IMREAD_UNCHANGED)
        a = q[..., 3]
        if not a.any(): return
        if n < F_FULL: z, tx, ty = self.move(n)
        else: z, tx, ty = s, self.W / 2 * (1 - s), self.H / 2 * (1 - s)
        x, y, w, h = cv2.boundingRect(a)
        x, y, w, h = max(0, x - 2), max(0, y - 2), min(self.W, x + w + 2) - max(0, x - 2), min(self.H, y + h + 2) - max(0, y - 2)
        q, a = q[y:y + h, x:x + w, :3], a[y:y + h, x:x + w]
        q = cv2.multiply(q, cv2.merge([a, a, a]), scale=1 / 255)
        X, Y = z * x + tx, z * y + ty
        p, r, u, v = max(0, math.floor(X)), max(0, math.floor(Y)), min(self.W, math.ceil(X + z * w)), min(self.H, math.ceil(Y + z * h))
        if u <= p or v <= r: return
        M = np.float64([[z, 0, X - p + .5 * z - .5], [0, z, Y - r + .5 * z - .5]])
        # what reaches the edge of the shot continues past it instead of fading
        q, a = (cv2.warpAffine(i, M, (u - p, v - r), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in (q, a))
        t = cv[r:v, p:u]
        i = 255 - a
        t[:] = cv2.add(cv2.multiply(t, cv2.merge([i, i, i]), scale=1 / 255), q)

    def frame(self, n):
        W, H, R = self.W, self.H, self.R
        cv = np.full((H, W, 3), 252, np.uint8)
        s = plate_scale(n)
        main = lambda: m.load(self.dir / "main" / f"{n:04d}.jpg")
        if F_FRAME <= n < F_LIVE:
            B = .0128 * R
            w, h = W * s + 2 * B, H * s + 2 * B
            if s < 1: shade(cv, W / 2 - w / 2, H / 2 - h / 2 + .0056 * R, w, h, .0095 * R, .38)
            place(cv, None, W / 2 - w / 2, H / 2 - h / 2, w, h)
            p = self.dir / "plate" / f"{n:04d}.jpg"
            self.whole(cv, m.load(p) if p.exists() else main(), s)
            if n < 16: place(cv, None, W / 2 - W * s / 2, H / 2 - H * s / 2, W * s, H * s, ramp(FLASH, n) / 100)
        if n > F_FULL: self.whole(cv, main(), s, min(1, (n - F_FULL) / (F_LIVE - F_FULL)))
        live = sorted((i for i, c in enumerate(self.cards) if c[0] <= n < c[1] and n - c[0] < c[6]), key=lambda i: -(self.cards[i][6] - n + self.cards[i][0]))
        for i in live:
            if self.cards[i][7]: self.card(cv, i, n)
        if n < self.walker: self.person(cv, n, s)
        for i in live:
            if not self.cards[i][7]: self.card(cv, i, n)
        self.year.draw(cv, n)
        return cv


SCENE = None


def start(work):
    global SCENE
    cv2.setNumThreads(1)
    SCENE = Scene(work)


def one(n): return SCENE.frame(n).tobytes()
