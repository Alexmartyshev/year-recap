"""The same room without the person: borrows what other frames of the clip saw behind him, invents only the rest."""
import time

import cv2
import numpy as np

import media as m
import person

STEP = 4                                                    # every fourth frame is repaired, those between follow it
E = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def spread(d, known, grid=(135, 240)):
    """a field known in some places -> smooth everywhere"""
    h, w = known.shape
    g = (grid[0], max(16, round(grid[0] * h / w))) if w <= h else (max(16, round(grid[0] * w / h)), grid[0])
    k = (known > 0).astype(np.float32)
    d = d[..., None] if d.ndim == 2 else d
    a = cv2.resize(d.astype(np.float32) * k[..., None], g, interpolation=cv2.INTER_AREA).reshape(g[1], g[0], -1)
    b = cv2.resize(k, g, interpolation=cv2.INTER_AREA)
    out, wt = np.zeros_like(a), np.zeros_like(b)
    for s in (1.5, 3, 6, 12, 24, 48, 96):
        A, B = cv2.GaussianBlur(a, (0, 0), s).reshape(a.shape), cv2.GaussianBlur(b, (0, 0), s)
        c = (1 - wt) * np.clip(B * 8, 0, 1)
        out += c[..., None] * A / np.maximum(B, 1e-5)[..., None]
        wt += c
    out = cv2.GaussianBlur(out / np.maximum(wt, 1e-5)[..., None], (0, 0), 2)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    return out if d.shape[2] > 1 else out.reshape(h, w)


def match_look(im, w, known):
    """light and sharpness of the borrowed piece follow the frame it goes into"""
    f, w = im.astype(np.float32), w.astype(np.float32)
    bi, bw = cv2.GaussianBlur(f, (0, 0), 4.5), cv2.GaussianBlur(w, (0, 0), 4.5)
    hw = w - bw
    small = lambda z: cv2.resize(z, (z.shape[1] // 4, z.shape[0] // 4), interpolation=cv2.INTER_AREA)
    kk = small((known > 0).astype(np.float32))
    en = lambda z: cv2.GaussianBlur(small((z ** 2).mean(-1)) * (kk > .99), (0, 0), 4)
    ei, ew = en(f - bi), en(hw)
    c = np.clip(np.sqrt(ei / np.maximum(ew, .05)), 0, 1.25)
    c = np.clip(spread(c, ((kk > .99) & (ew > .4)).astype(np.uint8) * 255), 0, 1.2)
    return np.clip(bw + spread(bi - bw, known) + hw * cv2.resize(c, (w.shape[1], w.shape[0]))[..., None], 0, 255)


class Invent:
    """LaMa on a reduced picture: large holes come out as a believable room instead of fog"""

    def __init__(self, threads): self.s = person.session("lama.onnx", threads)

    def __call__(self, im, hole):
        if cv2.countNonZero(hole) < 30: return im
        h, w = hole.shape
        z = 448 / max(h, w)
        a, b = round(w * z), round(h * z)
        q, k = cv2.resize(im, (a, b), interpolation=cv2.INTER_AREA), (cv2.resize(hole, (a, b), interpolation=cv2.INTER_AREA) > 8).astype(np.uint8) * 255
        t, l = (512 - b) // 2, (512 - a) // 2
        P = lambda v: cv2.copyMakeBorder(v, t, 512 - b - t, l, 512 - a - l, cv2.BORDER_REFLECT_101)
        q, k = P(q), P(k)
        if self.s:
            y = self.s.run(None, {"image": q[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255, "mask": (k > 0).astype(np.float32)[None, None]})[0][0]
            y = np.clip((y if y.max() > 2 else y * 255).transpose(1, 2, 0)[..., ::-1], 0, 255).astype(np.uint8)
        else: y = cv2.GaussianBlur(cv2.inpaint(q, k, 6, cv2.INPAINT_TELEA), (0, 0), 1.5)
        g = cv2.resize(y[t:t + b, l:l + a], (w, h), interpolation=cv2.INTER_CUBIC)
        return paste(im, g, hole, 2.5)


def paste(im, g, mask, soft):
    a = cv2.GaussianBlur(mask, (0, 0), soft).astype(np.float32) / 255
    a[mask > 0] = 1
    return cv2.blendLinear(g.astype(np.uint8), im.astype(np.uint8), a, 1 - a)


def sane(H, w, h):
    q = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)): return False
    return .15 < abs(cv2.contourArea(q.astype(np.float32))) / (w * h) < 7


class Room:
    def __init__(self, work, W, H, first, last, seg, threads, extra=()):
        self.work, self.W, self.H, self.w, self.h = work, W, H, W // 2, H // 2
        self.first, self.last, self.seg = first, last, seg
        self.sift, self.bf = cv2.SIFT_create(2000, contrastThreshold=.012, edgeThreshold=16), cv2.BFMatcher(cv2.NORM_L2)
        self.clahe, self.fe, self.im, self.ho = cv2.createCLAHE(3, (8, 8)), {}, {}, {}
        self.invent = Invent(threads)
        self.extra = list(extra)
        for i, e in enumerate(self.extra):                      # shots of the same place without the person
            self.im[-1 - i], self.ho[-1 - i] = cv2.resize(e, (self.w, self.h), interpolation=cv2.INTER_AREA), np.zeros((self.h, self.w), np.uint8)

    def pic(self, n):
        if n not in self.im: self.im[n] = cv2.resize(m.load(self.work / "main" / f"{n:04d}.jpg"), (self.w, self.h), interpolation=cv2.INTER_AREA)
        return self.im[n]

    def hole(self, n):
        if n not in self.ho:
            a = person.alpha(self.work, n)
            z = np.zeros((self.h, self.w), np.uint8)
            if a is not None: z = cv2.dilate((cv2.resize(a, (self.w, self.h), interpolation=cv2.INTER_AREA) > 10).astype(np.uint8) * 255, E(17))
            self.ho[n] = z
        return self.ho[n]

    def grey(self, n): return cv2.cvtColor(self.pic(n), cv2.COLOR_BGR2GRAY)

    def feat(self, n):
        if n not in self.fe:
            k, d = self.sift.detectAndCompute(self.clahe.apply(self.grey(n)), 255 - cv2.dilate(self.hole(n), E(9)))
            if d is None or len(k) < 8: self.fe[n] = (np.zeros((0, 2), np.float32), None)
            else: self.fe[n] = (np.float32([x.pt for x in k]), np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6)).astype(np.float32))
        return self.fe[n]

    def planes(self, i, j, many=3):
        """how surfaces seen in frame j lie in frame i (a wall, a floor ...)"""
        a, b = self.feat(j), self.feat(i)
        if a[1] is None or b[1] is None: return
        g = [p[0] for p in self.bf.knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < .8 * p[1].distance]
        if len(g) < 12: return
        X, Y = np.float32([a[0][p.queryIdx] for p in g]), np.float32([b[0][p.trainIdx] for p in g])
        x, y, w, h = cv2.boundingRect(self.hole(i))
        near = (Y[:, 0] > x - .35 * self.w) & (Y[:, 0] < x + w + .35 * self.w)
        if near.sum() >= 30: X, Y = X[near], Y[near]
        for _ in range(many):
            if len(X) < 12: return
            H, ok = cv2.findHomography(X, Y, cv2.USAC_MAGSAC, 2.2, maxIters=3000, confidence=.995)
            if H is None: return
            ok = ok.ravel() > 0
            if ok.sum() < 11: return
            if sane(H, self.w, self.h): yield H, int(ok.sum())
            X, Y = X[~ok], Y[~ok]

    def still_camera(self):
        """does the phone stand still? then one clean picture serves the whole clip"""
        idx = [n for n in range(self.first - self.first % STEP, self.last, STEP * 5)]
        q = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])[None]
        far = []
        for n in idx[1:]:
            H = next(self.planes(n, idx[0], 1), None)
            if H is None: return False
            far.append(float(np.abs(cv2.perspectiveTransform(q, H[0]) - q).max()))
        return max(far or [99]) < 2.5

    def borrow(self, i):
        """fills the hole of frame i from other frames; returns the picture and what nobody has seen"""
        im, hole = self.pic(i), self.hole(i)
        rest, total = hole.copy(), max(1, cv2.countNonZero(hole))
        lo, hi = self.seg(i)
        near, cand = cv2.dilate(hole, E(9)), []
        order = [-1 - k for k in range(len(self.extra))]
        for d in (8, 16, 28, 44, 64, 88, 116, 148): order += [j for j in (i + d, i - d) if lo <= j < hi]
        for j in order:
            for H, votes in self.planes(i, j, 2):
                k = cv2.warpPerspective(255 - cv2.dilate(self.hole(j), E(7)), H, (self.w, self.h), flags=cv2.INTER_NEAREST)
                k = cv2.erode(k, E(7), borderType=cv2.BORDER_CONSTANT, borderValue=0)
                new = cv2.bitwise_and(k, hole)
                if cv2.countNonZero(new) < .02 * total: continue
                known = cv2.bitwise_and(k, 255 - near)
                if cv2.countNonZero(known) < 1500: continue
                g = match_look(im, cv2.warpPerspective(self.pic(j), H, (self.w, self.h), flags=cv2.INTER_LINEAR), known)
                # a surface is trusted only where it also agrees with the frame beside the hole
                e = np.abs(cv2.GaussianBlur(im, (0, 0), 1.2).astype(np.float32) - cv2.GaussianBlur(g, (0, 0), 1.2)).mean(-1)
                e = spread(e, known)
                new[e > 9] = 0
                new = cv2.morphologyEx(new, cv2.MORPH_OPEN, E(13))
                if cv2.countNonZero(new) < .02 * total: continue
                cand.append((g.astype(np.uint8), new, np.exp(-(e / 7) ** 2) * (1 if j < 0 else np.exp(-abs(i - j) / 160))))
        # few large pieces instead of many small ones: things standing in front of the wall keep their shape
        while cand:
            gain = [float(w[cv2.bitwise_and(n, rest) > 0].sum()) for _, n, w in cand]
            b = int(np.argmax(gain))
            g, n, _ = cand.pop(b)
            n = cv2.morphologyEx(cv2.bitwise_and(n, rest), cv2.MORPH_OPEN, E(9))
            if gain[b] < .02 * total or cv2.countNonZero(n) < .02 * total: break
            im = paste(im, g, n, 2.5)
            rest = cv2.bitwise_and(rest, 255 - n)
        rest = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, E(9))
        return im, cv2.bitwise_and(rest, hole)

    def motion(self, a, b, box):
        """how the picture around the hole moves from frame a to frame b"""
        k = cv2.bitwise_and(box, 255 - cv2.dilate(self.hole(a), E(9)))
        p = cv2.goodFeaturesToTrack(self.grey(a), 400, .004, 7, mask=k)
        if p is None or len(p) < 12: return np.eye(3)
        o = dict(winSize=(21, 21), maxLevel=4)
        q, s, _ = cv2.calcOpticalFlowPyrLK(self.grey(a), self.grey(b), p, None, **o)
        r, t, _ = cv2.calcOpticalFlowPyrLK(self.grey(b), self.grey(a), q, None, **o)
        ok = (s[:, 0] > 0) & (t[:, 0] > 0) & (np.abs(r - p).max(axis=(1, 2)) < 1)
        if ok.sum() < 10: return np.eye(3)
        A, _ = cv2.estimateAffinePartial2D(p[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=2.5)
        return np.eye(3) if A is None else np.vstack([A, [0, 0, 1]])

    def around(self, n):
        x, y, w, h = cv2.boundingRect(self.hole(n))
        z = np.zeros((self.h, self.w), np.uint8)
        d = int(.25 * self.w)
        z[max(0, y - d):y + h + d, max(0, x - d):x + w + d] = 255
        return z


def finish(room, n, fill, out):
    """the repaired piece goes into the full-size frame, everything else stays as filmed"""
    f = m.load(room.work / "main" / f"{n:04d}.jpg")
    k = cv2.resize(room.hole(n), (room.W, room.H), interpolation=cv2.INTER_LINEAR)
    g = cv2.resize(fill, (room.W, room.H), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(k, (0, 0), 5).astype(np.float32) / 255
    m.write(out / f"{n:04d}.jpg", cv2.blendLinear(g, f, a, 1 - a))


def build(work, W, H, first, last, joins, budget, extra=(), threads=0):
    out, tmp = work / "plate", work / "repair"
    out.mkdir(exist_ok=True)
    tmp.mkdir(exist_ok=True)
    if all((out / f"{n:04d}.jpg").exists() for n in range(first, last + 1)): return True
    cuts = [0] + sorted(joins) + [10**6]
    top = len(list((work / "person").glob("*.png")))

    def seg(i):
        lo = max(c for c in cuts if c <= i)
        return lo, min(top, min(c for c in cuts if c > i))

    room = Room(work, W, H, first, last, seg, threads, extra)
    t = time.time()
    if seg(first) == seg(last) and (tmp / "still.png").exists() or room.still_camera():
        m.say("  background: the phone stood still, one clean picture is enough")
        p = tmp / "still.png"
        if not p.exists():
            q = [n for n in range(first - first % STEP, seg(first)[1], max(STEP, (seg(first)[1] - first) // 36))]
            S = np.stack([room.pic(n) for n in q])
            K = np.stack([room.hole(n) > 0 for n in q])
            big = np.ma.masked_array(S, np.repeat(K[..., None], 3, -1))
            med = np.ma.median(big, axis=0).filled(0).astype(np.uint8)
            rest = cv2.dilate(K.all(0).astype(np.uint8) * 255, E(9))
            med[rest > 0] = room.pic(q[0])[rest > 0]
            if rest.any() and room.extra:                       # a shot of the empty place shows what he always covered
                im, left = room.borrow(q[0])
                med = paste(med, im, rest, 2.5)
                rest = cv2.dilate(cv2.bitwise_and(rest, left), E(9)) if cv2.bitwise_and(rest, left).any() else np.zeros_like(rest)
            m.write(p, room.invent(med, rest))
            m.say(f"  background: {100 * (rest > 0).mean():.0f}% of the picture was always hidden and is invented")
        s = m.load(p)
        for n in range(first, last + 1):
            if (out / f"{n:04d}.jpg").exists(): continue
            known = 255 - cv2.dilate(room.hole(n), E(9))
            im = room.pic(n).astype(np.float32)
            g = s + spread(cv2.GaussianBlur(im, (0, 0), 5) - cv2.GaussianBlur(s.astype(np.float32), (0, 0), 5), known)
            finish(room, n, np.clip(g, 0, 255).astype(np.uint8), out)
            room.im.pop(n, None)
            if budget(): return False
        return True
    keys = sorted(set(list(range(first - first % STEP, last, STEP)) + [last]))
    prev = None
    for c, i in enumerate(reversed(keys)):                                      # from the end: later frames know more about the place
        p, q = tmp / f"{i:04d}.png", tmp / f"{i:04d}_rest.png"
        if not p.exists():
            im, rest = room.borrow(i)
            wide = cv2.dilate(rest, E(11)) if rest.any() else rest
            im = room.invent(im, wide)
            if prev is not None and wide.any() and seg(prev) == seg(i):          # invented parts keep to the previous ones, so the floor does not boil
                M = room.motion(prev, i, room.around(prev))
                o = m.load(tmp / f"{prev:04d}.png")
                w = cv2.warpPerspective(o, M, (room.w, room.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                v = cv2.warpPerspective(np.full_like(rest, 255), M, (room.w, room.h))
                a = cv2.GaussianBlur(cv2.bitwise_and(wide, v), (0, 0), 3).astype(np.float32)[..., None] / 255 * .62
                l = cv2.GaussianBlur(im.astype(np.float32) - w, (0, 0), 14)
                im = np.clip(im * (1 - a) + (w + .5 * l) * a, 0, 255).astype(np.uint8)
            m.write(q, rest)
            m.write(p, im)
        prev = i
        if c % 8 == 7: m.say(f"  background: {c + 1} of {len(keys)} key frames, {(time.time() - t) / (c + 1):.1f} s each")
        if budget(): return False
    for a, b in zip(keys, keys[1:] + [None]):
        A = m.load(tmp / f"{a:04d}.png")
        if first <= a and not (out / f"{a:04d}.jpg").exists(): finish(room, a, A, out)
        if b is None: break
        B = m.load(tmp / f"{b:04d}.png")
        for n in range(a + 1, b):
            if n < first or (out / f"{n:04d}.jpg").exists(): continue
            im, hole, u = room.pic(n), room.hole(n), (n - a) / (b - a)
            known, g, s = 255 - cv2.dilate(hole, E(9)), 0, 0
            for k, K, wt in ((a, A, 1 - u), (b, B, u)):
                if seg(k) != seg(n): continue
                w = cv2.warpPerspective(K, room.motion(k, n, room.around(k)), (room.w, room.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                g, s = g + wt * (w + spread(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 5) - cv2.GaussianBlur(w, (0, 0), 5), known)), s + wt
            finish(room, n, np.clip(g / max(s, 1e-6), 0, 255).astype(np.uint8), out)
            room.im.pop(n, None)
            room.ho.pop(n, None)
        if budget(): return False
    return True
