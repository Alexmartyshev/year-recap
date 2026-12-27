"""Where the cards appear, how big they are and how fast they fly. Rhythm, sizes and the counter-clockwise order were measured on the reference reel."""
import math
import random

FORMATS = {"9:16": (1080, 1920), "4:5": (1080, 1350), "1:1": (1080, 1080), "4:3": (1440, 1080), "16:9": (1920, 1080)}
N, FPS = 400, 30
# opening burst: frame, angle, distance from the centre (of half a frame), width, shape, seconds to the camera, behind the person
BURST = [(15, -9, .40, .146, 1.46, 4.9, 0), (16, 27, .37, .090, 1.65, 8.7, 0), (17, 50, .49, .146, 1.36, 5.4, 0), (18, 79, .42, .064, .70, 9.5, 0),
         (19, 105, .54, .146, 1.55, 5.3, 1), (20, 149, .39, .105, 1.48, 7.25, 1), (22, 177, .36, .096, 1.62, 9.0, 1), (23, 186, .59, .148, 1.62, 4.8, 1),
         (24, 211, .41, .082, .70, 8.8, 1), (25, 272, .66, .157, 1.60, 6.7, 0), (26, 299, .66, .137, 1.62, 6.2, 0), (27, 303, .43, .100, 1.58, 8.5, 0), (30, 330, .39, .078, 1.42, 9.5, 0)]
# then one card every 12 frames, going round, near and far in turn
LATER = [(17, .52, .165, 1.75, 6.1), (61, .47, .078, .70, 8.7), (106, .47, .136, 1.76, 5.2), (149, .39, .062, 1.45, 9.5), (229, .46, .123, 1.57, 7.0),
         (271, .46, .160, 1.57, 8.2), (283, .64, .145, 1.59, 5.8), (352, .45, .111, 1.55, 9.4), (30, .39, .084, .69, 6.5), (90, .47, .099, 1.55, 8.5),
         (116, .60, .150, 1.70, 5.8), (152, .42, .099, 1.43, 10.4), (216, .50, .097, 1.57, 8.1), (241, .43, .110, 1.56, 9.6), (293, .45, .133, 1.47, 7.9),
         (339, .42, .075, .72, 10.4), (27, .44, .091, 1.41, 8.7), (75, .42, .090, 1.40, 9.6), (118, .44, .097, 1.51, 8.6)]
# phone formats: mostly upright cards, five wide ones for variety
TALL = [.5625, .75, .62, 1.5, .5625, .75, .5625, .75, 1.5, .5625, .75, .5625, .66,
        .5625, 1.5, .75, .5625, .66, .75, .5625, .75, 1.6, .5625, .75, .5625, .66, .75, .5625, 1.6, .5625, .75, .5625]
UPRIGHT, WIDE = [.5625, .75, .62, .5625, .75, .66], [1.5, 1.6, 1.45, 1.7]


def shapes(tall, wide):
    """card shapes for a given share of wide pictures; None keeps the measured set"""
    if wide is None or (.04 <= wide <= .30 if tall else .70 <= wide <= .92): return TALL if tall else None
    n = len(BURST) + len(LATER)
    k = min(n, max(0, round(n * wide)))
    few, many, m = (WIDE, UPRIGHT, k) if k <= n / 2 else (UPRIGHT, WIDE, n - k)
    at = {int((i + .5) * n / m) for i in range(m)} if m else set()
    out, a, b = [], 0, 0
    for i in range(n):
        if i in at: out.append(few[a % len(few)]); a += 1
        else: out.append(many[b % len(many)]); b += 1
    return out


def rect(c, f):
    k = c["D"] / max(c["D"] - (f - c["f"]), 1)
    x, y, w, h = c["x"] * k, c["y"] * k, c["w"] * k / 2, c["w"] / c["a"] * k / 2
    return x - w, y - h, x + w, y + h


def inter(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def build(fmt="9:16", wide=None, right=False, seed=2027):
    """cards as [frame in, frame out, x, y, width, shape, frames to the camera, behind the person, [frames where the picture changes]]"""
    W, H = FORMATS[fmt]
    R = math.sqrt(W * H)
    rnd = random.Random(seed)
    tall = H > W * 1.1
    cap = .097 * R * (1.12 if tall else 1)
    hw = cap * 1.17 + .014 * R
    lock = (-hw, -cap * 1.02 - .012 * R, hw, cap * .86 + .012 * R)                      # the year stays uncovered
    cards = []
    specs = [(f, a, r, w, s, D, b) for f, a, r, w, s, D, b in BURST] + [(42 + 12 * i, a, r, w, s, D, 0) for i, (a, r, w, s, D) in enumerate(LATER)]
    sh = shapes(tall, wide)
    if sh: specs = [(f, a, r, math.sqrt(w * w / s * t) * (1.22 if tall else 1.1 if t < 1 else 1), t, D, b) for (f, a, r, w, s, D, b), t in zip(specs, sh)]
    for f, ang, rad, w, asp, D, back in specs:
        best = None
        alive = [c for c in cards if f < c["o"]]
        for n in range(900):
            j = n / 900
            a = math.radians(ang + rnd.uniform(-9, 9) * (1 + 2.2 * j))
            r = rad * rnd.uniform(.93, 1.08 + .75 * j)
            c = dict(f=f, a=asp, b=back, w=w * R * rnd.uniform(.95, 1.05), D=round(D * FPS * rnd.uniform(.96, 1.04)), x=r * math.cos(a) * W / 2, y=-r * math.sin(a) * H / 2)
            if any(inter(rect(c, f + d), lock) > 0 for d in (0, 20, 60, 120)): continue
            q, q1, A = rect(c, f), rect(c, f + 40), c["w"] ** 2 / asp
            cost = 6 * max(0, .97 - inter(q, (-W / 2, -H / 2, W / 2, H / 2)) / A) + 1.3 * abs(r - rad) + .010 * abs(math.degrees(a) - ang)
            for o in alive:
                m = min(A, o["w"] ** 2 / o["a"])
                for p, s, wt in ((q, rect(o, f), 1.5), (q1, rect(o, f + 40), .9)): cost += wt * max(0, inter(p, s) / m - .10)
            if best is None or cost < best[0]: best = (cost, c)
        if best is None: continue
        c, o = best[1], f
        while o < N:
            q = rect(c, o)
            if inter((q[0] - .02 * R, q[1] - .02 * R, q[2] + .02 * R, q[3] + .02 * R), (-W / 2, -H / 2, W / 2, H / 2)) <= 0 or c["D"] - (o - f) < 24: break
            o += 1
        c["o"] = o
        cuts, t = [], rnd.randint(42, 54)                                               # the picture inside a card changes every ~1.7 s
        while t < o - f - 16:
            cuts.append(t)
            t += rnd.randint(46, 57)
        c["cuts"] = cuts
        cards.append(c)
    s = -1 if right else 1                                                              # the person enters from the right: everything mirrored
    return dict(W=W, H=H, cap=round(cap, 2), cards=[[c["f"], c["o"], round(c["x"] * s, 1), round(c["y"], 1), round(c["w"], 1), c["a"], c["D"], c["b"], c["cuts"]] for c in cards])


def slots(cards):
    """every picture of every card in the order of appearance"""
    out = []
    for i, c in enumerate(cards):
        st = [0] + c[8]
        for k, a in enumerate(st):
            b = st[k + 1] if k + 1 < len(st) else c[1] - c[0] + 2
            out.append(dict(card=i, k=k, a=a, b=b, at=c[0] + a, to=min(N, c[0] + b), asp=c[5]))
    return sorted(out, key=lambda s: (s["at"], s["card"]))
