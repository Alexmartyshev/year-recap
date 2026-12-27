"""Looks through the photos and videos, picks good moments and gives every card its pictures."""
import json
import math
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import layout
import media as m


def keyframes(path, i, long=320):
    """small pictures at the key frames of a video, with their times"""
    z = long / max(i["w"], i["h"])
    w, h = m.even(i["w"] * z), m.even(i["h"] * z)
    vf = f"showinfo,scale={w}:{h}:in_color_matrix={i['matrix']}:in_range={'pc' if i['full'] else 'tv'}:out_range=pc:flags=area"
    if i["hdr"]: vf += f",format=gbrp10le,lut3d={m.cube(i['hdr'])}"
    for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
        r = subprocess.run([m.ffmpeg(), "-hide_banner", "-nostdin", "-skip_frame", "nokey", "-i", str(path.resolve()), "-map", "0:v:0", "-an", *sync, "-vf", vf + ",format=bgr24", "-f", "rawvideo", "-"],
                           capture_output=True, cwd=str(m.CACHE) if m.CACHE.exists() else None)
        n = len(r.stdout) // (w * h * 3)
        if n: break
    t = [float(x) for x in re.findall(rb"pts_time:\s*([\d.]+)", r.stderr)][:n]
    im = [np.frombuffer(r.stdout, np.uint8, w * h * 3, k * w * h * 3).reshape(h, w, 3) for k in range(min(n, len(t)))]
    if t and t[0] < .5: t = [x - t[0] for x in t]
    if len(im) > 14:                                         # plenty: keep them evenly spread
        q = np.linspace(0, len(im) - 1, 14).round().astype(int)
        t, im = [t[k] for k in q], [im[k] for k in q]
    want = max(3, min(12, int(i["d"] / 1.5)))
    if len(im) < min(want, 4):                               # too few key frames: look at evenly spaced places
        t, im = [], []
        for x in np.linspace(.03, .92, want) * i["d"]:
            try: im.append(next(m.read_video(path, x, 1, (w, h)))); t.append(float(x))
            except (RuntimeError, StopIteration): pass
    return t, im


def judge(t, im):
    """sharp, well lit and lively places score higher"""
    out, prev = [], None
    for x, q in zip(t, im):
        g = cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)
        sharp = float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var()))
        light = float(g.mean())
        flat = float(g.std())
        move = 0.0 if prev is None else float(np.abs(cv2.absdiff(g, prev)).mean())
        out.append(dict(t=round(x, 2), sharp=round(sharp, 2), light=round(light), flat=round(flat), move=round(move, 1)))
        prev = g
    return out


def scan(folder, out, matte=None, skip=()):
    """scan.json with everything found, and sheets of pictures to look at"""
    out.mkdir(parents=True, exist_ok=True)
    found, songs, bad = [], [], []
    names = m.files_in(folder)
    short = {p.stem.lower() for p in names if p.suffix.lower() in m.VIDEO and (m.probe(str(p)) or {}).get("d", 99) < 3.6}
    for p in names:
        e = p.suffix.lower()
        if str(p) in skip: continue
        if e in m.SOUND: songs.append(str(p))
        elif e in m.VIDEO:
            i = m.probe(str(p))
            if i: found.append(dict(file=str(p), kind="video", **i))
            else: bad.append(p.name)
        elif e in m.PHOTO:
            if p.stem.lower() in short: continue              # the still half of a Live Photo
            found.append(dict(file=str(p), kind="photo", date=m.photo_date(p)))
    m.cube("hlg"), m.cube("pq")

    def look(f):
        p = m.Path(f["file"])
        try:
            if f["kind"] == "photo":
                q = m.read_photo(p, 1600)
                f["h"], f["w"] = q.shape[:2]
                z = 320 / max(q.shape[:2])
                im, t = [cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)], [0.0]
            else: t, im = keyframes(p, f)
            return f, judge(t, im), im
        except Exception as e: return f, None, str(e)

    res = []
    with ThreadPoolExecutor(max(2, (m.os.cpu_count() or 2))) as ex:
        for k, r in enumerate(ex.map(look, sorted(found, key=lambda f: (f["date"], f["file"])))):
            if r[1]: res.append(r)
            else: bad.append(m.Path(r[0]["file"]).name)
            if k % 15 == 14: m.say(f"  looked at {k + 1} of {len(found)}")
    items = []
    for n, (f, s, im) in enumerate(res, 1):
        f["id"] = f"{n:02d}"
        if matte:
            for a, q in zip(s, im):                          # where the people are, so a crop does not cut them off
                matte.reset()
                _, z = matte(q, warm=1)
                b = z > 128
                a["person"] = round(float(b.mean()), 3)
                if a["person"] > .015:
                    ys, xs = np.where(b)
                    a["cx"] = round(float(np.median(xs)) / b.shape[1], 2)
                    a["cy"] = round((float(np.percentile(ys, 2)) * .62 + float(np.percentile(ys, 98)) * .38) / b.shape[0], 2)
        f["samples"] = s
        items.append(f)
    for f in out.glob("look_*.jpg"): f.unlink()
    rows = [(f, im) for f, (_, _, im) in zip(items, res)]
    vid, pho, k = [r for r in rows if r[0]["kind"] == "video"], [r for r in rows if r[0]["kind"] == "photo"], 1
    for i in range(0, len(vid), 9):
        P, T = [], []
        for f, im in vid[i:i + 9]:
            q = np.linspace(0, len(im) - 1, 9).round().astype(int) if len(im) > 9 else list(range(len(im)))
            P += [im[j] for j in q] + [None] * (9 - len(q))
            T += [f"{f['id']}  {f['samples'][j]['t']:.1f}s" if n else f"{f['id']} {m.Path(f['file']).stem[:12]}" for n, j in enumerate(q)] + [""] * (9 - len(q))
        m.sheet(P, T, 9, out / f"look_{k}_videos.jpg", (150, 240), 18)
        k += 1
    if pho: m.sheet([im[0] for _, im in pho], [f"{f['id']} {m.Path(f['file']).stem[:14]}" for f, _ in pho], 9, out / f"look_{k}_photos.jpg", (190, 260), 18)
    (out / "scan.json").write_text(json.dumps(dict(items=items, music=songs, unreadable=bad), ensure_ascii=False, indent=1), encoding="utf8")
    return items, songs, bad


def suggest(items, need):
    """a few moments from every file, the best first"""
    n = max(1, len(items))
    each = max(1, min(6, math.ceil(need / n * 1.35)))
    out = []
    for f in items:
        if f["kind"] == "photo":
            s = f["samples"][0]
            out.append(dict(id=f["id"], t=0, zoom=1, cx=s.get("cx", .5), cy=s.get("cy", .5), turn=0, best=True))
            continue
        S = f["samples"]
        top = max(s["sharp"] for s in S) or 1
        mid = np.median([s["move"] for s in S]) + 1
        score = lambda s: 2.2 * s["sharp"] / top - (1.2 if s["light"] < 22 or s["light"] > 236 else 0) - (.8 if s["flat"] < 14 else 0) + .35 * min(1.5, s["move"] / mid) + (.5 if s.get("person", 0) > .03 else 0) \
            - (.8 if s["t"] < .25 and f["d"] > 5 else 0)
        got = []
        for s in sorted(S, key=score, reverse=True):
            t = min(s["t"], max(0, f["d"] - 2.1))
            if all(abs(t - g["t"]) >= 2.0 for g in got) and len(got) < each: got.append(dict(id=f["id"], t=round(max(0, t - .15), 2), zoom=1, cx=s.get("cx", .5), cy=s.get("cy", .5), turn=0, best=not got))
        out += got
    return out


def share_wide(items, moments):
    by = {f["id"]: f for f in items}
    w = [(by[q["id"]]["w"] > by[q["id"]]["h"]) ^ (q.get("turn", 0) % 180 == 90) for q in moments if q["id"] in by]
    return sum(w) / max(1, len(w))


def assign(items, moments, cards, seed=7):
    """moment for every picture of every card: in the order of dates, right shape, no file twice at the same time"""
    S = layout.slots(cards)
    by = {f["id"]: f for f in items}
    ids = [f["id"] for f in sorted(items, key=lambda f: (f["date"], f["file"])) if any(q["id"] == f["id"] for q in moments)]
    pos = {k: (n + .5) / len(ids) for n, k in enumerate(ids)}
    pool = [dict(q) for q in moments if q["id"] in pos]
    base = len(pool)
    while len(pool) < len(S) + 4:                            # few files: moments come back, a little later in the clip
        for q in pool[:base]:
            f = by[q["id"]]
            r = len(pool) // base
            pool.append(dict(q, t=round((q["t"] + 1.1 * r) % max(.1, f.get("d", 0) - 2.1), 2) if f["kind"] == "video" else 0, best=False, again=r, zoom=q.get("zoom", 1) * (1, 1.15, 1.3)[r % 3]))
    asp = np.array([(lambda f, q: f["h"] / f["w"] if q.get("turn", 0) % 180 == 90 else f["w"] / f["h"])(by[q["id"]], q) for q in pool])
    C = np.zeros((len(S), len(pool)))
    for i, s in enumerate(S):
        for k, q in enumerate(pool):
            cut = abs(math.log(asp[k] / s["asp"]))            # how much would be cropped away
            C[i, k] = 75 * abs((i + .5) / len(S) - pos[q["id"]]) ** 1.5 + 9 * max(0, cut - .32) ** 1.2 + (6 if (asp[k] > 1.05) != (s["asp"] > 1) else 0) \
                - (14 if q.get("best") else 0) - 2 * q.get("weight", 0) + 5 * q.get("again", 0) + (4 if by[q["id"]].get("d", 9) < (s["to"] - s["at"]) / 30 else 0)
    who, free = {}, set(range(len(pool)))
    for i in range(len(S)):                                   # a quick start, then many small swaps
        k = min(free, key=lambda k: C[i, k])
        who[i] = k
        free.discard(k)
    free = list(free)
    near = [[j for j in range(len(S)) if j != i and S[j]["at"] < S[i]["to"] + 1 and S[i]["at"] < S[j]["to"] + 1] for i in range(len(S))]
    name = [q["id"] for q in pool]
    clash = lambda i, k: sum(name[who[j]] == name[k] for j in near[i])
    rnd, cost = random.Random(seed), lambda: sum(C[i, k] for i, k in who.items()) + 15 * sum(clash(i, k) for i, k in who.items())
    cur, N = cost(), 160000
    best = (cur, dict(who))
    for it in range(N):
        T, i = max(.05, 9 * (1 - it / (.95 * N))), rnd.randrange(len(S))
        a = who[i]
        if free and rnd.random() < .35:
            q = rnd.randrange(len(free))
            b = free[q]
            d = C[i, b] - C[i, a] + 30 * (clash(i, b) - clash(i, a))
            if d < 0 or rnd.random() < math.exp(-d / T): who[i], free[q], cur = b, a, cur + d
        else:
            j = rnd.randrange(len(S))
            if i == j: continue
            b = who[j]
            o = C[i, a] + C[j, b] + 30 * (clash(i, a) + clash(j, b))
            who[i], who[j] = b, a
            d = C[i, b] + C[j, a] + 30 * (clash(i, b) + clash(j, a)) - o
            if d < 0 or rnd.random() < math.exp(-d / T): cur += d
            else: who[i], who[j] = a, b
        if cur < best[0] - 1e-6: best = (cur, dict(who))
    who = best[1]
    twice = sum(clash(i, k) for i, k in who.items()) // 2
    out = [dict(S[i], id=name[k], **{x: pool[k].get(x, d) for x, d in (("t", 0), ("zoom", 1), ("cx", .5), ("cy", .5), ("turn", 0))}) for i, k in sorted(who.items())]
    return out, dict(pictures=len(S), files=len(set(p["id"] for p in out)), of=len(ids), twice=twice, wide=sum(s["asp"] > 1 for s in S))


def cut(work, pics, items, budget):
    """cards/001_07/000.jpg ... or cards/001_07.jpg for a photo"""
    out, by, todo = work / "cards", {f["id"]: f for f in items}, []
    out.mkdir(exist_ok=True)
    for p in pics:
        if not (out / f"{p['pic']}.jpg").exists() and not (out / p["pic"] / "ok").exists(): todo.append(p)
    m.cube("hlg"), m.cube("pq")

    def one(p):
        f = by[p["id"]]
        a, turn = p["asp"], p.get("turn", 0) % 360
        W, H = (f["h"], f["w"]) if turn % 180 == 90 else (f["w"], f["h"])
        w, h = (540, m.even(540 / a)) if a < 1 else (840, m.even(840 / a))
        if f["kind"] == "photo":
            q = m.read_photo(f["file"])
            if turn: q = np.rot90(q, {90: 3, 180: 2, 270: 1}[turn]).copy()
            H, W = q.shape[:2]
            bw, bh, x, y = m.crop_box(W, H, a, p["zoom"], p["cx"], p["cy"])
            q = q[y:y + bh, x:x + bw]
            z = min(1, 2 * w / bw)
            m.write(out / f"{p['pic']}.jpg", cv2.resize(q, (max(2, round(bw * z)), max(2, round(bh * z))), interpolation=cv2.INTER_AREA), 93)
            return
        d = out / p["pic"]
        d.mkdir(exist_ok=True)
        box, n = m.crop_box(W, H, a, p["zoom"], p["cx"], p["cy"]), p["frames"]
        speed = min(1, max(.45, (f["d"] - .1) / (n / 30)))    # a very short clip is slowed down
        t = max(0, min(p["t"], f["d"] - n / 30 * speed - .06))
        k = 0
        for q in m.read_video(f["file"], t, n, (w, h), box, turn, speed=speed):
            m.write(d / f"{k:03d}.jpg", q, 92)
            k += 1
        while k < n:                                          # the clip ended early: hold its last picture
            m.write(d / f"{k:03d}.jpg", q, 92)
            k += 1
        (d / "ok").touch()

    with ThreadPoolExecutor(max(2, m.os.cpu_count() or 2)) as ex:
        for k in range(0, len(todo), 12):
            list(ex.map(one, todo[k:k + 12]))
            m.say(f"  cards: {len(pics) - len(todo) + min(len(todo), k + 12)} of {len(pics)}")
            if budget(): return k + 12 >= len(todo)
    return True
