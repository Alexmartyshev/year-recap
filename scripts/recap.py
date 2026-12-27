#!/usr/bin/env python3
"""Year recap reel: a person walks into a framed picture, a year of photos and videos flies past, 2026 rolls over to 2027.

  recap.py setup                                   check the computer, install what is missing, unpack the two models
  recap.py look  --work W --media FOLDER [...]     look through the files, write contact sheets and a first plan
  recap.py plan  --work W [options]                change the plan: main clip, texts, skipped files, moments
  recap.py make  --work W [--out reel.mp4]         do everything that is not done yet and write the reel
  recap.py still --work W 0,50,120                 draw single frames for a look
  recap.py clean --work W                          remove the large working files
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("YEAR_RECAP_HOME", Path.home() / ".year-recap"))
NEED = {"numpy": "numpy", "cv2": "opencv-python-headless", "PIL": "pillow", "onnxruntime": "onnxruntime", "pillow_heif": "pillow-heif"}
FINISHED, AGAIN = 0, 3


# ------------------------------------------------------------ setup: works on a bare Python
def missing():
    import importlib.util as u
    out = [p for n, p in NEED.items() if u.find_spec(n) is None]
    if not shutil.which("ffmpeg") and not os.environ.get("RECAP_FFMPEG") and u.find_spec("imageio_ffmpeg") is None: out.append("imageio-ffmpeg")
    return out


def own_python(): return HOME / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def boot():
    """hand over to our own Python if the packages live there"""
    if not missing(): return
    p = own_python()
    if p.exists() and Path(sys.prefix).resolve() != (HOME / "venv").resolve():
        sys.exit(subprocess.run([str(p), *sys.argv]).returncode)
    sys.exit("Missing packages: " + ", ".join(missing()) + f"\nRun first: {Path(sys.executable).name} {sys.argv[0]} setup")


def setup(a):
    if sys.version_info < (3, 9): sys.exit("Python 3.9 or newer is needed")
    m = missing()
    if m:
        print("installing:", ", ".join(m), flush=True)
        ok = False
        if not own_python().exists() and Path(sys.prefix).resolve() != (HOME / "venv").resolve():
            HOME.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(HOME / "venv")], capture_output=True)
        if own_python().exists(): ok = subprocess.run([str(own_python()), "-m", "pip", "install", "-q", "--disable-pip-version-check", *m]).returncode == 0
        if not ok:                                              # some systems come without venv
            for extra in ([], ["--break-system-packages"]):
                if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *extra, *m]).returncode == 0: ok = True; break
        if not ok: sys.exit("Could not install the packages. Is there an internet connection?")
        if own_python().exists() and Path(sys.prefix).resolve() != (HOME / "venv").resolve():
            sys.exit(subprocess.run([str(own_python()), *sys.argv]).returncode)
    import media
    import person
    for f in [Path(x).expanduser() for x in a.models]:
        for q in (sorted(f.rglob("*.onnx")) if f.is_dir() else [f]):
            for name, (sha, _) in person.MODELS.items():
                if hashlib.sha256(q.read_bytes()).hexdigest() == sha:
                    HOME.mkdir(parents=True, exist_ok=True)
                    shutil.copy(q, HOME / name)
    r, l = person.model("rvm.onnx"), person.model("lama.onnx")
    print("ffmpeg:", media.ffmpeg())
    print("cut-out of the person:", "ready" if r else "NOT available, the main clip will fill the frame without a figure in front of it")
    print("repair of the background:", "ready" if l else "simple version, the place where the person stood will look smeared")
    if not (r and l): print(f"Take the full template instead, it has everything inside: git clone --depth 1 {person.REPO}")
    print("ready")


# ------------------------------------------------------------ plan
def read(p, d=None): return json.loads(p.read_text(encoding="utf8")) if p.exists() else d


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf8")


def key(*x): return hashlib.sha1(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


def look(a):
    import media as m
    import moments
    import person
    W = Path(a.work)
    files = []
    for f in a.media:
        p = Path(f).expanduser()
        if not p.exists(): sys.exit(f"not found: {f}")
        files.append(p)
    # several folders or single files are looked through as one
    root = files[0] if len(files) == 1 and files[0].is_dir() else None
    if root is None:
        one = m.files_in
        seen = [q for p in files for q in (one(p) if p.is_dir() else [p])]
        m.files_in = lambda _: seen
        root = files[0]
    mt = person.Matte() if person.model("rvm.onnx") else None
    items, songs, bad = moments.scan(root, W / "look", mt)
    if not items: sys.exit("no photos or videos found")
    old = read(W / "plan.json", {})
    plan = {"main": [], "mirror": False, "side": "auto", "format": "9:16", "from": "2026", "to": "2027", "subtitle": "A NEW BEGINNING", "music": songs[0] if songs else None, "music_from": 0,
            "empty": None, "cutout": True, "skip": [], "moments": None, **{k: v for k, v in old.items() if k not in ("moments", "skip")}}
    save(W / "plan.json", plan)
    v = [f for f in items if f["kind"] == "video"]
    print(f"\n{len(items)} files: {len(v)} videos, {len(items) - len(v)} photos, {len(songs)} music" + (f", unreadable: {', '.join(bad)}" if bad else ""))
    for f in items:
        s = f["samples"]
        who = sum(x.get("person", 0) for x in s) / len(s)
        print(f"  {f['id']}  {Path(f['file']).name[:44]:44s} {f['date'][:10]}  {f['w']}x{f['h']}" + (f"  {f['d']:.1f}s" if f["kind"] == "video" else "  photo") + (f"  person {who:.0%}" if who > .02 else ""))
    print("\nSheets to look at:", *sorted(str(p) for p in (W / "look").glob("look_*.jpg")), sep="\n  ")


def find(items, name, songs=()):
    """a file by its number, name or path"""
    for f in items:
        if name in (f["id"], f["file"], Path(f["file"]).name, Path(f["file"]).stem) or name.isdigit() and len(name) < 4 and int(f["id"]) == int(name): return f["file"]
    for f in songs:
        if name in (Path(f).name, Path(f).stem): return f
    p = Path(name).expanduser()
    return str(p.resolve()) if p.exists() else None


def moments_of(W, plan, need=None):
    import layout
    import moments
    items = (read(W / "look" / "scan.json") or sys.exit("run `look` first"))["items"]
    used = {p["file"] for p in plan["main"]}
    keep = [f for f in items if f["file"] not in used and f["id"] not in plan["skip"]]
    if not keep: sys.exit("no photos or videos are left for the cards")
    M = plan["moments"] or moments.suggest(keep, need or len(layout.slots(layout.build(plan["format"])["cards"])))
    ids = {f["id"] for f in keep}
    return keep, [q for q in M if q["id"] in ids]


def change(a):
    W = Path(a.work)
    plan = read(W / "plan.json") or sys.exit("run `look` first")
    seen = read(W / "look" / "scan.json") or sys.exit("run `look` first")
    items, songs = seen["items"], seen["music"]
    ids = {f["id"] for f in items}
    if a.main:
        plan["main"] = []
        for s in a.main:
            g = re.match(r"^(.*?)(?:@([\d.]*)-([\d.]*))?$", s)
            f = find(items, g[1]) or sys.exit(f"main clip not found: {g[1]}")
            plan["main"].append({"file": f, "from": float(g[2] or 0), "to": float(g[3]) if g[3] else None})
        plan["moments"] = None if not a.keep else plan["moments"]
    for k in ("format", "from", "to", "subtitle", "side", "music_from"):
        if getattr(a, k.replace("from", "year_from") if k == "from" else "year_to" if k == "to" else k) is not None: plan[k] = getattr(a, "year_from" if k == "from" else "year_to" if k == "to" else k)
    if a.mirror is not None: plan["mirror"] = a.mirror == "yes"
    if a.cutout is not None: plan["cutout"] = a.cutout == "yes"
    for k in ("music", "empty"):
        v = getattr(a, k)
        if v is not None: plan[k] = None if v in ("", "no") else find(items, v, songs) or sys.exit(f"not found: {v}")
    if a.skip is not None: plan["skip"] = [f"{int(x):02d}" for x in re.findall(r"\d+", a.skip)]
    keep, M = moments_of(W, plan)
    for s in a.turn or []:                                     # 36:270 = turn file 36 by 270 degrees clockwise
        i, d = s.split(":")
        i = f"{int(i):02d}"
        for q in M: q["turn"] = int(d) % 360 if q["id"] == i else q.get("turn", 0)
    for s in a.only or []:                                     # 10:1.1,5.6,14.8 = exactly these moments of file 10
        i, t = s.split(":")
        i = f"{int(i):02d}"
        if i not in ids: sys.exit(f"no file {i}")
        old = next((q for q in M if q["id"] == i), {})
        f = next(f for f in items if f["id"] == i)
        near = lambda x: min(f["samples"], key=lambda s: abs(s["t"] - x))
        M = [q for q in M if q["id"] != i] + [dict(id=i, t=float(x), zoom=1, cx=near(float(x)).get("cx", .5), cy=near(float(x)).get("cy", .5), turn=old.get("turn", 0), best=not n) for n, x in enumerate(t.split(","))]
    for s in a.crop or []:                                     # 35:2.4,0.62,0.52 = zoom and centre for file 35
        i, z = s.split(":")
        z = [float(x) for x in z.split(",")]
        for q in M:
            if q["id"] == f"{int(i):02d}": q.update(zoom=max(1, z[0]), **({"cx": z[1], "cy": z[2]} if len(z) > 2 else {}))
    plan["moments"] = sorted(M, key=lambda q: (q["id"], q["t"]))
    save(W / "plan.json", plan)
    print("main clip:", "; ".join(f"{Path(p['file']).name} {p['from']:g}-{p['to'] or 'end'}" for p in plan["main"]) or "NOT CHOSEN")
    print(f"{plan['from']} -> {plan['to']}, \"{plan['subtitle']}\", {plan['format']}, music: {Path(plan['music']).name if plan['music'] else 'none'}")
    print(f"cards: {len(M)} moments from {len({q['id'] for q in M})} files" + (f", skipped {', '.join(plan['skip'])}" if plan["skip"] else ""))


# ------------------------------------------------------------ main clip
def main_clip(W, plan, size, budget):
    """405 frames of the finished size"""
    import cv2
    import numpy as np
    import media as m
    import person
    out, (w, h) = W / "main", size
    out.mkdir(exist_ok=True)
    parts = plan["main"]
    f0 = Path(parts[0]["file"])
    if f0.suffix.lower() in m.PHOTO:                           # a photo instead of a clip
        q = m.read_photo(f0, 3200)
        if plan["mirror"]: q = q[:, ::-1].copy()
        H, X = q.shape[:2]
        cx = parts[0].get("cx")
        if cx is None and abs(X / H - w / h) > .02 and person.model("rvm.onnx"): cx = middle([q])
        a, b, x, y = m.crop_box(X, H, w / h, 1, cx if cx is not None else .5, .5)
        m.write(out / "0000.jpg", cv2.resize(q[y:y + b, x:x + a], (w, h), interpolation=cv2.INTER_AREA if a > w else cv2.INTER_CUBIC))
        for n in range(1, m.NH): link(out / "0000.jpg", out / f"{n:04d}.jpg")
        save(W / "main.json", dict(joins=[], still=True))
        return True
    info = [m.probe(p["file"]) or sys.exit(f"cannot read {p['file']}") for p in parts]
    ends = [min(p["to"] or i["d"], i["d"]) for p, i in zip(parts, info)]
    long = [max(.2, e - p["from"]) for e, p in zip(ends, parts)]
    speed = min(1.0, max(.55, sum(long) / (m.NH / 30 + .02)))
    if speed < 1: m.say(f"  the main clip is {sum(long):.1f} s long, it is slowed down to {speed:.0%}" + (" and its last frame is held" if sum(long) / speed < m.NH / 30 - .1 else ""))
    n, joins, todo = 0, [], []
    for k, (p, i, l) in enumerate(zip(parts, info, long)):
        c = min(m.NH - n, round(l / speed * 30) if k < len(parts) - 1 else m.NH - n)
        if c <= 0: break
        if k: joins.append(n)
        cx = p.get("cx")
        if cx is None and abs(i["w"] / i["h"] - w / h) > .02 and person.model("rvm.onnx"):
            s = m.even(480 * i["w"] / max(i["w"], i["h"])), m.even(480 * i["h"] / max(i["w"], i["h"]))
            cx = middle([q for t in np.linspace(p["from"] + .1, p["from"] + min(l, 8) - .2, 6) for q in m.read_video(p["file"], t, 1, s)])
        todo.append((p, m.crop_box(i["w"], i["h"], w / h, 1, cx if cx is not None else .5, p.get("cy", .5)), n, c))
        n += c
    # is it too bright behind the white year? measured on small frames, corrected gently and slowly
    lum = []
    for p, box, _, c in todo:
        q = [float(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[int(.43 * 160):int(.57 * 160), int(.3 * 90):int(.7 * 90)].mean()) for x in m.read_video(p["file"], p["from"], c, (90, 160), box, speed=speed)]
        lum += q + [q[-1]] * (c - len(q))
    e = cv2.GaussianBlur(np.clip((np.array(lum, np.float32) - 196) / 48, 0, 1).reshape(1, -1), (0, 0), 12).ravel() * .85
    down = np.interp(np.arange(256), [0, 110, 200, 255], [0, 108, 184, 226])
    for p, box, a, c in todo:
        k, last = 0, None
        have = [x for x in range(a, a + c) if not (out / f"{x:04d}.jpg").exists()]
        if not have: continue
        for q in m.read_video(p["file"], p["from"], c, size, box, mirror=plan["mirror"], speed=speed):
            z = e[a + k]
            if z > .03: q = cv2.LUT(q, (np.arange(256) * (1 - z) + down * z).round().astype(np.uint8))
            m.write(out / f"{a + k:04d}.jpg", q)
            k += 1
        last = out / f"{a + k - 1:04d}.jpg"
        for x in range(a + k, a + c): link(last, out / f"{x:04d}.jpg")
    save(W / "main.json", dict(joins=joins, still=False))
    return True


def middle(pics):
    """where the person is, from left to right"""
    import cv2
    import numpy as np
    import person
    mt, x = person.Matte(), []
    for q in pics:
        z = 480 / max(q.shape[:2])
        mt.reset()
        _, a = mt(cv2.resize(q, None, fx=z, fy=z, interpolation=cv2.INTER_AREA), warm=1)
        if (a > 128).mean() > .01: x.append(float(np.median(np.where(a > 128)[1])) / a.shape[1])
    return float(np.median(x)) if x else .5


def link(a, b):
    if b.exists(): b.unlink()
    try: os.link(a, b)
    except OSError: shutil.copy(a, b)


# ------------------------------------------------------------ everything
def make(a, only=None):
    import cv2
    import background
    import layout
    import media as m
    import moments
    import person
    t0 = time.time()
    budget = lambda: bool(a.budget) and time.time() - t0 > a.budget
    W = Path(a.work)
    plan = read(W / "plan.json") or sys.exit("run `look` first")
    if not plan["main"]: sys.exit("choose the main clip first: recap.py plan --work W --main NUMBER")
    if plan["format"] not in layout.FORMATS: sys.exit("format is one of " + ", ".join(layout.FORMATS))
    size = layout.FORMATS[plan["format"]]
    state = read(W / "state.json", {})
    bye = lambda: (m.say("time is up, run the same command again to continue"), sys.exit(AGAIN))

    def fresh(step, k, *dirs):
        """a changed setting throws away only what depends on it"""
        if state.get(step) != k:
            for d in dirs: shutil.rmtree(W / d, ignore_errors=True)
            state[step] = k
            save(W / "state.json", state)

    # 1 main clip
    k = key(plan["main"], plan["mirror"], plan["format"], 1)
    fresh("main", k, "main", "person", "plate", "repair")
    if len(list((W / "main").glob("*.jpg"))) < m.NH or not (W / "main.json").exists():
        m.say("1/6 main clip")
        main_clip(W, plan, size, budget)
        if budget(): bye()
    clip = read(W / "main.json")
    # 2 person
    ok = False
    if plan["cutout"]:
        n = 240
        if len(list((W / "person").glob("*.png"))) < n:
            m.say("2/6 cutting out the person")
            ok = person.cut(W, 1 if clip["still"] else n, clip["joins"], budget)
            if ok is False: bye()
            if ok and clip["still"]:
                for x in range(1, n): link(W / "person" / "0000.png", W / "person" / f"{x:04d}.png")
        else: ok = True
        if ok is None: m.say("  the cut-out model is not here: the clip will simply fill the frame")
    pose = person.stance(W, *size, plan["side"]) if ok else dict(found=False)
    if ok and not pose["found"]: m.say("  no person found at the start of the main clip: it will simply fill the frame")
    # 3 cards: layout and pictures
    keep, M = moments_of(W, plan)
    L = layout.build(plan["format"], moments.share_wide(keep, M), pose.get("right", False))
    pics, info = moments.assign(keep, M, L["cards"])
    by = {f["id"]: f for f in keep}
    for p in pics:
        p["frames"] = p["b"] - p["a"] + 2
        p["still"] = by[p["id"]]["kind"] == "photo"
        p["pic"] = f"{p['id']}_{key(by[p['id']]['file'], p['t'], p['zoom'], p['cx'], p['cy'], p['turn'], p['asp'], p['frames'])}"
    back = max([c[1] for c in L["cards"] if c[7]] + [layout_live()])
    y = int(re.sub(r"\D", "", str(plan["from"])) or 2026)
    scene = {"layout": L, "from": plan["from"], "to": plan["to"], "subtitle": plan["subtitle"], "days": plan.get("days") or (366 if y % 4 == 0 and (y % 100 or y % 400 == 0) else 365),
             "person": min(240, back + 1) if pose["found"] else 0, "path": pose.get("path"),
             "pictures": [dict(card=p["card"], k=p["k"], id=p["pic"], still=p["still"], frames=p["frames"]) for p in pics]}
    m.say(f"3/6 cards: {info['pictures']} pictures from {info['files']} of {info['of']} files" + (f", the same file is on screen twice {info['twice']} times (few files)" if info["twice"] else ""))
    # 4 room without the person
    if pose["found"]:
        k = key(state["main"], plan["empty"])
        fresh("plate", k, "plate", "repair")
        if len(list((W / "plate").glob("*.jpg"))) < 154:
            m.say("4/6 background without the person")
            extra = []
            if plan["empty"]:
                e = Path(plan["empty"])
                if e.suffix.lower() in m.PHOTO: q = [m.read_photo(e)]
                else: i = m.probe(str(e)); q = [x for t in (.3, i["d"] / 2) for x in m.read_video(e, t, 1, (i["w"], i["h"]))]
                for x in q:
                    bw, bh, bx, by_ = m.crop_box(x.shape[1], x.shape[0], size[0] / size[1])
                    x = cv2.resize(x[by_:by_ + bh, bx:bx + bw], size, interpolation=cv2.INTER_AREA)
                    extra.append(x[:, ::-1].copy() if plan["mirror"] else x)
            if not background.build(W, *size, 7, 160, clip["joins"], budget, extra): bye()
    else: shutil.rmtree(W / "plate", ignore_errors=True)
    # 5 cut the pictures
    m.say("5/6 cutting the pictures for the cards")
    if not moments.cut(W, pics, keep, budget): bye()
    now = {p["pic"] for p in pics}
    for p in (W / "cards").iterdir():
        if p.name.replace(".jpg", "") not in now: shutil.rmtree(p) if p.is_dir() else p.unlink()
    save(W / "scene.json", scene)
    check_main(W, size, scene)
    if only is not None: return
    # 6 render
    render(W, plan, scene, size, Path(a.out) if a.out else W / "reel.mp4", a.jobs, budget, bye)


def layout_live():
    import draw
    return draw.F_LIVE


def check_main(W, size, scene):
    """main clip, cut-out in place and empty room side by side"""
    import numpy as np
    import draw
    import media as m
    S, P, T = draw.Scene(W), [], []
    for n in (0, 16, 40, 70, 100, 130, 159, 200, 300):
        q = [m.load(W / "main" / f"{n:04d}.jpg")]
        c = np.full_like(q[0], 252)
        if n < scene["person"]: S.person(c, n, draw.plate_scale(n))
        p = W / "plate" / f"{max(7, n):04d}.jpg"
        q += [c, m.load(p) if p.exists() else np.full_like(c, 60)]
        P += [q]
        T.append(n)
    flat = [x[r] for r in range(3) for x in P]
    m.sheet(flat, [f"{('clip', 'person', 'empty')[r]} {n}" for r in range(3) for n in T], len(T), W / "check_main.jpg", (170, round(170 * size[1] / size[0])), 18)


def render(W, plan, scene, size, out, jobs, budget, bye):
    import multiprocessing as mp
    import draw
    import media as m
    code = hashlib.sha1((Path(__file__).parent / "draw.py").read_bytes()).hexdigest()[:8]
    d = W / "video"
    tag = d / "key"
    k = key(scene, code, read(W / "state.json"))
    if not tag.exists() or tag.read_text() != k:
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        tag.write_text(k)
    step, enc = 40, ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    todo = [f for f in range(0, m.NF, step) if not (d / f"{f:03d}.mp4").exists()]
    if todo:
        m.say("6/6 drawing the reel")
        jobs = jobs or max(1, min(8, os.cpu_count() or 2))
        t = time.time()
        with mp.get_context("spawn").Pool(jobs, draw.start, (str(W),)) as pool:
            for c, f in enumerate(todo):
                p = d / f"{f:03d}.part.mp4"
                w = subprocess.Popen([m.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", "30", "-i", "-", "-vf",
                                      "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int", *enc, "-preset", "ultrafast", "-crf", "9", str(p)], stdin=subprocess.PIPE)
                for b in pool.imap(draw.one, range(f, min(m.NF, f + step)), 2): w.stdin.write(b)
                w.stdin.close()
                if w.wait(): sys.exit("the video could not be written")
                os.replace(p, d / f"{f:03d}.mp4")
                m.say(f"  {min(m.NF, f + step)} of {m.NF} frames, {(time.time() - t) / (c + 1) / step:.2f} s per frame")
                if budget() and f != todo[-1]: bye()
    (d / "list.txt").write_text("".join(f"file '{f:03d}.mp4'\n" for f in range(0, m.NF, step)))
    out = out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    long = m.NF / m.FPS
    music = plan["music"]
    cmd = [m.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str((d / "list.txt").resolve())]
    if music: cmd += ["-ss", str(plan["music_from"] or 0), "-i", music]
    cmd += ["-map", "0:v", *enc, "-preset", "veryfast", "-crf", "18", "-maxrate", "20M", "-bufsize", "40M", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]
    if music: cmd += ["-map", "1:a:0", "-af", f"apad,atrim=0:{long:.3f},afade=t=in:d=0.05,afade=t=out:st={long - .7:.3f}:d=0.7", "-c:a", "aac", "-b:a", "192k"]
    r = subprocess.run(cmd + ["-t", f"{long:.3f}", str(out)], capture_output=True, text=True)
    if r.returncode: sys.exit("the final file could not be written: " + r.stderr[-400:])
    pick = [2, 12, 20, 31, 50, 70, 94, 120, 145, 159, 175, 190, 205, 214, 230, 245, 275, 300, 330, 360, 398]
    q = [x for n, x in enumerate(m.read_video(out, 0, m.NF, (size[0] // 4 * 2, size[1] // 4 * 2))) if n in pick]
    m.sheet(q, pick, 7, W / "check_reel.jpg", (250, round(250 * size[1] / size[0])), 18)
    i = m.probe(str(out)) if m.probe.cache_clear() is None else None
    print(f"\nready: {out}\n{i['w']}x{i['h']}, {i['d']:.2f} s, {out.stat().st_size / 1e6:.1f} MB, sound: {'yes' if i['audio'] else 'no'}\nlook at {W / 'check_main.jpg'} and {W / 'check_reel.jpg'}")


def still(a):
    import draw
    import media as m
    W = Path(a.work)
    if not (W / "scene.json").exists(): sys.exit("run `make` first")
    S = draw.Scene(W)
    for n in map(int, a.frames.split(",")):
        m.write(W / f"still_{n:03d}.jpg", S.frame(n), 93)
        print(W / f"still_{n:03d}.jpg")


def clean(a):
    W = Path(a.work)
    for d in ("main", "person", "plate", "repair", "cards", "video"): shutil.rmtree(W / d, ignore_errors=True)
    print("working files removed; the plan and the sheets are still there")


def cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("setup")
    q.add_argument("--models", nargs="+", default=[], help="model files the person downloaded by hand, for computers without access to GitHub")
    q = s.add_parser("look")
    q.add_argument("--media", nargs="+", required=True, help="folder with everything, or several folders and files")
    c = s.add_parser("plan")
    c.add_argument("--main", nargs="+", metavar="CLIP[@FROM-TO]", help="number, name or path; seconds are optional; several parts are joined")
    c.add_argument("--keep", action="store_true", help="keep hand-made moments when the main clip changes")
    c.add_argument("--from", dest="year_from")
    c.add_argument("--to", dest="year_to")
    c.add_argument("--subtitle")
    c.add_argument("--format", help="9:16 (default), 4:5, 1:1, 4:3, 16:9")
    c.add_argument("--music", help="file, or 'no'")
    c.add_argument("--music-from", type=float, help="second of the track where the reel starts")
    c.add_argument("--mirror", choices=["yes", "no"], help="flip the main clip")
    c.add_argument("--side", choices=["auto", "left", "right"], help="corner where the person starts")
    c.add_argument("--cutout", choices=["yes", "no"])
    c.add_argument("--empty", help="photo or video of the same place without the person, or 'no'")
    c.add_argument("--skip", help="numbers of files to leave out: 3,7,12")
    c.add_argument("--turn", nargs="+", metavar="N:DEGREES", help="turn a sideways file clockwise: 36:270")
    c.add_argument("--only", nargs="+", metavar="N:T,T", help="exact moments of a file in seconds: 10:1.1,5.6")
    c.add_argument("--crop", nargs="+", metavar="N:ZOOM,CX,CY", help="closer crop of a file: 35:2.4,0.62,0.52")
    k = s.add_parser("make")
    k.add_argument("--out")
    k.add_argument("--jobs", type=int, default=0)
    k.add_argument("--budget", type=float, default=0, help="stop after so many seconds; run again to continue (exit code 3)")
    f = s.add_parser("still")
    f.add_argument("frames")
    e = s.add_parser("clean")
    for x in (q, c, k, f, e): x.add_argument("--work", required=True, help="working folder")
    return p.parse_args()


if __name__ == "__main__":
    a = cli()
    if a.cmd == "setup": setup(a)
    else:
        boot()
        {"look": look, "plan": change, "make": make, "still": still, "clean": clean}[a.cmd](a)
