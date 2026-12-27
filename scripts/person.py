"""Cuts the person out of the main clip and finds where he should stand at the start."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

import media as m

# both models lie in assets/models of the full template; the small package brings only the first one
HERE = Path(__file__).resolve().parent.parent / "assets" / "models"
REPO = "https://github.com/Alexmartyshev/year-recap"
MODELS = {
    "rvm.onnx": ("88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828",
                 ["https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"]),
    "lama.onnx": ("7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2",
                  ["https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/inpainting_lama/inpainting_lama_2025jan.onnx",
                   "https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx"]),
}


def keep(name, data):
    """puts a model into the cache when it is complete"""
    if hashlib.sha256(data).hexdigest() != MODELS[name][0]: raise RuntimeError("wrong checksum")
    m.CACHE.mkdir(parents=True, exist_ok=True)
    q = m.CACHE / f"{name}.{os.getpid()}"
    q.write_bytes(data)
    os.replace(q, m.CACHE / name)
    return m.CACHE / name


def packed(name, folder=HERE):
    """a model that came with the template, whole or in numbered parts"""
    f = [folder / name] if (folder / name).exists() else sorted(folder.glob(name + ".[0-9]"))
    return b"".join(x.read_bytes() for x in f) if f else None


def cloned(name):
    """the same file out of the template's repository: plain git works where other downloads are blocked"""
    if not shutil.which("git"): raise RuntimeError("git is not installed")
    with tempfile.TemporaryDirectory() as t:
        go = lambda *c: subprocess.run(["git", *c], check=True, capture_output=True, timeout=400, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        go("clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, t + "/r")
        go("-C", t + "/r", "sparse-checkout", "set", "assets/models")
        return packed(name, Path(t) / "r" / "assets" / "models") or b""


def model(name, fetch=True):
    """path of a model, or None when it is not here and cannot be downloaded"""
    p = m.CACHE / name
    if p.exists(): return p
    try:
        b = packed(name)
        if b: return keep(name, b)
    except Exception as e: m.say(f"  {name} from the template is damaged: {str(e)[:120]}")
    if not fetch: return None
    web = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "year-recap"}), timeout=120).read()
    for where, get in [(REPO.split("//")[1], lambda: cloned(name))] + [(u.split("/")[2], lambda u=u: web(u)) for u in MODELS[name][1]]:
        try: return keep(name, get())
        except Exception as e: m.say(f"  could not get {name} from {where}: {str(e)[:120]}")
    return None


def session(name, threads=0):
    import onnxruntime as ort
    p = model(name)
    if not p: return None
    o = ort.SessionOptions()
    o.log_severity_level = 3
    o.intra_op_num_threads = threads or os.cpu_count() or 2
    return ort.InferenceSession(str(p), o, providers=["CPUExecutionProvider"])


class Matte:
    """Robust Video Matting: remembers the previous frames, so the outline stays calm"""

    def __init__(self, threads=0): self.s, self.r = session("rvm.onnx", threads), None

    def reset(self): self.r = None

    def __call__(self, im, warm=6):
        x = im[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        d = np.array([min(1.0, 576 / max(im.shape[:2]))], np.float32)
        if self.r is None:
            self.r = [np.zeros((1, 1, 1, 1), np.float32)] * 4
            for _ in range(warm): *_, self.r[0], self.r[1], self.r[2], self.r[3] = self.s.run(None, dict(src=x, r1i=self.r[0], r2i=self.r[1], r3i=self.r[2], r4i=self.r[3], downsample_ratio=d))
        f, a, *self.r = self.s.run(None, dict(src=x, r1i=self.r[0], r2i=self.r[1], r3i=self.r[2], r4i=self.r[3], downsample_ratio=d))
        return (f[0].transpose(1, 2, 0)[..., ::-1] * 255 + .5).astype(np.uint8), (a[0, 0] * 255 + .5).astype(np.uint8)


def only(a, last):
    """keeps the main figure and what touches it, drops passers-by and specks"""
    s = cv2.resize(a, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate((s > 60).astype(np.uint8), np.ones((5, 5), np.uint8)))
    if n < 2: return a, None
    area = st[1:, 4].astype(np.float64)
    if last is not None: area = area * .2 + np.array([((lab == i) & last).sum() for i in range(1, n)]) * 2
    keep = lab == 1 + int(area.argmax())
    if n > 2:
        k = cv2.resize(cv2.dilate(keep.astype(np.uint8), np.ones((7, 7), np.uint8)) * 255, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = cv2.min(a, k)
    return a, keep


def cut(work, count, joins, budget):
    """person/0000.png ... with transparency; continues where it stopped"""
    out = work / "person"
    out.mkdir(exist_ok=True)
    todo = [n for n in range(count) if not (out / f"{n:04d}.png").exists()]
    if not todo: return True
    f = Matte()
    if f.s is None: return None
    n = max(0, todo[0] - 8)
    last, t = None, time.time()
    while n < count:
        if n in joins: f.reset(); last = None
        im = m.load(work / "main" / f"{n:04d}.jpg")
        fg, a = f(im)
        a[a < 9] = 0
        a[a > 247] = 255
        a, last = only(a, last)
        if n >= todo[0]: m.write(out / f"{n:04d}.png", np.dstack([cv2.bitwise_and(fg, fg, mask=(a > 0).astype(np.uint8)), a]))
        n += 1
        if n % 60 == 0: m.say(f"  person: {n} of {count}, {(time.time() - t) / max(1, n - todo[0] + 8):.2f} s per frame")
        if budget(): return False
    return True


def alpha(work, n):
    p = work / "person" / f"{n:04d}.png"
    return m.load(p, cv2.IMREAD_UNCHANGED)[..., 3] if p.exists() else None


def body(a):
    """left, right, top, bottom of the figure, then left and right of the head"""
    b = a > 128
    ys = np.where(b.sum(1) > a.shape[1] * .01)[0]
    if len(ys) < 20: return None
    y0, y1 = ys[0], ys[-1]
    q = b[y0:y0 + max(20, int((y1 - y0) * .6))]
    xs = np.where(q.sum(0) > len(q) * .15)[0]
    p = b[y0:y0 + max(12, int((y1 - y0) * .14))]
    hs = np.where(p.sum(0) > len(p) * .25)[0]
    return (xs[0], xs[-1], y0, y1, hs[0], hs[-1]) if len(xs) > 10 and len(hs) > 4 else None


def stance(work, W, H, side="auto"):
    """The reel opens with the person large at the lower corner, next to the year, and by the time the picture fills the screen he stands where he really was.
    Returns (scale, dx, dy, touches the bottom edge) or None, and whether he comes from the right."""
    q = [alpha(work, n) for n in range(0, 161, 4)]
    q = [a for a in q if a is not None]
    if len(q) < 10 or np.median([(a > 128).mean() for a in q[:16]]) < .012: return dict(found=False)
    b = [body(a) for a in q]
    mid = np.mean([(x[0] + x[1]) / 2 / W for x in b if x] or [.5])
    st = [x for x in b[:4] if x]
    if not st: return dict(found=True, path=None, right=False)
    x0, x1, y0, y1, h0, h1 = (float(v) for v in np.median(np.array(st), 0))
    right = mid > .56 if side == "auto" else side == "right"
    if right: x0, x1, h0, h1 = W - x1, W - x0, W - h1, W - h0                           # solve for the left corner, then mirror
    tall = H > W * 1.1
    low = y1 >= H - H * .008
    # is he already beside the year on his own?
    r = np.sqrt(W * H)
    t = np.mean([(a[int(.42 * H):int(.58 * H), int(W / 2 - .13 * r):int(W / 2 + .13 * r)] > 128).mean() for a in q[:8]])
    p = np.mean([(a[int(.3 * H):int(.7 * H), int(.3 * W):int(.7 * W)] > 128).mean() for a in q[:8]])
    if t < .10 and p < .30: return dict(found=True, path=None, right=bool(right))
    w, edge, top = (.53, .42, .48) if tall else (.33, .345, .47)
    s = float(np.clip(w * W / max(1, x1 - x0), .55, 1))
    if not low and s >= 1: s = float(np.clip(.62 * H / max(1, y1 - y0), 1, min(1.5, max(1, w * W / max(1, x1 - x0)))))
    dx, dy = edge * W - s * x1, top * H - s * y0
    if low: dy = max(dy, H * (1 - s) + 2)
    else: dy = max(dy, .97 * H - s * y1)
    over = s * h1 + dx - (W / 2 - 1.17 * .097 * r * (1.12 if tall else 1) - .014 * r - .015 * W)      # the head stays clear of the year
    if over > 0: dx -= min(over, max(0, .4 * s * (x1 - x0) + s * x0 + dx))
    if right: dx = W * (1 - s) - dx                             # x -> W - x
    return dict(found=True, path=[round(float(s), 4), round(float(dx), 1), round(float(dy), 1), bool(low)], right=bool(right))
