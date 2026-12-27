"""Files, ffmpeg and colour: everything that touches the person's originals (read only)."""
import functools, os, re, shutil, subprocess, sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

FPS, NF, NH = 30, 400, 405            # output frames, frames prepared for the main clip
VIDEO = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp", ".mts", ".m2ts", ".mpg", ".mpeg"}
PHOTO = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}
SOUND = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff"}
ASSETS = Path(__file__).resolve().parent.parent / "assets"
CACHE = Path(os.environ.get("YEAR_RECAP_HOME", Path.home() / ".year-recap"))


def even(v): return max(2, int(round(v / 2)) * 2)


@functools.lru_cache(None)
def ffmpeg():
    p = os.environ.get("RECAP_FFMPEG") or shutil.which("ffmpeg")
    if p: return p
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@functools.lru_cache(None)
def probe(path):
    """size as it is shown, length, HDR kind and shooting date; no ffprobe needed"""
    t = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, encoding="utf8", errors="replace").stderr
    v = next((l for l in t.splitlines() if "Video:" in l and "attached pic" not in l), None)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    s = v and re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", v + " ")
    if not s or not d: return None
    w, h = int(s[1]), int(s[2])
    after = t[t.index(v):]
    after = after[:after.find("Stream #", 10)] if "Stream #" in after[10:] else after
    r = re.search(r"rotation of (-?[\d.]+) degrees", after) or re.search(r"rotate\s*:\s*(-?\d+)", after)
    if r and round(abs(float(r[1]))) % 180 == 90: w, h = h, w
    f = re.search(r"([\d.]+) fps", v)
    hdr = "hlg" if "arib-std-b67" in v else "pq" if "smpte2084" in v else ""
    m = "bt601" if re.search(r"smpte170m|bt470bg", v) else "bt2020" if hdr or "bt2020" in v else "bt709" if ("bt709" in v or min(w, h) >= 700) else "bt601"
    return dict(w=w, h=h, d=int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), fps=float(f[1]) if f else 30.0, hdr=hdr, matrix=m,
                full="yuvj" in v or "(pc" in v, audio="Audio:" in t, date=shot_date(path, t))


def shot_date(path, text=""):
    """when it was filmed: camera tag, then the file name, then the file itself"""
    m = re.search(r"com\.apple\.quicktime\.creationdate\s*:\s*(\S+)", text) or re.search(r"creation_time\s*:\s*(\S+)", text)
    s = m[1] if m else text if re.match(r"\d{4}:\d\d:\d\d", text) else ""
    if s and s[:4] > "1990": return s[:10].replace(":", "-") + "T" + (s[11:19] or "12:00:00")
    m = re.search(r"(?<!\d)(20[12]\d)[-_.]?([01]\d)[-_.]?([0-3]\d)(?:[-_ .T]?([0-2]\d)[-_.]?([0-5]\d))?", Path(path).stem)
    if m and 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31: return f"{m[1]}-{m[2]}-{m[3]}T{m[4] or 12}:{m[5] or '00'}:00"
    return datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%dT%H:%M:%S")


@functools.lru_cache(None)
def cube(kind):
    """HDR phone video to ordinary colours, as a lookup table any ffmpeg can apply"""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{kind}.cube"
    if not p.exists():
        a = np.load(ASSETS / "hdr.npz")[kind].astype(np.float64) / 65535
        n = a.shape[0]
        body = "\n".join("%.5f %.5f %.5f" % tuple(x) for x in a.transpose(2, 1, 0, 3).reshape(-1, 3))      # red changes fastest
        q = p.with_suffix(f".{os.getpid()}")
        q.write_text(f"LUT_3D_SIZE {n}\n{body}\n")
        os.replace(q, p)
    return p.name


def read_video(path, start, count, size, box=None, turn=0, mirror=False, speed=1.0, extra=""):
    """yields `count` BGR frames at 30 fps; box = (w, h, x, y) in the turned picture"""
    i = probe(str(path))
    w, h = size
    vf = []
    if turn % 360 == 90: vf.append("transpose=1")
    if turn % 360 == 270: vf.append("transpose=2")
    if turn % 360 == 180: vf += ["hflip", "vflip"]
    if speed != 1: vf.append(f"setpts=(PTS-STARTPTS)/{speed:.5f}")
    else: vf.append("setpts=PTS-STARTPTS")
    vf.append("minterpolate=fps=30:mi_mode=blend" if speed * i["fps"] < 29 else "fps=30")
    if box: vf.append("crop=%d:%d:%d:%d" % box)
    if mirror: vf.append("hflip")
    rng = "pc" if i["full"] else "tv"
    vf.append(f"scale={w}:{h}:in_color_matrix={i['matrix']}:in_range={rng}:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int")
    if i["hdr"]: vf += ["format=gbrp10le", f"lut3d={cube(i['hdr'])}:interp=tetrahedral"]
    if extra: vf.append(extra)
    vf.append("format=rgb24")
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{max(0, start):.3f}", "-i", str(Path(path).resolve()), "-map", "0:v:0", "-an", "-sn", "-vf", ",".join(vf),
           "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(CACHE) if CACHE.exists() else None, bufsize=w * h * 3)
    n = 0
    try:
        while n < count:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3: break
            n += 1
            yield cv2.cvtColor(np.frombuffer(b, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    finally:
        p.stdout.close()
        err = p.stderr.read().decode("utf8", "replace").strip()
        p.stderr.close()
        p.terminate() if n >= count else None
        p.wait()
    if not n: raise RuntimeError(f"cannot read {Path(path).name}: {err[-300:]}")


def read_photo(path, longest=2400):
    """upright, in ordinary colours"""
    from PIL import Image, ImageCms, ImageOps
    import io
    if Path(path).suffix.lower() in (".heic", ".heif"):
        import pillow_heif
        pillow_heif.register_heif_opener()
    im = Image.open(path)
    icc, im = im.info.get("icc_profile"), ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    if icc:
        try: im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except Exception: pass
    im.thumbnail((longest, longest), Image.LANCZOS)
    return np.asarray(im)[..., ::-1].copy()


def photo_date(path):
    from PIL import Image
    try:
        if Path(path).suffix.lower() in (".heic", ".heif"):
            import pillow_heif
            pillow_heif.register_heif_opener()
        e = Image.open(path).getexif()
        return shot_date(path, str(e.get_ifd(0x8769).get(36867) or e.get(306) or ""))
    except Exception: return shot_date(path)


def crop_box(W, H, aspect, zoom=1.0, cx=.5, cy=.5):
    """largest rectangle of the wanted shape around a point"""
    w, h = (W, W / aspect) if W / H < aspect else (H * aspect, H)
    w, h = w / zoom, h / zoom
    x, y = min(max(cx * W - w / 2, 0), W - w), min(max(cy * H - h / 2, 0), H - h)
    w, h = min(even(w), W // 2 * 2), min(even(h), H // 2 * 2)
    return w, h, min(int(x / 2) * 2, W - w), min(int(y / 2) * 2, H - h)


def files_in(folder):
    out = []
    for r, ds, fs in os.walk(folder):
        ds[:] = sorted(d for d in ds if not d.startswith(".") and d != "__MACOSX")
        out += [Path(r) / f for f in sorted(fs) if not f.startswith(".")]
    return out


def sheet(images, labels, cols, path, cell=(200, 356), bar=20):
    """pictures side by side with labels, for looking at"""
    w, h = cell
    r = []
    for im, t in zip(images, labels):
        c = np.full((h + bar, w, 3), 24, np.uint8)
        if im is not None:
            s = min(w / im.shape[1], h / im.shape[0])
            q = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
            y, x = bar + (h - q.shape[0]) // 2, (w - q.shape[1]) // 2
            c[y:y + q.shape[0], x:x + q.shape[1]] = q
        cv2.putText(c, str(t), (4, bar - 6), cv2.FONT_HERSHEY_SIMPLEX, .43, (90, 255, 255), 1, cv2.LINE_AA)
        r.append(np.pad(c, ((0, 2), (0, 2), (0, 0))))
    while len(r) % cols: r.append(np.zeros_like(r[0]))
    write(path, np.vstack([np.hstack(r[k:k + cols]) for k in range(0, len(r), cols)]), 88)


def write(path, im, q=95):
    """also works for folders with non-Latin names, unlike cv2.imwrite on Windows"""
    e = Path(path).suffix
    ok, b = cv2.imencode(e, im, [cv2.IMWRITE_JPEG_QUALITY, q] if e == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 1])
    t = f"{path}.part"
    b.tofile(t)
    os.replace(t, path)


def load(path, flag=cv2.IMREAD_COLOR):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    if im is None: raise RuntimeError(f"broken picture {path}")
    return im


def say(*a):
    print(*a, flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]: say(p, probe(p))
