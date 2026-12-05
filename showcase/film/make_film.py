"""The pitch film: no voice-over. Kinetic text, animated robot arms, real latent clouds, real simulation clips and an
original synthesized background track (make_music.py). Every number on screen is copied from REPORT.md.
usage: python3 showcase/film/make_film.py            -> FINAL/platos_key_film.mp4
       python3 showcase/film/make_film.py --stills 5,30,60   (PNG stills at those seconds, for checking)"""
import sys, os, json, csv, math, colorsys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
W, H, FPS = 1920, 1080, 30
BG = (9, 13, 28); WHITE = (240, 244, 250); DIM = (138, 150, 172); FAINT = (70, 82, 108)
BLUE = (37, 125, 224); BLUE_L = (96, 168, 255); ORANGE = (244, 114, 48); GRAY = (156, 156, 156)
GREEN = (70, 200, 120); CARD = (18, 26, 48); CARD_EDGE = (40, 54, 88)
AV = "/System/Library/Fonts/Avenir Next.ttc"; FW = dict(heavy=8, bold=0, demi=2, med=5, reg=7, it=4)
_fc = {}


def F(w, s):
    k = (w, s)
    if k not in _fc: _fc[k] = ImageFont.truetype(AV, s, index=FW[w])
    return _fc[k]


clamp = lambda x, a=0.0, b=1.0: max(a, min(b, x))
def ease(x): x = clamp(x); return x * x * (3 - 2 * x)
def eout(x): x = clamp(x); return 1 - (1 - x) ** 3
def mix(c0, c1, a): return tuple(int(round(c0[i] + (c1[i] - c0[i]) * a)) for i in range(3))
def fade(col, a, bg=BG): return mix(bg, col, clamp(a))


# ---------------- text ----------------
def layout(segs, f, maxw):
    sp = f.getlength(" "); lines = [[]]; cur = 0.0
    for txt, c in segs:
        for wd in txt.split(" "):
            if not wd: continue
            wl = f.getlength(wd)
            if maxw and lines[-1] and cur + sp + wl > maxw: lines.append([]); cur = 0.0
            if lines[-1]: cur += sp
            lines[-1].append((wd, c, cur, wl)); cur += wl
    return lines


def rich(d, segs, x, y, size, w="heavy", t=99, t0=0, per=0.055, dur=0.5, maxw=None, lh=1.2, center=False, out=1.0):
    """word-by-word kinetic text. segs: str or [(text, colour)]. x is the left edge (or centre if center). returns bottom y."""
    if isinstance(segs, str): segs = [(segs, WHITE)]
    f = F(w, size); lines = layout(segs, f, maxw); i = 0
    for li, ln in enumerate(lines):
        lw = ln[-1][2] + ln[-1][3] if ln else 0
        x0 = x - lw / 2 if center else x
        for wd, c, off, wl in ln:
            e = eout((t - t0 - i * per) / dur) * out
            if e > 0:
                d.text((x0 + off, y + li * size * lh + (1 - e) * size * 0.45), wd, font=f, fill=fade(c, e))
            i += 1
    return y + len(lines) * size * lh


def txt(d, s, x, y, size, w="med", col=WHITE, a=1.0, anchor="la"):
    if a > 0: d.text((x, y), s, font=F(w, size), fill=fade(col, a), anchor=anchor)


def countup(target, p, dec=1, suffix="%"):
    if p >= 1: return f"{target:.{dec}f}{suffix}"
    return f"{target * ease(p):.{dec}f}{suffix}"


# ---------------- background ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
_r = np.sqrt(((xx - 0.28 * W) / W) ** 2 + ((yy - 0.15 * H) / H) ** 2)
_g = np.clip(1 - _r / 1.0, 0, 1)[..., None] ** 1.6
BG_ARR = (np.array(BG, np.float32) + _g * np.array([16, 26, 54], np.float32)).astype(np.uint8)
del yy, xx, _r, _g
prng = np.random.default_rng(5)
PART = np.c_[prng.uniform(0, W, 70), prng.uniform(0, H, 70), prng.uniform(-6, 6, 70), prng.uniform(-4, 4, 70),
             prng.uniform(1.5, 3.5, 70), prng.uniform(0.25, 0.6, 70)]


def background(tg):
    im = Image.fromarray(BG_ARR.copy()); d = ImageDraw.Draw(im)
    for x, y, vx, vy, r, a in PART:
        px = (x + vx * tg) % W; py = (y + vy * tg) % H
        d.ellipse((px - r, py - r, px + r, py + r), fill=fade((90, 130, 210), a * 0.55))
    return im, d


def footer(d, a=1.0):
    txt(d, "all results in simulation", W - 40, H - 34, 22, "med", FAINT, a, "ra")


# ---------------- robots ----------------
def fk(spec, q):
    b = np.array(spec["base"], float); ang = spec["theta"]; pts = [b.copy()]
    for l, qi in zip(spec["links"], q):
        ang += qi; b = b + l * np.array([math.cos(ang), math.sin(ang)]); pts.append(b.copy())
    return pts


def arm_tile(spec, t, size, goal=None, haz=None, view=1.45, col=WHITE, joint=BLUE_L, bg=CARD, seed=0, lw=None):
    """one robot in its square workspace, animated by smooth joint motion. returns an Image."""
    im = Image.new("RGB", (size, size), bg); d = ImageDraw.Draw(im)
    m = lambda p: (size / 2 + p[0] / view * size / 2, size / 2 - p[1] / view * size / 2)
    ws = 0.45; a, b = m((-ws, ws)), m((ws, -ws))
    d.rectangle((a[0], a[1], b[0], b[1]), outline=fade(DIM, 0.35), width=max(1, size // 160))
    if haz is not None:
        c = m(haz); r = 0.15 / view * size / 2
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=ORANGE)
    if goal is not None:
        c = m(goal); r = max(4, size / 40)
        d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=GREEN)
    n = len(spec["links"]); rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 6.28, n); fr = rng.uniform(0.35, 0.8, n)
    q = [0.55 * math.sin(fr[i] * t + ph[i]) + (0.35 if i else 0.0) * (-1) ** i for i in range(n)]
    pts = [m(p) for p in fk(spec, q)]; lw = lw or max(3, size // 45)
    d.line(pts, fill=col, width=lw, joint="curve")
    for p in pts[1:-1]:
        r = lw * 0.9; d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=joint)
    p = pts[-1]; r = lw * 1.2; d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=WHITE)
    p = pts[0]; r = lw * 1.6; d.rectangle((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(200, 210, 230))
    return im


def paste_card(im, tile, x, y, a=1.0, edge=CARD_EDGE, ew=2, radius=14):
    if a <= 0: return
    if a < 1: tile = Image.blend(Image.new("RGB", tile.size, BG), tile, a)
    mask = Image.new("L", tile.size, 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, tile.size[0] - 1, tile.size[1] - 1), radius, fill=255)
    im.paste(tile, (int(x), int(y)), mask)
    ImageDraw.Draw(im).rounded_rectangle((x, y, x + tile.size[0] - 1, y + tile.size[1] - 1), radius, outline=fade(edge, a), width=ew)


def lock(d, cx, cy, s, col):
    d.arc((cx - s * 0.45, cy - s * 0.95, cx + s * 0.45, cy - s * 0.05), 180, 360, fill=col, width=max(2, int(s * 0.16)))
    d.line((cx - s * 0.45, cy - s * 0.5, cx - s * 0.45, cy - s * 0.1), fill=col, width=max(2, int(s * 0.16)))
    d.line((cx + s * 0.45, cy - s * 0.5, cx + s * 0.45, cy - s * 0.1), fill=col, width=max(2, int(s * 0.16)))
    d.rounded_rectangle((cx - s * 0.7, cy - s * 0.15, cx + s * 0.7, cy + s * 0.75), s * 0.15, fill=col)


# ---------------- data ----------------
sys.path.insert(0, ROOT)
from robokey.env import ZOO_SPEC  # noqa: E402
FLEET = {k: dict(v, base=list(v["base"])) for k, v in ZOO_SPEC.items()}
LAT = np.load(os.path.join(HERE, "latents_A2_C4.npz"))
_A = LAT["A"] - LAT["ma"]; _B = LAT["B"] - LAT["mb"]
_Vb = np.linalg.svd(_B, full_matrices=False)[2]; _Va = np.linalg.svd(_A, full_matrices=False)[2]
_sd = (_B @ _Vb[:2].T).std()
PB = (_B @ _Vb[:3].T) / _sd                        # target robot's latents, its own top-3 PCs
PA_OWN = (_A @ _Va[:2].T) / ((_A @ _Va[:2].T).std())   # source robot's latents in its own basis
PK = (float(LAT["s"]) * _A @ LAT["R"] @ _Vb[:2].T) / _sd   # source latents through the key, in the target's basis
_ga = np.arctan2(LAT["goal"][:, 1], LAT["goal"][:, 0])
PCOL = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(((g + math.pi) / (2 * math.pi) + 0.55) % 1, 0.62, 0.98)) for g in _ga]
SWEEP = [dict(robot=int(r["robot"]), deploy=r["deploy"] == "True", spec=json.loads(r["spec"]))
         for r in csv.DictReader(open(os.path.join(ROOT, "analysis", "sweep", "robots.csv")))]
SNAME = dict(cart="Cartesian", polar="polar", heat="heat-map")
N_CLAIMS, N_NUMBERS = 121, 866   # evidence build (python3 evidence/build.py REPORT.md): claims, numbers checked
LANES = ("5 lanes", "3-D arms · pixels · practice", "RL · new bodies, in parallel")


def cloud3d(d, cx, cy, scale, ang, a, tilt=0.35):
    ca, sa = math.cos(ang), math.sin(ang); ct, st = math.cos(tilt), math.sin(tilt)
    x = PB[:, 0] * ca + PB[:, 2] * sa; z = -PB[:, 0] * sa + PB[:, 2] * ca
    y = PB[:, 1] * ct - z * st; z2 = PB[:, 1] * st + z * ct
    for i in np.argsort(z2):
        dep = clamp(0.55 + 0.18 * z2[i], 0.25, 1.0); r = 3 + 2.5 * dep
        px, py = cx + x[i] * scale, cy - y[i] * scale
        d.ellipse((px - r, py - r, px + r, py + r), fill=fade(PCOL[i], a * dep))


# ---------------- clips ----------------
class Clip:
    def __init__(self, path, crop, size, start=0.0):
        self.size = size; self.n = size[0] * size[1] * 3; self.last = None
        vf = f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]},scale={size[0]}:{size[1]}:flags=lanczos,fps={FPS}"
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(start), "-i", path, "-vf", vf, "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

    def next(self):
        b = self.p.stdout.read(self.n)
        if len(b) == self.n: self.last = Image.frombuffer("RGB", self.size, b)
        return self.last


_clips = {}
def clip(key, *a, **k):
    if key not in _clips: _clips[key] = Clip(*a, **k)
    return _clips[key].next()


# ---------------- scenes ----------------
def s_title(im, d, t, D, tg):
    cloud3d(d, 1380, 560, 210, 0.25 * tg, ease(t / 2.5) * 0.9)
    rich(d, "Plato's Key", 140, 330, 150, "heavy", t, 0.4, per=0.15, dur=0.8)
    rich(d, [("for robots", BLUE_L)], 146, 520, 88, "demi", t, 1.2, dur=0.8)
    rich(d, "Every robot you train leaves a key behind.", 146, 680, 44, "med", t, 3.0, per=0.07)
    txt(d, "Alloy Robotics × OpenAI Physical AI Hackathon  ·  5 Dec 2026", 146, 960, 26, "med", DIM, ease((t - 5) / 1))
    txt(d, "real latents of one of our robots' world models (rotating)", 1380, 860, 20, "it", FAINT, ease((t - 5) / 1), "ma")


PROB_W = [(0.25, -0.2, -0.2, 0.25), (-0.3, 0.15, 0.2, -0.15), (0.0, 0.3, 0.05, -0.15), (0.3, 0.25, -0.2, -0.1),
          (-0.2, -0.3, 0.15, 0.1), (0.1, -0.3, -0.25, 0.15)]


def s_problem(im, d, t, D, tg):
    names = list(FLEET); tw = 270
    for k, nm in enumerate(names):
        a = ease((t - 0.3 - 0.25 * k) / 0.6)
        if a <= 0: continue
        sp = FLEET[nm]; g = PROB_W[k]
        tile = arm_tile(sp, tg * 1.1 + k, tw, goal=g[:2], haz=g[2:], seed=k)
        x = 990 + (k % 3) * (tw + 22); y = 200 + (k // 3) * (tw + 92)
        paste_card(im, tile, x, y, a)
        txt(d, f"{nm}  ·  {len(sp['links'])} joints", x + tw / 2, y + tw + 10, 24, "demi", WHITE, a, "ma")
        txt(d, f"{SNAME[sp['modality']]} sensor", x + tw / 2, y + tw + 42, 22, "med", DIM, a, "ma")
        la = ease((t - 6.4 - 0.12 * k) / 0.5)
        if la > 0: lock(d, x + tw - 30, y + 34, 18, fade(ORANGE, la))
    y = rich(d, "Every robot has different joints, sensors and physics.", 110, 230, 58, "heavy", t, 0.5, maxw=820)
    y = rich(d, [("What one robot learns is", WHITE), ("locked inside its body.", ORANGE)], 110, y + 40, 58, "heavy", t, 6.0, maxw=820)
    y = rich(d, "So every new robot learns it all again, through its own failures.", 110, y + 40, 40, "med", t, 10.5, maxw=820)
    rich(d, [("“What breaks at robot 100 that did not break at robot 1?”", BLUE_L)], 110, y + 50, 30, "it", t, 14.0, maxw=860)
    txt(d, "— from the challenge brief", 110, y + 100, 24, "med", DIM, ease((t - 15) / 0.6))


def s_insight(im, d, t, D, tg):
    txt(d, "AN IDEA FROM LANGUAGE-MODEL INTERPRETABILITY", W / 2, 70, 26, "demi", BLUE_L, ease((t - 0.2) / 0.6), "ma")
    rich(d, "Different models learn the same world, up to one rotation.", W / 2, 120, 54, "heavy", t, 0.6, center=True, maxw=1700)
    txt(d, "“Plato's Key”, Hazy Research, 25 Nov 2026", W / 2, 200, 24, "it", DIM, ease((t - 2.5) / 0.6), "ma")
    CL, CR, S = (520, 600), (1400, 600), 120
    a0 = ease((t - 3.2) / 1.0)
    tf = 9.0  # key applied
    for i in range(len(PB)):
        # target robot: rings
        x, y = CR[0] + PB[i, 0] * S, CR[1] - PB[i, 1] * S
        d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=fade(PCOL[i], a0 * 0.85), width=2)
    for i in range(len(PB)):
        p = ease((t - tf - 0.004 * i) / 2.6)
        x0, y0 = CL[0] + PA_OWN[i, 0] * S, CL[1] - PA_OWN[i, 1] * S
        x1, y1 = CR[0] + PK[i, 0] * S, CR[1] - PK[i, 1] * S
        lift = math.sin(math.pi * p) * 140
        x, y = x0 + (x1 - x0) * p, y0 + (y1 - y0) * p - lift
        d.ellipse((x - 4.5, y - 4.5, x + 4.5, y + 4.5), fill=fade(PCOL[i], a0))
    la = a0 * (1 - ease((t - tf) / 1.0))
    txt(d, "Robot A2's world model", CL[0], 900, 32, "demi", WHITE, la, "ma")
    txt(d, "2 joints  ·  Cartesian sensor", CL[0], 944, 24, "med", DIM, la, "ma")
    txt(d, "Robot C4's world model", CR[0], 900, 32, "demi", WHITE, a0, "ma")
    txt(d, "4 joints  ·  heat-map sensor", CR[0], 944, 24, "med", DIM, a0, "ma")
    txt(d, "each dot: one calibration pose  ·  colour: where the goal is", W / 2, 240, 22, "it", DIM, a0, "ma")
    if t > 6.0:
        rich(d, [("One rotation.", BLUE_L)], 150, 330, 50, "heavy", t, 6.0)
        rich(d, "Closed form.", 150, 400, 50, "heavy", t, 6.8)
        rich(d, "No task labels.", 150, 470, 50, "heavy", t, 7.6)
        rich(d, [("Fitted in about a millisecond.", DIM)], 150, 560, 32, "med", t, 12.2)
        rich(d, [("Robot A2's latents, turned by the key, land on robot C4's.", WHITE)], 150, 640, 30, "demi", t, 13.6, maxw=560)
    txt(d, "Illustration with real data: the 8-D world latents of two fleet robots on the same 512 calibration poses, shown in 2-D.",
        W / 2, 1010, 21, "it", FAINT, a0, "ma")


def s_demo(im, d, t, D, tg):
    rich(d, "A robot that never existed", 135, 50, 62, "heavy", t, 0.2)
    rich(d, [("4 joints  ·  heat-map sensor  ·  its own world model from random play  ·  zero task labels", DIM)], 137, 135, 28, "med", t, 1.0, per=0.03)
    fr = clip("demo", os.path.join(ROOT, "showcase", "videos", "new_robot_heatmap_keyed_vs_random.mp4"), (0, 26, 660, 284), (1650, 710), start=0.0)
    a = ease((t - 0.8) / 0.8)
    if fr is not None: paste_card(im, fr, 135, 195, a, edge=(200, 210, 230), radius=18)
    p = (t - 9.5) / 2.2
    if t > 9.5:
        xL, xR = 135 + 200 * 2.5, 135 + 478 * 2.5
        txt(d, "WITH THE KEY", xL, 925, 26, "demi", BLUE_L, ease(p * 2), "ma")
        txt(d, countup(67, p, 0) + " success", xL, 958, 62, "heavy", BLUE_L, ease(p * 2), "ma")
        txt(d, "RANDOM ROTATION (CONTROL)", xR, 925, 26, "demi", GRAY, ease(p * 2), "ma")
        txt(d, "0% success", xR, 958, 62, "heavy", GRAY, ease(p * 2), "ma")
        txt(d, "100 episodes, one recorded run  ·  straight line that knows the goal: 40%  ·  clip: episodes with the hot plate in the way",
            W / 2, 1042, 20, "it", FAINT, ease((t - 12) / 1), "ma")


def bar(d, x, y, w, h, frac, col, a):
    d.rounded_rectangle((x, y, x + w, y + h), h / 2, fill=fade((26, 36, 62), a))
    if frac > 0.004: d.rounded_rectangle((x, y, x + max(h, w * frac), y + h), h / 2, fill=fade(col, a))


def s_bars(im, d, t, D, tg):
    rich(d, "Six different arms. Zero task labels.", 135, 60, 62, "heavy", t, 0.2)
    rich(d, [("Success at reaching the goal  ·  12 robot-seeds × 200 episodes each", DIM)], 137, 145, 28, "med", t, 0.9, per=0.03)
    rows = [("Plato's Key (borrowed through one rotation)", 67.1, BLUE), ("Straight line that knows the goal", 35.5, ORANGE),
            ("Random rotation (control)", 1.3, GRAY)]
    for k, (lab, v, c) in enumerate(rows):
        a = ease((t - 1.2 - 0.3 * k) / 0.5); p = (t - 1.6 - 0.3 * k) / 2.2; y = 245 + k * 118
        txt(d, lab, 135, y, 30, "demi", WHITE, a)
        bar(d, 135, y + 44, 1250, 44, v / 100 * eout(p), c, a)
        txt(d, countup(v, p), 135 + max(44, 1250 * v / 100 * eout(p)) + 24, y + 34, 50, "heavy", c if c != GRAY else WHITE, a)
    a = ease((t - 7.5) / 0.6)
    txt(d, "Touched the hot plate", 135, 640, 34, "heavy", WHITE, a)
    for k, (lab, v, c) in enumerate([("Plato's Key", 12.5, BLUE), ("Straight line", 62.1, ORANGE)]):
        p = (t - 8.0 - 0.3 * k) / 2.0; y = 700 + k * 74
        txt(d, lab, 135, y + 6, 26, "demi", DIM, a)
        bar(d, 360, y, 900, 36, v / 100 * eout(p), c, a)
        txt(d, countup(v, p), 360 + max(36, 900 * v / 100 * eout(p)) + 20, y - 6, 40, "heavy", WHITE, a)
    a = ease((t - 12.0) / 0.6)
    if a > 0:
        d.rounded_rectangle((1440, 640, 1800, 860), 22, fill=fade((20, 40, 80), a), outline=fade(BLUE_L, a), width=3)
        txt(d, countup(60, (t - 12.0) / 1.6, 0, "") + " / 60", 1620, 668, 84, "heavy", BLUE_L, a, "ma")
        txt(d, "pre-registered tests:", 1620, 780, 24, "demi", WHITE, a, "ma")
        txt(d, "the key beat both controls", 1620, 812, 24, "demi", WHITE, a, "ma")
    footer(d, ease(t))


def s_sweep(im, d, t, D, tg):
    rich(d, "20 robot designs nobody had built", 135, 50, 62, "heavy", t, 0.2)
    rich(d, [("random joints, link lengths, bases, gains and sensors  ·  each trained its own world model on Antioch", DIM)], 137, 135, 28, "med", t, 0.9, per=0.03)
    tw, th, gx, gy = 316, 164, 18, 16; x0, y0 = 135, 200
    for k, r in enumerate(SWEEP):
        a = ease((t - 0.8 - 0.08 * k) / 0.5)
        if a <= 0: continue
        x = x0 + (k % 5) * (tw + gx); y = y0 + (k // 5) * (th + gy)
        lit = ease((t - 5.0 - 0.32 * k) / 0.35)
        tile = Image.new("RGB", (tw, th), CARD)
        tile.paste(arm_tile(r["spec"], tg + k, th - 16, view=2.0, seed=10 + k, lw=4,
                            col=WHITE if r["deploy"] or lit < 0.5 else GRAY), (8, 8))
        td = ImageDraw.Draw(tile); sp = r["spec"]
        td.text((th + 4, 16), f"Robot {r['robot']:02d}", font=F("demi", 24), fill=WHITE)
        td.text((th + 4, 50), f"{len(sp['links'])} joints", font=F("med", 20), fill=DIM)
        td.text((th + 4, 76), SNAME[sp['modality']], font=F("med", 20), fill=DIM)
        if lit > 0:
            if r["deploy"]:
                cc = mix(CARD, BLUE_L, lit); td.line([(th + 6, 126), (th + 13, 133), (th + 26, 116)], fill=cc, width=4)
                td.text((th + 34, 112), "beat both", font=F("demi", 22), fill=cc)
            else:
                td.text((th + 4, 104), "gate: don't", font=F("demi", 20), fill=mix(CARD, GRAY, lit))
                td.text((th + 4, 132), "deploy", font=F("demi", 20), fill=mix(CARD, GRAY, lit))
        edge = mix(CARD_EDGE, BLUE_L if r["deploy"] else GRAY, lit)
        paste_card(im, tile, x, y, a, edge=edge, ew=3 if lit > 0.5 else 2)
    a = ease((t - 12.6) / 0.6)
    if a > 0:
        txt(d, "The label-free gate cleared 19 of 20, and refused the one robot that reached only 42% of the calibration poses.",
            W / 2, 935, 28, "med", WHITE, a, "ma")
        txt(d, "All 19 beat both baselines:", 640, 985, 40, "heavy", BLUE_L, ease((t - 13.6) / 0.6), "ma")
        txt(d, "68.1% success vs 35.9% for the straight line", 1300, 990, 34, "demi", WHITE, ease((t - 14.2) / 0.6), "ma")
    footer(d, ease(t))


def s_panda(im, d, t, D, tg):
    rich(d, "Real arm kinematics, in 3-D", 135, 50, 62, "heavy", t, 0.2)
    rich(d, [("A Franka Panda borrows value and safety knowledge learned only by a UR5e and an SO-101", DIM)], 137, 135, 28, "med", t, 0.9, per=0.03)
    fr = clip("panda", os.path.join(ROOT, "lanes", "t1_3d", "figures", "arrive_Panda_seed11_ep78.mp4"), (0, 98, 1650, 606), (1650, 606))
    if fr is not None: paste_card(im, fr, 135, 195, ease((t - 0.8) / 0.8), edge=(200, 210, 230), radius=18)
    a = ease((t - 6.5) / 0.6)
    if a > 0:
        txt(d, countup(69.3, (t - 6.5) / 2.0), 135, 838, 96, "heavy", BLUE_L, a)
        txt(d, "success with the fleet's knowledge (2 seeds × 200 episodes)", 560, 850, 34, "demi", WHITE, a)
        txt(d, "better than the Panda's own fully labelled model: 61.5%", 560, 900, 34, "demi", WHITE, ease((t - 8.5) / 0.6))
        txt(d, "clip: one example episode (seed 11) where the key succeeds and both others fail", 135, 1000, 21, "it", FAINT, ease((t - 9.5) / 0.6))
    footer(d, ease(t))


def s_body(im, d, t, D, tg):
    rich(d, "Bodies transfer too", 135, 50, 62, "heavy", t, 0.2)
    rich(d, [("A robot steers with another robot's entire world model, its dynamics included", DIM)], 137, 135, 28, "med", t, 0.9, per=0.03)
    sp = FLEET["D5"]; tw = 330
    for k, (x, lab, mod) in enumerate([(135, "donor", "Cartesian"), (585, "new robot", "heat-map")]):
        a = ease((t - 0.8 - 0.3 * k) / 0.6)
        paste_card(im, arm_tile(sp, tg, tw, goal=(0.2, -0.15), haz=(-0.15, 0.2), seed=3), x, 230, a)
        txt(d, f"D5 · {mod} sensor", x + tw / 2, 580, 26, "demi", WHITE, a, "ma")
        txt(d, lab, x + tw / 2, 616, 24, "med", DIM, a, "ma")
    a = ease((t - 2.0) / 0.6)
    if a > 0:
        d.line((478, 395, 572, 395), fill=fade(BLUE_L, a), width=5); d.polygon([(572, 383), (584, 395), (572, 407)], fill=fade(BLUE_L, a))
        txt(d, "world key", 528, 330, 20, "demi", BLUE_L, a, "ma"); txt(d, "+ body key", 528, 418, 20, "demi", BLUE_L, a, "ma")
    rows = [("Borrowed whole world model, through the keys", 59.4, BLUE), ("Straight line that knows the goal", 35.7, ORANGE),
            ("Body key replaced by a random rotation", 34.3, GRAY), ("Both keys random", 1.4, GRAY)]
    for k, (lab, v, c) in enumerate(rows):
        a = ease((t - 2.6 - 0.3 * k) / 0.5); p = (t - 3.0 - 0.3 * k) / 2.0; y = 230 + k * 100
        txt(d, lab, 1010, y, 26, "demi", WHITE, a)
        bar(d, 1010, y + 38, 640, 36, v / 100 * eout(p), c, a)
        txt(d, countup(v, p), 1010 + max(36, 640 * v / 100 * eout(p)) + 20, y + 30, 40, "heavy", c if c != GRAY else WHITE, a)
    a = ease((t - 7.0) / 0.6)
    if a > 0:
        d.rounded_rectangle((1010, 660, 1840, 790), 22, fill=fade((20, 40, 80), a), outline=fade(BLUE_L, a), width=3)
        txt(d, countup(12, (t - 7.0) / 1.2, 0, "") + " of 12", 1050, 680, 72, "heavy", BLUE_L, a)
        txt(d, "pair-seeds: beat every control", 1425, 710, 28, "demi", WHITE, a)
    txt(d, "Exploratory lane, in simulation: the same arm with each of three sensors, seeds 50 and 51, 100 episodes per robot-seed.",
        W / 2, 905, 24, "med", DIM, ease((t - 8.5) / 0.6), "ma")
    txt(d, "The new robot still trains its own encoder; the keys map it into the donor's frame, and the donor's dynamics and heads plan.",
        W / 2, 945, 24, "med", DIM, ease((t - 9.0) / 0.6), "ma")
    footer(d, ease(t))


def s_labels(im, d, t, D, tg):
    rich(d, "Fewer labels. Less practice.", 135, 50, 62, "heavy", t, 0.2)
    # left: label curve (v2, median held-out value-head R²)
    gx, gy, gw, gh = 190, 300, 760, 520
    a = ease((t - 0.6) / 0.6)
    txt(d, "How well a new robot predicts value (R²)", 135, 200, 30, "demi", WHITE, a)
    d.line((gx, gy + gh, gx + gw, gy + gh), fill=fade(FAINT, a), width=2)
    for v in (0.25, 0.5, 0.75, 1.0):
        yv = gy + gh - v * gh; d.line((gx, yv, gx + gw, yv), fill=fade((28, 38, 64), a), width=1)
        txt(d, f"{v:.2f}", gx - 14, yv - 12, 20, "med", DIM, a, "ra")
    labs = [30, 100, 300, 1000]; vals = [0.32, 0.87, 0.97, 0.98]
    X = lambda n: gx + 40 + (math.log10(n) - math.log10(30)) / (math.log10(1000) - math.log10(30)) * (gw - 80)
    for n in labs: txt(d, f"{n:,}", X(n), gy + gh + 12, 22, "med", DIM, a, "ma")
    txt(d, "the robot's own labels", gx + gw / 2, gy + gh + 46, 22, "it", DIM, a, "ma")
    p = ease((t - 1.2) / 1.0)
    if p > 0:
        yk = gy + gh - 0.96 * gh
        for xs in range(int(X(30)), int(X(30) + (X(1000) - X(30)) * p), 22): d.line((xs, yk, xs + 12, yk), fill=BLUE_L, width=5)
        txt(d, "through the key, zero labels: 0.96", X(30), yk - 44, 24, "demi", BLUE_L, p)
    q = (t - 2.6) / 3.0
    if q > 0:
        pts = [(X(n), gy + gh - v * gh) for n, v in zip(labs, vals)]; segs = len(pts) - 1; u = clamp(q) * segs
        draw = pts[:int(u) + 1]
        if int(u) < segs: f = u - int(u); a0, b0 = pts[int(u)], pts[int(u) + 1]; draw.append((a0[0] + (b0[0] - a0[0]) * f, a0[1] + (b0[1] - a0[1]) * f))
        d.line(draw, fill=ORANGE, width=5, joint="curve")
        for (x, y), v in zip(pts[:int(u) + 1], vals):
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=ORANGE); txt(d, f"{v:.2f}", x + 12, y + 8, 22, "demi", ORANGE)
        txt(d, "learning from its own labels", X(100) + 30, gy + gh - 0.55 * gh, 24, "demi", ORANGE, ease(q))
    rich(d, [("The key is worth about", WHITE), ("300 of the robot's own labels", BLUE_L), ("(11 of 12 tests).", DIM)], 135, 945, 30, "demi", t, 6.2, maxw=1000)
    # right: practice budget
    x0 = 1110; a = ease((t - 8.0) / 0.6)
    txt(d, "With only 25 play trajectories", x0, 200, 30, "demi", WHITE, a)
    for k, (lab, v, c) in enumerate([("Through the key", 43.1, BLUE), ("Own heads from its 1,025 labelled states", 30.1, ORANGE)]):
        p = (t - 8.6 - 0.35 * k) / 2.0; y = 300 + k * 170
        txt(d, lab, x0, y, 26, "demi", DIM, a)
        bar(d, x0, y + 44, 560, 50, v / 60 * eout(p), c, a)
        txt(d, countup(v, p), x0, y + 104, 44, "heavy", WHITE, a)
    rich(d, [("success, better in all 4 target-seeds. From 100 trajectories on, its own labels win.", DIM)], x0, 660, 26, "med", t, 11.5, maxw=640)
    footer(d, ease(t))


def s_today(im, d, t, D, tg):
    rich(d, "Built from scratch, today", W / 2, 70, 66, "heavy", t, 0.2, center=True)
    tiles = [("60/60", "pre-registered pair-seeds:", "the key beat both controls"), ("12/12", "on published UR5e, Panda", "and SO-101 kinematics"),
             ("20", "never-seen robot designs", "trained and tested on Antioch"), ("~1 ms", "to fit a new robot's key", "(closed form, no training)"),
             (f"{N_CLAIMS}", f"automated checks tie all {N_NUMBERS}", "numbers to the runs that made them"), (LANES[0], LANES[1], LANES[2])]
    tw, th = 520, 300
    for k, (big, l1, l2) in enumerate(tiles):
        a = ease((t - 1.0 - 0.45 * k) / 0.6); x = 135 + (k % 3) * (tw + 45); y = 230 + (k // 3) * (th + 40)
        if a <= 0: continue
        d.rounded_rectangle((x, y + (1 - a) * 30, x + tw, y + th + (1 - a) * 30), 22, fill=fade(CARD, a), outline=fade(CARD_EDGE, a), width=2)
        yo = y + (1 - a) * 30
        txt(d, big, x + tw / 2, yo + 40, 96 if len(big) < 8 else 54, "heavy", BLUE_L, a, "ma")
        txt(d, l1, x + tw / 2, yo + 190, 28, "demi", WHITE, a, "ma"); txt(d, l2, x + tw / 2, yo + 228, 28, "med", DIM, a, "ma")
    txt(d, "Hypotheses written down before the runs  ·  fresh seeds  ·  the full report keeps every result, including what did not work",
        W / 2, 960, 26, "med", DIM, ease((t - 4.5) / 0.8), "ma")
    footer(d, ease(t))


def s_close(im, d, t, D, tg):
    cloud3d(d, W / 2, 470, 230, 0.25 * tg, 0.45 * ease(t / 1.5))
    rich(d, "Every robot you train", W / 2, 330, 92, "heavy", t, 0.5, center=True, per=0.12)
    rich(d, [("leaves a key behind.", BLUE_L)], W / 2, 450, 92, "heavy", t, 1.6, center=True, per=0.12)
    txt(d, "Plato's Key for robots", W / 2, 700, 46, "demi", WHITE, ease((t - 4.0) / 0.8), "ma")
    txt(d, "one closed-form rotation  ·  zero task labels  ·  a label-free gate that says when not to trust it", W / 2, 775, 28, "med", DIM, ease((t - 5.0) / 0.8), "ma")
    txt(d, "All results in simulation. Code, report and every run: in the repository.", W / 2, 960, 24, "it", FAINT, ease((t - 6.0) / 0.8), "ma")


SCENES = [(9, s_title), (17, s_problem), (18, s_insight), (21, s_demo), (18, s_bars), (18, s_sweep), (16, s_panda),
          (13, s_body), (17, s_labels), (14, s_today), (12, s_close)]
TOTAL = sum(s[0] for s in SCENES)


def frame(tg):
    acc = 0
    for D, fn in SCENES:
        if tg < acc + D: break
        acc += D
    t = tg - acc; im, d = background(tg); fn(im, d, t, D, tg)
    g = min(1.0, t / 0.45, (D - t) / 0.45)
    if g < 1: im = Image.blend(Image.new("RGB", (W, H), (0, 0, 0)), im, clamp(g))
    return im


if __name__ == "__main__":
    if "--stills" in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else HERE
        for s in ts: frame(s).save(os.path.join(out, f"still_{s:05.1f}.png"))
        print("stills written to", out); sys.exit()
    if "--chunk" in sys.argv:  # render scenes i0..i1 (video only) for parallel rendering; join with --join
        i = sys.argv.index("--chunk"); i0, i1, out = int(sys.argv[i + 1]), int(sys.argv[i + 2]), sys.argv[i + 3]
        t0 = sum(s[0] for s in SCENES[:i0]); t1 = sum(s[0] for s in SCENES[:i1 + 1])
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                              "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for k in range(int(round(t0 * FPS)), int(round(t1 * FPS))):
            p.stdin.write(frame(k / FPS).tobytes())
        p.stdin.close(); p.wait(); print("wrote", out); sys.exit()
    if "--join" in sys.argv:  # --join a.mp4 b.mp4 ... : concatenate chunks and add the music
        parts = sys.argv[sys.argv.index("--join") + 1:]; lst = os.path.join(HERE, "_parts.txt")
        open(lst, "w").write("".join(f"file '{os.path.abspath(x)}'\n" for x in parts))
        out = os.path.join(ROOT, "FINAL", "platos_key_film.mp4"); music = os.path.join(HERE, "music.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-i", music, "-af",
                        f"afade=t=out:st={TOTAL - 4}:d=4", "-t", str(TOTAL), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
        os.remove(lst); print("wrote", out); sys.exit()
    out = os.path.join(ROOT, "FINAL", "platos_key_film.mp4"); music = os.path.join(HERE, "music.wav")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", music, "-af", f"afade=t=out:st={TOTAL - 4}:d=4", "-t", str(TOTAL), "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE); n = int(TOTAL * FPS)
    for i in range(n):
        p.stdin.write(frame(i / FPS).tobytes())
        if i % 300 == 0: print(f"{i}/{n}", flush=True)
    p.stdin.close(); p.wait(); print("wrote", out, f"{TOTAL}s")
