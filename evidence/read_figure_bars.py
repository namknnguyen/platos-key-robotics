"""Measure bar heights of a raster bar chart so values "read from a figure" come from code, not eyes.

  python3 read_figure_bars.py <image.png | paper.pdf> [--page N --image K] --ymin 0 --ymax 1 \
      --color "J-lens=dark" --color "logit=red" --color "tuned=blue"

The y axis is the longest dark vertical line; its tick marks give the pixel scale, assumed evenly spaced
from --ymin (bottom tick) to --ymax (top tick). Each bar's height is the median top edge across its
columns, walking up from the baseline so legend text and error bars above a bar are ignored.
Colour presets: dark, red, blue, green, orange; or an "r,g,b" value (matched within 40 per channel).
Check the result against the picture once; save the printed output next to the evidence.
"""
import sys, io, argparse
import numpy as np
from PIL import Image

PRESETS = {"dark": lambda p: p.sum(-1) < 200, "red": lambda p: (p[..., 0] > 180) & (p[..., 1] < 120),
           "blue": lambda p: (p[..., 2] > 160) & (p[..., 0] < 120), "green": lambda p: (p[..., 1] > 150) & (p[..., 0] < 120) & (p[..., 2] < 150),
           "orange": lambda p: (p[..., 0] > 200) & (p[..., 1] > 100) & (p[..., 1] < 190) & (p[..., 2] < 90)}

def load(a):
    if a.src.endswith(".pdf"):
        import fitz
        doc = fitz.open(a.src); xref = doc[a.page - 1].get_images(full=True)[a.image][0]
        return np.asarray(Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")).astype(int)
    return np.asarray(Image.open(a.src).convert("RGB")).astype(int)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--page", type=int, default=1); ap.add_argument("--image", type=int, default=0)
    ap.add_argument("--ymin", type=float, default=0); ap.add_argument("--ymax", type=float, required=True); ap.add_argument("--color", action="append", required=True)
    a = ap.parse_args(); img = load(a)
    dark = img.sum(2) < 200; ax = int(np.argmax(dark.sum(0)))
    rows = np.flatnonzero(dark[:, max(0, ax - 3)])
    ticks = [g.mean() for g in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)]
    y1, y0 = ticks[0], ticks[-1]; val = lambda y: a.ymin + (y0 - y) / (y0 - y1) * (a.ymax - a.ymin)
    print(f"axis x={ax}; {len(ticks)} ticks from y={y0:.1f} ({a.ymin}) to y={y1:.1f} ({a.ymax})")
    for spec in a.color:
        name, c = spec.split("=", 1)
        f = PRESETS[c] if c in PRESETS else (lambda rgb: (lambda p: (np.abs(p - np.array(rgb)) <= 40).all(-1)))(list(map(int, c.split(","))))
        m = f(img[:, ax + 5:]); m[int(y0) - 1:] = False
        cols = np.flatnonzero(m.sum(0) > 25) + ax + 5
        vals = []
        for g in np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1):
            if len(g) < 15: continue
            tops = []
            for col in g[3:-3]:
                cm = f(img[:, col:col + 1]).ravel(); y = int(y0) - 2
                while y > 0 and cm[y - 1]: y -= 1
                tops.append(y)
            vals.append(val(float(np.median(tops))))
        print(f"{name}: " + ", ".join(f"{v:.2f}" for v in vals) + (f"  (range {min(vals):.2f}-{max(vals):.2f})" if vals else ""))

if __name__ == "__main__": main()
