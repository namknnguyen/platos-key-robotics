"""Slides only (no video, no voice): renders showcase/deck.html to one PNG per slide (showcase/video/slides/) and builds
showcase/deck.pptx for Google Slides import (python-pptx). usage: python3 showcase/make_slides.py"""
import os, re, glob, subprocess

S = os.path.dirname(os.path.abspath(__file__)); SL = os.path.join(S, "video", "slides"); os.makedirs(SL, exist_ok=True)
CHROME = os.path.expanduser("~/Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell")
deck = "file://" + os.path.join(S, "deck.html")
n = len(re.findall(r'<section class="slide"', open(os.path.join(S, "deck.html")).read()))
for f in glob.glob(os.path.join(SL, "slide_*.png")): os.remove(f)
for i in range(1, n + 1):
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1080", "--virtual-time-budget=3000",
                    f"--screenshot={os.path.join(SL, f'slide_{i:02d}.png')}", f"{deck}?clean#{i}"], check=True, capture_output=True)
print(n, "slides ->", SL)
from pptx import Presentation
from pptx.util import Emu
p = Presentation(); p.slide_width, p.slide_height = Emu(12192000), Emu(6858000)
for f in sorted(glob.glob(os.path.join(SL, "slide_*.png"))):
    p.slides.add_slide(p.slide_layouts[6]).shapes.add_picture(f, 0, 0, p.slide_width, p.slide_height)
out = os.path.join(S, "deck.pptx"); p.save(out); print("wrote", out)
