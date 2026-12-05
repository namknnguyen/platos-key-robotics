"""Backup slides as .pptx (imports into Google Slides): one full-bleed slide image per deck slide (Google Slides
drops embedded videos; link the YouTube video instead). Needs python-pptx. usage: python3 showcase/make_pptx.py (after showcase/make_video.py rendered the PNGs)"""
import os, glob
from pptx import Presentation
from pptx.util import Emu

S = os.path.dirname(os.path.abspath(__file__)); SL = os.path.join(S, "video", "slides")
p = Presentation(); p.slide_width, p.slide_height = Emu(12192000), Emu(6858000)  # 16:9
blank = p.slide_layouts[6]
for f in sorted(glob.glob(os.path.join(SL, "slide_*.png"))):
    s = p.slides.add_slide(blank)
    s.shapes.add_picture(f, 0, 0, p.slide_width, p.slide_height)
out = os.path.join(S, "deck.pptx"); p.save(out); print("wrote", out)
