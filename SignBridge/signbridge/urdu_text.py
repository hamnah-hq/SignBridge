"""Draw English and Urdu (right-to-left, joined letters) text on an OpenCV/PIL image.

OpenCV's own putText cannot show Urdu. We use Pillow with TrueType fonts, plus
arabic-reshaper (joins the letters) and python-bidi (right-to-left order).

Two fonts are used: a Latin font for English text and an Urdu-capable font for Urdu.
The Urdu font is looked up in this order:
  1. the file named in the SIGNBRIDGE_FONT environment variable
  2. any .ttf/.otf in assets/fonts/  (Noto Naskh Arabic is bundled there)
  3. common system fonts (Arial, Segoe UI, Tahoma, ...)
"""
import os
from functools import lru_cache

import arabic_reshaper
try:
    from bidi import get_display            # python-bidi 0.5 and newer
except ImportError:
    from bidi.algorithm import get_display  # older python-bidi
from PIL import ImageFont

from . import config

LATIN_FONTS = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
URDU_SYSTEM_FONTS = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/GeezaPro.ttc",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def find_font_path(urdu=False):
    if urdu:
        env = os.environ.get("SIGNBRIDGE_FONT")
        if env and os.path.exists(env):
            return env
        bundled = sorted(config.FONT_DIR.glob("*.ttf")) + sorted(config.FONT_DIR.glob("*.otf"))
        if bundled:
            return str(bundled[0])
    for path in (URDU_SYSTEM_FONTS if urdu else LATIN_FONTS):
        if os.path.exists(path):
            return path
    return None


@lru_cache(maxsize=None)
def get_font(size, urdu=False):
    path = find_font_path(urdu)
    if path is None:
        print("[urdu_text] WARNING: no suitable font found. Put a .ttf in assets/fonts/.")
        return ImageFont.load_default()
    # BASIC layout = no built-in right-to-left handling, so our own reshape + bidi step is the
    # only one applied (identical result on every OS, whether or not Pillow has 'raqm').
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def shape(text):
    """Make Urdu text display correctly: join letters, then fix the direction."""
    return get_display(arabic_reshaper.reshape(text))


def draw_text(draw, xy, text, size=28, fill=(255, 255, 255), urdu=False):
    """Draw text at xy (top-left). Set urdu=True for Urdu strings."""
    draw.text(xy, shape(text) if urdu else text, font=get_font(size, urdu), fill=fill)
