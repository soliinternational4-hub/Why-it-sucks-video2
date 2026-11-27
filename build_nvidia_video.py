#!/usr/bin/env python3
"""Render the 'WHY IT SUCKS TO BE THE NEXT NVIDIA CEO' split-screen explainer.

Minimalist 2D dark-mode split screen, 1920x1080 @ 30 fps, driven by the exact
durations measured in segments.json so every animation lands on its narration.

  python build_nvidia_video.py                 # full render + mux
  python build_nvidia_video.py --stills 12,120 # QA stills only
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 30
SS = 2  # supersampling factor for the animated layer

BG = (5, 6, 10)
BANNER = (0, 0, 0)
PANEL = (10, 17, 40)          # #0A1128
PANEL_TOP = (13, 22, 50)
PANEL_BOT = (7, 12, 30)
PANEL_EDGE = (38, 58, 105)
STRIP = (4, 6, 12)
STRIP_EDGE = (24, 38, 70)
GRID = (22, 34, 62)
WHITE = (245, 247, 255)
DIM = (128, 145, 178)
DIM2 = (86, 102, 136)
GOLD = (255, 196, 64)
GOLD_DK = (176, 128, 24)
GREEN = (54, 214, 130)
RED = (236, 82, 74)
CYAN = (0, 214, 255)
ACCENT = (0, 170, 235)

LEFT = (40, 170, 910, 1040)
RIGHT = (1010, 170, 1880, 1040)
DIV = (910, 170, 1010, 1040)
LC = (70, 262, 880, 1010)     # left content box
RC = (1040, 262, 1850, 1010)  # right content box

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
F_BOLD = f"{FONT_DIR}/DejaVuSans-Bold.ttf"
F_REG = f"{FONT_DIR}/DejaVuSans.ttf"
F_MONO = f"{FONT_DIR}/DejaVuSansMono-Bold.ttf"

CHAPTERS = [
    {"n": "01", "name": "THE GOLDEN CROWN"},
    {"n": "02", "name": "THE MOAT CRUMBLES"},
    {"n": "03", "name": "THE FOUNDER PREMIUM"},
    {"n": "04", "name": "THE GEOPOLITICAL TRAP"},
]

# stock value / stress level, start and end of each chapter
DIV_TABLE = {
    1: (0.26, 0.96, 0.16, 0.46),
    2: (0.96, 0.72, 0.46, 0.63),
    3: (0.72, 0.50, 0.63, 0.79),
    4: (0.50, 0.28, 0.79, 0.97),
}


# --------------------------------------------------------------------------- maths
def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(a, b, x):
    if b == a:
        return 1.0 if x >= b else 0.0
    t = clamp01((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def ease_out(x):
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_in_out(x):
    x = clamp01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def mix(c1, c2, t):
    t = clamp01(t)
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1[:3], c2[:3]))


def shade(c, d):
    return tuple(max(0, min(255, v + d)) for v in c[:3])


# --------------------------------------------------------------------------- fonts
@lru_cache(maxsize=512)
def font(path, size):
    return ImageFont.truetype(path, max(6, int(round(size * SS))))


# --------------------------------------------------------------------------- pen
class Pen:
    """Draws in 1920x1080 design units onto a supersampled surface."""

    def __init__(self, draw, scale=SS):
        self.d = draw
        self.s = scale

    def _b(self, box):
        s = self.s
        x0, y0, x1, y1 = box
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        return [int(round(v * s)) for v in (x0, y0, x1, y1)]

    def _p(self, pts):
        s = self.s
        return [(int(round(x * s)), int(round(y * s))) for x, y in pts]

    def _w(self, w):
        return max(1, int(round(w * self.s)))

    def rect(self, box, fill=None, outline=None, width=1):
        self.d.rectangle(self._b(box), fill=fill, outline=outline, width=self._w(width))

    def rrect(self, box, r, fill=None, outline=None, width=1):
        self.d.rounded_rectangle(
            self._b(box), radius=max(1, int(round(r * self.s))), fill=fill,
            outline=outline, width=self._w(width),
        )

    def ellipse(self, box, fill=None, outline=None, width=1):
        self.d.ellipse(self._b(box), fill=fill, outline=outline, width=self._w(width))

    def circle(self, cx, cy, r, fill=None, outline=None, width=1):
        self.ellipse([cx - r, cy - r, cx + r, cy + r], fill, outline, width)

    def line(self, pts, fill, width=1):
        self.d.line(self._p(pts), fill=fill, width=self._w(width), joint="curve")

    def polygon(self, pts, fill=None, outline=None):
        self.d.polygon(self._p(pts), fill=fill, outline=outline)

    def arc(self, box, start, end, fill, width=2):
        self.d.arc(self._b(box), start, end, fill=fill, width=self._w(width))

    def text(self, xy, s, size, fill, fpath=F_BOLD, anchor="la"):
        self.d.text(
            (int(round(xy[0] * self.s)), int(round(xy[1] * self.s))),
            s, font=font(fpath, size), fill=fill, anchor=anchor,
        )

    def spaced(self, xy, s, size, fill, extra=2.0, fpath=F_BOLD, anchor="la"):
        f = font(fpath, size)
        widths = [self.d.textlength(ch, font=f) for ch in s]
        total = sum(widths) + extra * self.s * (len(s) - 1)
        x = xy[0] * self.s
        y = xy[1] * self.s
        if anchor[0] == "m":
            x -= total / 2
        elif anchor[0] == "r":
            x -= total
        asc, desc = f.getmetrics()
        if anchor[1] == "m":
            y -= (asc + desc) / 2
        elif anchor[1] in ("s", "d"):
            y -= asc
        for ch, w in zip(s, widths):
            self.d.text((x, y), ch, font=f, fill=fill)
            x += w + extra * self.s
        return total / self.s


def dashed(pen, p0, p1, color, width=2, dash=8, gap=6):
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    s = 0.0
    while s < length:
        e = min(s + dash, length)
        pen.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)], color, width)
        s = e + gap


def glow_circle(pen, cx, cy, r, color, bg, layers=5, spread=16, strength=0.55):
    for i in range(layers, 0, -1):
        rr = r + spread * i / layers
        f = strength * (1.0 - i / (layers + 1)) ** 2 * 1.7
        pen.circle(cx, cy, rr, fill=mix(bg, color, min(0.9, f)))


def glow_rrect(pen, box, rad, color, bg, layers=5, spread=14, strength=0.55):
    x0, y0, x1, y1 = box
    for i in range(layers, 0, -1):
        sp = spread * i / layers
        f = strength * (1.0 - i / (layers + 1)) ** 2 * 1.7
        pen.rrect([x0 - sp, y0 - sp, x1 + sp, y1 + sp], rad + sp,
                  fill=mix(bg, color, min(0.9, f)))


# --------------------------------------------------------------------------- icons
def stick(pen, x, y, s, color, lw=2):
    hr = 4.4 * s
    hcy = y - 27 * s
    pen.circle(x, hcy, hr, fill=color)
    pen.line([(x, hcy + hr), (x, y - 10 * s)], color, lw)
    pen.line([(x - 7.5 * s, y - 19 * s), (x + 7.5 * s, y - 19 * s)], color, lw)
    pen.line([(x, y - 10 * s), (x - 6 * s, y)], color, lw)
    pen.line([(x, y - 10 * s), (x + 6 * s, y)], color, lw)


def crown(pen, cx, cy, w, color=GOLD, jewel=(255, 240, 190)):
    h = w * 0.66
    x0, x1 = cx - w / 2, cx + w / 2
    base, top = cy + h / 2, cy - h / 2
    pts = [
        (x0, base), (x0, base - h * 0.60), (x0 + w * 0.23, base - h * 0.26),
        (cx, base - h * 0.80), (x1 - w * 0.23, base - h * 0.26), (x1, base - h * 0.60),
        (x1, base),
    ]
    pen.polygon(pts, fill=color)
    pen.rect([x0, base - h * 0.18, x1, base], fill=shade(color, -45))
    for px, py in ((x0 + w * 0.23, base - h * 0.26), (cx, base - h * 0.80),
                   (x1 - w * 0.23, base - h * 0.26)):
        pen.circle(px, py, w * 0.055, fill=jewel)
    for k in range(3):
        pen.circle(x0 + w * (0.3 + 0.2 * k), base - h * 0.09, w * 0.032, fill=jewel)


def arrow(pen, cx, cy, size, color, up=True, width=6):
    d = -1 if up else 1
    tip = (cx, cy + d * size * 0.58)
    pen.line([(cx, cy - d * size * 0.58), tip], color, width)
    pen.line([(cx - size * 0.40, cy + d * size * 0.14), tip,
              (cx + size * 0.40, cy + d * size * 0.14)], color, width)


def chip(pen, cx, cy, w, h, label, accent, bg=PANEL, glow=0.0):
    if glow > 0:
        glow_rrect(pen, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 8,
                   accent, bg, layers=4, spread=18, strength=glow)
    pen.rrect([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 8,
              fill=(14, 24, 46), outline=accent, width=2)
    for k in range(4):
        px = cx - w / 2 + (k + 0.7) * w / 5
        pen.line([(px, cy - h / 2 - 7), (px, cy - h / 2)], accent, 2)
        pen.line([(px, cy + h / 2), (px, cy + h / 2 + 7)], accent, 2)
    pen.rrect([cx - w * 0.27, cy - h * 0.26, cx + w * 0.27, cy + h * 0.26], 4,
              fill=(8, 14, 28), outline=accent, width=1)
    pen.text((cx, cy), label, 13, WHITE, F_MONO, "mm")


def gavel(pen, cx, cy, s, color, t, bg=PANEL):
    ang = math.radians(-45)
    ca, sa = math.cos(ang), math.sin(ang)

    def rot(dx, dy):
        return (cx + (dx * ca - dy * sa) * s, cy + (dx * sa + dy * ca) * s)

    pen.line([rot(62, 0), rot(-14, 0)], shade(color, -38), 15)
    pen.circle(*rot(62, 0), 8 * s, fill=shade(color, -18))
    hl, ht = 52, 24
    pen.polygon([rot(-40 - ht, -hl), rot(-40 + ht, -hl), rot(-40 + ht, hl), rot(-40 - ht, hl)],
                fill=color)
    pen.line([rot(-40 - ht + 5, -hl + 6), rot(-40 + ht - 5, -hl + 6)], shade(color, 48), 5)
    for dx in (-40 - ht + 11, -40 + ht - 11):
        pen.line([rot(dx, -hl + 3), rot(dx, hl - 3)], shade(color, -52), 3)
    for k in range(3):
        ph = (t * 1.2 + k / 3.0) % 1.0
        r0 = 30 + 30 * ph
        pen.line([rot(-40 - ht - 8, -18 + k * 18), rot(-40 - ht - 8 - r0, -18 + k * 18)],
                 mix(bg, color, 0.22 + 0.55 * (1 - ph)), 4)


def wall(pen, cx, cy, w, h, progress, color, bg=PANEL):
    courses, cols = 5, 4
    bh = h / courses
    for c in range(courses):
        vis = clamp01(progress * courses - c)
        if vis <= 0:
            continue
        y1 = cy + h / 2 - c * bh
        y0 = y1 - bh * vis
        off = 0.5 * (w / cols) if c % 2 else 0.0
        for k in range(-1, cols + 1):
            x0 = cx - w / 2 + k * (w / cols) + off + 2
            x1 = x0 + (w / cols) - 4
            if x1 <= cx - w / 2 or x0 >= cx + w / 2 or y1 - y0 < 8:
                continue
            pen.rect([max(x0, cx - w / 2), y0 + 2, min(x1, cx + w / 2), y1 - 2],
                     fill=mix(bg, color, 0.35 + 0.35 * vis))


def clock_face(pen, cx, cy, r, frac, days, t, bg=PANEL):
    pen.circle(cx, cy, r, fill=(9, 15, 32), outline=(40, 58, 96), width=3)
    for k in range(12):
        a = math.radians(-90 + k * 30)
        r0 = r - 18
        r1 = r - 8 if k % 3 else r - 5
        pen.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)),
                  (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], (58, 80, 122), 2)
    col = RED if frac < 0.34 else GOLD
    pen.arc([cx - r + 10, cy - r + 10, cx + r - 10, cy + r - 10], -90, -90 + 360 * frac, col, 7)
    ang = math.radians(-90 + 360 * (1 - frac))
    mx, my = cx + (r - 10) * math.cos(ang), cy + (r - 10) * math.sin(ang)
    glow_circle(pen, mx, my, 6, col, bg, layers=4, spread=16, strength=0.65)
    pen.circle(mx, my, 6, fill=WHITE)
    pen.line([(mx, my), (cx + (r - 36) * math.cos(ang), cy + (r - 36) * math.sin(ang))], col, 3)
    pen.text((cx, cy - 14), str(int(math.ceil(days))), 92, WHITE, F_MONO, "mm")
    pen.text((cx, cy + 56), "DAYS", 15, DIM, F_MONO, "mm")


# --------------------------------------------------------------------------- static chrome
def build_background(meta):
    img = Image.new("RGBA", (W * SS, H * SS), BG + (255,))
    d = ImageDraw.Draw(img)
    pen = Pen(d)

    pen.rect([0, 0, W, 150], fill=BANNER)
    pen.rect([0, 148, W, 150], fill=(16, 30, 56))
    pen.rect([0, 0, W, 2], fill=(10, 18, 34))

    for box, top, bot in ((LEFT, PANEL_TOP, PANEL_BOT), (RIGHT, PANEL_TOP, PANEL_BOT)):
        x0, y0, x1, y1 = box
        grad = np.zeros((int((y1 - y0) * SS), int((x1 - x0) * SS), 4), dtype=np.uint8)
        rows = np.linspace(0.0, 1.0, grad.shape[0])[:, None]
        for c in range(3):
            grad[:, :, c] = (top[c] + (bot[c] - top[c]) * rows).astype(np.uint8)
        grad[:, :, 3] = 255
        grad_img = Image.fromarray(grad, "RGBA")
        mask = Image.new("L", grad_img.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle(
            [0, 0, grad_img.size[0] - 1, grad_img.size[1] - 1],
            radius=20 * SS, fill=255)
        img.paste(grad_img, (int(x0 * SS), int(y0 * SS)), mask)
        pen.rrect(box, 20, outline=PANEL_EDGE, width=2)
        pen.rrect([x0 + 1, y0 + 1, x1 - 1, y0 + 3], 1, fill=(46, 70, 124))
        for cxp, cyp, dx, dy in ((x0 + 14, y0 + 14, 1, 1), (x1 - 14, y0 + 14, -1, 1),
                                 (x0 + 14, y1 - 14, 1, -1), (x1 - 14, y1 - 14, -1, -1)):
            pen.line([(cxp, cyp), (cxp + 16 * dx, cyp)], (52, 78, 130), 2)
            pen.line([(cxp, cyp), (cxp, cyp + 16 * dy)], (52, 78, 130), 2)

    for box, label, col in ((LEFT, "WHAT YOU THINK", CYAN), (RIGHT, "THE REALITY", RED)):
        x0, y0, x1, y1 = box
        pen.rect([x0 + 28, y0 + 30, x0 + 33, y0 + 56], fill=col)
        pen.spaced((x0 + 46, y0 + 30), label, 23, WHITE, 3.4)
        pen.line([(x0 + 28, y0 + 70), (x1 - 28, y0 + 70)], (26, 42, 78), 2)
        pen.rect([x0 + 28, y0 + 69, x0 + 90, y0 + 72], fill=mix(PANEL, col, 0.55))

    # divider strip
    pen.rect([DIV[0], DIV[1], DIV[2], DIV[3]], fill=STRIP)
    pen.line([(DIV[0], DIV[1]), (DIV[0], DIV[3])], STRIP_EDGE, 2)
    pen.line([(DIV[2], DIV[1]), (DIV[2], DIV[3])], STRIP_EDGE, 2)

    bar_top, bar_bot = 360, 995
    for x0, x1 in ((912, 924), (988, 1000)):
        pen.rrect([x0, bar_top, x1, bar_bot], (x1 - x0) / 2, fill=(14, 22, 40),
                  outline=(34, 50, 86), width=1)

    for x0, x1, txt in ((924, 944, "STOCK VALUE"), (972, 988, "STRESS LEVEL")):
        tmp = Image.new("RGBA", (260 * SS, 20 * SS), (0, 0, 0, 0))
        td = ImageDraw.Draw(tmp)
        td.text((tmp.size[0] // 2, tmp.size[1] // 2), txt,
                font=font(F_BOLD, 10), fill=DIM, anchor="mm")
        rot = tmp.rotate(90, expand=True)
        cx = (x0 + x1) / 2 * SS
        cy = (bar_top + bar_bot) / 2 * SS
        img.paste(rot, (int(cx - rot.size[0] / 2), int(cy - rot.size[1] / 2)), rot)


    # vignette
    yy, xx = np.mgrid[0:H * SS, 0:W * SS]
    nx = (xx / (W * SS) - 0.5) * 2
    ny = (yy / (H * SS) - 0.5) * 2
    vig = np.clip(1.0 - 0.30 * (nx ** 2 + ny ** 2) ** 1.4, 0.0, 1.0)[:, :, None]
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) * vig
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)).reduce(SS)


# --------------------------------------------------------------------------- banner
def draw_banner(pen, T, meta, pi, t, dur):
    prog = clamp01(T / meta["total_duration"])
    pen.rect([0, 146, W * prog, 150], fill=ACCENT)
    pen.rect([W * prog, 146, W, 150], fill=(14, 22, 40))
    pen.text((60, 38), "WHY IT SUCKS TO BE THE NEXT NVIDIA CEO", 45, WHITE)
    pen.text((60, 96), "NVIDIA · CEO SUCCESSION", 17, (96, 116, 152), F_MONO)

    ch = CHAPTERS[pi]
    sub = f"CHAPTER {ch['n']}  ·  {ch['name']}"
    if pi == 3 and t > dur - 5.5:
        sub = "HEAVY IS THE CROWN."
    w = pen.spaced((1856, 96), sub, 22, ACCENT, 2.2, anchor="rm")
    pen.rect([1856 - w - 16, 88, 1856 - w - 11, 106], fill=ACCENT)
    pen.text((1856, 60), f"{pi + 1} / 4", 15, (86, 104, 138), F_MONO, "rm")


# --------------------------------------------------------------------------- part 1
def left_p1(pen, t, d):
    appear = ease_out(clamp01(t / 1.6))
    fy = 5 * math.sin(2 * math.pi * 0.24 * t)
    cw = 150 * (0.72 + 0.28 * appear)
    glow_circle(pen, 475, 386 + fy, cw * 0.60, GOLD, PANEL, layers=5, spread=20,
                strength=0.26 * appear)
    crown(pen, 475, 386 + fy, cw, mix(PANEL, GOLD, appear))
    pen.spaced((475, 486), "GOLDEN THRONE · INFINITE GROWTH", 17,
               mix(PANEL, DIM, appear), 3.0, anchor="mm")

    x0, x1, y0, y1 = 110, 850, 552, 962
    pen.line([(x0, y0), (x0, y1)], (44, 62, 102), 2)
    pen.line([(x0, y1), (x1, y1)], (44, 62, 102), 2)
    for k in range(1, 4):
        y = lerp(y1, y0, k / 4)
        pen.line([(x0, y), (x1, y)], GRID, 1)

    n = 44
    grow = ease_in_out(clamp01((t - 1.0) / max(d * 0.55, 1.0)))
    pts = []
    for i in range(n + 1):
        u = i / n
        pts.append((x0 + (x1 - x0) * u,
                    y1 - (y1 - y0) * (u ** 1.75 * 0.93 + 0.035 * math.sin(i * 1.1))))
    m = grow * n
    k = int(m)
    seg = pts[: k + 1]
    if k < n:
        f = m - k
        seg.append((lerp(pts[k][0], pts[k + 1][0], f), lerp(pts[k][1], pts[k + 1][1], f)))
    if len(seg) >= 2:
        pen.polygon(seg + [(seg[-1][0], y1), (seg[0][0], y1)], fill=mix(PANEL, GOLD, 0.10))
        pen.line(seg, GOLD, 4)
        hx, hy = seg[-1]
        glow_circle(pen, hx, hy, 7, GOLD, PANEL, layers=4, spread=20, strength=0.7)
        pen.circle(hx, hy, 8, fill=WHITE)
    if grow > 0.18:
        pen.text((842, 524), "+412%", 32, GOLD, F_MONO, "ra")
    pen.text((x0, y1 + 14), "MARKET CAP · LAST 5 YEARS", 13, DIM2, F_MONO)


def right_p1(pen, t, d, ctx):
    p = clamp01(t / d)
    bx0, bx1, base = 1108, 1232, 512
    evap = ease_in_out(clamp01((t - 2.0) / max(d * 0.55, 1.0)))
    h = lerp(214, 54, evap)
    dashed(pen, (bx0, base - 214), (bx1, base - 214), (52, 74, 112), 2, 6, 5)
    pen.text((bx1 + 12, base - 214 - 8), "WAS $1T", 13, DIM2, F_MONO)
    glow_rrect(pen, [bx0, base - h, bx1, base], 6, (26, 150, 140), PANEL, layers=4,
               spread=14, strength=0.35)
    pen.rrect([bx0, base - h, bx1, base], 6, fill=(18, 34, 58), outline=(64, 96, 140), width=2)
    if h > 20:
        pen.rrect([bx0 + 4, base - h + 4, bx1 - 4, base - 4], 4, fill=(24, 138, 130))
        pen.text(((bx0 + bx1) / 2, base - h / 2), "$1T", 26, WHITE, F_MONO, "mm")
    pen.line([(1068, base + 3), (1290, base + 3)], (58, 80, 120), 2)
    pen.text((1068, base + 16), "MARKET VALUE EVAPORATING", 13, DIM, F_MONO)

    for i in range(34):
        ph = (t * 0.30 + ctx["p1_off"][i]) % 1.0
        y = base - h - 8 - ph * 170
        x = bx0 + 8 + ctx["p1_rand"][i] * (bx1 - bx0 - 16) + 12 * math.sin(ph * 6 + i)
        sz = 2 + 3 * ctx["p1_rand2"][i]
        a = (1 - ph) * 0.75
        pen.rect([x, y, x + sz, y + sz], fill=mix(PANEL, (120, 220, 210), a))

    pen.spaced((1068, 588), "60 DIRECT REPORTS · ONE CHAIR", 17, DIM, 2.6)
    cx, cy = 1448, 878
    conv = ease_in_out(clamp01(t / max(d * 0.7, 1.0)))
    for i in range(60):
        ang = ctx["p1_ang"][i]
        r = lerp(ctx["p1_r0"][i], ctx["p1_r1"][i], conv)
        x = cx + r * math.cos(ang)
        y = cy + r * 0.34 * math.sin(ang)
        stick(pen, x, y, 0.52, mix(PANEL, (108, 130, 172), 0.55), 2)
    glow_circle(pen, cx, cy - 34, 26, GOLD, PANEL, layers=3, spread=18, strength=0.25)
    stick(pen, cx, cy, 1.15, WHITE, 3)
    crown(pen, cx, cy - 34 - 31, 26, GOLD)


# --------------------------------------------------------------------------- part 2
def left_p2(pen, t, d):
    pen.spaced((70, 330), "ONE CLEAN CHAIN OF COMMAND", 18, DIM, 3.0)
    rows = [(7, 400), (5, 500), (3, 600), (1, 700)]
    bw, gap, bh = 92, 12, 74
    colors = [(60, 110, 190), (70, 130, 205), (90, 160, 220), GOLD]
    centers = []
    for li, (count, ytop) in enumerate(rows):
        app = ease_out(clamp01((t - 0.4 - li * 1.1) / 0.9))
        row_w = count * bw + (count - 1) * gap
        x_start = 475 - row_w / 2
        cxs = []
        for k in range(count):
            bx = x_start + k * (bw + gap)
            cxs.append(bx + bw / 2)
            if app > 0:
                pen.rrect([bx, ytop, bx + bw, ytop + bh], 8,
                          fill=mix(PANEL, (16, 30, 62), app),
                          outline=mix(PANEL, colors[li], app), width=2)
                pen.circle(bx + bw / 2, ytop + bh / 2, 6,
                           fill=mix(PANEL, colors[li], app))
        centers.append(cxs)
        pen.text((92, ytop + bh / 2), str(count), 22,
                 mix(PANEL, DIM, app), F_MONO, "rm")
    for li in range(1, len(rows)):
        app = ease_out(clamp01((t - 0.4 - li * 1.1) / 0.9))
        if app <= 0:
            continue
        parent_y = rows[li - 1][1] + bh
        child_y = rows[li][1]
        for cx2 in centers[li]:
            px = min(centers[li - 1], key=lambda v: abs(v - cx2))
            pen.line([(px, parent_y), (px, (parent_y + child_y) / 2),
                      (cx2, (parent_y + child_y) / 2), (cx2, child_y)],
                     mix(PANEL, (42, 70, 118), app), 2)
    pen.spaced((475, 900), "CLEAN LINES · CLEAR COMMAND", 17, DIM, 2.8, anchor="mm")


def right_p2(pen, t, d):
    pen.spaced((1040, 292), "WHAT THE ORG CHART HIDES", 16, DIM2, 2.6)
    for i in range(7):
        ang = -0.6 + i * 0.55
        jx = 14 * math.sin(t * 1.3 + i * 2.1)
        jy = 10 * math.cos(t * 1.1 + i * 1.7)
        cx2 = 1180 + (i % 4) * 165 + jx
        cy2 = 360 + (i // 4) * 78 + jy
        s = 34 + (i % 3) * 8
        pts = [(cx2 + s * math.cos(ang + k * 2.094), cy2 + s * math.sin(ang + k * 2.094))
               for k in range(3)]
        pen.polygon(pts, outline=mix(PANEL, (150, 70, 70), 0.55), fill=mix(PANEL, (44, 22, 30), 0.7))
    pen.line([(1080, 500), (1250, 420)], mix(PANEL, RED, 0.45), 2)
    pen.line([(1250, 500), (1080, 420)], mix(PANEL, RED, 0.45), 2)
    pen.line([(1520, 500), (1700, 430)], mix(PANEL, RED, 0.35), 2)
    pen.text((1750, 462), "CHAOS", 34, mix(PANEL, RED, 0.75), F_MONO, "rm")
    pen.text((1752, 464), "CHAOS", 34, mix(PANEL, CYAN, 0.20), F_MONO, "rm")

    share = lerp(87.0, 75.0, ease_in_out(clamp01((t - 1.0) / max(d * 0.8, 1.0))))
    pen.line([(1040, 540), (1850, 540)], (26, 42, 78), 2)
    pen.spaced((1040, 566), "NVIDIA MARKET SHARE", 16, DIM, 2.8)
    col = mix(GOLD, RED, (87 - share) / 12)
    pen.text((1040, 596), f"{share:.0f}%", 70, col, F_MONO)
    pen.text((1272, 618), "▼ 12 PTS", 21, RED, F_MONO)
    pen.text((1272, 648), "87% → 75%", 15, DIM2, F_MONO)

    bx0, bx1, by, bh = 1040, 1840, 700, 26
    pen.rrect([bx0, by, bx1, by + bh], bh / 2, fill=(16, 24, 44), outline=(40, 58, 96), width=1)
    wfill = (share / 100) * (bx1 - bx0)
    glow_rrect(pen, [bx0, by, bx0 + wfill, by + bh], bh / 2, col, PANEL, layers=4,
               spread=10, strength=0.30)
    pen.rrect([bx0 + 2, by + 2, bx0 + wfill - 2, by + bh - 2], (bh - 4) / 2, fill=col)
    mx = bx0 + 0.75 * (bx1 - bx0)
    dashed(pen, (mx, by - 10), (mx, by + bh + 10), WHITE, 2, 4, 4)
    pen.text((mx, by + bh + 14), "75%", 13, WHITE, F_MONO, "ma")

    for i, (name, acc) in enumerate((("TPU", (66, 133, 244)), ("TRAINIUM", (255, 153, 51)),
                                     ("JALAPENO", (46, 204, 113)))):
        cx2 = 1175 + i * 270
        ph = 0.5 + 0.5 * math.sin(t * 2.0 + i * 1.3)
        chip(pen, cx2, 826, 158, 74, name, acc, PANEL, glow=0.12 + 0.14 * ph)
        pen.text((cx2, 890), ["GOOGLE", "AWS", "GOOGLE"][i], 12, DIM2, F_MONO, "ma")
        ay = 760 + 10 * ph
        pen.line([(cx2, ay), (cx2, ay + 12)], mix(PANEL, acc, 0.85), 2)
        pen.line([(cx2 - 5, ay + 7), (cx2, ay + 13), (cx2 + 5, ay + 7)], mix(PANEL, acc, 0.85), 2)
    pen.spaced((1445, 940), "SHARE DRAINING TO CUSTOM SILICON", 15, DIM2, 2.2, anchor="mm")


# --------------------------------------------------------------------------- part 3
def left_p3(pen, t, d):
    app = ease_out(clamp01(t / 1.2))
    glow_circle(pen, 236, 330, 50, GREEN, PANEL, layers=4, spread=22, strength=0.20 * app)
    arrow(pen, 236, 330, 92, mix(PANEL, GREEN, app), True, 9)
    pen.text((326, 330), "+31%", 104, mix(PANEL, GREEN, app), F_MONO, "lm")
    pen.spaced((326, 400), "FOUNDER PREMIUM", 20, mix(PANEL, DIM, app), 3.4, anchor="lm")

    stage = clamp01((t - 2.0) / max(d * 0.45, 1.0))
    spread = ease_in_out(stage)
    bw, bh, gap = 120, 132, 18
    pen.spaced((475, 556), "STOCK SPLIT · 1 → 4", 16, DIM, 2.6, anchor="mm")
    for i in range(4):
        cx2 = 475 + (i - 1.5) * (bw + gap) * spread
        box = [cx2 - bw / 2, 596, cx2 + bw / 2, 596 + bh]
        glow_rrect(pen, box, 10, GREEN, PANEL, layers=3, spread=12, strength=0.12)
        pen.rrect(box, 10, fill=mix(PANEL, (18, 46, 40), 0.9), outline=GREEN, width=2)
        pen.text((cx2, 596 + bh / 2), "100%" if spread < 0.15 else "25%", 20,
                 mix(PANEL, GREEN, 0.9), F_MONO, "mm")
    pen.text((475, 772), "4-FOR-1 SPLIT", 26, WHITE, F_MONO, "mm")
    for k in range(11):
        x = 200 + k * 55
        pen.line([(x, 812), (x, 824 if k % 5 else 832)], (40, 58, 96), 2)
    pen.line([(200, 818), (760, 818)], (30, 46, 80), 2)
    pen.spaced((475, 975), "THE MARKET REWARDS THE FOUNDER", 17, DIM, 2.8, anchor="mm")


def right_p3(pen, t, d):
    app = ease_out(clamp01(t / 1.2))
    pen.text((1240, 330), "-15%", 104, mix(PANEL, RED, app), F_MONO, "lm")
    pen.spaced((1240, 400), "INTERIM DISCOUNT", 20, mix(PANEL, DIM, app), 3.4, anchor="lm")
    glow_circle(pen, 1652, 330, 50, RED, PANEL, layers=4, spread=22, strength=0.20 * app)
    arrow(pen, 1652, 330, 92, mix(PANEL, RED, app), False, 9)

    cx, cy, r = 1450, 592, 80
    glow_circle(pen, cx, cy, r, ACCENT, PANEL, layers=4, spread=22, strength=0.20 * app)
    pen.circle(cx, cy, r, fill=(16, 28, 54), outline=mix(PANEL, ACCENT, app), width=3)
    pen.text((cx, cy), "CK", 46, mix(PANEL, WHITE, app), F_MONO, "mm")
    pen.text((cx, 718), "COLETTE KRESS", 33, mix(PANEL, WHITE, app), F_BOLD, "mm")

    q = smoothstep(0.34, 0.62, clamp01(t / d))
    if q < 1:
        pen.text((cx, 762), "CHIEF FINANCIAL OFFICER", 19, mix(PANEL, DIM, (1 - q) * 0.9), F_MONO, "mm")
    if q > 0:
        pen.text((cx, 762), "INTERIM CEO", 21, mix(PANEL, WHITE, q), F_MONO, "mm")
        if q > 0.6:
            bw2 = 120 * ease_out((q - 0.6) / 0.4)
            pen.rrect([cx - bw2 / 2, 792, cx + bw2 / 2, 820], 14,
                      fill=mix(PANEL, RED, 0.22), outline=mix(PANEL, RED, 0.9), width=2)
            if bw2 > 60:
                pen.text((cx, 806), "INTERIM", 15, mix(PANEL, WHITE, 0.95), F_MONO, "mm")
    pen.spaced((1450, 975), "THE MARKET PUNISHES THE INTERIM", 17, DIM, 2.8, anchor="mm")


# --------------------------------------------------------------------------- part 4
def left_p4(pen, t, d):
    app = ease_out(clamp01(t / 1.4))
    pen.spaced((70, 292), "SQUEEZED FROM EVERY SIDE", 18, DIM, 3.0)
    glow_circle(pen, 288, 386, 58, GOLD, PANEL, layers=4, spread=24, strength=0.16 * app)
    gavel(pen, 288, 386, 1.0, mix(PANEL, GOLD, app), t)
    pen.text((288, 502), "EXPORT CONTROLS", 14, DIM, F_MONO, "ma")
    wall(pen, 660, 386, 210, 120, clamp01((t - 0.8) / 3.0), mix(PANEL, (150, 160, 190), app))
    pen.text((660, 502), "TECH WALL", 14, DIM, F_MONO, "ma")

    rows = [("CHINA EXPORT BAN", "×"), ("TARIFF PRESSURE", "×"), ("ALLIED CHIP CURBS", "×")]
    for i, (label, mark) in enumerate(rows):
        a = ease_out(clamp01((t - 1.6 - i * 1.0) / 0.8))
        y = 604 + i * 92
        pen.rrect([90, y, 850, y + 68], 8, fill=mix(PANEL, (16, 26, 48), a * 0.9),
                  outline=mix(PANEL, (44, 64, 104), a), width=1)
        pen.circle(124, y + 34, 16, fill=mix(PANEL, (52, 20, 24), a),
                   outline=mix(PANEL, RED, a), width=2)
        pen.text((124, y + 34), mark, 22, mix(PANEL, RED, a), F_MONO, "mm")
        pen.spaced((156, y + 34), label, 19, mix(PANEL, WHITE, a), 2.4, anchor="lm")
    pen.spaced((475, 975), "POLICY RISK IS NOW A LINE ITEM", 17, DIM, 2.8, anchor="mm")


def right_p4(pen, t, d):
    pen.spaced((1040, 292), "THE CLOCK NOBODY CAN STOP", 18, DIM, 3.0)
    frac = 1.0 - clamp01((t - 1.5) / max(d - 6.5, 1.0))
    days = 90 * frac
    clock_face(pen, 1448, 600, 158, frac, days, t)
    pen.text((1448, 800), "TO NEXT EARNINGS", 16, DIM, F_MONO, "mm")
    for k in range(3):
        ph = (t * 0.8 + k / 3.0) % 1.0
        pen.circle(1448, 600, 176 + ph * 22, outline=mix(PANEL, RED, (1 - ph) * 0.35), width=2)
    pen.spaced((1448, 975), "90 DAYS · NO MARGIN FOR ERROR", 17, DIM, 2.8, anchor="mm")


def draw_payoff(pen, t, d):
    start = d - 5.6
    if t < start:
        return
    a = ease_out(clamp01((t - start) / 1.3))
    pen.rect([0, 0, W, H], fill=(2, 3, 6, int(214 * a)))
    rise = ease_out(clamp01((t - start - 0.15) / 1.4))
    ty = 540 + 34 * (1 - rise)
    size = 116
    pen.text((W / 2 + 5, ty + 5), "HEAVY IS THE CROWN.", size,
             mix((2, 3, 6), GOLD_DK, 0.65 * rise), F_BOLD, "mm")
    pen.text((W / 2, ty), "HEAVY IS THE CROWN.", size, mix((2, 3, 6), WHITE, rise), F_BOLD, "mm")
    half = 420 * rise
    pen.line([(W / 2 - half, ty - 84), (W / 2 + half, ty - 84)], mix((2, 3, 6), GOLD, 0.8 * rise), 3)
    pen.line([(W / 2 - half, ty + 84), (W / 2 + half, ty + 84)], mix((2, 3, 6), GOLD, 0.8 * rise), 3)
    pen.spaced((W / 2, ty + 124), "NVIDIA · THE NEXT CEO", 18,
               mix((2, 3, 6), DIM, rise), 4.0, anchor="mm")


# --------------------------------------------------------------------------- divider
def draw_divider(pen, T, meta, pi, t, dur):
    prog = clamp01(T / meta["total_duration"])
    sv0, sv1, st0, st1 = DIV_TABLE[pi + 1]
    p = clamp01(t / dur)
    sv = lerp(sv0, sv1, smoothstep(0, 1, p)) + 0.006 * math.sin(2 * math.pi * 0.6 * t)
    st = lerp(st0, st1, smoothstep(0, 1, p)) + 0.006 * math.sin(2 * math.pi * 0.8 * t + 1)
    top, bot = 360, 995

    for x0, x1, val, col in ((912, 924, sv, GOLD), (988, 1000, st, RED)):
        h = (bot - top - 6) * clamp01(val)
        if h > 3:
            glow_rrect(pen, [x0 + 3, bot - 3 - h, x1 - 3, bot - 3], 4, col, STRIP,
                       layers=3, spread=10, strength=0.35)
            pen.rrect([x0 + 3, bot - 3 - h, x1 - 3, bot - 3], 4, fill=col)
            pen.circle((x0 + x1) / 2, bot - 3 - h, 4, fill=WHITE)

    px0, px1, py0, py1 = 944, 972, 195, 1015
    pen.rrect([px0, py0, px1, py1], (px1 - px0) / 2, fill=(10, 16, 30),
              outline=(50, 72, 116), width=1)
    hh = (py1 - py0 - 8) * prog
    if hh > 6:
        fy0 = py1 - 4 - hh
        glow_rrect(pen, [px0 + 4, fy0, px1 - 4, py1 - 4], (px1 - px0 - 8) / 2, WHITE, STRIP,
                   layers=5, spread=16, strength=0.55)
        pen.rrect([px0 + 4, fy0, px1 - 4, py1 - 4], (px1 - px0 - 8) / 2, fill=WHITE)
        hy = fy0
        glow_circle(pen, (px0 + px1) / 2, hy, 7, WHITE, STRIP, layers=5, spread=22, strength=0.8)
        pen.circle((px0 + px1) / 2, hy, 6, fill=WHITE)
    total = meta["total_duration"]
    for p in meta["parts"][1:]:
        y = py0 + (py1 - py0) * (p["start"] / total)
        pen.line([(px0 + 2, y), (px1 - 2, y)], mix(WHITE, STRIP, 0.55), 2)
    pen.text((958, 182), "TIMELINE", 9, DIM2, F_MONO, "mm")
    pen.text((958, 1034), f"{int(prog * 100)}%", 11, DIM, F_MONO, "mm")


# --------------------------------------------------------------------------- frame
def locate(T, meta):
    pi = 0
    for i, p in enumerate(meta["parts"]):
        if T >= p["start"]:
            pi = i
    t = min(max(T - meta["parts"][pi]["start"], 0.0), meta["parts"][pi]["duration"])
    return pi, t, meta["parts"][pi]["duration"]


def draw_frame(T, ctx):
    meta = ctx["meta"]
    layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    pen = Pen(ImageDraw.Draw(layer))
    pi, t, dur = locate(T, meta)

    draw_banner(pen, T, meta, pi, t, dur)

    # slow scan highlight to keep the panels alive
    scan = (T * 30) % (1010 - 262)
    for box in (LC, RC):
        pen.rect([box[0], 262 + scan, box[2], 262 + scan + 1], mix(PANEL, (30, 46, 84), 0.30))

    if pi == 0:
        left_p1(pen, t, dur)
        right_p1(pen, t, dur, ctx)
    elif pi == 1:
        left_p2(pen, t, dur)
        right_p2(pen, t, dur)
    elif pi == 2:
        left_p3(pen, t, dur)
        right_p3(pen, t, dur)
    else:
        left_p4(pen, t, dur)
        right_p4(pen, t, dur)

    draw_divider(pen, T, meta, pi, t, dur)
    draw_payoff(pen, t, dur)

    small = layer.reduce(SS)
    out = ctx["bg"].copy()
    out.paste(small, (0, 0), small)
    return out


# --------------------------------------------------------------------------- encode
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = ffmpeg_exe()
CTX = None


def _init(meta):
    global CTX
    rng = np.random.default_rng(11)
    CTX = {
        "meta": meta,
        "bg": build_background(meta),
        "p1_off": rng.random(34),
        "p1_rand": rng.random(34),
        "p1_rand2": rng.random(34),
        "p1_ang": rng.random(60) * 2 * math.pi,
        "p1_r0": rng.uniform(300, 360, 60),
        "p1_r1": rng.uniform(96, 132, 60),
    }


def render_chunk(job):
    idx, f0, f1, path = job
    ctx = CTX
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-threads", "1", "-g", "60",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for f in range(f0, f1):
            proc.stdin.write(draw_frame(f / FPS, ctx).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on chunk {idx}")
    return idx, f1 - f0, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", default=None, help="comma separated seconds to dump as PNG")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="draw every 0.25s and discard")
    args = ap.parse_args()

    meta = json.loads((ROOT / "segments.json").read_text())
    total = meta["total_duration"]
    total_frames = int(round(total * FPS))

    if args.stills:
        _init(meta)
        out = ROOT / "stills"
        out.mkdir(exist_ok=True)
        for s in args.stills.split(","):
            T = float(s)
            draw_frame(T, CTX).save(out / f"t{T:07.2f}.png")
            print("wrote", out / f"t{T:07.2f}.png")
        return

    if args.smoke:
        _init(meta)
        step, T, count = 0.25, 0.0, 0
        while T <= total:
            draw_frame(T, CTX)
            T += step
            count += 1
        print(f"smoke ok: {count} frames across 0..{total:.1f}s")
        return

    work = ROOT / "render"
    work.mkdir(exist_ok=True)
    chunks = []
    if not args.skip_render:
        per = total_frames // args.workers
        f = 0
        for i in range(args.workers):
            end = total_frames if i == args.workers - 1 else f + per
            chunks.append((i, f, end, str(work / f"chunk_{i:02d}.mp4")))
            f = end
        print(f"rendering {total_frames} frames in {len(chunks)} chunks "
              f"({total:.2f}s @ {FPS}fps)")
        t0 = time.time()
        with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(meta,)) as pool:
            for idx, n, dt in pool.imap_unordered(render_chunk, chunks):
                print(f"  chunk {idx}: {n} frames in {dt:.1f}s")
        print(f"render finished in {time.time() - t0:.1f}s")

    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{c[3]}'\n" for c in chunks))
    video_only = work / "video_only.mp4"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(video_only)],
                   check=True)
    print("concat ->", video_only)

    final = ROOT / "final_nvidia_video.mp4"
    audio = ROOT / "final_mix.wav"
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(video_only), "-i", str(audio),
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-movflags", "+faststart", "-shortest", str(final)], check=True)
    size = final.stat().st_size
    print(f"final: {final} {size / 1e6:.2f} MB")

    if size > 82e6:
        print("too large, re-encoding at a fixed bitrate")
        target_kbps = int((80e6 * 8) / total / 1000) - 192
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(video_only), "-i", str(audio),
                        "-c:v", "libx264", "-preset", "medium", "-b:v", f"{target_kbps}k",
                        "-maxrate", f"{int(target_kbps * 1.3)}k", "-bufsize", f"{target_kbps * 2}k",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                        "-movflags", "+faststart", "-shortest", str(final)], check=True)
        print(f"final: {final} {final.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
