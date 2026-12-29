"""论文图 1：审计方法示意图（版式仿照 CertTA, USENIX Security 2025 的工作流程图：
黑色虚线阶段框、框顶居中标题、粗黑箭头、图标 + 斜体短标签、蓝/红描边、右侧带角标图标的结果框，字体 Gill Sans）。
上排：被审计的策略 -> 一次只改一个变量 -> 配对评测 -> 四个研究问题；
下排：沿攻击链，每个通道在哪一步变得可读（接触前 = 蓝，接触后 = 红）。
图标全部用 matplotlib 图形自己画，不用外部素材。
用法（项目根目录）：python code/plot_framework.py
输出：paper/figs/framework.pdf/.png，并复制到 paper/js/figs/；文字溢出时打印警告。
"""
import os
import shutil
import textwrap

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTS = [os.path.join(ROOT, "paper", "figs"), os.path.join(ROOT, "paper", "js", "figs")]

INK, GRAY, PANEL = "#141414", "#6a6a6a", "#f0f0f0"
BLUE, BLUE_F = "#2b6fdc", "#e8f0fd"
RED, RED_F, RED_D = "#c9302c", "#fbe3e1", "#8e1b17"
PURPLE = "#8e44ad"
CYAN = "#7fe3e3"
GOLD, GOLD_D = "#f2c14e", "#8a6a12"

W, H = 6.3, 5.45
WARN = []

plt.rcParams.update({"font.family": "Gill Sans MT", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "hatch.color": RED, "hatch.linewidth": 0.6})
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
REND = fig.canvas.get_renderer()


# ------------------------------------------------------------------ basic helpers
def width(t):
    return t.get_window_extent(renderer=REND).width / fig.dpi


def rbox(x0, y0, x1, y1, fc="white", ec=INK, lw=0.8, r=0.05, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=6.8, color=INK, style="normal", weight="normal", ha="center", va="center", z=5, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, style=style, fontweight=weight, ha=ha, va=va,
                   zorder=z, **kw)


def rich(x, y, parts, ha="left", size=6.6, z=5):
    """Consecutive text pieces with their own style; a float in `parts` is a gap in inches."""
    items = []
    for p in parts:
        if isinstance(p, float):
            items.append((None, p))
            continue
        s, kw = p
        t = txt(0, y, s, size=kw.get("size", size), color=kw.get("color", INK), style=kw.get("style", "normal"),
                weight=kw.get("weight", "normal"), ha="left", z=z)
        items.append((t, width(t)))
    total = sum(w for _, w in items)
    x0 = {"left": x, "center": x - total / 2, "right": x - total}[ha]
    for t, w in items:
        if t is not None:
            t.set_x(x0)
        x0 += w
    return total


def lines(x, y_top, s, chars, size=6.4, style="italic", color=INK, max_w=None, lh=1.22):
    step = size / 72 * lh
    out = textwrap.wrap(s, chars)
    for i, line in enumerate(out):
        t = txt(x, y_top - i * step, line, size=size, style=style, color=color, va="top")
        if max_w is not None and width(t) > max_w:
            WARN.append(f"overflow {width(t):.2f}>{max_w:.2f}: {line}")
    return y_top - len(out) * step


def stage(x0, y0, x1, y1, title):
    """CertTA-style stage: black dashed rounded frame with the title centred at the top."""
    rbox(x0, y0, x1, y1, fc="none", ec=INK, lw=1.0, r=0.07, ls=(0, (4, 2.4)), z=1)
    txt((x0 + x1) / 2, y1 - 0.135, title, size=8.2)


def big_arrow(x0, y0, x1, y1, color=INK, lw=1.7, ms=10, z=6, **kw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=z, **kw))


# ------------------------------------------------------------------ icons (centre x, y; size s in inches)
def server(x, y, s, ec=BLUE, fc="white"):
    w, h = 0.95 * s, 0.40 * s
    for dy in (0.23 * s, -0.23 * s):
        rbox(x - w / 2, y + dy - h / 2, x + w / 2, y + dy + h / 2, fc=fc, ec=ec, lw=1.0, r=0.07 * s, z=3)
        ax.add_patch(Circle((x + w / 2 - 0.16 * s, y + dy), 0.055 * s, fc=ec, ec="none", zorder=4))
        ax.plot([x - w / 2 + 0.13 * s, x + 0.05 * s], [y + dy, y + dy], color=ec, lw=0.9,
                solid_capstyle="round", zorder=4)


def nn(x, y, s):
    layers = [[(-0.42, -0.22), (-0.42, 0.22)], [(0, -0.34), (0, 0), (0, 0.34)], [(0.42, -0.17), (0.42, 0.17)]]
    for a, b in zip(layers[:-1], layers[1:]):
        for p in a:
            for q in b:
                ax.plot([x + p[0] * s, x + q[0] * s], [y + p[1] * s, y + q[1] * s], color="#8c8c8c", lw=0.5,
                        zorder=3)
    for li, layer in enumerate(layers):
        for k, (dx, dy) in enumerate(layer):
            ec = RED if (li == 1 and k == 1) else BLUE
            fc = CYAN if (li == 2 and k == 0) else "white"
            ax.add_patch(Circle((x + dx * s, y + dy * s), 0.095 * s, fc=fc, ec=ec, lw=1.0, zorder=4))


def devil(x, y, s):
    for sg in (-1, 1):
        ax.add_patch(Polygon([(x + sg * 0.30 * s, y + 0.16 * s), (x + sg * 0.44 * s, y + 0.52 * s),
                              (x + sg * 0.10 * s, y + 0.31 * s)], fc=RED_D, ec="none", zorder=3))
    ax.add_patch(Circle((x, y), 0.37 * s, fc=RED, ec=RED_D, lw=0.8, zorder=4))
    for sg in (-1, 1):
        ax.add_patch(Circle((x + sg * 0.13 * s, y + 0.05 * s), 0.075 * s, fc="white", ec="none", zorder=5))
        ax.add_patch(Circle((x + sg * 0.11 * s, y + 0.04 * s), 0.035 * s, fc=INK, ec="none", zorder=6))
        ax.plot([x + sg * 0.05 * s, x + sg * 0.23 * s], [y + 0.13 * s, y + 0.19 * s], color=RED_D, lw=1.0,
                zorder=6)
    ax.add_patch(Arc((x, y - 0.06 * s), 0.38 * s, 0.24 * s, theta1=200, theta2=340, color="white", lw=1.1,
                     zorder=6))


def gear(x, y, s, color="#4d4d4d"):
    n, pts = 8, []
    for i in range(n * 4):
        a = 2 * np.pi * (i + 0.5) / (n * 4)
        r = 0.46 * s if i % 4 in (1, 2) else 0.34 * s
        pts.append((x + r * np.cos(a), y + r * np.sin(a)))
    ax.add_patch(Polygon(pts, fc=color, ec="none", zorder=4))
    ax.add_patch(Circle((x, y), 0.14 * s, fc="white", ec="none", zorder=5))


def bug(x, y, s):
    for sg in (-1, 1):
        for dy in (-0.16, 0.0, 0.16):
            ax.plot([x + sg * 0.16 * s, x + sg * 0.38 * s], [y + (dy - 0.04) * s, y + (dy - 0.12) * s],
                    color=RED_D, lw=0.9, zorder=3)
        ax.plot([x + sg * 0.05 * s, x + sg * 0.20 * s], [y + 0.36 * s, y + 0.50 * s], color=RED_D, lw=0.8,
                zorder=3)
    ax.add_patch(matplotlib.patches.Ellipse((x, y - 0.06 * s), 0.44 * s, 0.58 * s, fc=RED, ec=RED_D, lw=0.8,
                                            zorder=4))
    ax.add_patch(Circle((x, y + 0.29 * s), 0.13 * s, fc=RED_D, ec="none", zorder=4))
    ax.plot([x, x], [y - 0.33 * s, y + 0.20 * s], color=RED_D, lw=0.8, zorder=5)


def mask_grid(x, y, s):
    c, g = 0.26 * s, 0.07 * s
    masked = {(1, 1), (2, 0)}
    for i in range(3):
        for j in range(2):
            x0 = x - (1.5 * c + g) + i * (c + g)
            y0 = y - (c + g / 2) + j * (c + g)
            if (i, j) in masked:
                ax.add_patch(Rectangle((x0, y0), c, c, fc="white", ec=RED, lw=0.9, zorder=4))
                ax.plot([x0 + 0.2 * c, x0 + 0.8 * c], [y0 + 0.2 * c, y0 + 0.8 * c], color=RED, lw=1.0, zorder=5)
                ax.plot([x0 + 0.2 * c, x0 + 0.8 * c], [y0 + 0.8 * c, y0 + 0.2 * c], color=RED, lw=1.0, zorder=5)
            else:
                ax.add_patch(Rectangle((x0, y0), c, c, fc=BLUE_F, ec=BLUE, lw=0.9, zorder=4))


def cards(x, y, s):
    w, h = 0.52 * s, 0.68 * s
    for k, off in enumerate((0.20, 0.10, 0.0)):
        ec = RED if k == 1 else BLUE
        x0, y0 = x - w / 2 - 0.10 * s + off * s, y - h / 2 + 0.10 * s - off * s
        ax.add_patch(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - 0.12 * s), (x0 + w - 0.12 * s, y0 + h),
                              (x0, y0 + h)], fc="white", ec=ec, lw=1.0, zorder=3 + k))
    x0, y0 = x - w / 2 - 0.10 * s, y - h / 2 + 0.10 * s  # the front card
    for k in range(3):
        yy = y0 + h * (0.68 - 0.2 * k)
        ax.plot([x0 + 0.08 * s, x0 + w - 0.12 * s], [yy, yy], color="#9a9a9a", lw=0.7, zorder=6)


def dice(x, y, s):
    rbox(x - 0.3 * s, y - 0.3 * s, x + 0.3 * s, y + 0.3 * s, fc="white", ec=INK, lw=0.9, r=0.08 * s, z=4)
    for dx, dy in ((-0.15, 0.15), (0, 0), (0.15, -0.15), (0.15, 0.15), (-0.15, -0.15)):
        ax.add_patch(Circle((x + dx * s, y + dy * s), 0.045 * s, fc=INK, ec="none", zorder=5))


def clock(x, y, s):
    ax.add_patch(Circle((x, y), 0.42 * s, fc="white", ec=RED_D, lw=1.2, zorder=4))
    for a in range(0, 360, 90):
        r0, r1 = 0.30 * s, 0.37 * s
        ax.plot([x + r0 * np.cos(np.radians(a)), x + r1 * np.cos(np.radians(a))],
                [y + r0 * np.sin(np.radians(a)), y + r1 * np.sin(np.radians(a))], color=INK, lw=0.7, zorder=5)
    ax.plot([x, x], [y, y + 0.27 * s], color=INK, lw=1.0, zorder=5)
    ax.plot([x, x + 0.19 * s], [y, y - 0.05 * s], color=INK, lw=1.0, zorder=5)


def bell(x, y, s):
    pts = [(x - 0.38 * s, y - 0.22 * s), (x + 0.38 * s, y - 0.22 * s), (x + 0.28 * s, y - 0.08 * s),
           (x + 0.26 * s, y + 0.17 * s), (x + 0.13 * s, y + 0.32 * s), (x - 0.13 * s, y + 0.32 * s),
           (x - 0.26 * s, y + 0.17 * s), (x - 0.28 * s, y - 0.08 * s)]
    ax.add_patch(Polygon(pts, fc=GOLD, ec=GOLD_D, lw=0.8, zorder=4))
    ax.add_patch(Circle((x, y - 0.30 * s), 0.08 * s, fc=GOLD_D, ec="none", zorder=4))
    ax.add_patch(Circle((x, y + 0.37 * s), 0.05 * s, fc=GOLD_D, ec="none", zorder=4))


def hourglass(x, y, s):
    ax.add_patch(Polygon([(x - 0.24 * s, y + 0.36 * s), (x + 0.24 * s, y + 0.36 * s), (x, y)], fc="white", ec=INK,
                         lw=0.8, zorder=4))
    ax.add_patch(Polygon([(x - 0.24 * s, y - 0.36 * s), (x + 0.24 * s, y - 0.36 * s), (x, y)], fc="white", ec=INK,
                         lw=0.8, zorder=4))
    ax.add_patch(Polygon([(x - 0.15 * s, y - 0.36 * s), (x + 0.15 * s, y - 0.36 * s), (x, y - 0.14 * s)], fc=GOLD,
                         ec="none", zorder=5))
    for yy in (0.38, -0.38):
        ax.plot([x - 0.30 * s, x + 0.30 * s], [y + yy * s] * 2, color=INK, lw=1.3, zorder=5)


def cross(x, y, s):
    for sg in (-1, 1):
        ax.plot([x - 0.30 * s, x + 0.30 * s], [y - sg * 0.30 * s, y + sg * 0.30 * s], color=RED, lw=1.5, zorder=7,
                solid_capstyle="round")


def eye(x, y, s):
    t = np.linspace(-1, 1, 30)
    up = [(x + 0.46 * s * v, y + 0.24 * s * (1 - v * v)) for v in t]
    dn = [(x + 0.46 * s * v, y - 0.24 * s * (1 - v * v)) for v in t[::-1]]
    ax.add_patch(Polygon(up + dn, fc="white", ec=INK, lw=0.9, zorder=4))
    ax.add_patch(Circle((x, y), 0.16 * s, fc=BLUE, ec="none", zorder=5))
    ax.add_patch(Circle((x, y), 0.07 * s, fc=INK, ec="none", zorder=6))
    ax.add_patch(Circle((x + 0.05 * s, y + 0.05 * s), 0.03 * s, fc="white", ec="none", zorder=7))


def shield(x, y, s):
    pts = [(x - 0.36 * s, y + 0.33 * s), (x, y + 0.45 * s), (x + 0.36 * s, y + 0.33 * s), (x + 0.33 * s, y - 0.06 * s),
           (x, y - 0.46 * s), (x - 0.33 * s, y - 0.06 * s)]
    ax.add_patch(Polygon(pts, fc=BLUE_F, ec=BLUE, lw=1.1, zorder=4, joinstyle="round"))
    ax.plot([x - 0.15 * s, x - 0.03 * s, x + 0.17 * s], [y + 0.0 * s, y - 0.13 * s, y + 0.15 * s], color=BLUE,
            lw=1.4, zorder=5, solid_capstyle="round")


# ================================================================== top row: audit pipeline
TOP0, TOP1 = 2.86, 5.40
MID = 4.05

# input: the learned defender (no frame, like CertTA's input flow)
nn(0.55, 4.86, 0.40)
txt(0.55, 4.55, "PPO defender", style="italic", size=6.8)
big_arrow(0.55, 4.45, 0.55, 4.17, color=BLUE, lw=1.1, ms=7)
txt(0.62, 4.31, "deploy /\nremove", style="italic", size=5.8, color=GRAY, ha="left", linespacing=1.0)
for k, (dx, dy) in enumerate([(-0.29, 0), (0, 0), (0.29, 0), (-0.29, -0.40), (0, -0.40), (0.29, -0.40)]):
    decoy = k in (2, 4)
    server(0.55 + dx, 3.90 + dy, 0.26, ec=RED if decoy else BLUE, fc=RED_F if decoy else "white")
txt(0.55, 3.12, "Cyberwheel network", style="italic", size=6.8)
rich(0.55, 2.98, [("red", {"color": RED, "style": "italic", "size": 6.0}), 0.025,
                  ("= decoy", {"style": "italic", "size": 6.0, "color": GRAY})], ha="center")
big_arrow(1.00, MID, 1.13, MID)

# stage 1: one variable at a time
S1 = (1.15, 3.22)
stage(S1[0], TOP0, S1[1], TOP1, "Controlled Interventions")
CELLS = [
    (devil, "Probe attackers", "RQ2", "official + one exclusion rule per channel"),
    (gear, "Environment", "RQ1–2","sweep-flag fix; names, order, role, timing"),
    (nn, "Training", "RQ3", "reward, simulator, opponent, action masks"),
    (mask_grid, "Deployment", "RQ4", "leakage constraint from own alerts"),
]
cw = (S1[1] - S1[0]) / 2
for k, (icon, name, rq, detail) in enumerate(CELLS):
    cx = S1[0] + cw * (k % 2 + 0.5)
    cy = 4.72 if k < 2 else 3.62
    icon(cx, cy, 0.40 if icon is not mask_grid else 0.44)
    if icon is gear:
        bug(cx + 0.19, cy - 0.14, 0.20)
    rich(cx, cy - 0.33, [(name, {"size": 7.2}), 0.05, (rq, {"size": 6.0, "color": PURPLE, "weight": "bold"})],
         ha="center")
    lines(cx, cy - 0.43, detail, 23, size=6.3, max_w=cw - 0.08)
big_arrow(S1[1] + 0.02, MID, S1[1] + 0.13, MID)

# stage 2: paired evaluation on real assets
S2 = (3.37, 4.53)
stage(S2[0], TOP0, S2[1], TOP1, "Paired Evaluation")
xc = (S2[0] + S2[1]) / 2
cards(xc - 0.12, 4.78, 0.44)
dice(xc + 0.28, 4.70, 0.26)
lines(xc, 4.46, "200 episodes per cell, same seeds in every cell", 24, size=6.3, max_w=S2[1] - S2[0] - 0.08)
txt(xc, 4.00, "Real-asset metrics", size=7.2)
for k, (icon, lab) in enumerate([(server, "server downtime"), (clock, "first compromise"), (bell, "early warning")]):
    yy = 3.72 - k * 0.29
    if icon is server:
        server(S2[0] + 0.20, yy, 0.22, ec=RED, fc=RED_F)
    else:
        icon(S2[0] + 0.20, yy, 0.26)
    t = txt(S2[0] + 0.37, yy, lab, size=6.6, ha="left")
    if S2[0] + 0.37 + width(t) > S2[1] - 0.05:
        WARN.append(f"overflow metric {lab}")
big_arrow(S2[1] + 0.02, MID, S2[1] + 0.13, MID)

# stage 3: what the audit answers (like CertTA's application cases)
S3 = (4.68, 6.25)
stage(S3[0], TOP0, S3[1], TOP1, "What the Audit Answers")
RQS = [(bug, "Where does the learned\nprotection come from?", "RQ1"),
       (eye, "Which channels leak,\nand what do they erase?", "RQ2"),
       (gear, "Why does training produce\nlate deployment?", "RQ3"),
       (shield, "What is left for\ndynamic deployment?", "RQ4")]
bx0, bx1, bh, gap = S3[0] + 0.17, S3[1] - 0.09, 0.44, 0.115
top = TOP1 - 0.30
for k, (icon, q, rq) in enumerate(RQS):
    y1 = top - k * (bh + gap)
    y0 = y1 - bh
    rbox(bx0, y0, bx1, y1, fc="white", ec=BLUE, lw=1.1, r=0.03, z=2)
    icon(bx0 + 0.02, y1 - 0.02, 0.26)
    t = txt((bx0 + bx1) / 2 + 0.02, (y0 + y1) / 2, q, size=6.7, linespacing=1.1)
    txt(bx1 - 0.05, y0 + 0.07, rq, size=5.8, color=PURPLE, weight="bold", ha="right")
    if width(t) > bx1 - bx0 - 0.12:
        WARN.append(f"overflow RQ box {rq}")

# ================================================================== bottom row: channels along the kill chain
B0, B1 = 0.05, 2.74
stage(0.05, B0, 6.25, B1, "Channels along the Attacker's Kill Chain")
P0, P1 = 0.42, 2.47
rbox(0.15, P0, 6.15, P1, fc=PANEL, ec="#9a9a9a", lw=0.7, r=0.07, z=0)

STEPS = ["Ping sweep", "Port scan", "Lateral\nmovement", "Discovery", "Privilege\nescalation", "Impact"]
SY0, SY1 = 1.20, 1.54
SX0, SW, SG = 0.86, 0.72, 0.175
xs = [(SX0 + k * (SW + SG), SX0 + k * (SW + SG) + SW) for k in range(len(STEPS))]
for k, ((a, b), name) in enumerate(zip(xs, STEPS)):
    rbox(a, SY0, b, SY1, fc="white", ec=BLUE, lw=1.1, r=0.04, z=2)
    txt((a + b) / 2, (SY0 + SY1) / 2, name, size=6.8, linespacing=1.0)
    if k:
        big_arrow(xs[k - 1][1] + 0.02, (SY0 + SY1) / 2, a - 0.02, (SY0 + SY1) / 2, lw=1.1, ms=7)
devil(0.45, 1.40, 0.44)
txt(0.45, 1.08, "attacker", style="italic", size=6.4)
big_arrow(0.66, (SY0 + SY1) / 2, xs[0][0] - 0.02, (SY0 + SY1) / 2, color=RED, lw=1.1, ms=7)

DIV = (xs[0][1] + xs[1][0]) / 2
ax.plot([DIV, DIV], [0.50, 2.25], color=GRAY, lw=0.9, ls=(0, (3, 2)), zorder=1)
txt(DIV, 2.35, "first contact", style="italic", size=6.2, color=GRAY)
txt(0.24, 2.35, "Pre-contact channels", size=7.0, color=BLUE, ha="left")
txt(DIV + 0.42, 2.35, "Post-contact channels", size=7.0, color=RED, ha="left")


def tag(x0, x1, yc, name, detail, probe, col, fill):
    rbox(x0, yc - 0.09, x1, yc + 0.09, fc=fill, ec=col, lw=1.0, r=0.03, z=3)
    used = rich(x0 + 0.06, yc, [(name, {"size": 6.6}), 0.04, (detail, {"size": 6.3, "style": "italic"})])
    t = txt(x1 - 0.06, yc, probe, size=6.2, style="italic", color=PURPLE, ha="right", z=5)
    if x0 + 0.06 + used + 0.04 > x1 - 0.06 - width(t):
        WARN.append(f"tag overflow: {name}")


ROWS = [2.17, 1.96, 1.75]
tx0, tx1 = 0.22, DIV - 0.07
tag(tx0, tx1, ROWS[0], "Timing", "appeared after sweep", "late", BLUE, BLUE_F)
tag(tx0, tx1, ROWS[1], "Name", "unique in its subnet", "name", BLUE, BLUE_F)
tag(tx0, tx1, ROWS[2], "Order", "listed after real hosts", "BFS", BLUE, BLUE_F)
sweep_c = (xs[0][0] + xs[0][1]) / 2
big_arrow(sweep_c, ROWS[2] - 0.09, sweep_c, SY1 + 0.01, color=BLUE, lw=1.0, ms=6)

disc_c = (xs[3][0] + xs[3][1]) / 2
priv_c = (xs[4][0] + xs[4][1]) / 2
tag(disc_c - 0.95, disc_c + 0.62, ROWS[1], "Role", "discovery returns Server", "fprint", RED, RED_F)
tag(priv_c - 0.55, 6.05, ROWS[0], "Behavior", "3 failed actions in a row", "fail3", RED, RED_F)
big_arrow(disc_c, ROWS[1] - 0.09, disc_c, SY1 + 0.01, color=RED, lw=1.0, ms=6)
big_arrow(priv_c, ROWS[0] - 0.09, priv_c, SY1 + 0.01, color=RED, lw=1.0, ms=6)

# consequences below the chain
bell(0.47, 0.80, 0.24)
cross(0.47, 0.80, 0.26)
hourglass(0.98, 0.80, 0.26)
cross(0.98, 0.80, 0.26)
txt(0.47, 0.57, "no warning", style="italic", size=6.2)
txt(0.98, 0.57, "no delay", style="italic", size=6.2)

bell(xs[1][0] + 0.10, 0.95, 0.24)
txt(xs[1][0] + 0.25, 0.95, "early warning: a decoy is touched before any server falls", style="italic", size=6.4, ha="left")
BAR0, BAR1 = 0.66, 0.77
keep_end = xs[3][1]
ax.add_patch(Rectangle((xs[1][0], BAR0), keep_end - xs[1][0], BAR1 - BAR0, fc="#f2a29e", ec=RED, lw=0.8,
                       zorder=3))
ax.add_patch(Rectangle((keep_end + 0.02, BAR0), xs[5][1] - keep_end - 0.02, BAR1 - BAR0, fc="white", ec=RED,
                       lw=0.8, hatch="//////", zorder=3))
txt(xs[1][0], 0.53, "delay: steps the attacker spends on the decoy", style="italic", size=6.3, ha="left")
txt(xs[5][1], 0.53, "lost once the role is read", style="italic", size=6.3, ha="right", color=GRAY)

# CertTA-style summary lines at the bottom of the frame
rich(3.15, 0.29, [("Pre-contact:", {"color": BLUE, "style": "italic", "size": 6.8}), 0.07,
                  ("decoy skipped or reached too late, so neither warning nor delay", {"style": "italic", "size": 6.8})],
     ha="center")
rich(3.15, 0.15, [("Post-contact:", {"color": RED, "style": "italic", "size": 6.8}), 0.07,
                  ("warning already raised, only the remaining delay is lost", {"style": "italic", "size": 6.8})],
     ha="center")

for out in OUTS:
    os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(OUTS[0], "framework.pdf"))
fig.savefig(os.path.join(OUTS[0], "framework.png"), dpi=600)
for ext in ("pdf", "png"):
    shutil.copy(os.path.join(OUTS[0], f"framework.{ext}"), os.path.join(OUTS[1], f"framework.{ext}"))
for w in WARN:
    print("WARNING", w)
print("saved framework.pdf/.png")
