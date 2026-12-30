"""
Plain-language explainer (Vietnamese) of the whole project, one small picture per step, plus one combined
"progress" poster. No academic vocabulary on the pictures.

    python report/make_explainer_vi.py   ->  report/figures/explainer/step_*.png + progress_overview_vi.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figures", "explainer")
os.makedirs(OUT, exist_ok=True)
XR = [os.path.join(ROOT, "demo", "demo_samples", f) for f in
      ["00010568_007.png", "00017405_017.png", "00025707_018.png", "00006329_014.png"]]
HERO = os.path.join(HERE, "figures", "fig_hero.png")
ATTN = os.path.join(ROOT, "results", "attn", "attn_maps.png")
CHEX = os.path.join(ROOT, "results", "chexfound", "attn_maps_chexfound.png")

INK, INK2, EDGE = "#1f2328", "#555b63", "#b8bec6"
BLUE, BLUE_L = "#2a78d6", "#dbe9fa"
ORANGE, ORANGE_L = "#eb6834", "#fde4d8"
GREEN, GREEN_L = "#1baf7a", "#d8f3e8"
PURPLE, PURPLE_L = "#6250d6", "#e6e2fb"
RED = "#d9534f"
EMOJI = FontProperties(family="Segoe UI Emoji")
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "savefig.dpi": 220,
                     "figure.facecolor": "white"})


# ---------------------------------------------------------------------------------------------
def xray(ax, path, x, y, s, color=False, crop=None, zorder=3):
    im = Image.open(path).convert("RGB" if color else "L")
    if crop:
        w, h = im.size
        im = im.crop((int(w * crop[0]), int(h * crop[1]), int(w * crop[2]), int(h * crop[3])))
    ax.imshow(np.asarray(im), cmap=None if color else "gray", extent=(x, x + s, y, y + s), zorder=zorder,
              aspect="auto")
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=EDGE, lw=0.8, zorder=zorder + 0.1))


def emoji(ax, x, y, ch, size=22, color=INK):
    ax.text(x, y, ch, fontproperties=EMOJI, fontsize=size, ha="center", va="center", color=color, zorder=8)


def arrow(ax, x1, y1, x2, y2, color=INK2, lw=1.6, rad=0.0, ms=12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 zorder=6, connectionstyle=f"arc3,rad={rad}"))


def pill(ax, x, y, w, h, text, fc, ec, fs=8.5, tc=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc, ec=ec, lw=1,
                                zorder=4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, zorder=5,
            fontweight="bold" if bold else "normal")


def bars(ax, items, x, y, w, h, vmin, vmax, fs=8.5, highlight=None):
    """Vertical bars: items = [(label, value, colour)] inside box (x, y, w, h)."""
    n = len(items)
    bw = w / n * 0.62
    for k, (lab, v, col) in enumerate(items):
        cx = x + w / n * (k + 0.5)
        hh = (v - vmin) / (vmax - vmin) * h
        ax.add_patch(Rectangle((cx - bw / 2, y), bw, hh, fc=col, ec="none", zorder=4))
        ax.text(cx, y + hh + 0.02, (f"{v * 100:.1f}" if v < 1.5 else f"{v:g}").replace(".", ","), ha="center", va="bottom",
                fontsize=fs + 0.5, fontweight="bold" if k == highlight else "normal", zorder=5)
        ax.text(cx, y - 0.025, lab, ha="center", va="top", fontsize=fs - 0.5, color=INK2, zorder=5,
                linespacing=1.15)


def grid8(ax, x, y, s, seed=0, cmap=plt.cm.Blues):
    rng = np.random.RandomState(seed)
    c = s / 8
    for i in range(8):
        for j in range(8):
            ax.add_patch(Rectangle((x + i * c, y + j * c), c * 0.9, c * 0.9, fc=cmap(0.3 + 0.55 * rng.rand()),
                                   ec="none", zorder=4))


# ---------------------------- pipeline steps --------------------------------------------------
def p_collect(ax):
    for k, p in enumerate(XR[:3]):
        xray(ax, p, 0.1 + k * 0.08, 0.32 + k * 0.06, 0.38, zorder=3 + k)
    for k, (t, col) in enumerate([("Tràn dịch", ORANGE_L), ("Tim to", BLUE_L), ("Bình thường", GREEN_L)]):
        pill(ax, 0.68, 0.7 - k * 0.12, 0.29, 0.085, t, col, EDGE, fs=7.2)
    ax.text(0.5, 0.24, "112.120 tấm phim\nX-quang ngực", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.5, 0.07, "mỗi tấm ghi sẵn bệnh gì\n(14 loại)", ha="center", fontsize=8.5, color=INK2)


def p_split(ax):
    groups = [("Học", "78.235", BLUE, BLUE_L), ("Kiểm tra\ngiữa chừng", "8.289", PURPLE, PURPLE_L),
              ("Thi cuối", "25.596", ORANGE, ORANGE_L)]
    for k, (t, n, c, cl) in enumerate(groups):
        x = 0.06 + k * 0.31
        for d in range(3):
            ax.add_patch(Rectangle((x + d * 0.025, 0.42 + d * 0.025), 0.22, 0.27, fc=cl, ec=c, lw=1, zorder=3 + d))
        ax.text(x + 0.135, 0.575, n, ha="center", va="center", fontsize=9.5, fontweight="bold", color=c, zorder=7)
        ax.text(x + 0.135, 0.36, t, ha="center", va="top", fontsize=8.3, zorder=7)
    emoji(ax, 0.86, 0.79, "\U0001F512", 16, ORANGE)
    ax.text(0.5, 0.06, "chia theo bệnh nhân;\nnhóm thi cuối khoá lại,\nchỉ mở 1 lần",
            ha="center", fontsize=8.2, color=INK2)


def p_crop(ax):
    xray(ax, HERO, 0.26, 0.3, 0.48, color=True)
    ax.text(0.5, 0.2, "Thử cắt riêng vùng phổi", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.5, 0.07, "(sau thấy không cần\n→ bỏ, đỡ 4,3 giờ)", ha="center", fontsize=8.3, color=INK2)


def p_expert(ax):
    xray(ax, XR[0], 0.05, 0.42, 0.3)
    arrow(ax, 0.37, 0.57, 0.45, 0.57)
    ax.add_patch(FancyBboxPatch((0.46, 0.44), 0.2, 0.26, boxstyle="round,pad=0,rounding_size=0.04", fc=BLUE,
                                ec=BLUE, zorder=4))
    emoji(ax, 0.56, 0.6, "\U0001F9E0", 18, "white")
    ax.text(0.56, 0.48, "RAD-DINO", ha="center", fontsize=7.5, color="white", fontweight="bold", zorder=6)
    emoji(ax, 0.66, 0.73, "❄️", 12, BLUE)
    arrow(ax, 0.68, 0.57, 0.74, 0.57)
    grid8(ax, 0.76, 0.46, 0.2, seed=1)
    ax.text(0.5, 0.29, "'Chuyên gia' có sẵn xem\nmỗi tấm phim 1 lần", ha="center", fontsize=9.3, fontweight="bold")
    ax.text(0.5, 0.11, "ghi 64 ô tóm tắt từng vùng\n+ 1 tóm tắt chung (❄ không dạy lại)",
            ha="center", fontsize=8.2, color=INK2)


def p_cache(ax):
    cx, cy = 0.5, 0.42
    for yy, z in ((cy, 2), (cy + 0.3, 4)):
        ax.add_patch(Ellipse((cx, yy), 0.5, 0.12, fc="#eef1f4", ec=INK2, lw=1, zorder=z))
    ax.add_patch(Rectangle((cx - 0.25, cy), 0.5, 0.3, fc="#eef1f4", ec="none", zorder=3))
    ax.plot([cx - 0.25, cx - 0.25], [cy, cy + 0.3], color=INK2, lw=1, zorder=3)
    ax.plot([cx + 0.25, cx + 0.25], [cy, cy + 0.3], color=INK2, lw=1, zorder=3)
    ax.text(cx, cy + 0.15, "11 GB\nghi chú", ha="center", va="center", fontsize=9, fontweight="bold", zorder=5)
    ax.text(0.5, 0.22, "Cất vào 'tủ hồ sơ'", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.5, 0.09, "làm 1 lần (~2,3 giờ),\nvề sau chỉ mở tủ ra đọc", ha="center", fontsize=8.3, color=INK2)


def p_askers(ax):
    grid8(ax, 0.56, 0.4, 0.32, seed=2)
    names = ["Tim to", "Tràn dịch", "Tràn khí", "Khối u", "…"]
    for k, n in enumerate(names):
        pill(ax, 0.04, 0.73 - k * 0.085, 0.3, 0.07, n, GREEN_L, GREEN, fs=7.5)
    for k in range(4):
        arrow(ax, 0.35, 0.765 - k * 0.085, 0.55, 0.62 - k * 0.04, color=GREEN, lw=1.1, ms=9, rad=-0.1)
    emoji(ax, 0.37, 0.87, "\U0001F525", 12, ORANGE)
    ax.text(0.5, 0.28, "14 'người hỏi',\nmỗi người lo 1 bệnh", ha="center", fontsize=9.3, fontweight="bold")
    ax.text(0.5, 0.11, "mỗi người tự tìm vùng phim\nliên quan bệnh của mình",
            ha="center", fontsize=8.2, color=INK2)


def p_score(ax):
    labs = ["Tim to", "Tràn dịch", "Thâm nhiễm", "Khối u", "Tràn khí", "Xơ hoá"]
    vals = [0.94, 0.71, 0.33, 0.08, 0.04, 0.03]
    for k, (l, v) in enumerate(zip(labs, vals)):
        y = 0.8 - k * 0.085
        ax.text(0.3, y + 0.03, l, ha="right", va="center", fontsize=8)
        ax.add_patch(Rectangle((0.32, y), 0.55, 0.06, fc="#eef1f4", ec="none", zorder=3))
        ax.add_patch(Rectangle((0.32, y), 0.55 * v, 0.06, fc=RED if v > 0.5 else BLUE, ec="none", zorder=4))
        ax.text(0.89, y + 0.03, f"{v * 100:.0f}%", va="center", fontsize=8)
    ax.text(0.5, 0.24, "Ra 14 con số:\nkhả năng có từng bệnh", ha="center", fontsize=9.3, fontweight="bold")
    ax.text(0.5, 0.1, "(ví dụ minh hoạ)", ha="center", fontsize=8.2, color=INK2)


def p_heat(ax):
    a = Image.open(ATTN)
    w, h = a.size
    for k, (x0, nm) in enumerate([(0.012, "Tim to"), (0.259, "Tràn dịch")]):
        crop = a.crop((int(w * x0), int(h * 0.535), int(w * (x0 + 0.231)), int(h * 0.985)))
        ax.imshow(np.asarray(crop), extent=(0.06 + k * 0.46, 0.48 + k * 0.46, 0.34, 0.76), zorder=3, aspect="auto")
        ax.text(0.27 + k * 0.46, 0.79, nm, ha="center", fontsize=8.5, fontweight="bold")
    ax.text(0.5, 0.26, "Kèm 'bản đồ nhiệt'\nchỉ chỗ máy đã nhìn", ha="center", fontsize=9.3, fontweight="bold")
    ax.text(0.5, 0.1, "bác sĩ kiểm tra được\nmáy nhìn có đúng chỗ không", ha="center", fontsize=8.2, color=INK2)


# ---------------------------- experiment steps ------------------------------------------------
def e_exam(ax):
    xray(ax, XR[1], 0.1, 0.45, 0.3)
    xray(ax, XR[3], 0.6, 0.45, 0.3)
    ax.text(0.25, 0.8, "có bệnh", ha="center", fontsize=8.5, color=RED, fontweight="bold")
    ax.text(0.75, 0.8, "không bệnh", ha="center", fontsize=8.5, color=GREEN, fontweight="bold")
    ax.text(0.5, 0.6, ">", ha="center", va="center", fontsize=26, fontweight="bold")
    ax.text(0.5, 0.36, "Máy có chấm tấm bệnh\ncao hơn tấm lành không?", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(0.5, 0.14, "25.596 tấm chưa từng thấy\nđiểm: 100 = hoàn hảo, 50 = đoán bừa",
            ha="center", fontsize=8, color=INK2)


def e_vs_old(ax):
    bars(ax, [("Cách cũ:\ndạy lại\ntoàn bộ", 0.808, ORANGE), ("Cách\ncủa mình", 0.827, BLUE)],
         0.15, 0.42, 0.7, 0.36, 0.78, 0.84, highlight=1)
    ax.text(0.5, 0.15, "Thắng ở cả 14/14 bệnh", ha="center", fontsize=9.3, fontweight="bold")


def e_seeds(ax):
    bars(ax, [("lần 1", 0.826, BLUE), ("lần 2", 0.828, BLUE), ("lần 3", 0.828, BLUE)],
         0.12, 0.42, 0.76, 0.36, 0.78, 0.84)
    ax.text(0.5, 0.2, "Dạy lại 3 lần:\nkết quả gần như y hệt", ha="center", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.06, "→ không phải ăn may", ha="center", fontsize=8.3, color=INK2)


def e_vietnam(ax):
    emoji(ax, 0.13, 0.79, "\U0001F3E5", 16, RED)
    ax.text(0.22, 0.79, "2 bệnh viện ở Hà Nội", va="center", fontsize=8.5, fontweight="bold")
    bars(ax, [("Cách cũ", 0.873, ORANGE), ("Cách\ncủa mình", 0.906, BLUE)],
         0.15, 0.4, 0.7, 0.33, 0.84, 0.93, highlight=1)
    ax.text(0.5, 0.15, "15.000 phim Việt Nam", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(0.5, 0.06, "không dạy lại → còn hơn nhiều hơn", ha="center", fontsize=8.2, color=INK2)


def e_ablation(ax):
    steps = [("chỉ đọc\ntóm tắt chung", 0.801), ("+ trung bình\ncác vùng", 0.815), ("+ 14 người\nhỏi riêng", 0.827)]
    for k, (t, v) in enumerate(steps):
        x = 0.08 + k * 0.3
        hh = (v - 0.79) / 0.04 * 0.3
        ax.add_patch(Rectangle((x, 0.42), 0.24, hh, fc=[EDGE, "#8fb6e8", BLUE][k], ec="none", zorder=3))
        ax.text(x + 0.12, 0.42 + hh + 0.02, f"{v * 100:.1f}".replace(".", ","), ha="center", fontsize=9, fontweight="bold")
        ax.text(x + 0.12, 0.4, t, ha="center", va="top", fontsize=7.5, color=INK2)
    ax.text(0.5, 0.17, "Thêm dần từng phần:\nphần nào giúp nhiều?", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(0.5, 0.05, "(cắt phổi: không giúp gì)", ha="center", fontsize=8.2, color=INK2)


def e_expert(ax):
    bars(ax, [("RAD-DINO\n(nhỏ)", 0.827, BLUE), ("CheXFound\n(to gấp 3,5)", 0.818, GREEN),
              ("Cách cũ", 0.808, ORANGE)], 0.08, 0.42, 0.84, 0.36, 0.78, 0.84, highlight=0)
    ax.text(0.5, 0.15, "Đổi chuyên gia khác:", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(0.5, 0.04, "vẫn hơn cách cũ, nhưng\nchuyên gia nhỏ lại tốt hơn", ha="center", fontsize=8.2, color=INK2)


def e_shortcut(ax):
    a = Image.open(CHEX)
    w, h = a.size
    crop = a.crop((int(w * 0.508), int(h * 0.535), int(w * 0.742), int(h * 0.985)))
    ax.imshow(np.asarray(crop), extent=(0.27, 0.73, 0.34, 0.8), zorder=3, aspect="auto")
    emoji(ax, 0.82, 0.74, "⚠️", 18, ORANGE)
    ax.text(0.5, 0.26, "Bản đồ nhiệt\nbắt được 'mẹo'", ha="center", fontsize=9.3, fontweight="bold")
    ax.text(0.5, 0.1, "máy nhìn ống dẫn lưu\nthay vì chỗ bệnh",
            ha="center", fontsize=8.1, color=INK2)


def e_cost(ax):
    emoji(ax, 0.27, 0.62, "⌛", 30, ORANGE)
    ax.text(0.27, 0.4, "1,9 giờ\nmỗi lần thử", ha="center", va="top", fontsize=8.8, color=ORANGE, fontweight="bold")
    emoji(ax, 0.73, 0.62, "⏱️", 30, BLUE)
    ax.text(0.73, 0.4, "2,6 phút\nmỗi lần thử", ha="center", va="top", fontsize=8.8, color=BLUE, fontweight="bold")
    ax.text(0.5, 0.62, "vs", ha="center", va="center", fontsize=12, color=INK2)
    ax.text(0.5, 0.13, "Mỗi lần thử nhanh\nhơn ~40 lần", ha="center", fontsize=9.3, fontweight="bold")


PIPE = [("Thu thập phim", p_collect), ("Chia nhóm", p_split), ("Cắt vùng phổi", p_crop),
        ("Chuyên gia ghi chú", p_expert), ("Cất vào tủ", p_cache), ("14 người hỏi", p_askers),
        ("Chấm điểm", p_score), ("Bản đồ nhiệt", p_heat)]
EXPS = [("Thi cuối", e_exam), ("So với cách cũ", e_vs_old), ("Làm lại 3 lần", e_seeds),
        ("Thử ở Việt Nam", e_vietnam), ("Thêm dần từng phần", e_ablation), ("Đổi chuyên gia", e_expert),
        ("Kiểm tra chỗ nhìn", e_shortcut), ("Tiết kiệm thời gian", e_cost)]


def card(ax, num, title, fn, color, light):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="white", ec=color, lw=1.6, zorder=1, transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0.01, 0.88), 0.98, 0.11, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=light, ec="none", zorder=1.5))
    ax.add_patch(Circle((0.1, 0.935), 0.045, fc=color, ec="none", zorder=2))
    ax.text(0.1, 0.935, str(num), ha="center", va="center", color="white", fontsize=9.5, fontweight="bold",
            zorder=3)
    ax.text(0.18, 0.935, title, va="center", fontsize=10.5, fontweight="bold", zorder=3)
    fn(ax)


# individual step images
for k, (t, fn) in enumerate(PIPE, 1):
    fig = plt.figure(figsize=(3.6, 3.6))
    card(fig.add_axes([0, 0, 1, 1]), k, t, fn, BLUE, BLUE_L)
    fig.savefig(os.path.join(OUT, f"step_A{k}.png"))
    plt.close(fig)
for k, (t, fn) in enumerate(EXPS, 1):
    fig = plt.figure(figsize=(3.6, 3.6))
    card(fig.add_axes([0, 0, 1, 1]), k, t, fn, ORANGE, ORANGE_L)
    fig.savefig(os.path.join(OUT, f"step_B{k}.png"))
    plt.close(fig)

# combined progress poster
fig = plt.figure(figsize=(26, 15))
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")
bg.text(0.5, 0.965, "Máy đọc phim X-quang ngực: làm ra như thế nào và kiểm tra ra sao", ha="center",
        fontsize=24, fontweight="bold")
bg.text(0.5, 0.932, "Một 'chuyên gia' có sẵn ghi chú mỗi tấm phim một lần; một bộ óc nhỏ học cách đọc ghi chú "
        "đó để đoán 14 bệnh — rồi đem đi thi trên phim Mỹ và phim Việt Nam",
        ha="center", fontsize=13, color=INK2)
W, Hc, gap, x0 = 0.112, 0.33, 0.0075, 0.035
for row, (items, color, light, ytop, label) in enumerate([
        (PIPE, BLUE, BLUE_L, 0.86, "PHẦN 1 · LÀM RA MÁY (pipeline + method)"),
        (EXPS, ORANGE, ORANGE_L, 0.43, "PHẦN 2 · KIỂM TRA MÁY (experiment)")]):
    bg.add_patch(FancyBboxPatch((0.012, ytop - Hc - 0.035), 0.976, Hc + 0.075, boxstyle="round,pad=0,"
                                "rounding_size=0.01", fc=light, ec="none", alpha=0.45, zorder=0))
    bg.text(0.022, ytop + 0.022, label, fontsize=14, fontweight="bold", color=color, va="center")
    for k, (t, fn) in enumerate(items):
        x = x0 + k * (W + gap)
        card(fig.add_axes([x, ytop - Hc, W, Hc]), k + 1, t, fn, color, light)
        if k < len(items) - 1:
            bg.add_patch(FancyArrowPatch((x + W - 0.002, ytop - Hc / 2), (x + W + gap + 0.002, ytop - Hc / 2),
                                         arrowstyle="-|>", mutation_scale=16, lw=2, color=color, zorder=5))
# bracket: stage labels under row 1
for (a, b, txt, col) in [(0, 4, "làm 1 lần — 'chuyên gia' không phải học lại ❄", BLUE),
                         (5, 7, "phần được dạy — vài phút mỗi lần 🔥", ORANGE)]:
    xa, xb = x0 + a * (W + gap), x0 + b * (W + gap) + W
    bg.plot([xa, xb], [0.505, 0.505], color=col, lw=3, solid_capstyle="round")
    bg.text((xa + xb) / 2, 0.488, txt, ha="center", va="top", fontsize=11.5, color=col, fontweight="bold",
            fontproperties=FontProperties(family=["DejaVu Sans", "Segoe UI Emoji"], weight="bold", size=11.5))
bg.add_patch(FancyBboxPatch((0.18, 0.012), 0.64, 0.045, boxstyle="round,pad=0,rounding_size=0.012", fc=INK,
                            ec="none"))
bg.text(0.5, 0.0345, "Kết quả: 82,7 điểm trên phim Mỹ (cách cũ 80,8) · 90,6 trên phim Việt Nam (cách cũ 87,3) · "
        "mỗi lần thử 2,6 phút thay vì 1,9 giờ", ha="center", va="center", fontsize=13, color="white",
        fontweight="bold")
fig.savefig(os.path.join(OUT, "progress_overview_vi.png"), dpi=170)
plt.close(fig)
print("wrote", sorted(os.listdir(OUT)))
