"""论文图：集中与分散布防的取舍（100 主机网络，修复后模拟器，官方顺序）。

横轴：局末被攻陷的真服务器数（越少越好）；纵轴：预警率（越高越好）。
每条折线是一种攻击者，点从 c=10（全部放在两个 DMZ）到 c=0（全部分散到 U、U2、M），误差棒为 95% 置信区间。
用法（项目根目录）：python code/plot_pareto.py
输入：results/pareto100_k{10,20}_append.jsonl、results/scripted100_fixed.jsonl
输出：paper/figs/pareto100.pdf 和 .png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUTS = [os.path.join(ROOT, "paper", "figs"), os.path.join(ROOT, "paper", "js", "figs")]

# 参考配色的分类色前两位（已用 dataviz 的 validate_palette.js 校验，light 模式）
COLORS = {"official": "#257de0", "bfs": "#f47230"}
LABELS = {"official": "official", "bfs": "BFS"}
TEXT = "#1f1f1f"
TEXT2 = "#6b6b6b"
GRID = "#e6e6e6"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dmz_share(blue):
    parts = blue.split(":")[1].split("+")
    return sum(p in ("dmz_subnet", "dmz_subnet2") for p in parts)


def series(rows, red):
    pts = []
    for r in rows:
        if r["red"] != red:
            continue
        s = r["summary"]
        pts.append((dmz_share(r["blue"]), s["real_impacted"]["mean"], s["real_impacted"]["ci95"],
                    100 * s["early_warning"]["mean"], 100 * s["early_warning"]["ci95"]))
    return sorted(pts, reverse=True)  # c 从 10 到 0


def main():
    for out in OUTS:
        os.makedirs(out, exist_ok=True)
    none = {r["red"]: r["summary"] for r in load(os.path.join(RES, "scripted100_fixed.jsonl")) if r["blue"] == "none"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, sharex=True)
    for ax, k in zip(axes, (10, 20)):
        rows = load(os.path.join(RES, f"pareto100_k{k}_append.jsonl"))
        for red in ("official", "bfs"):
            pts = series(rows, red)
            c, x, xe, y, ye = zip(*pts)
            col = COLORS[red]
            ax.plot(x, y, color=col, lw=2, zorder=2)
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=col, elinewidth=0.8, alpha=0.45, zorder=1)
            ax.scatter(x, y, s=34, color=col, edgecolor="white", linewidth=1.5, zorder=3)
            # 每个点标出 c（放在两个 DMZ 的份数）：official 标在点下方，BFS 标在点上方，
            # 避免 K=20 时 official 折回造成归属不清（审稿意见）
            # 只标关键点：两端、official 预警率最高的点，以及 K=20 时 official 折回的 c=8
            peak = max(range(len(y)), key=lambda i: y[i])
            last = len(c) - 1
            if red == "official":
                offs = {0: (0, -12), last: (0, -12), peak: (0, 6)}
                if k == 20:
                    offs[1] = (-9, -3)
            else:  # BFS 在 c=10..2 的预警率都是 74.5%，只标两端
                offs = {0: (0, 6), last: (9, -3)}
            for i, (dx, dy) in offs.items():
                ax.annotate(str(c[i]), (x[i], y[i]), textcoords="offset points", xytext=(dx, dy),
                            ha="center", va="center" if dy > -5 and dy < 5 else ("bottom" if dy > 0 else "top"),
                            fontsize=7.5, color=col, fontweight="bold")
            n = none[red]
            ax.scatter([n["real_impacted"]["mean"]], [100 * n["early_warning"]["mean"]], s=34, marker="s",
                       facecolor="white", edgecolor=col, linewidth=1.5, zorder=3)
        ax.set_title(f"K = {k} decoys", fontsize=9.5, color=TEXT)
        ax.set_xlabel("Compromised real servers (of 38)")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(-5, 102)
        ax.set_xlim(3.0, 9.4)
    # 更好的方向：左上（攻陷少、预警多）
    axes[0].annotate("better", xy=(3.25, 97), xytext=(4.35, 84), fontsize=7.5, color=TEXT2,
                     ha="center", va="center",
                     arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1))
    axes[0].text(3.15, 14, "numbers next to points: c,\nthe tenths of decoys in the DMZs", fontsize=7.5,
                 color=TEXT2, ha="left", va="center")
    axes[0].set_ylabel("Early-warning rate (%)")
    # 图例：两条攻击者序列 + 不防御参考点
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[r], lw=2, marker="o", markersize=5, markeredgecolor="white",
                      label=LABELS[r]) for r in ("official", "bfs")]
    handles.append(Line2D([], [], color=TEXT2, lw=0, marker="s", markersize=5, markerfacecolor="white",
                          label="no defense (attacker color)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.02))
    # 每条线的走向、c 的含义和误差棒写在论文图注里，图内不重复
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for out in OUTS:
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out, f"pareto100.{ext}"), dpi=600, bbox_inches="tight")
        print("saved", os.path.join(out, "pareto100.pdf"))


if __name__ == "__main__":
    main()
