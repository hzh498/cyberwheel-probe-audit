"""论文图：15 主机网络上各防守方面对官方攻击者和 late 探测攻击者的停机比例（逐个种子）。
两点之间的距离 = 建立在后到诱饵上的那部分保护；不防御为 64.7%（虚线）。
数据：修复后模拟器、真实命名、默认插入顺序、按策略采样动作，各 200 局。
用法（项目根目录）：python code/plot_main_results.py
输出：paper/figs/main_results.pdf/.png，并复制到 paper/js/figs/；同时打印作图数字供核对。
"""
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUTS = [os.path.join(ROOT, "paper", "figs"), os.path.join(ROOT, "paper", "js", "figs")]

# 分类色：官方攻击者沿用图 3 的蓝色；late 探测攻击者用红色（与蓝色的组合已用 validate_palette.js 校验通过）
C_OFF, C_LATE = "#257de0", "#ec4647"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
NO_DEFENSE = 64.7

# (标签, 结果文件, blue 字段里要包含的字符串, 需要的开关)
GROUPS = [
    ("Random defender", "churn_default_fix.jsonl", ["random"], {}),
    ("PPO, official setup\n(default reward)", "churn_default_fix.jsonl",
     ["official_s1", "official_s2", "official_s3"], {}),
    ("PPO, aligned reward,\nfixed simulator (Sec. 4.3.1)", "trained_fixedsim_fix.jsonl",
     ["fixed_aligned_s1", "fixed_aligned_s2", "fixed_aligned_s3"], {}),
    ("PPO, both masks,\naligned reward (Sec. 4.3.3)", "jimg_capn.jsonl",
     ["capn_aligned_s1", "capn_aligned_s2", "capn_aligned_s3", "capn_aligned_s4", "capn_aligned_s5"],
     {"no_remove": True, "cap_mask": True}),
    ("PPO, both masks,\ndefault reward (Sec. 4.3.4)", "trained_capd_fix.jsonl",
     ["capd_official_s1", "capd_official_s2", "capd_official_s3"], {"no_remove": True, "cap_mask": True}),
    ("PPO, both masks +\nleakage constraint (Sec. 4.4.1)", "trained_capnm_fix.jsonl",
     ["capnm_aligned_s1", "capnm_aligned_s2", "capnm_aligned_s3"],
     {"no_remove": True, "cap_mask": True, "leak_mask": True}),
    ("Static, 5 decoys in DMZ", "static15_d6_fix.jsonl", ["static:dmz_subnet:5"], {}),
    ("Static, 6 decoys in DMZ", "static15_d6_fix.jsonl", ["static:dmz_subnet:6"], {}),
]


def model_name(blue):
    """ppo:.../<name>/blue_agent.pt -> <name>; random and static:* stay as they are."""
    if blue.startswith("ppo:"):
        return blue.rstrip("/").split("/")[-2]
    return blue


def load(fname, name, flags):
    out = {}
    for line in open(os.path.join(RES, fname), encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if (r.get("decoy_names") != "realistic" or not r.get("fix_sweep") or r.get("greedy")
                or "15" not in r["network"] or r.get("decoy_order", "append") != "append"
                or model_name(r["blue"]) != name):
            continue
        if any(bool(r.get(k)) != bool(flags.get(k)) for k in ("no_remove", "cap_mask", "leak_mask", "valid_remove")):
            continue
        out[r["red"]] = 100 * r["summary"]["real_downtime"]["mean"]
    return out["official"], out["late"]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y, ticks, labels = 0.0, [], []
    step, gap = 0.26, 0.55
    for g_i, (label, fname, keys, flags) in enumerate(GROUPS):
        ys = []
        for k in keys:
            off, late = load(fname, k, flags)
            print(f"{label.replace(chr(10), ' '):55s} {k:22s} official {off:5.1f}  late {late:5.1f}  "
                  f"retained {NO_DEFENSE - late:+.1f}")
            ax.plot([off, late], [y, y], color=GRID if abs(late - off) < 0.05 else "#9a9a9a", lw=1.2, zorder=1)
            ax.scatter([late], [y], s=46, marker="D", facecolor="white", edgecolor=C_LATE, linewidth=1.6, zorder=3)
            ax.scatter([off], [y], s=34, marker="o", color=C_OFF, edgecolor="white", linewidth=0.8, zorder=4)
            ys.append(y)
            y -= step
        ticks.append(sum(ys) / len(ys))
        labels.append(label)
        if g_i < len(GROUPS) - 1:
            ax.axhline(y + step - gap / 2 - 0.02, color=GRID, lw=0.8, zorder=0)
        y -= gap - step

    ax.axvline(NO_DEFENSE, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(NO_DEFENSE + 0.25, ticks[0] + 0.25, "no defense\n64.7%", fontsize=7.5, color=TEXT2,
            va="center", ha="left")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(41, 68.5)
    ax.set_ylim(y + gap - step - 0.25, 0.45)
    ax.set_xlabel("Server downtime (%), lower is better")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    handles = [
        Line2D([], [], marker="o", ls="", color=C_OFF, markeredgecolor="white", markersize=6.5,
               label="against the training (official) attacker"),
        Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=C_LATE, markeredgewidth=1.6,
               markersize=6, label="against the late probe (ignores hosts appearing after its sweep)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=1, frameon=False,
              fontsize=7.8, handletextpad=0.4)
    fig.tight_layout()
    for out in OUTS:
        os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(OUTS[0], "main_results.pdf"))
    fig.savefig(os.path.join(OUTS[0], "main_results.png"), dpi=600)
    for ext in ("pdf", "png"):
        shutil.copy(os.path.join(OUTS[0], f"main_results.{ext}"), os.path.join(OUTS[1], f"main_results.{ext}"))
    print("saved main_results.pdf/.png")


if __name__ == "__main__":
    main()
