"""论文图 2：动作空间修复实验（原表 7 的主体部分改画成图）。
每个点是一次训练运行：左栏是每局撤除的诱饵数（反复替换 churn），中栏是晚部署诱饵比例，
右栏是面对 late 探测攻击者时保留的保护（不防御 64.7% 减去 late 下的停机率）。
数据：修复后模拟器、真实命名、默认插入顺序、按策略采样动作、对齐奖励、各 200 局。
用法（项目根目录）：python code/plot_action_space.py
输出：paper/figs/action_space.pdf/.png，并写到 paper/js/figs/；同时打印每次运行的数字供核对。
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUTS = [os.path.join(ROOT, "paper", "figs"), os.path.join(ROOT, "paper", "js", "figs")]
NO_DEFENSE = 64.7
C_PEN, C_MASK = "#6b6b6b", "#257de0"
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

# (removal label, budget enforcement, model prefix, flags, files)
ROWS = [
    ("unrestricted removal", "penalty", "fixed_aligned", dict(no_remove=False, cap_mask=False, valid_remove=False),
     ["trained_fixedsim_fix.jsonl"]),
    ("valid-only removal", "penalty", "capvp_aligned", dict(no_remove=False, cap_mask=False, valid_remove=True),
     ["trained_capvp_fix.jsonl"]),
    ("removal masked", "penalty", "norem_aligned", dict(no_remove=True, cap_mask=False, valid_remove=False),
     ["trained_norem_fix.jsonl"]),
    ("unrestricted removal", "mask", "capr_aligned", dict(no_remove=False, cap_mask=True, valid_remove=False),
     ["trained_capr_fix.jsonl", "review_train_capr_aligned_s4.jsonl", "review_train_capr_aligned_s5.jsonl"]),
    ("valid-only removal", "mask", "capv_aligned", dict(no_remove=False, cap_mask=True, valid_remove=True),
     ["trained_capv_fix.jsonl", "review_train_capv_aligned_s4.jsonl", "review_train_capv_aligned_s5.jsonl"]),
    ("removal masked", "mask", "capn_aligned", dict(no_remove=True, cap_mask=True, valid_remove=False),
     ["jimg_capn.jsonl"]),
]


def model_name(blue):
    return blue.rstrip("/").split("/")[-2] if blue.startswith("ppo:") else blue


def load(prefix, flags, files):
    """{run: {red: summary}} for sampled actions on the fixed 15-host simulator with realistic names."""
    runs = {}
    for f in files:
        for line in open(os.path.join(RES, f), encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            name = model_name(r["blue"])
            if (not name.startswith(prefix + "_s") or "15" not in r["network"] or not r.get("fix_sweep")
                    or r.get("greedy") or r.get("decoy_names") != "realistic" or r.get("leak_mask")
                    or r.get("decoy_order", "append") != "append"):
                continue
            if any(bool(r.get(k)) != v for k, v in flags.items()):
                continue
            runs.setdefault(name, {})[r["red"]] = r["summary"]
    return dict(sorted(runs.items()))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": TEXT2,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.2), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.15], wspace=0.08))
    ys, labels = [], []
    for i, (rem, bud, prefix, flags, files) in enumerate(ROWS):
        y = len(ROWS) - 1 - i + (0.0 if bud == "mask" else 0.6)
        ys.append(y)
        labels.append(f"{rem}\n{'budget mask' if bud == 'mask' else 'budget penalty'}")
        runs = load(prefix, flags, files)
        col = C_MASK if bud == "mask" else C_PEN
        vals = []
        for k, (name, s) in enumerate(runs.items()):
            off = s["official"]
            removed = off["decoys_removed"]["mean"]
            late = 100 * off["late_deploy_frac"]["mean"]
            retained = NO_DEFENSE - 100 * s["late"]["real_downtime"]["mean"]
            jit = (k - (len(runs) - 1) / 2) * 0.13
            for ax, v in zip(axes, (removed, late, retained)):
                ax.scatter([v], [y + jit], s=26, color=col, edgecolor="white", linewidth=0.6, zorder=3)
            vals.append((name, removed, late, retained, 100 * off["real_downtime"]["mean"]))
        print(f"{rem:20s} {bud:8s} n={len(runs)}")
        for name, removed, late, retained, offd in vals:
            print(f"    {name:18s} removed {removed:5.1f}  late {late:5.1f}%  retained {retained:+5.1f}  "
                  f"official {offd:5.1f}%")
    # static references on the retained-protection panel
    axes[2].axvline(21.1, color=TEXT2, lw=0.9, ls=(0, (3, 2)), zorder=1)
    axes[2].text(20.6, max(ys) + 0.55, "6 static DMZ\ndecoys (21.1)", ha="right", va="top", fontsize=7, color=TEXT2)
    axes[2].axvline(0, color=GRID, lw=0.8, zorder=0)
    titles = ["Decoys removed per episode\n(churn)", "Late decoys (%)", "Retained protection (points)\nagainst the late probe"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=8.5, color=TEXT)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlim(-2, 45)
    axes[1].set_xlim(-3, 100)
    axes[1].set_xticks([0, 25, 50, 75])
    axes[2].set_xlim(-2, 23)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=7.8)
    axes[0].set_ylim(-0.6, max(ys) + 0.6)
    for ax in axes:
        ax.axhline(2.8, color=GRID, lw=0.8)
    handles = [Line2D([], [], marker="o", ls="", color=C_PEN, markeredgecolor="white", markersize=6,
                      label="budget enforced by a penalty (3 runs each)"),
               Line2D([], [], marker="o", ls="", color=C_MASK, markeredgecolor="white", markersize=6,
                      label="budget enforced by a mask (5 runs each)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.8,
               bbox_to_anchor=(0.58, 0.0))
    fig.subplots_adjust(left=0.185, right=0.99, top=0.85, bottom=0.22)
    for out in OUTS:
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, "action_space.pdf"))
        fig.savefig(os.path.join(out, "action_space.png"), dpi=600)
    print("saved action_space.pdf/.png")


if __name__ == "__main__":
    main()
