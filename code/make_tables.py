"""把 eval_defense.py 输出的 JSONL 汇总成 Markdown 表格。

用法：python make_tables.py <结果.jsonl> [更多.jsonl ...] [--metrics real_impacted,red_on_decoy]
同一 (命名, 防守方, 攻击者) 组合出现多次时取最后一次。
每个格子写“均值 ± 95% 置信区间半宽”。
"""
import argparse
import json
import os
from collections import OrderedDict

BLUE_ORDER = ["none", "random", "ppo", "static", "predeploy", "ahead", "churn", "reactive"]
RED_ORDER = ["official", "bfs", "fail3", "late", "name", "late_name", "fprint", "oracle"]
METRIC_LABEL = {
    "blue_return": "官方分数（蓝方回合奖励）",
    "real_impacted": "局末被攻陷的真服务器数（越低越好）",
    "first_real_impact": "首次攻陷真服务器的步数（越大越好；没攻陷记 100）",
    "real_downtime": "真服务器平均停机比例（越低越好）",
    "red_on_decoy": "攻击者动作落在诱饵上的比例（越高越好）",
    "decoys_deployed": "每局部署诱饵次数",
    "late_deploy_frac": "部署时该子网已被扫描过的比例（时机泄露程度）",
    "early_warning": "攻陷第一台真服务器之前攻击者碰过诱饵的局数比例（预警率，越高越好）",
    "decoys_touched": "被攻击者打过的不同诱饵数",
    "first_decoy_touch": "攻击者第一次碰诱饵的步数",
}


def short_blue(b):
    """ppo:<路径> → ppo；predeploy:server_subnet1:5 → predeploy；churn:server_subnet1:5:10 → churn/10。"""
    if b.startswith("ppo:"):
        # ppo:cyberwheel/data/models/official_s2/blue_agent.pt → ppo(official_s2)
        return f"ppo({os.path.basename(os.path.dirname(b.split(':', 1)[1]))})"
    parts = b.split(":")
    if parts[0] == "churn":
        return f"churn/{parts[3]}"
    if parts[0] == "ahead":
        # ahead:<k>:<cap>[:<p>] → ahead[cap2,p0.5]/5
        extra = f",p{parts[3]}" if len(parts) > 3 else ""
        return f"ahead[cap{parts[2]}{extra}]/{parts[1]}"
    if parts[0] in ("predeploy", "reactive", "static"):
        abbr = {
            "dmz_subnet": "D", "user_subnet1": "U", "server_subnet1": "S",
            "dmz_subnet2": "D2", "user_subnet2": "U2", "server_subnet2": "S2",
            "subnet3": "M", "subnet4": "M2",
        }
        where = "".join(abbr.get(s, s) for s in parts[1].split("+"))
        return f"{parts[0]}[{where}]/{parts[2]}"
    return parts[0]


def blue_rank(b):
    head = b.split("/")[0].split("[")[0].split("(")[0]
    tail = int(b.split("/")[1]) if "/" in b and not b.startswith("ppo") else 0
    return (BLUE_ORDER.index(head) if head in BLUE_ORDER else 99, -tail)


def load(paths):
    rows = OrderedDict()
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            key = (r.get("network", ""), r["decoy_names"], short_blue(r["blue"]), r["red"])
            rows[key] = r
    return rows


def fmt(s, metric):
    if not s.get(metric):
        return "—"
    m, ci = s[metric]["mean"], s[metric]["ci95"]
    if metric in ("blue_return", "first_real_impact", "decoys_deployed", "decoys_touched", "first_decoy_touch"):
        return f"{m:.0f}±{ci:.0f}" if metric == "blue_return" else f"{m:.1f}±{ci:.1f}"
    if metric in ("red_on_decoy", "real_downtime", "late_deploy_frac", "early_warning"):
        return f"{100 * m:.1f}%±{100 * ci:.1f}"
    return f"{m:.2f}±{ci:.2f}"


def main():
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument(
        "--metrics",
        default="real_impacted,first_real_impact,red_on_decoy,blue_return",
    )
    a = ap.parse_args()
    rows = load(a.paths)
    nets = sorted({k[0] for k in rows})
    names = [n for n in ("uuid", "realistic") if any(k[1] == n for k in rows)]
    for net in nets:
        for nm in names:
            blues = sorted({k[2] for k in rows if k[:2] == (net, nm)}, key=blue_rank)
            reds = [r for r in RED_ORDER if any(k[0] == net and k[1] == nm and k[3] == r for k in rows)]
            for metric in a.metrics.split(","):
                print(f"\n**{os.path.splitext(net)[0]}，诱饵命名 {nm}：{METRIC_LABEL.get(metric, metric)}**\n")
                print("| 防守方 \\ 攻击者 | " + " | ".join(reds) + " |")
                print("|---" * (len(reds) + 1) + "|")
                for b in blues:
                    cells = []
                    for r in reds:
                        row = rows.get((net, nm, b, r))
                        cells.append(fmt(row["summary"], metric) if row else "—")
                    print(f"| {b} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
