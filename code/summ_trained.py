"""训练干预模型的汇总：每个模型在两种模拟器上，真实命名，official/bfs/late 的停机比例，
对 late 攻击者保留的保护（不防御 64.7% 减去对 late 的停机比例），后到比例，每局部署数，预警率。
文件名以 _fix.jsonl / _orig.jsonl 结尾的按模拟器区分；其他文件读记录里的 fix_sweep 字段。
用法：python code/summ_trained.py results/trained_xxx_fix.jsonl results/trained_xxx_orig.jsonl ...
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import short_blue  # noqa: E402

NO_DEFENSE = 0.647  # 15 主机网络不防御时 official / late 的停机比例
rows = {}
for p in sys.argv[1:]:
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        if r["decoy_names"] != "realistic":
            continue
        if p.endswith("_fix.jsonl"):
            sim = "fix"
        elif p.endswith("_orig.jsonl"):
            sim = "orig"
        else:
            sim = "fix" if r.get("fix_sweep") else "orig"
        tag = (" +mask" if r.get("leak_mask") else "") + (" +norem" if r.get("no_remove") else "") + (
            " +cap" if r.get("cap_mask") else ""
        ) + (" +valid" if r.get("valid_remove") else "") + (" [greedy]" if r.get("greedy") else "")
        rows[(short_blue(r["blue"]) + tag, sim, r["red"])] = r["summary"]

models = sorted({k[0] for k in rows})
print("模型 | 模拟器 | official | bfs | late | 对late保留 | 后到比例 | 报警子网部署比例 | 每局部署 | 首次部署步 | P(部署)/P(删除) | 预警率 official/bfs/late")
for m in models:
    for sim in ("orig", "fix"):
        def g(rd, k):
            return (rows.get((m, sim, rd), {}) or {}).get(k) or {}
        if not g("official", "real_downtime"):
            continue
        dt = " | ".join(
            f"{100 * g(rd, 'real_downtime').get('mean', float('nan')):.1f}%" for rd in ("official", "bfs", "late")
        )
        late_dt = g("late", "real_downtime").get("mean", float("nan"))
        keep = 100 * (NO_DEFENSE - late_dt)
        ew = "/".join(
            f"{100 * g(rd, 'early_warning').get('mean', float('nan')):.0f}%" for rd in ("official", "bfs", "late")
        )
        alerted = g("official", "alerted_deploy_frac").get("mean", float("nan"))
        nan = float("nan")
        probs = f"{100 * g('official', 'p_deploy').get('mean', nan):.0f}%/{100 * g('official', 'p_remove').get('mean', nan):.0f}%"
        print(
            f"{m} | {sim} | {dt} | {keep:+.1f} | {100 * g('official', 'late_deploy_frac').get('mean', nan):.0f}% | "
            f"{100 * alerted:.0f}% | {g('official', 'decoys_deployed').get('mean', nan):.1f} | "
            f"{g('official', 'first_deploy').get('mean', nan):.1f} | {probs} | {ew}"
        )
