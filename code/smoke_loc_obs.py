"""冒烟测试：位置观测补丁是否把各子网诱饵数写进观测向量。
在 cyberwheel 仓库根目录运行：PYTHONPATH=$(pwd) python ../code/smoke_loc_obs.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_defense as ed  # noqa: E402

args, ev = ed.build_evaluator("art_agent_vs_rl_blue.yaml", "15-host-network.yaml")
import sim_fixes  # noqa: E402

sim_fixes.patch_loc_obs()
sim_fixes.patch_cap_mask()
env = ev.env
tab = ed.blue_action_table(env)
obs, _ = env.reset()
ag = env.blue_agent
st = ag.observation.len_alerts
subs = list(ag.action_space.subnets)
print("subnets", subs, "obs len", len(obs["blue"]), "slots", st, "..", st + len(subs))
print("reset:", list(obs["blue"][st:st + len(subs)]), "tail:", obs["blue"][-1])
plan = [tab["deploy"][subs[0]], tab["deploy"][subs[0]], tab["deploy"][subs[2]], tab["remove"][subs[0]], tab["nothing"]]
for a in plan:
    obs, r, term, trunc, info = env.step({"blue": a})
    print("after", a, "->", list(obs["blue"][st:st + len(subs)]), "total", obs["blue"][-1],
          "decoys", sorted(h.subnet.name for h in env.network.decoys.values()))
