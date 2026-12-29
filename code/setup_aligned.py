"""给官方 Cyberwheel 加一个“对齐真资产”的防守方奖励，用于奖励干预实验（幂等，可重复运行）。

用法：在 cyberwheel 仓库根目录运行  python ../code/setup_aligned.py

做两件事：
1. 在 cyberwheel/reward/blue_reward_functions.py 末尾追加 reward_real_asset。
2. 复制 art_agent_vs_rl_blue.yaml 为 art_agent_vs_rl_blue_aligned.yaml，只把 blue_reward_function 换掉。

reward_real_asset 和官方 reward_red_delay 的唯一区别是“给什么打分”：
  官方：攻击者每成功打中一次诱饵 +100。
  对齐：每一步，每台已被攻陷的真服务器（非诱饵）-100。
动作成本（移除诱饵 -1）和超出诱饵上限的惩罚（-5000）两者相同，单位也一致（每个事件 100）。
"""
import os
import re

FUNC = '''

def reward_real_asset(rewarder, **kwargs):
    """对齐真资产的防守方奖励（本项目添加，用于奖励干预实验）。"""
    blue_agent_result = kwargs.get("blue_agent_result", None)
    red = rewarder.red_agent
    net = red.network  # 环境重置时可能换网络对象，攻击者手里的总是当前这一个
    n_imp = 0
    for h, info in red.history.hosts.items():
        if info.impacted and h in net.hosts and not net.hosts[h].decoy and h in net.server_hosts.data_set:
            n_imp += 1
    b = -100.0 * n_imp
    if blue_agent_result.success:
        b += rewarder.blue_rewards[blue_agent_result.name][0]
    if blue_agent_result.id == "decoy_limit_exceeded":
        b += -5000
    return b, 0
'''

root = "cyberwheel"
rf = os.path.join(root, "reward", "blue_reward_functions.py")
src = open(rf, encoding="utf-8").read()
if "def reward_real_asset" not in src:
    with open(rf, "a", encoding="utf-8") as f:
        f.write(FUNC)
    print("appended reward_real_asset")
else:
    print("reward_real_asset already present")

envdir = os.path.join(root, "data", "configs", "environment")
base = open(os.path.join(envdir, "art_agent_vs_rl_blue.yaml"), encoding="utf-8").read()
new = re.sub(r"(?m)^blue_reward_function:.*$", "blue_reward_function: reward_real_asset", base)
assert new != base
open(os.path.join(envdir, "art_agent_vs_rl_blue_aligned.yaml"), "w", encoding="utf-8").write(new)
print("wrote art_agent_vs_rl_blue_aligned.yaml")
