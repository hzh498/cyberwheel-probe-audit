"""对手种群训练：每局开始时从攻击者种群里随机选一个策略（种子想法 S5）。

用法（在 cw_fixed/ 目录下运行，即修复后的模拟器）：
  python ../code/train_pop.py --pop official,late train art_agent_vs_rl_blue_aligned.yaml \
      --experiment-name pop_aligned_s1 --seed 1 --network-config 15-host-network.yaml ...

--pop 取 chan_redstrats.RED_STRATEGIES 里的名字，逗号分隔，等概率抽取。
攻击者实例在每局 reset 后装上观测记录器（late/name 等策略需要），再换成抽到的策略。
并行环境在 Linux 上用 fork 创建子进程，补丁会被继承；启动时打印自检信息。
"""
import os
import random
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())  # 优先加载当前目录（cw_fixed）下的 cyberwheel 包

pop_arg = "official,late"
if "--pop" in sys.argv:
    i = sys.argv.index("--pop")
    pop_arg = sys.argv[i + 1]
    del sys.argv[i : i + 2]
leak_mask = "--leak-mask" in sys.argv  # 泄露约束（动作掩码），见 sim_fixes.patch_leak_mask
if leak_mask:
    sys.argv.remove("--leak-mask")
no_remove = "--no-remove" in sys.argv  # 禁止删除诱饵（动作掩码），见 sim_fixes.patch_no_remove
if no_remove:
    sys.argv.remove("--no-remove")
cap_mask = "--cap-mask" in sys.argv  # 诱饵数到上限时屏蔽部署（动作掩码），见 sim_fixes.patch_cap_mask
if cap_mask:
    sys.argv.remove("--cap-mask")
valid_remove = "--valid-remove" in sys.argv  # 子网没有诱饵时屏蔽对它的删除，见 sim_fixes.patch_valid_remove
if valid_remove:
    sys.argv.remove("--valid-remove")
loc_obs = "--loc-obs" in sys.argv  # 观测里加入各子网诱饵数，见 sim_fixes.patch_loc_obs
if loc_obs:
    sys.argv.remove("--loc-obs")

import cyberwheel  # noqa: E402
import cyberwheel.utils  # noqa: E402,F401  按官方入口顺序先导入，避免循环导入
import importlib  # noqa: E402

import chan_redstrats as crs  # noqa: E402

mod = importlib.import_module("cyberwheel.red_agents.art_agent")
POP = [crs.RED_STRATEGIES[n] for n in pop_arg.split(",")]
_orig_reset = mod.ARTAgent.reset


def reset(self, *args, **kwargs):
    out = _orig_reset(self, *args, **kwargs)
    crs.install_observers(self)
    if not hasattr(self, "_default_strategy"):
        self._default_strategy = self.strategy
    choice = random.choice(POP)
    self.strategy = self._default_strategy if choice is None else choice
    if os.environ.get("POP_DEBUG"):
        print(f"[train_pop] pid={os.getpid()} strategy={getattr(self.strategy, '__name__', self.strategy)}", flush=True)
    return out


mod.ARTAgent.reset = reset
if leak_mask or no_remove or cap_mask or valid_remove or loc_obs:
    import sim_fixes  # noqa: E402

    if leak_mask:
        sim_fixes.patch_leak_mask()
    if no_remove:
        sim_fixes.patch_no_remove()
    if cap_mask:
        sim_fixes.patch_cap_mask()
    if valid_remove:
        sim_fixes.patch_valid_remove()
    if loc_obs:
        sim_fixes.patch_loc_obs()
src = open(mod.__file__, encoding="utf-8").read()
print(
    f"[train_pop] cyberwheel={cyberwheel.__file__} fixed_sim={'FIX(sweep-flag)' in src} "
    f"pop={pop_arg} leak_mask={leak_mask} no_remove={no_remove} cap_mask={cap_mask} valid_remove={valid_remove} loc_obs={loc_obs}",
    flush=True,
)

sys.argv = ["cyberwheel"] + sys.argv[1:]
runpy.run_module("cyberwheel", run_name="__main__", alter_sys=True)
