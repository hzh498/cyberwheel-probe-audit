"""在修复了攻击者扫描缺陷的模拟器上训练（参数与 `python -m cyberwheel train ...` 完全相同）。

用法（在 cyberwheel 仓库根目录）：
  python ../code/train_fixed.py train art_agent_vs_rl_blue.yaml --experiment-name fixed_s1 --seed 1 ...

先打补丁（sim_fixes.patch_sweep_flag），再以 __main__ 身份运行官方入口。
并行环境在 Linux 上用 fork 创建子进程，补丁会被子进程继承；启动后会打印一行自检结果。
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cyberwheel.utils  # noqa: E402,F401  按官方入口的顺序先导入，避免包内循环导入
import sim_fixes  # noqa: E402

sim_fixes.patch_sweep_flag()

import importlib  # noqa: E402
import multiprocessing as mp  # noqa: E402

mod = importlib.import_module("cyberwheel.red_agents.art_agent")
print(
    f"[train_fixed] sweep-flag patch active: {mod.ARTAgent.run_action.__module__ == 'sim_fixes'}; "
    f"mp start method: {mp.get_start_method()}",
    flush=True,
)

sys.argv = ["cyberwheel"] + sys.argv[1:]
runpy.run_module("cyberwheel", run_name="__main__", alter_sys=True)
