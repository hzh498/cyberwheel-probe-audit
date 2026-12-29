"""生成修复了攻击者扫描缺陷的 Cyberwheel 副本（../cw_fixed），只改 art_agent.py 里的一行。

用法：在 <workspace_root> 下运行  python code/make_fixed_copy.py
之后在 cw_fixed/ 目录里运行 `python -m cyberwheel ...`，Python 会优先加载当前目录下的 cyberwheel 包。
改动内容与 sim_fixes.py 相同：重扫子网时只把被扫子网里的主机标为已扫描。
"""
import os
import shutil

SRC, DST = "cyberwheel", "cw_fixed"
if not os.path.exists(DST):
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns(".git", "__pycache__", "models"))
p = os.path.join(DST, "cyberwheel", "red_agents", "art_agent.py")
src = open(p, encoding="utf-8").read()
old = (
    "                    else:\n"
    "                        self.history.hosts[h.name].sweeped = True\n"
)
new = (
    "                    elif h.subnet.name == target_host.subnet.name:  # FIX(sweep-flag): 只标记被扫子网里的主机\n"
    "                        self.history.hosts[h.name].sweeped = True\n"
)
if "FIX(sweep-flag)" not in src:
    assert src.count(old) == 1, "没找到要修复的那一行，官方代码可能已变化"
    open(p, "w", encoding="utf-8").write(src.replace(old, new))
    print("patched", p)
else:
    print("already patched", p)
os.makedirs(os.path.join(DST, "cyberwheel", "data", "models"), exist_ok=True)
