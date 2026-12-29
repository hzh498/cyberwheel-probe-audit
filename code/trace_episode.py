"""逐步打印一局里攻击者的动作，用来对比不同防守方下攻击者行为的差别（调试/机制分析用）。

用法（在 cyberwheel 仓库根目录）：
  python ../code/trace_episode.py --blue static:user_subnet1:5 --blue predeploy:user_subnet1:5 --seed 10003 --steps 60
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from eval_defense import BluePolicy, build_evaluator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="art_agent_vs_rl_blue.yaml")
    ap.add_argument("--network", default="15-host-network.yaml")
    ap.add_argument("--blue", action="append", required=True)
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=60)
    a = ap.parse_args()
    _, ev = build_evaluator(a.config, a.network)
    env = ev.env
    from cyberwheel.utils.set_seed import set_seed

    for spec in a.blue:
        blue = BluePolicy(spec, ev, env)
        set_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        blue.reset()
        obs, _ = env.reset()
        red, net = env.red_agent, env.network
        if blue.kind == "static":
            for i in range(blue.k):
                env.blue_agent.act(blue.table["deploy"][blue.subnets[i % len(blue.subnets)]])
        print(f"\n===== {spec}  seed={a.seed}  entry={red.current_host.name} =====")
        for step in range(a.steps):
            act = blue.act(obs["blue"], env.action_mask["blue"], step, rng)
            obs, _, _, _, info = env.step({"blue": act})
            dst = info["red_action_dst"]
            tag = "DECOY" if dst in net.decoys else ("srv" if dst in net.server_hosts.data_set else "")
            hist = red.history.hosts.get(dst)
            typ = hist.type if hist is not None else "-"
            print(
                f"{step:3d} blue={info['blue_action']:<13} red={info['red_action']:<22} "
                f"{info['red_action_src']:>10} -> {dst[:12]:<12} {tag:<5} ok={int(info['red_action_success'])} "
                f"type={typ:<8} |unk|={len(red.unknowns)} |srv|={len(red.unimpacted_servers)}"
            )


if __name__ == "__main__":
    main()
