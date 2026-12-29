"""外观通道的另一项：诱饵的服务画像和同子网真主机是否可分。

用法（在 cyberwheel 仓库根目录）：python ../code/check_services.py [网络配置]
在每个子网部署一个诱饵，打印诱饵与同子网真主机的服务（端口/名字）和漏洞数。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_defense import blue_action_table, build_evaluator  # noqa: E402


def profile(h):
    # 服务挂在主机类型上（host.services 在默认配置里是空列表）
    svc_src = list(h.services or []) + list(getattr(h.host_type, "services", None) or [])
    svcs = sorted({f"{getattr(s, 'port', '?')}/{getattr(s, 'name', '?')}" for s in svc_src})
    cves = getattr(h.host_type, "cve_list", None) or []
    return svcs, len(cves), f"{h.host_type.name} os={h.os}"


def main():
    net_cfg = sys.argv[1] if len(sys.argv) > 1 else "15-host-network.yaml"
    _, ev = build_evaluator("art_agent_vs_rl_blue.yaml", net_cfg)
    env = ev.env
    env.reset()
    table = blue_action_table(env)
    net = env.network
    for s, idx in table["deploy"].items():
        env.blue_agent.act(idx)
    for s in table["deploy"]:
        hosts = [h for h in net.hosts.values() if h.subnet.name == s]
        print(f"\n=== {s}")
        for h in hosts:
            svcs, ncve, t = profile(h)
            tag = "诱饵" if h.decoy else "真"
            print(f"  [{tag}] {h.name:<40} type={t:<12} cves={ncve:<3} services={svcs}")


if __name__ == "__main__":
    main()
