"""诊断用攻击者：每个策略只利用一条信息通道识别诱饵。

所有策略都只用攻击者合法能观察到的信息（主机名、IP 所属子网、自己是怎么得知某台主机的、
自己动作的成败），不读取模拟器里的 decoy 标记。唯一的例外是 OracleAvoid，它直接读取
network.decoys，用作“攻击者完全识破诱饵”的上界。

目标选择逻辑沿用官方 ServerDowntime（随机从未攻陷服务器池、未知主机池中选），
只是先把被判为诱饵的主机排除掉，保证各攻击者之间只差“排除规则”这一个变量。

需要配合 install_observers(agent) 使用：它包装 handle_network_change 和 act，
记录“哪些主机是在已扫描子网里后来冒出来的”和“上一步动作的目标与成败”。
"""
import random
import re

from cyberwheel.red_agents.strategies.red_strategy import RedStrategy


# ---------------------------------------------------------------- 观测记录
def install_observers(agent):
    """给 ARTAgent 实例装上记录器（幂等）。"""
    if getattr(agent, "_chan_installed", False):
        return
    orig_hnc = agent.handle_network_change
    orig_act = agent.act

    def handle_network_change_wrapped():
        before = set(agent.history.hosts.keys())
        orig_hnc()
        after = set(agent.history.hosts.keys())
        # handle_network_change 只会把“已扫描子网里新出现的主机”加入视野，
        # 这些就是攻击者眼中的“后到主机”。
        _st(agent)["late"].update(after - before)

    def act_wrapped(policy_action=None):
        res = orig_act(policy_action)
        st = _st(agent)
        tgt = res.target_host.name if res.target_host != "invalid" else None
        st["last"] = (tgt, bool(res.success), res.action.get_name())
        if tgt is not None and res.success and st["last"][2] == "discovery":
            # 发现动作返回的角色字符串（ARTDiscovery 的 metadata["type"]），攻击者合法可见
            st["role"][tgt] = res.target_host.host_type.name
        if tgt is not None and st["last"][2] not in ("pingsweep", "portscan"):
            if res.success:
                st["fail"][tgt] = 0
            else:
                st["fail"][tgt] = st["fail"].get(tgt, 0) + 1
        return res

    agent.handle_network_change = handle_network_change_wrapped
    agent.act = act_wrapped
    agent._chan_installed = True


def _st(agent):
    """每局独立的状态；history 对象在 reset 时会换新，据此判断新的一局。"""
    st = getattr(agent, "_chan_state", None)
    if st is None or st["hist_id"] != id(agent.history):
        st = {"hist_id": id(agent.history), "late": set(), "fail": {}, "last": None, "role": {}}
        agent._chan_state = st
    return st


# ---------------------------------------------------------------- 公共选择逻辑
def _select(agent, excluded, bfs=False):
    """官方 ServerDowntime（bfs=False）或 BFSServerDowntime（bfs=True）的选择逻辑，加一个排除集合。

    BFS 版本取池子里第一个仍然存在的主机。官方 BFSServerDowntime 直接取 data_list[0]，
    诱饵被防守方移除后这个名字已不在网络里，会抛 KeyError；这里只多做了“过滤不存在主机”一步。
    """
    cur = agent.current_host
    cur_type = agent.history.hosts[cur.name].type
    if cur.name not in excluded and (
        cur_type == "Unknown" or cur.name in agent.unimpacted_servers
    ):
        return cur
    for pool in (agent.unimpacted_servers, agent.unknowns):
        cands = [
            h for h in pool.data_list if h not in excluded and h in agent.network.hosts
        ]
        if cands:
            return agent.network.hosts[cands[0] if bfs else random.choice(cands)]
    return cur


class ServerDowntimeX(RedStrategy):
    """与官方 ServerDowntime 等价的对照组（不排除任何主机）。"""

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, set())


class BFSX(RedStrategy):
    """官方 BFSServerDowntime 的容错版（Trident 的默认攻击者）。"""

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, set(), bfs=True)


class LateAvoid(RedStrategy):
    """时机通道：忽略在已扫描子网里后来才出现的主机。"""

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, _st(agent_obj)["late"])


_DIGITS = re.compile(r"\d+")


def _signature(name):
    return _DIGITS.sub("#", name)


def _name_suspects(agent_obj, min_peers=3):
    by_subnet = {}
    for h in agent_obj.history.hosts:
        if h in agent_obj.network.hosts:
            by_subnet.setdefault(agent_obj.network.hosts[h].subnet.name, []).append(h)
    excluded = set()
    for _, names in by_subnet.items():
        if len(names) < min_peers:
            continue
        counts = {}
        for n in names:
            counts[_signature(n)] = counts.get(_signature(n), 0) + 1
        excluded.update(n for n in names if counts[_signature(n)] == 1)
    return excluded


class NameAvoid(RedStrategy):
    """外观通道：主机名的形态和同子网其他主机都不一样，就当作诱饵。

    例如同子网有 server0..server4（形态都是 server#），一台叫 3f2a-... 的主机形态独一无二。
    """

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, _name_suspects(agent_obj))


class LateNameAvoid(RedStrategy):
    """同时利用时机和外观两条通道。"""

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, _st(agent_obj)["late"] | _name_suspects(agent_obj))


class FailAvoid(RedStrategy):
    """行为通道（Trident 式）：对同一台主机连续失败 K 次就放弃它。"""

    threshold = 3

    @classmethod
    def select_target(cls, agent_obj):
        st = _st(agent_obj)
        excluded = {h for h, c in st["fail"].items() if c >= cls.threshold}
        return _select(agent_obj, excluded)


class FingerprintAvoid(RedStrategy):
    """接触后的外观通道（蜜罐指纹）：发现动作返回的角色字符串等于诱饵产品的默认值，就放弃这台主机。

    Cyberwheel 的 DeployDecoyHost 把所有诱饵的角色写死成通用的 "Server"，真服务器是 proxy_server、
    mail_server 这类具体角色，真工作站是 workstation。对应现实中按默认配置/横幅识别蜜罐。
    这条通道只有在攻击者接触诱饵（端口扫描、横向移动、发现）之后才可用。
    """

    fingerprint = "Server"

    @classmethod
    def select_target(cls, agent_obj):
        st = _st(agent_obj)
        excluded = {h for h, r in st["role"].items() if r == cls.fingerprint}
        return _select(agent_obj, excluded)


class OracleAvoid(RedStrategy):
    """上界：攻击者完全知道哪些是诱饵（直接读模拟器标记，仅用于归一化）。"""

    @classmethod
    def select_target(cls, agent_obj):
        return _select(agent_obj, set(agent_obj.network.decoys.keys()))


RED_STRATEGIES = {
    "official": None,  # 保持配置文件里的策略（ServerDowntime）
    "bfs": BFSX,  # 官方 BFS 版本的容错实现（Trident 的默认攻击者）
    "sdx": ServerDowntimeX,
    "late": LateAvoid,
    "name": NameAvoid,
    "late_name": LateNameAvoid,
    "fail3": FailAvoid,
    "fprint": FingerprintAvoid,
    "oracle": OracleAvoid,
}
