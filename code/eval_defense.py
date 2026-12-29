"""评测诱饵防守方：官方分数之外，补充真资产保护指标和泄露诊断指标。

用法（在 cyberwheel 仓库根目录、激活 .venv 后运行）：
  python eval_defense.py --blue ppo:cyberwheel/data/models/official_s1/blue_agent.pt \
      --blue none --blue random --red official --red late --red name --red fail3 --red oracle \
      --network 15-host-network.yaml --episodes 200 --out results/xxx.jsonl

每个 (防守方, 攻击方) 组合用同一组局种子（第 i 局种子 = base_seed + i），便于配对比较。

每局记录的指标：
  blue_return          官方防守方奖励之和（Cyberwheel 默认 reward_red_delay）
  red_return           官方攻击方奖励之和
  real_impacted        局末被攻陷的真服务器数
  real_total           真服务器总数
  first_real_impact    首次攻陷真服务器的步数（没有攻陷记为局长）
  real_downtime        真服务器“被攻陷状态”的时间占比：sum_t 被攻陷数_t / (步数 * 真服务器数)
  red_on_decoy         攻击方动作目标是诱饵的比例
  decoy_success        攻击方在诱饵上成功的动作数（官方 decoy_attacked）
  decoys_deployed      成功部署的诱饵数
  late_deploy_frac     部署时该子网已被攻击方扫过的比例（这些诱饵在攻击方看来是“后到主机”）
  first_deploy         首次部署诱饵的步数（没有部署记为局长）
  decoys_removed       成功移除的诱饵数
  first_decoy_touch    攻击方第一次把动作打在诱饵上的步数（没有记为局长）
  early_warning        攻击方在攻陷第一台真服务器之前碰过诱饵（1/0），即诱饵起到预警作用
  decoys_touched       被攻击方打过至少一次的不同诱饵数（诱饵“吸收”了几次攻击者的注意）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ---------------------------------------------------------------- 环境构造
def build_evaluator(config, network_cfg):
    saved = sys.argv
    sys.argv = [saved[0]]
    from cyberwheel.utils import parse

    args = parse(config, "evaluate")
    sys.argv = saved
    args.evaluation = True
    args.network_config = network_cfg
    # 观测向量长度由官方开关 network_size_compatibility 决定（small=100 台，medium=1000 台），
    # 200 主机网络在 small 下会越界。只在网络超过 100 台时改成 medium，
    # 不影响 15/100 主机网络和已训练模型的输入维度（脚本化防守方不读观测）。
    import yaml

    net_path = os.path.join("cyberwheel", "data", "configs", "network", network_cfg)
    if os.path.exists(net_path):
        n_hosts = len(yaml.safe_load(open(net_path, encoding="utf-8"))["hosts"])
        if n_hosts > 100 and getattr(args, "network_size_compatibility", "small") == "small":
            args.network_size_compatibility = "medium"
    args.download_model = False
    from cyberwheel.runners.rl_evaluator import RLEvaluator

    ev = RLEvaluator(args)
    ev.configure_evaluation()
    return args, ev


def blue_action_table(env):
    """返回 {'nothing': idx, 'deploy': {subnet: idx}, 'remove': {subnet: idx}}。"""
    asp = env.blue_agent.action_space
    table = {"nothing": None, "deploy": {}, "remove": {}}
    for ac in asp._action_checkers:
        if ac.type == "standalone":
            table["nothing"] = ac.lower_bound
        elif ac.type == "subnet":
            key = "deploy" if "deploy" in ac.name.lower() else "remove"
            for i, s in enumerate(asp.subnets):
                table[key][s] = ac.lower_bound + i
    return table


# ---------------------------------------------------------------- 防守方
class BluePolicy:
    def __init__(self, spec, ev, env):
        self.spec = spec
        self.kind = spec.split(":")[0]
        self.table = blue_action_table(env)
        self.policy = None
        if self.kind == "ppo":
            from cyberwheel.utils import RLPolicy

            path = spec.split(":", 1)[1]
            info = ev.agents["blue"]
            self.policy = RLPolicy(info["max_action_space_size"], info["obs"].shape)
            self.policy.load_state_dict(torch.load(path, map_location="cpu"))
            self.policy.eval()
        elif self.kind in ("predeploy", "reactive", "static"):
            # static:<subnet>:<k>     入侵开始前就布好：在攻击者第一次行动之前连续部署 k 个诱饵
            #                         （<subnet> 同样可写成 a+b），之后不动。对应传统的静态蜜罐。
            # predeploy:<subnet>:<k>  开局前 k 步往指定子网部署诱饵；<subnet> 可以写成
            #                         a+b+c，表示在这几个子网之间轮流部署，总数 k
            # reactive:<subnet>:<k>   攻击者扫描完该子网之后的 k 步里部署（干预实验用的对照组，
            #                         触发条件读的是模拟器真值，不是可部署的策略）
            _, self.subnet, k = spec.split(":")
            self.subnets = self.subnet.split("+")
            self.k = int(k)
            self.env = env
        elif self.kind == "ahead":
            # ahead:<k>:<cap>[:<p>]  提前部署（只用防守方可观测信息）：
            #   每步从报警（攻击动作的源主机和目标主机）记下攻击者“碰过”的子网 E；
            #   只往 E 的相邻子网中不属于 E 的子网部署，优先离含服务器子网最近的；
            #   每个子网最多 cap 个，总数 k。永不往 E 里部署，所以从设计上不产生后到主机。
            #   p 为每条报警被检测到的概率（默认 1，即官方的完美检测器）。
            #   之后可加 key=value 选项（2026-12-10 审稿补充实验）：
            #     fp=<q>  每步以概率 q 产生一条假报警，指向随机一台真实主机（误报注入）；
            #     up=1    只往不含真实服务器的子网部署（上游版 Ahead）。
            parts = spec.split(":")
            self.k, self.cap = int(parts[1]), int(parts[2])
            self.p_detect = float(parts[3]) if len(parts) > 3 and "=" not in parts[3] else 1.0
            opts = dict(x.split("=") for x in parts[3:] if "=" in x)
            self.p_fp = float(opts.get("fp", 0))
            self.upstream_only = opts.get("up", "0") == "1"
            # al=1（2026-12-12 Journal of Imaging 审稿补充）：读官方检测器输出的原始告警
            # （Alert.src_host 与 Alert.dst_hosts），漏报时整条告警一起丢失；默认 0 保持原实现。
            self.use_alerts = opts.get("al", "0") == "1"
            self.env = env
            self._build_graph()
        elif self.kind == "churn":
            # churn:<subnet>:<k>:<period>  开局前 k 步部署 k 个诱饵；之后每 period 步轮换一次：
            # 先移除子网里最老的诱饵，下一步补一个新的。period 越小，补进来的“新靶子”越多，
            # 但新靶子都出现在攻击者扫描之后（时机通道）。用来单独改变“补充频率”这一个量。
            _, self.subnet, k, period = spec.split(":")
            self.k, self.period = int(k), int(period)
            assert self.period >= 2
        self.done = 0

    def reset(self):
        self.done = 0
        self.trigger = None
        self.exposed = set()
        self.placed = {}

    # ---- ahead 策略用到的拓扑与观测
    def _build_graph(self):
        net = self.env.network
        self.adj = {s: set() for s in self.table["deploy"]}
        for h in net.hosts.values():
            for o in getattr(h, "interfaces", []) or []:
                a, b = h.subnet.name, o.subnet.name
                if a != b and a in self.adj and b in self.adj:
                    self.adj[a].add(b)
                    self.adj[b].add(a)
        srv = {
            h.subnet.name
            for h in net.hosts.values()
            if "server" in h.host_type.name.lower() and not h.decoy
        }
        # 每个子网到最近含服务器子网的跳数
        self.dist = {}
        for s in self.adj:
            seen, frontier, d = {s}, [s], 0
            while frontier and not (set(frontier) & srv):
                d += 1
                nxt = [n for f in frontier for n in self.adj[f] if n not in seen]
                seen.update(nxt)
                frontier = nxt
            self.dist[s] = d if frontier else 99

    def observe(self, info, rng):
        """读本步报警（完美检测器下等于攻击动作的源和目标），以概率 p 漏报。"""
        if self.kind != "ahead":
            return
        net = self.env.network
        if self.use_alerts:
            for al in _ALERTS["last"]:
                if rng.random() < self.p_detect:
                    self.exposed.update(alert_subnets([al], net))
        else:
            for key in ("red_action_src", "red_action_dst"):
                h = info.get(key)
                if h in net.hosts and rng.random() < self.p_detect:
                    self.exposed.add(net.hosts[h].subnet.name)
        if self.p_fp > 0 and rng.random() < self.p_fp:
            real = sorted(n for n, x in net.hosts.items() if not x.decoy)
            self.exposed.add(net.hosts[real[int(rng.integers(len(real)))]].subnet.name)

    def _subnet_swept(self):
        net, red = self.env.network, self.env.red_agent
        return any(
            info.sweeped and h in net.hosts and net.hosts[h].subnet.name == self.subnet
            for h, info in red.history.hosts.items()
        )

    def act(self, obs, mask, step, rng):
        if self.kind == "ppo":
            with torch.no_grad():
                if _OPTS["greedy"]:
                    logits = self.policy.actor(torch.Tensor(obs))
                    logits = logits.masked_fill(~torch.tensor(mask, dtype=torch.bool), float("-inf"))
                    return int(torch.argmax(logits))
                a, _, _, _ = self.policy.get_action_and_value(
                    torch.Tensor(obs), action_mask=torch.tensor(mask, dtype=torch.bool)
                )
            return int(a)
        if self.kind == "none":
            return self.table["nothing"]
        if self.kind == "random":
            valid = np.flatnonzero(np.asarray(mask, dtype=bool))
            return int(rng.choice(valid))
        if self.kind == "static":
            return self.table["nothing"]
        if self.kind == "ahead":
            if sum(self.placed.values()) >= self.k or not self.exposed:
                return self.table["nothing"]
            cands = {
                n
                for e in self.exposed
                for n in self.adj.get(e, ())
                if n not in self.exposed and self.placed.get(n, 0) < self.cap
                and not (self.upstream_only and self.dist.get(n, 99) == 0)
            }
            if not cands:
                return self.table["nothing"]
            best = min(cands, key=lambda s: (self.dist[s], self.placed.get(s, 0), s))
            self.placed[best] = self.placed.get(best, 0) + 1
            return self.table["deploy"][best]
        if self.kind == "predeploy":
            if step < self.k:
                return self.table["deploy"][self.subnets[step % len(self.subnets)]]
            return self.table["nothing"]
        if self.kind == "reactive":
            if self.done < self.k and self._subnet_swept():
                self.done += 1
                return self.table["deploy"][self.subnet]
            return self.table["nothing"]
        if self.kind == "churn":
            if step < self.k:
                return self.table["deploy"][self.subnet]
            phase = (step - self.k) % self.period
            if phase == self.period - 2:
                return self.table["remove"][self.subnet]
            if phase == self.period - 1:
                return self.table["deploy"][self.subnet]
            return self.table["nothing"]
        raise ValueError(self.spec)


# ---------------------------------------------------------------- 诱饵命名干预
def patch_decoy_names(mode):
    """mode='uuid' 保持官方随机 UUID；mode='realistic' 让诱饵沿用所在子网的命名规则
    （例如子网里有 server0..server4，诱饵就叫 server5、server6……），用来关闭命名通道。"""
    if mode == "uuid":
        return
    import importlib
    import re

    mod = importlib.import_module("cyberwheel.blue_actions.actions.DeployDecoyHost")

    orig_execute = mod.DeployDecoyHost.execute
    digits = re.compile(r"^(.*?)(\d+)$")
    # 编号全局递增、永不复用：攻击方的 tracked_hosts 跨局不清空，名字一旦复用，
    # 攻击方会把新诱饵当成“早就见过的主机”而看不到它，引入额外差异。
    counter = {"n": 1000}

    def execute(self, subnet, **kwargs):
        names = list(self.network.hosts.keys())
        peers = [h for h in names if self.network.hosts[h].subnet.name == subnet.name]
        prefix_counts, max_idx = {}, {}
        for h in peers:
            mt = digits.match(h)
            if mt:
                p, i = mt.group(1), int(mt.group(2))
                prefix_counts[p] = prefix_counts.get(p, 0) + 1
                max_idx[p] = max(max_idx.get(p, -1), i)
        if prefix_counts:
            p = max(prefix_counts, key=prefix_counts.get)
            counter["n"] += 1
            new_name = f"{p}{counter['n']}"
        else:
            new_name = None
        saved = mod.generate_id
        if new_name:
            mod.generate_id = lambda seed=None: new_name
        try:
            return orig_execute(self, subnet, **kwargs)
        finally:
            mod.generate_id = saved

    mod.DeployDecoyHost.execute = execute


def patch_decoy_order(mode):
    """顺序通道的干预：官方把新诱饵接在子网主机列表末尾，Ping 扫描按列表顺序返回，
    按发现顺序挑目标的攻击者（bfs）于是总是先看到同子网的真主机。
    mode=append 保持官方行为；random 把诱饵插到列表中的伪随机位置（相当于诱饵 IP 与真主机混排）；
    front 插到最前面（极端对照）。位置由（本局种子，子网，这是该子网第几个诱饵）的 CRC32 决定，
    不依赖诱饵名字（真实命名的编号跨局递增），也不消耗全局随机数，保证不同攻击者、不同防守方之间逐局配对。"""
    if mode == "append":
        return
    import importlib
    import zlib

    mod = importlib.import_module("cyberwheel.blue_actions.actions.DeployDecoyHost")
    orig_execute = mod.DeployDecoyHost.execute

    def execute(self, subnet, **kwargs):
        ret = orig_execute(self, subnet, **kwargs)
        hosts = subnet.connected_hosts
        idx = next((i for i, h in enumerate(hosts) if h.name == ret.id), None)
        if ret.success and idx is not None:
            h = hosts.pop(idx)
            k = sum(1 for x in hosts if x.decoy)  # 该子网里已有的诱饵数
            key = f"{_EPISODE['seed']}:{subnet.name}:{k}".encode()
            pos = 0 if mode == "front" else zlib.crc32(key) % (len(hosts) + 1)
            hosts.insert(pos, h)
        return ret

    mod.DeployDecoyHost.execute = execute


def patch_decoy_profile(mode):
    """接触后外观通道（角色指纹）的干预：官方诱饵的角色字符串写死为通用的 "Server"。
    mode=default 保持官方行为；clone 让诱饵从网络里真服务器的角色中取一个（按诱饵名 CRC32 选，
    不消耗全局随机数），仍含 "server"，所以攻击者照样把它当服务器。"""
    if mode == "default":
        return
    import importlib
    import zlib

    mod = importlib.import_module("cyberwheel.blue_actions.actions.DeployDecoyHost")
    orig_execute = mod.DeployDecoyHost.execute

    def execute(self, subnet, **kwargs):
        ret = orig_execute(self, subnet, **kwargs)
        net = self.network
        if ret.success and ret.id in net.hosts:
            roles = sorted({
                h.host_type.name for h in net.hosts.values()
                if not h.decoy and "server" in h.host_type.name.lower()
            })
            if roles:
                net.hosts[ret.id].host_type.name = roles[zlib.crc32(ret.id.encode()) % len(roles)]
        return ret

    mod.DeployDecoyHost.execute = execute


# ---------------------------------------------------------------- 原始告警捕获（只读）
_ALERTS = {"last": []}


def patch_alert_capture():
    """记录官方检测器（DetectorHandler.obs）本步输出的告警，供核对“防守方可见信息”。
    只把输出转成列表再原样返回，不改变观测。"""
    from cyberwheel.detectors.handler import DetectorHandler

    orig = DetectorHandler.obs

    def obs(self, perfect_alerts):
        out = list(orig(self, perfect_alerts))
        _ALERTS["last"] = out
        return out

    DetectorHandler.obs = obs


def alert_subnets(alerts, net):
    subs = set()
    for al in alerts:
        for h in [getattr(al, "src_host", None)] + list(getattr(al, "dst_hosts", None) or []):
            name = getattr(h, "name", h)
            if isinstance(name, str) and name in net.hosts:
                subs.add(net.hosts[name].subnet.name)
    return subs


# ---------------------------------------------------------------- 一局
_EPISODE = {"seed": 0}  # 当前局的种子，供 patch_decoy_order 计算确定性的插入位置
_OPTS = {"no_remove": False, "greedy": False}
# no_remove：评测时禁止“删除诱饵”动作（频繁删除干预，只影响读掩码的 ppo/random）
# greedy：ppo 取概率最大的动作，而不是按策略分布采样


def run_episode(env, blue, seed, num_steps):
    from cyberwheel.utils.set_seed import set_seed

    set_seed(seed)
    _EPISODE["seed"] = seed
    rng = np.random.default_rng(seed)
    blue.reset()
    obs, _ = env.reset()
    net = env.network
    red = env.red_agent
    assert len(net.decoys) == 0
    real_servers = set(net.server_hosts.data_set) - set(net.decoys)

    m = dict(
        blue_return=0.0, red_return=0.0, real_impacted=0, real_total=len(real_servers),
        first_real_impact=num_steps, real_downtime=0.0, red_on_decoy=0, decoy_success=0,
        decoys_deployed=0, late_deploys=0, first_deploy=num_steps, red_actions=0,
        decoys_removed=0, first_decoy_touch=num_steps,
        alerted_deploys=0, here_deploys=0, alert_late_mismatch=0,
        raw_alerts=0, iface_mismatch_steps=0, raw_alert_mismatch=0, full6_step=num_steps,
    )
    raw_exposed = set()  # 由官方检测器原始告警得到的“攻击者碰过的子网”
    touched = set()
    # 防守方可见的量：攻击动作的源/目标主机所在子网（检测概率为 1 时即报警涉及的子网）
    alerted = set()
    deploy_names = {v: k for k, v in blue.table["deploy"].items()}
    for s in blue.table["deploy"]:
        m[f"dep@{s}"] = 0  # 每个子网成功部署的诱饵数
        m[f"entry@{s}"] = float(red.current_host.subnet.name == s)  # 攻击者入口所在子网
    if blue.kind == "static":
        # 攻击者行动之前直接让防守方执行 k 次部署（不推进环境、不计奖励）
        for i in range(blue.k):
            s = blue.subnets[i % len(blue.subnets)]
            res = env.blue_agent.act(blue.table["deploy"][s])
            if res.success and res.id != "decoy_limit_exceeded":
                m["decoys_deployed"] += 1
                m[f"dep@{s}"] += 1
                m["first_deploy"] = 0
        if len(net.decoys) >= 6:
            m["full6_step"] = 0
    remove_ids = set(blue.table["remove"].values())
    p_sum = {"remove": 0.0, "deploy": 0.0, "steps": 0}
    for step in range(num_steps):
        mask = env.action_mask["blue"]
        if blue.kind == "ppo":
            # 只读诊断：策略在原掩码下分给各类动作的概率（不消耗随机数）
            with torch.no_grad():
                lg = blue.policy.actor(torch.Tensor(obs["blue"]))
                lg = lg.masked_fill(~torch.tensor(np.asarray(mask, dtype=bool)), float("-inf"))
                pr = torch.softmax(lg, dim=-1).numpy()
            p_sum["remove"] += float(pr[list(remove_ids)].sum())
            p_sum["deploy"] += float(pr[list(deploy_names)].sum())
            p_sum["steps"] += 1
        if _OPTS["no_remove"]:
            mask = np.array(mask, dtype=bool)
            mask[list(remove_ids)] = False
        a = blue.act(obs["blue"], mask, step, rng)
        # 部署前攻击方已扫描过的子网（用于判断这个诱饵会不会成为“后到主机”）
        swept = {
            net.hosts[h].subnet.name
            for h, info in red.history.hosts.items()
            if info.sweeped and h in net.hosts
        }
        alerted_before = set(alerted)
        here = red.current_host.subnet.name if red.current_host is not None else None
        raw_before = set(raw_exposed)
        _ALERTS["last"] = []
        obs, _, _, _, info = env.step({"blue": a})
        a_sub = alert_subnets(_ALERTS["last"], net)
        i_sub = {net.hosts[info[k]].subnet.name for k in ("red_action_src", "red_action_dst")
                 if info.get(k) in net.hosts}
        m["raw_alerts"] += len(_ALERTS["last"])
        m["iface_mismatch_steps"] += int(a_sub != i_sub)  # 原始告警与 Ahead/掩码所读接口不一致的步数
        raw_exposed |= a_sub
        if here is not None:
            alerted.add(here)  # 本步攻击动作的源主机所在子网
        if red.current_host is not None:
            alerted.add(red.current_host.subnet.name)
        dst = info.get("red_action_dst")
        if dst in net.hosts:
            alerted.add(net.hosts[dst].subnet.name)
        blue.observe(info, rng)
        m["blue_return"] += float(info["blue_reward"])
        m["red_return"] += float(info["red_reward"])
        if a in deploy_names and info["blue_action_success"] and info["blue_action_id"] != "decoy_limit_exceeded":
            m["decoys_deployed"] += 1
            m[f"dep@{deploy_names[a]}"] += 1
            m["first_deploy"] = min(m["first_deploy"], step)
            if deploy_names[a] in swept:
                m["late_deploys"] += 1
            if deploy_names[a] in alerted_before:
                m["alerted_deploys"] += 1
            # 报警判断（防守方可见）与扫描真值（模拟器内部）不一致的部署次数
            m["alert_late_mismatch"] += int((deploy_names[a] in alerted_before) != (deploy_names[a] in swept))
            if deploy_names[a] == here:
                m["here_deploys"] += 1
            m["raw_alert_mismatch"] += int((deploy_names[a] in raw_before) != (deploy_names[a] in swept))
        if a in remove_ids and info["blue_action_success"]:
            m["decoys_removed"] += 1
        m["red_actions"] += 1
        if info["red_action_dst"] in net.decoys:
            m["red_on_decoy"] += 1
            touched.add(info["red_action_dst"])
            m["first_decoy_touch"] = min(m["first_decoy_touch"], step)
        if info["decoy_attacked"]:
            m["decoy_success"] += 1
        n_imp = sum(
            1 for s in real_servers if s in red.history.hosts and red.history.hosts[s].impacted
        )
        if n_imp > 0 and m["first_real_impact"] == num_steps:
            m["first_real_impact"] = step
        m["real_downtime"] += n_imp
        if len(net.decoys) >= 6 and m["full6_step"] == num_steps:
            m["full6_step"] = step
    m["held_end"] = len(net.decoys)
    m["real_impacted"] = n_imp
    m["decoys_touched"] = len(touched)
    m["early_warning"] = float(m["first_decoy_touch"] < m["first_real_impact"])
    m["real_downtime"] /= max(1, num_steps * len(real_servers))
    m["red_on_decoy"] /= max(1, m["red_actions"])
    m["late_deploy_frac"] = m["late_deploys"] / m["decoys_deployed"] if m["decoys_deployed"] else float("nan")
    m["alerted_deploy_frac"] = m["alerted_deploys"] / m["decoys_deployed"] if m["decoys_deployed"] else float("nan")
    m["here_deploy_frac"] = m["here_deploys"] / m["decoys_deployed"] if m["decoys_deployed"] else float("nan")
    if p_sum["steps"]:
        m["p_remove"] = p_sum["remove"] / p_sum["steps"]
        m["p_deploy"] = p_sum["deploy"] / p_sum["steps"]
    return m


def summarize(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        if len(v) == 0:
            out[k] = None
            continue
        out[k] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
            "n": int(len(v)),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="art_agent_vs_rl_blue.yaml")
    p.add_argument("--network", default="15-host-network.yaml")
    p.add_argument("--blue", action="append", required=True)
    p.add_argument("--red", action="append", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--base-seed", type=int, default=10_000)
    p.add_argument("--out", required=True)
    p.add_argument("--per-episode", action="store_true", help="同时保存逐局结果")
    p.add_argument("--decoy-names", choices=["uuid", "realistic"], default="uuid")
    p.add_argument("--fix-sweep", action="store_true",
                   help="修复官方攻击者重扫子网时误标跨子网主机为已扫描的缺陷（见 sim_fixes.py）")
    p.add_argument("--leak-mask", action="store_true",
                   help="泄露约束：用动作掩码禁止往攻击者接触过的子网部署（只影响读掩码的 ppo/random，见 sim_fixes.py）")
    p.add_argument("--decoy-order", choices=["append", "random", "front"], default="append",
                   help="诱饵在子网主机列表中的位置（顺序通道干预，见 patch_decoy_order）")
    p.add_argument("--decoy-profile", choices=["default", "clone"], default="default",
                   help="诱饵角色字符串：官方通用 Server，或克隆真服务器的角色（见 patch_decoy_profile）")
    p.add_argument("--no-remove", action="store_true",
                   help="评测时用掩码禁止删除诱饵（频繁删除干预；ppo 的其余动作按原概率重新归一化）")
    p.add_argument("--greedy", action="store_true",
                   help="ppo 取概率最大的动作（确定性评测），默认按策略分布采样")
    p.add_argument("--cap-mask", action="store_true",
                   help="诱饵数到上限时用掩码屏蔽部署（只影响读掩码的 ppo/random，见 sim_fixes.patch_cap_mask）")
    p.add_argument("--valid-remove", action="store_true",
                   help="子网没有诱饵时用掩码屏蔽对它的删除（见 sim_fixes.patch_valid_remove）")
    p.add_argument("--loc-obs", action="store_true",
                   help="观测里加入各子网诱饵数（只影响 ppo，见 sim_fixes.patch_loc_obs）")
    a = p.parse_args()
    _OPTS["no_remove"] = a.no_remove
    _OPTS["greedy"] = a.greedy

    # 先按官方入口的顺序导入 cyberwheel.utils，否则会触发包内的循环导入
    args, ev = build_evaluator(a.config, a.network)
    import chan_redstrats as crs

    patch_alert_capture()
    from cyberwheel.red_agents import strategies as official_strats

    patch_decoy_names(a.decoy_names)
    patch_decoy_order(a.decoy_order)
    patch_decoy_profile(a.decoy_profile)
    import sim_fixes

    if a.fix_sweep:
        sim_fixes.patch_sweep_flag()
    if a.leak_mask:
        sim_fixes.patch_leak_mask()
    if a.cap_mask:
        sim_fixes.patch_cap_mask()
    if a.valid_remove:
        sim_fixes.patch_valid_remove()
    if a.loc_obs:
        sim_fixes.patch_loc_obs()

    env = ev.env
    crs.install_observers(env.red_agent)
    default_strategy = env.red_agent.strategy

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        for bspec in a.blue:
            blue = BluePolicy(bspec, ev, env)
            for rname in a.red:
                strat = crs.RED_STRATEGIES[rname]
                if strat is None:
                    env.red_agent.strategy = default_strategy
                elif isinstance(strat, str):
                    env.red_agent.strategy = getattr(official_strats, strat)
                else:
                    env.red_agent.strategy = strat
                t0 = time.time()
                rows = [
                    run_episode(env, blue, a.base_seed + i, a.steps) for i in range(a.episodes)
                ]
                rec = {
                    "network": a.network, "blue": bspec, "red": rname,
                    "decoy_names": a.decoy_names, "fix_sweep": a.fix_sweep, "leak_mask": a.leak_mask,
                    "decoy_order": a.decoy_order, "decoy_profile": a.decoy_profile,
                    "no_remove": a.no_remove, "greedy": a.greedy, "cap_mask": a.cap_mask, "valid_remove": a.valid_remove, "loc_obs": a.loc_obs,
                    "episodes": a.episodes, "base_seed": a.base_seed,
                    "seconds": round(time.time() - t0, 1),
                    "summary": summarize(rows),
                }
                if a.per_episode:
                    rec["rows"] = rows
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                s = rec["summary"]
                print(
                    f"[{a.decoy_names}] {bspec:<45} {rname:<9} blue_ret={s['blue_return']['mean']:9.1f} "
                    f"real_imp={s['real_impacted']['mean']:.2f}/{rows[0]['real_total']} "
                    f"downtime={s['real_downtime']['mean']:.3f} first={s['first_real_impact']['mean']:5.1f} "
                    f"on_decoy={s['red_on_decoy']['mean']:.3f} deployed={s['decoys_deployed']['mean']:.2f} "
                    f"late={(s['late_deploy_frac'] or {}).get('mean', float('nan')):.2f} ({rec['seconds']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
