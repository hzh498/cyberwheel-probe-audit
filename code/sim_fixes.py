"""官方 Cyberwheel 模拟器缺陷的最小修复，用于干预实验（只在调用 patch_* 时生效，不改官方文件）。

缺陷：ARTAgent.run_action 的 Ping 扫描分支里，对“已在攻击者记录里的主机”一律把 sweeped 设为 True，
包括经接口看到的、属于其他子网的主机。后到主机（例如扫描后才部署的诱饵）没有 sweeped 标记，
攻击者打它时会重扫所在子网，于是把接口另一端的跨子网主机（15 主机网络里的 dmz2、server2）也标成
“已扫描”。之后攻击者到达那台主机时不会再扫它的子网，也就发现不了更深处的子网（服务器子网），
打完手头的主机后卡住不动。

修复：和新主机的规则保持一致，只有属于被扫子网的主机才标记为已扫描。除这一行外，
run_action 与官方实现逐行相同。
"""


def patch_sweep_flag():
    import importlib

    mod = importlib.import_module("cyberwheel.red_agents.art_agent")

    def run_action(self, target_host):
        step = self.history.hosts[target_host.name].get_next_step()
        if step > len(self.killchain) - 1:
            step = len(self.killchain) - 1
        if not self.history.hosts[target_host.name].sweeped:
            action_results = mod.ARTPingSweep(self.current_host, target_host).sim_execute()
            if action_results.attack_success:
                for h in action_results.metadata[target_host.subnet.name]["sweeped_hosts"]:
                    sweeped = h.subnet.name == target_host.subnet.name
                    if h.name not in self.history.hosts:
                        self.history.hosts[h.name] = mod.KnownHostInfo(sweeped=sweeped, ip_address=h.ip_address)
                        if h.subnet.name not in self.history.subnets:
                            self.history.subnets[h.subnet.name] = mod.KnownSubnetInfo()
                        self.unknowns.add(h.name)
                    elif sweeped:  # 唯一的改动：官方代码这里无条件设为 True
                        self.history.hosts[h.name].sweeped = True
            return action_results, mod.ARTPingSweep
        elif not self.history.hosts[target_host.name].scanned:
            action_results = mod.ARTPortScan(self.current_host, target_host).sim_execute()
            if action_results.attack_success:
                self.history.hosts[target_host.name].scanned = True
            return action_results, mod.ARTPortScan
        elif self.current_host.name != target_host.name:
            action_results = mod.ARTLateralMovement(
                self.current_host,
                target_host,
                self.service_mapping[target_host.name][mod.ARTLateralMovement],
            ).sim_execute()
            if action_results.attack_success:
                self.history.hosts[self.current_host.name].on_host = False
                self.history.hosts[target_host.name].on_host = True
                self.current_host = target_host
            return action_results, mod.ARTLateralMovement

        action = self.killchain[step]
        action_results = action(
            self.current_host, target_host, self.service_mapping[target_host.name][action]
        ).sim_execute()
        if action == mod.ARTImpact and self.history.hosts[target_host.name].impacted:
            action_results.success = False
        return action_results, action

    mod.ARTAgent.run_action = run_action


def patch_leak_mask():
    """泄露约束：用动作掩码禁止防守方往攻击者已经接触过的子网部署诱饵。

    “接触过”只按防守方能看到的报警判断：每一步攻击动作的源主机和目标主机所在子网
    （官方完美检测器下，报警就是这两台主机）。这是攻击者已扫描子网的超集，所以被允许的
    部署从设计上不会成为“后到主机”。掩码作用在官方训练循环和评测都会读取的
    env.action_mask 上，训练时策略只在合法动作里采样，评测时同样生效。
    """
    import importlib

    rl = importlib.import_module("cyberwheel.blue_agents.rl_blue_agent")
    dsp = importlib.import_module("cyberwheel.blue_agents.action_space.discrete")
    Agent, Space = rl.RLBlueAgent, dsp.DiscreteActionSpace
    orig_obs, orig_reset, orig_mask = Agent.get_observation_space, Agent.reset, Space.get_action_mask

    def deploy_index(space):
        if "_deploy_idx" not in space.__dict__:
            idx = {}
            for ac in space._action_checkers:
                if ac.type == "subnet" and "deploy" in ac.name.lower():
                    for i, s in enumerate(space.subnets):
                        idx[ac.lower_bound + i] = s
            space._deploy_idx = idx
        return space._deploy_idx

    def get_observation_space(self, red_agent_result):
        exposed = self.action_space.__dict__.setdefault("_exposed", set())
        for h in (getattr(red_agent_result, "src_host", None), getattr(red_agent_result, "target_host", None)):
            sub = getattr(h, "subnet", None)  # target_host 可能是字符串 "invalid"
            if sub is not None:
                exposed.add(sub.name)
        return orig_obs(self, red_agent_result)

    def reset(self, network):
        out = orig_reset(self, network)
        self.action_space._exposed = set()
        return out

    def get_action_mask(self):
        mask = orig_mask(self)
        exposed = self.__dict__.get("_exposed")
        if exposed:
            for i, s in deploy_index(self).items():
                if s in exposed:
                    mask[i] = False
        return mask

    Agent.get_observation_space = get_observation_space
    Agent.reset = reset
    Space.get_action_mask = get_action_mask


def patch_no_remove():
    """频繁删除干预：用动作掩码禁止防守方删除诱饵。

    官方动作空间里，子网没有诱饵时“删除”会失败且不扣分，等同于“不动作”；防守方观测里只有
    诱饵总数，看不到诱饵在哪个子网，所以策略把删除当空操作用时会误删早放的诱饵。
    这个补丁包在当前的 get_action_mask 外层（可与 patch_leak_mask 叠加），训练和评测都生效。
    """
    import importlib

    dsp = importlib.import_module("cyberwheel.blue_agents.action_space.discrete")
    Space = dsp.DiscreteActionSpace
    inner = Space.get_action_mask

    def remove_index(space):
        if "_remove_idx" not in space.__dict__:
            space._remove_idx = [
                ac.lower_bound + i
                for ac in space._action_checkers
                if ac.type == "subnet" and "remove" in ac.name.lower()
                for i in range(len(space.subnets))
            ]
        return space._remove_idx

    def get_action_mask(self):
        mask = inner(self)
        for i in remove_index(self):
            mask[i] = False
        return mask

    Space.get_action_mask = get_action_mask


def patch_valid_remove():
    """有效删除掩码：子网里没有诱饵时，屏蔽对这个子网的删除动作。

    官方的删除动作在子网没有诱饵时失败且不扣分，等同于“不动作”，策略可以拿它当免费的等待。
    这个补丁去掉这一用途，但保留删除本身（子网里有诱饵时仍可删除）。哪些子网有诱饵在防守方计算
    观测时（本步动作执行之后）记录，供下一步的掩码读取。可与其他 patch_* 叠加。
    """
    import importlib

    rl = importlib.import_module("cyberwheel.blue_agents.rl_blue_agent")
    dsp = importlib.import_module("cyberwheel.blue_agents.action_space.discrete")
    Agent, Space = rl.RLBlueAgent, dsp.DiscreteActionSpace
    orig_obs, orig_reset, inner = Agent.get_observation_space, Agent.reset, Space.get_action_mask

    def remove_subnet_index(space):
        if "_remove_sub_idx" not in space.__dict__:
            idx = {}
            for ac in space._action_checkers:
                if ac.type == "subnet" and "remove" in ac.name.lower():
                    for i, s in enumerate(space.subnets):
                        idx[ac.lower_bound + i] = s
            space._remove_sub_idx = idx
        return space._remove_sub_idx

    def get_observation_space(self, red_agent_result):
        self.action_space._decoy_subnets = {h.subnet.name for h in self.network.decoys.values()}
        return orig_obs(self, red_agent_result)

    def reset(self, network):
        out = orig_reset(self, network)
        self.action_space._decoy_subnets = {h.subnet.name for h in self.network.decoys.values()}
        return out

    def get_action_mask(self):
        mask = inner(self)
        have = self.__dict__.get("_decoy_subnets", set())
        for i, s in remove_subnet_index(self).items():
            if s not in have:
                mask[i] = False
        return mask

    Agent.get_observation_space = get_observation_space
    Agent.reset = reset
    Space.get_action_mask = get_action_mask


def patch_cap_mask():
    """上限掩码：诱饵数已到上限、再部署必然失败时，用动作掩码屏蔽所有部署动作。

    官方 DeployDecoyHost 在 len(network.decoys) > max_decoys 时返回 decoy_limit_exceeded，
    奖励函数对它扣 5000 分，但动作掩码从不屏蔽部署。能删除时，策略可以靠删除把诱饵数压在上限以下；
    禁止删除后，超上限部署每步扣 5000，PPO 会塌缩成完全不部署。这个补丁让“到上限”只意味着
    部署不可选，而不是巨额惩罚。判断条件与官方完全相同，在防守方计算观测时（本步动作执行之后）
    记录，供下一步的掩码读取。包在当前实现外层，可与 patch_leak_mask、patch_no_remove 叠加。
    """
    import importlib

    rl = importlib.import_module("cyberwheel.blue_agents.rl_blue_agent")
    dsp = importlib.import_module("cyberwheel.blue_agents.action_space.discrete")
    Agent, Space = rl.RLBlueAgent, dsp.DiscreteActionSpace
    orig_obs, orig_reset, inner = Agent.get_observation_space, Agent.reset, Space.get_action_mask

    def deploy_index(space):
        if "_deploy_idx" not in space.__dict__:
            idx = {}
            for ac in space._action_checkers:
                if ac.type == "subnet" and "deploy" in ac.name.lower():
                    for i, s in enumerate(space.subnets):
                        idx[ac.lower_bound + i] = s
            space._deploy_idx = idx
        return space._deploy_idx

    def get_observation_space(self, red_agent_result):
        self.action_space._at_cap = len(self.network.decoys) > self.args.max_decoys
        return orig_obs(self, red_agent_result)

    def reset(self, network):
        out = orig_reset(self, network)
        self.action_space._at_cap = False
        return out

    def get_action_mask(self):
        mask = inner(self)
        if self.__dict__.get("_at_cap"):
            for i in deploy_index(self):
                mask[i] = False
        return mask

    Agent.get_observation_space = get_observation_space
    Agent.reset = reset
    Space.get_action_mask = get_action_mask


def patch_loc_obs():
    """位置观测干预：把每个子网当前的诱饵数写进防守方观测向量的空闲位。

    官方观测只有每台主机的报警和诱饵总数，策略看不到诱饵在哪个子网，删除时可能删掉有用的诱饵
    （审稿意见：频繁删除也许来自这种不可观测，而不是删除动作本身合法）。观测向量长度
    2*max_num_hosts+1（15 主机网络是 201），只有前 2*主机数 位是报警，其余是恒为 -1 的填充位；
    这里把按 action_space.subnets 顺序排列的各子网诱饵数写进报警之后紧接着的几个填充位，
    向量长度和网络结构都不变，只改变观测内容。值域 0..max_decoys+1，在官方 Box 上界内。
    在本步动作执行之后计算，与官方的诱饵总数同步。可与其他 patch_* 叠加。
    """
    import importlib

    rl = importlib.import_module("cyberwheel.blue_agents.rl_blue_agent")
    Agent = rl.RLBlueAgent
    orig_obs, orig_reset = Agent.get_observation_space, Agent.reset

    def fill(self, vec):
        subs = list(self.action_space.subnets)
        start = self.observation.len_alerts
        assert start + len(subs) < self.observation.max_size - len(self.observation.attributes["standalone"]), \
            "观测向量没有足够的空闲位"
        counts = {s: 0 for s in subs}
        for h in self.network.decoys.values():
            if h.subnet.name in counts:
                counts[h.subnet.name] += 1
        for i, s in enumerate(subs):
            vec[start + i] = counts[s]
        return vec

    def get_observation_space(self, red_agent_result):
        return fill(self, orig_obs(self, red_agent_result))

    def reset(self, network):
        out = orig_reset(self, network)
        fill(self, self.observation.obs_vec)
        return out

    Agent.get_observation_space = get_observation_space
    Agent.reset = reset
