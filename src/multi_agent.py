import numpy as np

from src.dqn_agent import DQNAgent
from src.rl_state import SharedRLState


class MultiHoneypotEnv:
    def __init__(self, n_zones: int = 6, n_agents: int = 3, n_attackers: int = 3, max_steps: int = 60, stealth=None,
                 seed: int = None, zone_capacity: int = 1, move_cost: float = 0.03, move_penalty: float = 0.4,
                 fingerprint_penalty: float = 3.0, refusal_penalty: float = 0.1, attacker_hop_prob: float = 0.06,
                 attacker_idle_prob: float = 0.12, aware_duration: int = 15, distance_decay: float = 0.3,
                 reward_mix: float = 0.5, t_low: float = 0.3, t_high: float = 0.9):
        if n_agents * zone_capacity < 1 or n_agents > n_zones * zone_capacity:
            raise ValueError("not enough zone capacity for the requested number of honeypots")
        if not 0.0 <= reward_mix <= 1.0:
            raise ValueError("reward_mix must be in [0, 1]")
        self.n_zones, self.n_agents, self.n_attackers = n_zones, n_agents, n_attackers
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        stealth = self.rng.uniform(0.3, 0.95, size=n_zones) if stealth is None else stealth
        self.stealth = np.asarray(stealth, dtype="float64")
        if len(self.stealth) != n_zones:
            raise ValueError("stealth must have one value per zone")
        self.zone_capacity = zone_capacity
        self.move_cost, self.move_penalty = move_cost, move_penalty
        self.fingerprint_penalty, self.refusal_penalty = fingerprint_penalty, refusal_penalty
        self.attacker_hop_prob, self.attacker_idle_prob = attacker_hop_prob, attacker_idle_prob
        self.aware_duration, self.distance_decay = aware_duration, distance_decay
        self.reward_mix = reward_mix
        self.t_low, self.t_high = t_low, t_high
        self.obs_dim = 3 * n_zones + 3
        self.action_space_size = n_zones
        self.reset()

    def reset(self):
        self.step_count = 0
        occupancy = np.zeros(self.n_zones, dtype=int)
        self.zones = []
        for _ in range(self.n_agents):
            free = [z for z in range(self.n_zones) if occupancy[z] < self.zone_capacity]
            z = int(self.rng.choice(free))
            occupancy[z] += 1
            self.zones.append(z)
        self.attacker_zones = [int(self.rng.randint(self.n_zones)) for _ in range(self.n_attackers)]
        self.dwell = [0] * self.n_agents
        self.aware_until = np.zeros(self.n_zones, dtype="int64")
        self.shared = SharedRLState(self.n_zones, move_cost=self.move_cost)
        self.conf_ema = 0.0
        self.engaged_recent = np.zeros(self.n_agents)
        return self._observations()

    def _occupancy(self) -> np.ndarray:
        occ = np.zeros(self.n_zones, dtype=int)
        for z in self.zones:
            occ[z] += 1
        return occ

    def _observations(self) -> list:
        obs = []
        for i in range(self.n_agents):
            own = np.zeros(self.n_zones, dtype="float32")
            own[self.zones[i]] = 1.0
            others = np.zeros(self.n_zones, dtype="float32")
            for j, z in enumerate(self.zones):
                if j != i:
                    others[z] = 1.0
            extra = np.array([self.conf_ema, min(1.0, self.engaged_recent[i]), self.shared.resource_budget], dtype="float32")
            obs.append(np.concatenate([own, others, self.shared.zone_heat, extra]).astype("float32"))
        return obs

    def _engage_prob(self, agent: int, attacker: int, moved: bool) -> float:
        zone = self.zones[agent]
        if self.aware_until[zone] > self.step_count:
            return 0.0
        distance = abs(zone - self.attacker_zones[attacker])
        p = max(0.0, 0.9 - self.distance_decay * distance) * (0.6 + 0.4 * self.stealth[zone])
        return 0.5 * p if moved else p

    def step(self, actions):
        if len(actions) != self.n_agents:
            raise ValueError("one action per agent is required")
        local = np.zeros(self.n_agents)
        moved = [False] * self.n_agents
        refused = [False] * self.n_agents
        budget_exhausted = False

        for i, action in enumerate(actions):
            action = int(action)
            if not 0 <= action < self.n_zones:
                raise ValueError(f"action {action} outside 0..{self.n_zones - 1}")
            if action == self.zones[i]:
                self.dwell[i] += 1
                continue
            occ = self._occupancy()
            if occ[action] >= self.zone_capacity:
                refused[i] = True
                local[i] -= self.refusal_penalty
                self.dwell[i] += 1
                continue
            self.zones[i] = action
            self.dwell[i] = 0
            moved[i] = True
            self.shared.record_move()
            budget_exhausted = budget_exhausted or self.shared.resource_budget <= 0.0
            local[i] -= self.move_penalty

        captured = np.zeros(self.n_agents)
        fingerprints = np.zeros(self.n_agents)
        engaged_count = 0
        self.shared.on_flow()
        for j in range(self.n_attackers):
            if self.rng.random() < self.attacker_hop_prob:
                self.attacker_zones[j] = int(self.rng.randint(self.n_zones))
            if self.rng.random() < self.attacker_idle_prob:
                continue
            confidence = float(self.rng.beta(12, 2))
            self.conf_ema = 0.9 * self.conf_ema + 0.1 * confidence
            self.shared.record_attack(self.attacker_zones[j])
            probs = [self._engage_prob(i, j, moved[i]) for i in range(self.n_agents)]
            best = int(np.argmax(probs))
            if self.rng.random() < probs[best]:
                captured[best] += 1
                engaged_count += 1
                zone = self.zones[best]
                fp = 0.01 + 0.06 * (1.0 - self.stealth[zone]) + 0.004 * self.dwell[best]
                if self.rng.random() < fp:
                    fingerprints[best] += 1
                    self.aware_until[zone] = self.step_count + self.aware_duration

        local += captured - self.fingerprint_penalty * fingerprints
        self.engaged_recent = 0.8 * self.engaged_recent + 0.2 * captured
        team = float(local.mean())
        rewards = (1.0 - self.reward_mix) * local + self.reward_mix * team

        self.step_count += 1
        done = self.step_count >= self.max_steps or budget_exhausted
        info = {
            "captured": captured.copy(), "engaged_total": engaged_count, "fingerprints": fingerprints.copy(),
            "moved": moved, "refused": refused, "local_rewards": local.copy(), "team_reward": team,
            "attacker_zones": list(self.attacker_zones),
        }
        return self._observations(), [float(r) for r in rewards], bool(done), info


def never_move_policy(env, obs):
    return list(env.zones)


def greedy_all_policy(env, obs):
    heat = env.shared.zone_heat
    target = int(np.argmax(heat)) if heat.max() > 0.05 else None
    return [target if target is not None else z for z in env.zones]


def coordinated_policy(env, obs):
    heat = env.shared.zone_heat
    if heat.max() <= 0.05:
        return list(env.zones)
    wanted = [int(z) for z in np.argsort(-heat)[:env.n_agents] if heat[z] > 0.05]
    pairs = sorted(((abs(z - env.zones[i]), i, z) for i in range(env.n_agents) for z in wanted), key=lambda t: t[0])
    assigned, used_zones, used_agents = list(env.zones), set(), set()
    for _, i, z in pairs:
        if i in used_agents or z in used_zones:
            continue
        assigned[i] = z
        used_agents.add(i)
        used_zones.add(z)
    return assigned


class MultiAgentDQN:
    def __init__(self, n_agents: int, obs_dim: int, n_actions: int, mode: str = "independent", seed: int = 0, **agent_kwargs):
        if mode not in ("independent", "shared"):
            raise ValueError("mode must be independent or shared")
        self.mode = mode
        self.n_agents = n_agents
        count = n_agents if mode == "independent" else 1
        self.agents = [DQNAgent(obs_dim, n_actions, seed=seed + i, **agent_kwargs) for i in range(count)]

    def _agent(self, i: int) -> DQNAgent:
        return self.agents[i if self.mode == "independent" else 0]

    def act(self, obs_list, greedy: bool = False):
        return [self._agent(i).act_greedy(o) if greedy else self._agent(i).act(o) for i, o in enumerate(obs_list)]

    def remember_and_train(self, obs, actions, rewards, next_obs, done):
        for i in range(self.n_agents):
            agent = self._agent(i)
            agent.remember(obs[i], actions[i], rewards[i], next_obs[i], done)
        trained = self.agents if self.mode == "independent" else self.agents[:1]
        for agent in trained:
            agent.train_step()

    @property
    def epsilon(self) -> float:
        return self.agents[0].epsilon


def train_multi_agent(env: MultiHoneypotEnv, learner: MultiAgentDQN, episodes: int, guide_policy=None,
                      guide_prob: float = 0.5, epsilon_fraction: float = 0.6) -> list:
    total_steps = max(1, episodes * env.max_steps)
    for agent in learner.agents:
        agent.epsilon_decay = agent.epsilon_end ** (1.0 / (epsilon_fraction * total_steps))
    rng = np.random.RandomState(0)
    episode_rewards = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        total = 0.0
        while not done:
            actions = learner.act(obs)
            if guide_policy is not None and rng.random() < learner.epsilon * guide_prob:
                actions = guide_policy(env, obs)
            next_obs, rewards, done, _ = env.step(actions)
            learner.remember_and_train(obs, actions, rewards, next_obs, done)
            obs = next_obs
            total += sum(rewards)
        episode_rewards.append(total)
    return episode_rewards


def evaluate_multi(policy, env_factory, episodes: int = 50, seed: int = 0) -> dict:
    totals, engaged, fps, moves, refusals = [], [], [], [], []
    for ep in range(episodes):
        env = env_factory(seed + ep)
        obs = env.reset()
        done = False
        team = eng = fp = mv = rf = 0.0
        steps = 0
        while not done:
            obs, _, done, info = env.step(policy(env, obs))
            team += float(info["local_rewards"].sum())
            eng += info["engaged_total"]
            fp += float(info["fingerprints"].sum())
            mv += sum(info["moved"])
            rf += sum(info["refused"])
            steps += 1
        totals.append(team)
        engaged.append(eng / max(1, steps))
        fps.append(fp)
        moves.append(mv)
        refusals.append(rf)
    return {
        "mean_team_reward": float(np.mean(totals)), "std_team_reward": float(np.std(totals)),
        "mean_engaged_per_step": float(np.mean(engaged)), "mean_fingerprints": float(np.mean(fps)),
        "mean_moves": float(np.mean(moves)), "mean_refused_moves": float(np.mean(refusals)), "episodes": episodes,
    }


def masked_greedy_policy(learner: MultiAgentDQN):
    def policy(env, obs):
        occupancy = env._occupancy().copy()
        actions = []
        for i in range(env.n_agents):
            q, _ = learner._agent(i).q_net.forward(np.asarray(obs[i], dtype="float32")[None, :])
            q = q[0].copy()
            for z in range(env.n_zones):
                if z != env.zones[i] and occupancy[z] >= env.zone_capacity:
                    q[z] = -np.inf
            action = int(np.argmax(q))
            if action != env.zones[i]:
                occupancy[env.zones[i]] -= 1
                occupancy[action] += 1
            actions.append(action)
        return actions

    return policy
