import json

import numpy as np

from src.dqn_agent import DQNAgent
from src.rl_state import RLStateTracker, SharedRLState

MULTI_AGENT_KWARGS = dict(gamma=0.9, target_update_every=200, buffer_size=40000, batch_size=64, hidden_dim=64, lr=0.005)


def multi_state_dim(n_zones: int) -> int:
    return 3 * n_zones + 3


class MultiHoneypotEnv:
    def __init__(self, n_zones: int = 6, n_agents: int = 2, n_attackers: int = 2, max_steps: int = 60, stealth=None,
                 seed: int = None, move_cost: float = 0.03, move_penalty: float = 0.3, conflict_penalty: float = 0.5,
                 fingerprint_penalty: float = 3.0, attacker_hop_prob: float = 0.06, attacker_idle_prob: float = 0.12,
                 aware_duration: int = 15, distance_decay: float = 0.3, team_weight: float = 0.5):
        if n_agents > n_zones:
            raise ValueError("cannot place more honeypots than zones")
        self.n_zones, self.n_agents, self.n_attackers = n_zones, n_agents, n_attackers
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        stealth = self.rng.uniform(0.3, 0.95, size=n_zones) if stealth is None else stealth
        self.stealth = np.asarray(stealth, dtype="float64")
        if len(self.stealth) != n_zones:
            raise ValueError("stealth must have one value per zone")
        self.move_cost, self.move_penalty = move_cost, move_penalty
        self.conflict_penalty, self.fingerprint_penalty = conflict_penalty, fingerprint_penalty
        self.attacker_hop_prob, self.attacker_idle_prob = attacker_hop_prob, attacker_idle_prob
        self.aware_duration, self.distance_decay = aware_duration, distance_decay
        self.team_weight = team_weight
        self.state_dim = multi_state_dim(n_zones)
        self.action_space_size = n_zones
        self.reset()

    def reset(self):
        self.step_count = 0
        self.zones = self.rng.choice(self.n_zones, size=self.n_agents, replace=False).astype(int)
        self.attacker_zones = self.rng.randint(self.n_zones, size=self.n_attackers)
        self.dwell = np.zeros(self.n_agents, dtype=int)
        self.aware_until = np.zeros((self.n_attackers, self.n_zones), dtype=int)
        self.shared = SharedRLState(self.n_zones, move_cost=self.move_cost)
        self.trackers = [RLStateTracker(self.n_zones, shared=self.shared) for _ in range(self.n_attackers)]
        return self._observations()

    def _observations(self) -> list:
        conf = float(np.mean([t.detection_confidence for t in self.trackers]))
        eng = float(np.mean([t.engagement_fraction for t in self.trackers]))
        obs = []
        for i in range(self.n_agents):
            own = np.zeros(self.n_zones, dtype="float32")
            own[self.zones[i]] = 1.0
            others = np.zeros(self.n_zones, dtype="float32")
            for j in range(self.n_agents):
                if j != i:
                    others[self.zones[j]] = 1.0
            obs.append(np.concatenate([own, others, self.shared.zone_heat, [conf, eng, self.shared.resource_budget]]).astype("float32"))
        return obs

    def _engagement_probability(self, attacker: int, zone: int) -> float:
        if self.aware_until[attacker, zone] > self.step_count:
            return 0.0
        base = max(0.0, 0.9 - self.distance_decay * abs(zone - self.attacker_zones[attacker]))
        return base * (0.6 + 0.4 * self.stealth[zone])

    def step(self, actions):
        actions = [int(a) for a in actions]
        if len(actions) != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {len(actions)}")
        if any(not 0 <= a < self.n_zones for a in actions):
            raise ValueError("action outside zone range")

        team = 0.0
        local = np.zeros(self.n_agents)
        conflicts = 0
        moves = 0
        budget_exhausted = False
        for i in self.rng.permutation(self.n_agents):
            target = actions[i]
            if target == self.zones[i]:
                self.dwell[i] += 1
                continue
            if target in self.zones:
                conflicts += 1
                local[i] -= self.conflict_penalty
                team -= self.conflict_penalty
                continue
            self.zones[i] = target
            self.dwell[i] = 0
            moves += 1
            self.shared.record_move()
            budget_exhausted = budget_exhausted or self.shared.resource_budget <= 0.0
            local[i] -= self.move_penalty
            team -= self.move_penalty

        for a in range(self.n_attackers):
            if self.rng.random() < self.attacker_hop_prob:
                self.attacker_zones[a] = int(self.rng.randint(self.n_zones))

        engaged_attackers = 0
        fingerprints = 0
        for a in range(self.n_attackers):
            active = self.rng.random() >= self.attacker_idle_prob
            if active:
                confidence = float(self.rng.beta(12, 2))
                decision = "auto_attack" if confidence >= 0.9 else "escalate_hitl"
                self.trackers[a].update(confidence, decision, target_zone=int(self.attacker_zones[a]))
            else:
                self.trackers[a].update(0.0, "auto_benign")
                continue
            probs = [self._engagement_probability(a, int(z)) for z in self.zones]
            best = int(np.argmax(probs))
            if self.rng.random() < probs[best]:
                engaged_attackers += 1
                team += 1.0
                local[best] += 1.0
                zone = int(self.zones[best])
                p_fp = 0.01 + 0.06 * (1.0 - self.stealth[zone]) + 0.004 * self.dwell[best]
                if self.rng.random() < p_fp:
                    fingerprints += 1
                    team -= self.fingerprint_penalty
                    local[best] -= self.fingerprint_penalty
                    self.aware_until[a, zone] = self.step_count + self.aware_duration

        self.step_count += 1
        rewards = [float(self.team_weight * team + (1 - self.team_weight) * local[i]) for i in range(self.n_agents)]
        done = self.step_count >= self.max_steps or budget_exhausted
        info = {"team_reward": float(team), "engaged_attackers": engaged_attackers, "fingerprints": fingerprints,
                "conflicts": conflicts, "moves": moves}
        return self._observations(), rewards, bool(done), info


def never_move_joint(env, observations):
    return [int(z) for z in env.zones]


def uncoordinated_heat_joint(env, observations):
    heat = observations[0][2 * env.n_zones:3 * env.n_zones]
    target = int(np.argmax(heat)) if heat.max() > 0.05 else None
    return [int(env.zones[i]) if target is None else target for i in range(env.n_agents)]


def coordinated_heat_joint(env, observations):
    heat = observations[0][2 * env.n_zones:3 * env.n_zones]
    if heat.max() <= 0.05:
        return [int(z) for z in env.zones]
    order = [int(z) for z in np.argsort(-heat)[:env.n_agents]]
    current = [int(z) for z in env.zones]
    actions = list(current)
    remaining = list(order)
    for i, z in enumerate(current):
        if z in remaining:
            actions[i] = z
            remaining.remove(z)
    free = [i for i in range(env.n_agents) if current[i] not in order]
    for i, z in zip(free, remaining):
        actions[i] = z
    return actions


def random_joint(env, observations):
    return [int(env.rng.randint(env.n_zones)) for _ in range(env.n_agents)]


class MultiAgentDQN:
    def __init__(self, n_zones: int, n_agents: int, shared: bool = True, seed: int = 0):
        self.n_agents = n_agents
        self.shared = shared
        dim = multi_state_dim(n_zones)
        count = 1 if shared else n_agents
        self.agents = [DQNAgent(dim, n_zones, seed=seed + i, **MULTI_AGENT_KWARGS) for i in range(count)]

    def agent_for(self, i: int) -> DQNAgent:
        return self.agents[0] if self.shared else self.agents[i]

    def act_greedy(self, observations) -> list:
        return [self.agent_for(i).act_greedy(o) for i, o in enumerate(observations)]

    def set_epsilon_decay(self, total_steps: int, fraction: float):
        for agent in self.agents:
            agent.epsilon_decay = agent.epsilon_end ** (1.0 / (fraction * max(1, total_steps)))


def train_multi_agent(team: MultiAgentDQN, env: MultiHoneypotEnv, episodes: int, guide=None, guide_prob: float = 0.5,
                      epsilon_fraction: float = 0.6) -> list:
    team.set_epsilon_decay(episodes * env.max_steps * (env.n_agents if team.shared else 1), epsilon_fraction)
    totals = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        total = 0.0
        while not done:
            guided = guide(env, obs) if guide is not None else None
            actions = []
            for i in range(env.n_agents):
                agent = team.agent_for(i)
                if agent.rng.random() < agent.epsilon:
                    if guided is not None and agent.rng.random() < guide_prob:
                        actions.append(int(guided[i]))
                    else:
                        actions.append(int(agent.rng.randint(agent.action_dim)))
                else:
                    actions.append(agent.act_greedy(obs[i]))
            next_obs, rewards, done, info = env.step(actions)
            for i in range(env.n_agents):
                team.agent_for(i).remember(obs[i], actions[i], rewards[i], next_obs[i], done)
            for agent in team.agents:
                agent.train_step()
            obs = next_obs
            total += info["team_reward"]
        totals.append(total)
    return totals


def evaluate_joint(policy, env_factory, episodes: int = 60, seed: int = 0) -> dict:
    keys = ("team_reward", "engaged_attackers", "fingerprints", "conflicts", "moves")
    sums = {k: [] for k in keys}
    for ep in range(episodes):
        env = env_factory(seed + ep)
        obs = env.reset()
        done = False
        acc = dict.fromkeys(keys, 0.0)
        while not done:
            obs, _, done, info = env.step(policy(env, obs))
            for k in keys:
                acc[k] += info[k]
        for k in keys:
            sums[k].append(acc[k])
    return {f"mean_{k}": float(np.mean(v)) for k, v in sums.items()} | {
        "std_team_reward": float(np.std(sums["team_reward"])), "episodes": episodes,
    }


def run_multi_agent_experiment(train_episodes: int = 500, eval_episodes: int = 60, seeds=(0, 1), n_zones: int = 6,
                               n_agents: int = 2, n_attackers: int = 2) -> dict:
    def factory_for(k):
        return lambda seed: MultiHoneypotEnv(n_zones, k, n_attackers, seed=seed)

    results = {"experiment": "multi_agent_honeypot_placement", "n_zones": n_zones, "n_agents": n_agents,
               "n_attackers": n_attackers, "train_episodes": train_episodes, "seeds": list(seeds)}
    factory = factory_for(n_agents)
    rows = {}
    for name, policy in (("never_move", never_move_joint), ("random", random_joint),
                         ("uncoordinated_heat", uncoordinated_heat_joint), ("coordinated_heat", coordinated_heat_joint)):
        per = [evaluate_joint(policy, factory, eval_episodes, seed=70_000 + 1000 * s) for s in seeds]
        rows[name] = per

    single_factory = factory_for(1)
    single_per = [evaluate_joint(coordinated_heat_joint, single_factory, eval_episodes, seed=70_000 + 1000 * s) for s in seeds]
    rows["single_honeypot_heuristic"] = single_per

    for label, shared in (("dqn_shared_parameters", True), ("dqn_independent", False)):
        per = []
        for s in seeds:
            env = MultiHoneypotEnv(n_zones, n_agents, n_attackers, seed=s + 1000)
            team = MultiAgentDQN(n_zones, n_agents, shared=shared, seed=s)
            train_multi_agent(team, env, train_episodes, guide=coordinated_heat_joint)
            per.append(evaluate_joint(lambda e, o, team=team: team.act_greedy(o), factory, eval_episodes, seed=70_000 + 1000 * s))
        rows[label] = per

    results["results"] = {}
    for name, per in rows.items():
        rewards = [r["mean_team_reward"] for r in per]
        results["results"][name] = {
            "mean_team_reward": float(np.mean(rewards)),
            "ci95": float(1.96 * np.std(rewards, ddof=1) / np.sqrt(len(rewards))) if len(rewards) > 1 else 0.0,
            "mean_engaged_attackers": float(np.mean([r["mean_engaged_attackers"] for r in per])),
            "mean_fingerprints": float(np.mean([r["mean_fingerprints"] for r in per])),
            "mean_conflicts": float(np.mean([r["mean_conflicts"] for r in per])),
            "mean_moves": float(np.mean([r["mean_moves"] for r in per])),
        }
    return results


def format_markdown(result: dict) -> str:
    lines = ["## Multi agent honeypot placement", "",
             f"Zones: {result['n_zones']}, honeypots (agents): {result['n_agents']}, attackers: {result['n_attackers']}, "
             f"training episodes: {result['train_episodes']}, seeds: {result['seeds']}", "",
             "| policy | team reward | 95% CI | attackers engaged | fingerprints | conflicts | moves |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in result["results"].items():
        lines.append(f"| {name} | {r['mean_team_reward']:.2f} | {r['ci95']:.2f} | {r['mean_engaged_attackers']:.1f} | "
                     f"{r['mean_fingerprints']:.2f} | {r['mean_conflicts']:.1f} | {r['mean_moves']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run the multi agent placement experiment")
    parser.add_argument("--out", default="results/experiments")
    parser.add_argument("--train-episodes", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    args = parser.parse_args(argv)
    result = run_multi_agent_experiment(args.train_episodes, args.eval_episodes, tuple(args.seeds))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "multi_agent.json").write_text(json.dumps(result, indent=2))
    report = format_markdown(result)
    (out / "multi_agent.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
