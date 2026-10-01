import numpy as np

from src.rl_state import RLStateTracker, SharedRLState, state_dim_for


class SessionHoneypotEnv:
    def __init__(self, n_zones: int = 5, max_steps: int = 60, stealth=None, seed: int = None,
                 move_cost: float = 0.05, move_penalty: float = 0.4, fingerprint_penalty: float = 3.0,
                 attacker_hop_prob: float = 0.08, attacker_idle_prob: float = 0.12,
                 background_prob: float = 0.3, aware_duration: int = 15, distance_decay: float = 0.3,
                 t_low: float = 0.3, t_high: float = 0.9):
        self.n_zones = n_zones
        self.max_steps = max_steps
        self.rng = np.random.RandomState(seed)
        if stealth is None:
            stealth = self.rng.uniform(0.3, 0.95, size=n_zones)
        self.stealth = np.asarray(stealth, dtype="float64")
        if len(self.stealth) != n_zones:
            raise ValueError("stealth must have one value per zone")
        self.move_cost = move_cost
        self.move_penalty = move_penalty
        self.fingerprint_penalty = fingerprint_penalty
        self.attacker_hop_prob = attacker_hop_prob
        self.attacker_idle_prob = attacker_idle_prob
        self.background_prob = background_prob
        self.aware_duration = aware_duration
        self.distance_decay = distance_decay
        self.t_low = t_low
        self.t_high = t_high
        self.state_dim = state_dim_for(n_zones)
        self.action_space_size = n_zones
        self.reset()

    def reset(self):
        self.step_count = 0
        self.current_zone = int(self.rng.randint(self.n_zones))
        self.attacker_zone = int(self.rng.randint(self.n_zones))
        self.dwell_in_zone = 0
        self.aware_until = np.zeros(self.n_zones, dtype="int64")
        self.shared = SharedRLState(self.n_zones, move_cost=self.move_cost)
        self.tracker = RLStateTracker(self.n_zones, shared=self.shared)
        return self._state()

    def _state(self) -> np.ndarray:
        return self.tracker.vector(self.current_zone)

    def _engagement_probability(self) -> float:
        if self.aware_until[self.current_zone] > self.step_count:
            return 0.0
        distance = abs(self.current_zone - self.attacker_zone)
        base = max(0.0, 0.9 - self.distance_decay * distance)
        return base * (0.6 + 0.4 * self.stealth[self.current_zone])

    def _emit_flow(self, attacker_active: bool):
        if attacker_active:
            confidence = float(self.rng.beta(12, 2))
            if confidence >= self.t_high:
                decision = "auto_attack"
            elif confidence >= self.t_low:
                decision = "escalate_hitl"
            else:
                decision = "auto_benign"
            self.tracker.update(confidence, decision, target_zone=self.attacker_zone)
        elif self.rng.random() < self.background_prob:
            confidence = float(self.rng.beta(1, 12))
            self.tracker.update(confidence, "auto_benign")
        else:
            self.tracker.update(0.0, "auto_benign")

    def step(self, action: int):
        action = int(action)
        if not 0 <= action < self.n_zones:
            raise ValueError(f"action {action} outside 0..{self.n_zones - 1}")

        reward = 0.0
        budget_exhausted = False
        moved = action != self.current_zone
        if moved:
            self.current_zone = action
            self.dwell_in_zone = 0
            self.tracker.record_move()
            budget_exhausted = self.shared.resource_budget <= 0.0
            reward -= self.move_penalty
        else:
            self.dwell_in_zone += 1

        if self.rng.random() < self.attacker_hop_prob:
            self.attacker_zone = int(self.rng.randint(self.n_zones))

        attacker_active = self.rng.random() >= self.attacker_idle_prob
        self._emit_flow(attacker_active)

        engaged = False
        fingerprinted = False
        if attacker_active and not moved:
            engaged = self.rng.random() < self._engagement_probability()
        elif attacker_active and moved:
            engaged = self.rng.random() < 0.5 * self._engagement_probability()

        if engaged:
            reward += 1.0
            fingerprint_prob = 0.01 + 0.06 * (1.0 - self.stealth[self.current_zone]) + 0.004 * self.dwell_in_zone
            if self.rng.random() < fingerprint_prob:
                fingerprinted = True
                reward -= self.fingerprint_penalty
                self.aware_until[self.current_zone] = self.step_count + self.aware_duration

        self.step_count += 1
        done = self.step_count >= self.max_steps or budget_exhausted
        info = {
            "engaged": engaged, "fingerprinted": fingerprinted, "moved": moved,
            "attacker_zone": self.attacker_zone, "attacker_active": attacker_active,
        }
        return self._state(), float(reward), bool(done), info


def never_move_policy(env, state):
    return env.current_zone


def follow_heat_policy(env, state):
    heat = state[env.n_zones:2 * env.n_zones]
    if heat.max() <= 0.05:
        return env.current_zone
    return int(np.argmax(heat))


def random_policy(env, state):
    return int(env.rng.randint(env.n_zones))


def evaluate_policy(policy, env_factory, episodes: int = 100, seed: int = 0) -> dict:
    totals, dwell, fingerprints, moves = [], [], [], []
    for ep in range(episodes):
        env = env_factory(seed + ep)
        state = env.reset()
        done = False
        total = 0.0
        engaged_steps = fingerprint_count = move_count = 0
        while not done:
            action = policy(env, state)
            state, reward, done, info = env.step(action)
            total += reward
            engaged_steps += int(info["engaged"])
            fingerprint_count += int(info["fingerprinted"])
            move_count += int(info["moved"])
        totals.append(total)
        dwell.append(engaged_steps)
        fingerprints.append(fingerprint_count)
        moves.append(move_count)
    return {
        "mean_reward": float(np.mean(totals)),
        "std_reward": float(np.std(totals)),
        "mean_engaged_steps": float(np.mean(dwell)),
        "mean_fingerprints": float(np.mean(fingerprints)),
        "mean_moves": float(np.mean(moves)),
        "episodes": episodes,
    }
