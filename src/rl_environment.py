"""
Adaptive Deception Mesh — Honeypot Repositioning Environment (Phase 2, Step 10)

A simplified, simulated environment for the RL agent to learn honeypot
repositioning against. This is a SKELETON — a toy simulation standing in
for the real live/red-team environment that will exist once the project
reaches live deployment (Phases 8+ in the project roadmap). Its purpose
here is to prove the RL agent architecture trains stably, not to be
production-realistic yet.

State: [current_honeypot_zone (one-hot), recent_detection_confidence,
        attacker_engagement_steps, resource_budget_remaining]
Action: move honeypot to one of N zones (discrete)
Reward: + for sustained attacker engagement in a zone with detections,
        - for resource cost of moving, - for attacker disengaging (found
        the honeypot / lost interest)

This directly encodes the reward-shaping consideration from the threat
model discussion: the reward function includes an explicit engagement-time
term (not just detection success), to avoid the agent learning a
degenerate "always evacuate" policy that avoids risk instead of adapting.
"""

import numpy as np


class HoneypotEnv:
    def __init__(self, n_zones: int = 5, max_steps: int = 50, move_cost: float = 0.1, seed: int = 42):
        self.n_zones = n_zones
        self.max_steps = max_steps
        self.move_cost = move_cost
        self.rng = np.random.RandomState(seed)

        self.action_space_size = n_zones  # move to zone i
        self.state_dim = n_zones + 3  # one-hot zone + confidence + engagement + resource

        self.reset()

    def reset(self) -> np.ndarray:
        self.current_zone = self.rng.randint(self.n_zones)
        self.step_count = 0
        self.engagement_steps = 0
        self.resource_budget = 1.0
        # Simulated attacker: has a "true target zone" it's probing toward
        self.attacker_target_zone = self.rng.randint(self.n_zones)
        self.detection_confidence = 0.0
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        zone_onehot = np.zeros(self.n_zones, dtype="float32")
        zone_onehot[self.current_zone] = 1.0
        extra = np.array([self.detection_confidence, self.engagement_steps / self.max_steps,
                           self.resource_budget], dtype="float32")
        return np.concatenate([zone_onehot, extra])

    def step(self, action: int):
        """
        action: index of zone to move honeypot to (can be same as current = "stay")
        """
        moved = action != self.current_zone
        self.current_zone = action
        self.step_count += 1

        # Simulated attacker behavior: engages if honeypot is in/near its
        # target zone, with some randomness; loses interest if the honeypot
        # keeps moving away (simulates evasion difficulty increasing with
        # honeypot mobility — the core premise this RL agent is meant to
        # exploit)
        zone_distance = abs(self.current_zone - self.attacker_target_zone)
        engagement_prob = max(0.0, 0.9 - 0.2 * zone_distance)
        attacker_engaged = self.rng.random() < engagement_prob

        if attacker_engaged:
            self.engagement_steps += 1
            self.detection_confidence = min(1.0, self.detection_confidence + 0.15)
            # Reward: engagement time is the PRIMARY signal (per the reward-
            # gaming mitigation discussed) — not just detection confidence
            reward = 1.0 + self.detection_confidence
        else:
            self.detection_confidence = max(0.0, self.detection_confidence - 0.1)
            reward = -0.5  # attacker not engaged — penalize passivity/evacuation

        if moved:
            self.resource_budget -= self.move_cost
            reward -= self.move_cost * 2  # cost of repositioning (ties to CSP/A* resource constraints)

        # Attacker occasionally shifts target (simulates evasive/adaptive behavior — Tier 2)
        if self.rng.random() < 0.1:
            self.attacker_target_zone = self.rng.randint(self.n_zones)

        done = (self.step_count >= self.max_steps) or (self.resource_budget <= 0)

        return self._get_state(), reward, done, {}
