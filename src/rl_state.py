import time
from collections import OrderedDict

import numpy as np

ATTACK_DECISIONS = ("auto_attack", "escalate_hitl")
DEFAULT_SESSION_KEY = "__default__"


def state_dim_for(n_zones: int) -> int:
    return 2 * n_zones + 3


class SharedRLState:
    def __init__(self, n_zones: int, move_cost: float = 0.1, regen_per_flow: float = 0.005,
                 heat_gain: float = 0.25, heat_decay: float = 0.98):
        if n_zones < 1:
            raise ValueError("n_zones must be at least 1")
        self.n_zones = n_zones
        self.move_cost = move_cost
        self.regen_per_flow = regen_per_flow
        self.heat_gain = heat_gain
        self.heat_decay = heat_decay
        self.reset()

    def reset(self):
        self.resource_budget = 1.0
        self.zone_heat = np.zeros(self.n_zones, dtype="float32")

    def on_flow(self):
        self.resource_budget = min(1.0, self.resource_budget + self.regen_per_flow)
        self.zone_heat = (self.zone_heat * self.heat_decay).astype("float32")

    def record_attack(self, zone: int):
        if zone is None:
            return
        if not 0 <= zone < self.n_zones:
            raise ValueError(f"target zone {zone} outside 0..{self.n_zones - 1}")
        self.zone_heat[zone] = min(1.0, self.zone_heat[zone] + self.heat_gain)

    def record_move(self):
        self.resource_budget = max(0.0, self.resource_budget - self.move_cost)


class RLStateTracker:
    def __init__(self, n_zones: int, max_steps: int = 50, idle_reset_after: int = 20,
                 confidence_alpha: float = 0.3, shared: SharedRLState = None, **shared_kwargs):
        if not 0.0 < confidence_alpha <= 1.0:
            raise ValueError("confidence_alpha must be in (0, 1]")
        self.n_zones = n_zones
        self.max_steps = max_steps
        self.idle_reset_after = idle_reset_after
        self.confidence_alpha = confidence_alpha
        self.shared = shared if shared is not None else SharedRLState(n_zones, **shared_kwargs)
        self.detection_confidence = 0.0
        self.engagement_steps = 0
        self.benign_run = 0

    def reset(self):
        self.detection_confidence = 0.0
        self.engagement_steps = 0
        self.benign_run = 0
        self.shared.reset()

    def update(self, confidence: float, decision: str, target_zone: int = None):
        confidence = float(np.clip(confidence, 0.0, 1.0))
        alpha = self.confidence_alpha
        self.detection_confidence = (1.0 - alpha) * self.detection_confidence + alpha * confidence

        self.shared.on_flow()
        if decision in ATTACK_DECISIONS:
            self.engagement_steps += 1
            self.benign_run = 0
            self.shared.record_attack(target_zone)
        else:
            self.benign_run += 1
            if self.benign_run >= self.idle_reset_after:
                self.engagement_steps = 0

    def record_move(self):
        self.shared.record_move()

    @property
    def resource_budget(self) -> float:
        return self.shared.resource_budget

    @property
    def engagement_fraction(self) -> float:
        return float(min(1.0, self.engagement_steps / self.max_steps))

    def vector(self, current_zone: int) -> np.ndarray:
        if not 0 <= current_zone < self.n_zones:
            raise ValueError(f"current_zone {current_zone} outside 0..{self.n_zones - 1}")
        zone_onehot = np.zeros(self.n_zones, dtype="float32")
        zone_onehot[current_zone] = 1.0
        extra = np.array(
            [self.detection_confidence, self.engagement_fraction, self.resource_budget],
            dtype="float32",
        )
        return np.concatenate([zone_onehot, self.shared.zone_heat, extra]).astype("float32")

    def snapshot(self) -> dict:
        return {
            "detection_confidence": float(self.detection_confidence),
            "engagement_fraction": self.engagement_fraction,
            "resource_budget": float(self.resource_budget),
            "zone_heat": [float(v) for v in self.shared.zone_heat],
        }


class SessionStateStore:
    def __init__(self, n_zones: int, max_sessions: int = 10_000, ttl_seconds: float = 900.0,
                 clock=time.monotonic, shared: SharedRLState = None, **tracker_kwargs):
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.n_zones = n_zones
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self.shared = shared if shared is not None else SharedRLState(n_zones)
        self.tracker_kwargs = tracker_kwargs
        self._sessions = OrderedDict()

    def _key(self, source_id):
        return DEFAULT_SESSION_KEY if source_id is None else str(source_id)

    def _expire(self, now: float):
        stale = [k for k, (_, seen) in self._sessions.items() if now - seen > self.ttl_seconds]
        for key in stale:
            del self._sessions[key]

    def tracker_for(self, source_id=None, now: float = None) -> RLStateTracker:
        now = self.clock() if now is None else now
        self._expire(now)
        key = self._key(source_id)
        entry = self._sessions.get(key)
        if entry is None:
            tracker = RLStateTracker(self.n_zones, shared=self.shared, **self.tracker_kwargs)
        else:
            tracker = entry[0]
        self._sessions[key] = (tracker, now)
        self._sessions.move_to_end(key)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return tracker

    def __len__(self) -> int:
        return len(self._sessions)

    def __contains__(self, source_id) -> bool:
        return self._key(source_id) in self._sessions

    @property
    def resource_budget(self) -> float:
        return self.shared.resource_budget

    def record_move(self):
        self.shared.record_move()

    def reset(self):
        self._sessions.clear()
        self.shared.reset()
