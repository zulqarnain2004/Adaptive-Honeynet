import math
import time
from dataclasses import dataclass


def session_reward(summary: dict) -> float:
    duration = float(summary.get("duration", 0.0) or 0.0)
    interactions = float(summary.get("credential_attempts", 0) or 0) + float(summary.get("requests", 0) or 0)
    if duration < 1.0 and interactions == 0:
        return 0.0
    return 0.5 * min(duration, 120.0) / 120.0 + 0.5 * min(1.0, interactions / 10.0)


def is_probe_and_leave(summary: dict) -> bool:
    duration = float(summary.get("duration", 0.0) or 0.0)
    interactions = float(summary.get("credential_attempts", 0) or 0) + float(summary.get("requests", 0) or 0)
    return duration < 1.0 and interactions == 0


@dataclass
class _Arm:
    n: float = 0.0
    total: float = 0.0
    sessions: int = 0


class PersonaBandit:
    def __init__(self, zone_ids, personas: dict, zone_map=None, discount: float = 0.98, exploration: float = 0.6,
                 min_hold_seconds: float = 3600.0, min_sessions_per_persona: int = 5, probe_window: int = 20,
                 probe_switch_ratio: float = 0.8, initial: dict = None, clock=time.time):
        if not 0.0 < discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if not personas:
            raise ValueError("at least one persona is required")
        self.personas = dict(personas)
        self.zone_map = zone_map
        self.discount = discount
        self.exploration = exploration
        self.min_hold_seconds = min_hold_seconds
        self.min_sessions_per_persona = min_sessions_per_persona
        self.probe_window = probe_window
        self.probe_switch_ratio = probe_switch_ratio
        self.clock = clock
        first = sorted(self.personas)[0]
        self.zone_ids = list(zone_ids)
        self.current = {z: (initial or {}).get(z, first) for z in self.zone_ids}
        self.since = {z: clock() for z in self.zone_ids}
        self.arms = {z: {p: _Arm() for p in self.personas} for z in self.zone_ids}
        self.recent_probes = {z: [] for z in self.zone_ids}
        self.switches = {z: 0 for z in self.zone_ids}

    def feasible(self, zone_id: int, persona_name: str) -> bool:
        if self.zone_map is None:
            return True
        capacity = self.zone_map.zones[zone_id].capacity
        if not capacity:
            return True
        need = self.personas[persona_name].requirements
        return all(need.get(k, 0.0) <= capacity.get(k, float("inf")) for k in need)

    def observe(self, event) -> bool:
        if getattr(event, "event", None) != "session_end":
            return False
        zone = event.zone
        if zone not in self.arms or event.persona not in self.personas:
            return False
        reward = session_reward(event.data)
        for arm in self.arms[zone].values():
            arm.n *= self.discount
            arm.total *= self.discount
        arm = self.arms[zone][event.persona]
        arm.n += 1.0
        arm.total += reward
        arm.sessions += 1
        if event.persona == self.current[zone]:
            probes = self.recent_probes[zone]
            probes.append(is_probe_and_leave(event.data))
            del probes[:-self.probe_window]
        return True

    def _ucb(self, zone: int, name: str) -> float:
        arms = self.arms[zone]
        arm = arms[name]
        if arm.n < 1e-9:
            return float("inf")
        total_n = sum(a.n for a in arms.values())
        return arm.total / arm.n + self.exploration * math.sqrt(math.log(max(total_n, 2.0)) / arm.n)

    def mean_reward(self, zone: int, name: str) -> float:
        arm = self.arms[zone][name]
        return arm.total / arm.n if arm.n > 1e-9 else 0.0

    def recommend(self, zone: int, now: float = None) -> dict:
        now = self.clock() if now is None else now
        current = self.current[zone]
        candidates = [p for p in sorted(self.personas) if self.feasible(zone, p)]
        if not candidates:
            return {"persona": current, "switch": False, "reason": "no feasible persona"}
        if current not in candidates:
            best = max(candidates, key=lambda p: self._ucb(zone, p))
            return {"persona": best, "switch": True, "reason": "current persona no longer feasible"}

        probes = self.recent_probes[zone]
        fingerprinted = len(probes) >= min(self.probe_window, 10) and sum(probes) / len(probes) >= self.probe_switch_ratio
        held = now - self.since[zone] >= self.min_hold_seconds
        enough = self.arms[zone][current].sessions >= self.min_sessions_per_persona
        if not fingerprinted and not (held and enough):
            return {"persona": current, "switch": False, "reason": "holding"}

        pool = [p for p in candidates if p != current] if fingerprinted else candidates
        if not pool:
            return {"persona": current, "switch": False, "reason": "no alternative"}
        best = max(pool, key=lambda p: self._ucb(zone, p))
        if best == current:
            return {"persona": current, "switch": False, "reason": "current is best"}
        return {"persona": best, "switch": True, "reason": "fingerprinting suspected" if fingerprinted else "better estimate"}

    def apply(self, manager, now: float = None) -> list:
        now = self.clock() if now is None else now
        changes = []
        for zone in self.zone_ids:
            rec = self.recommend(zone, now)
            if rec["switch"]:
                manager.set_persona(zone, rec["persona"])
                changes.append({"zone": zone, "from": self.current[zone], "to": rec["persona"], "reason": rec["reason"]})
                self.current[zone] = rec["persona"]
                self.since[zone] = now
                self.recent_probes[zone] = []
                self.switches[zone] += 1
        return changes

    def state(self) -> list:
        return [
            {"zone": z, "persona": self.current[z], "switches": self.switches[z],
             "estimates": {p: round(self.mean_reward(z, p), 3) for p in self.personas},
             "sessions": {p: self.arms[z][p].sessions for p in self.personas}}
            for z in self.zone_ids
        ]
