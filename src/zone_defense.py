import time
from collections import Counter, deque
from dataclasses import dataclass, field

from src.enforcement import EnforcementError, UnsafeTargetError

NORMAL = "normal"
DISTRIBUTED = "distributed_attack"


@dataclass
class ZoneDefenseConfig:
    window_seconds: float = 60.0
    distinct_source_threshold: int = 20
    flagged_flow_threshold: int = 500
    exit_fraction: float = 0.5
    cooldown_seconds: float = 120.0
    limit_ttl_seconds: int = 600
    refresh_seconds: float = 240.0
    retry_seconds: float = 30.0


@dataclass
class _ZoneState:
    events: deque = field(default_factory=deque)
    state: str = NORMAL
    entered_at: float = None
    quiet_since: float = None
    last_limit_at: float = None
    limited: list = field(default_factory=list)
    last_error: str = None
    entries: int = 0


class ZoneDefense:
    def __init__(self, zone_map, enforcer, config: ZoneDefenseConfig = None, bus=None, clock=time.time):
        self.zone_map = zone_map
        self.enforcer = enforcer
        self.config = config or ZoneDefenseConfig()
        self.bus = bus
        self.clock = clock
        self._zones = {zid: _ZoneState() for zid in zone_map.zones}

    def _publish(self, topic: str, payload: dict):
        if self.bus is not None:
            self.bus.publish(topic, payload)

    def _window_stats(self, st: _ZoneState, now: float) -> tuple:
        horizon = now - self.config.window_seconds
        while st.events and st.events[0][0] < horizon:
            st.events.popleft()
        return len({s for _, s in st.events}), len(st.events)

    def _apply_limits(self, zone_id: int, st: _ZoneState, now: float):
        limited = []
        errors = []
        for net in self.zone_map.zone_networks(zone_id):
            try:
                self.enforcer.limit_destination(str(net), ttl=self.config.limit_ttl_seconds)
                limited.append(str(net))
            except (UnsafeTargetError, EnforcementError) as exc:
                errors.append(str(exc))
        st.limited = limited
        st.last_limit_at = now
        st.last_error = "; ".join(errors) if errors else None

    def _remove_limits(self, st: _ZoneState):
        for net in st.limited:
            try:
                self.enforcer.unlimit_destination(net)
            except (UnsafeTargetError, EnforcementError):
                pass
        st.limited = []

    def record(self, zone_id, source, ts: float = None) -> dict:
        if zone_id is None or int(zone_id) not in self._zones:
            return {"state": None}
        zone_id = int(zone_id)
        st = self._zones[zone_id]
        now = self.clock() if ts is None else float(ts)
        st.events.append((now, str(source)))
        return self._evaluate(zone_id, st, now)

    def tick(self, now: float = None) -> dict:
        now = self.clock() if now is None else float(now)
        return {zid: self._evaluate(zid, st, now)["state"] for zid, st in self._zones.items()}

    def _evaluate(self, zone_id: int, st: _ZoneState, now: float) -> dict:
        cfg = self.config
        distinct, flows = self._window_stats(st, now)
        over = distinct >= cfg.distinct_source_threshold or flows >= cfg.flagged_flow_threshold
        calm = distinct < cfg.exit_fraction * cfg.distinct_source_threshold and flows < cfg.exit_fraction * cfg.flagged_flow_threshold
        event = None
        if st.state == NORMAL and over:
            st.state = DISTRIBUTED
            st.entered_at = now
            st.quiet_since = None
            st.entries += 1
            self._apply_limits(zone_id, st, now)
            event = "entered"
            self._publish("zone.distributed_attack", {"zone": zone_id, "distinct_sources": distinct, "flagged_flows": flows,
                                                      "limited": list(st.limited), "error": st.last_error})
        elif st.state == DISTRIBUTED:
            if over:
                st.quiet_since = None
                needs_retry = not st.limited and now - (st.last_limit_at or 0) >= cfg.retry_seconds
                needs_refresh = st.limited and now - (st.last_limit_at or 0) >= cfg.refresh_seconds
                if needs_retry or needs_refresh:
                    self._apply_limits(zone_id, st, now)
            elif calm:
                if st.quiet_since is None:
                    st.quiet_since = now
                if now - st.quiet_since >= cfg.cooldown_seconds:
                    self._remove_limits(st)
                    st.state = NORMAL
                    st.entered_at = None
                    st.quiet_since = None
                    event = "exited"
                    self._publish("zone.attack_ended", {"zone": zone_id})
            else:
                st.quiet_since = None
        return {"state": st.state, "distinct_sources": distinct, "flagged_flows": flows, "event": event}

    def is_distributed(self, zone_id) -> bool:
        st = self._zones.get(int(zone_id)) if zone_id is not None else None
        return st is not None and st.state == DISTRIBUTED

    def should_skip_per_ip_rules(self, zone_id) -> bool:
        return self.is_distributed(zone_id)

    def status(self, now: float = None) -> list:
        now = self.clock() if now is None else float(now)
        out = []
        for zid, st in self._zones.items():
            distinct, flows = self._window_stats(st, now)
            out.append({"zone": zid, "state": st.state, "distinct_sources": distinct, "flagged_flows": flows,
                        "limited_networks": list(st.limited), "times_entered": st.entries, "last_error": st.last_error})
        return out
