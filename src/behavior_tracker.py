import ipaddress
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class BehaviorConfig:
    windows: tuple = (600.0, 3600.0, 86400.0)
    port_thresholds: tuple = (20, 25, 40)
    host_thresholds: tuple = (10, 12, 25)
    pair_thresholds: tuple = (40, 60, 90)
    one_way_min_flows: tuple = (12, 15, 20)
    one_way_ratio: float = 0.7
    max_entries_per_source: int = 5000
    max_sources: int = 50_000
    recompute_seconds: float = 2.0
    allowlist: tuple = ()


@dataclass
class _SourceState:
    entries: deque = field(default_factory=deque)
    cached: dict = None
    cached_at: float = -1e18
    version: int = 0
    cached_version: int = -1


class SourceBehaviorTracker:
    def __init__(self, config: BehaviorConfig = None, clock=time.time):
        self.config = config or BehaviorConfig()
        if not len(self.config.windows) == len(self.config.port_thresholds) == len(self.config.host_thresholds) \
                == len(self.config.pair_thresholds) == len(self.config.one_way_min_flows):
            raise ValueError("every threshold tuple must have one value per window")
        self.clock = clock
        self._allow = [ipaddress.ip_network(n, strict=False) for n in self.config.allowlist]
        self._sources = OrderedDict()
        self.ignored = 0

    def update(self, source, ts: float, dst_ip, dst_port, one_way: bool = False) -> bool:
        if source is None or dst_ip is None:
            return False
        try:
            addr = ipaddress.ip_address(str(source))
        except ValueError:
            return False
        if any(addr in n for n in self._allow):
            self.ignored += 1
            return False
        key = str(addr)
        state = self._sources.get(key)
        if state is None:
            state = _SourceState()
            self._sources[key] = state
            while len(self._sources) > self.config.max_sources:
                self._sources.popitem(last=False)
        state.entries.append((float(ts), str(dst_ip), int(dst_port or 0), bool(one_way)))
        while len(state.entries) > self.config.max_entries_per_source:
            state.entries.popleft()
        horizon = float(ts) - max(self.config.windows)
        while state.entries and state.entries[0][0] < horizon:
            state.entries.popleft()
        state.version += 1
        self._sources.move_to_end(key)
        return True

    def _compute(self, state: _SourceState, now: float) -> dict:
        cfg = self.config
        rules = []
        windows = []
        for i, window in enumerate(cfg.windows):
            recent = [e for e in state.entries if 0 <= now - e[0] <= window]
            ports_by_host = defaultdict(set)
            hosts_by_port = defaultdict(set)
            pairs = set()
            one_way = 0
            for _, host, port, ow in recent:
                ports_by_host[host].add(port)
                hosts_by_port[port].add(host)
                pairs.add((host, port))
                one_way += 1 if ow else 0
            max_ports = max((len(v) for v in ports_by_host.values()), default=0)
            max_hosts = max((len(v) for v in hosts_by_port.values()), default=0)
            ratio = one_way / len(recent) if recent else 0.0
            info = {"window_seconds": window, "flows": len(recent), "hosts": len(ports_by_host), "pairs": len(pairs),
                    "max_ports_on_one_host": max_ports, "max_hosts_on_one_port": max_hosts, "one_way_ratio": round(ratio, 3)}
            windows.append(info)
            if max_ports >= cfg.port_thresholds[i]:
                rules.append({"rule": "port_sweep", "window": window, "value": max_ports, "threshold": cfg.port_thresholds[i]})
            if max_hosts >= cfg.host_thresholds[i]:
                rules.append({"rule": "host_sweep", "window": window, "value": max_hosts, "threshold": cfg.host_thresholds[i]})
            if len(pairs) >= cfg.pair_thresholds[i]:
                rules.append({"rule": "wide_probing", "window": window, "value": len(pairs), "threshold": cfg.pair_thresholds[i]})
            if len(recent) >= cfg.one_way_min_flows[i] and ratio >= cfg.one_way_ratio:
                rules.append({"rule": "unanswered_probing", "window": window, "value": round(ratio, 3),
                              "threshold": cfg.one_way_ratio})
        shortest = cfg.windows[0]
        slow = bool(rules) and all(r["window"] > shortest for r in rules)
        strong = len({r["rule"] for r in rules}) >= 2 or any(r["value"] >= 2 * r["threshold"] for r in rules if r["rule"] != "unanswered_probing")
        return {
            "suspicious": bool(rules), "rules": rules, "slow": slow,
            "severity": "high" if strong else ("low" if rules else "none"), "windows": windows,
        }

    def assess(self, source, now: float = None) -> dict:
        empty = {"suspicious": False, "rules": [], "slow": False, "severity": "none", "windows": []}
        if source is None:
            return empty
        state = self._sources.get(str(source))
        if state is None:
            return empty
        now = self.clock() if now is None else now
        if state.cached is not None and state.cached_version == state.version and now - state.cached_at < self.config.recompute_seconds:
            return state.cached
        result = self._compute(state, now)
        state.cached, state.cached_at, state.cached_version = result, now, state.version
        return result

    def prune(self, now: float = None) -> int:
        now = self.clock() if now is None else now
        horizon = now - max(self.config.windows)
        stale = [k for k, st in self._sources.items() if not st.entries or st.entries[-1][0] < horizon]
        for key in stale:
            del self._sources[key]
        return len(stale)

    def __len__(self) -> int:
        return len(self._sources)

    def tracked_entries(self) -> int:
        return sum(len(s.entries) for s in self._sources.values())
