import ipaddress
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from src.decoys import DecoyEvent

TOUCH_EVENTS = {"connect", "request", "command", "client_banner", "ssl_request", "credential_attempt", "malformed_request"}
HOSTILE_SERVICES_THRESHOLD = 2
HOSTILE_REQUESTS_THRESHOLD = 10
HEAD_BYTES = 512


@dataclass
class SourceRecord:
    first_seen: float
    last_seen: float
    events: int = 0
    credential_attempts: int = 0
    requests: int = 0
    services: set = field(default_factory=set)
    ports: set = field(default_factory=set)
    zones: set = field(default_factory=set)
    user_agents: set = field(default_factory=set)
    usernames: set = field(default_factory=set)

    def level(self) -> int:
        if self.credential_attempts > 0 or len(self.services) >= HOSTILE_SERVICES_THRESHOLD \
                or self.requests >= HOSTILE_REQUESTS_THRESHOLD:
            return 2
        return 1


class DecoyIntel:
    def __init__(self, allowlist=(), ttl_seconds: float = 86400.0, max_sources: int = 100_000, clock=time.time):
        self.allowlist = [ipaddress.ip_network(n, strict=False) for n in allowlist]
        self.ttl_seconds = ttl_seconds
        self.max_sources = max_sources
        self.clock = clock
        self._sources = OrderedDict()
        self.ignored = {"allowlisted": 0, "invalid_source": 0, "not_a_touch": 0}

    def _allowed(self, addr) -> bool:
        return any(addr in net for net in self.allowlist)

    def ingest(self, event: DecoyEvent) -> bool:
        if event.event not in TOUCH_EVENTS:
            self.ignored["not_a_touch"] += 1
            return False
        try:
            addr = ipaddress.ip_address(event.src_ip)
        except ValueError:
            self.ignored["invalid_source"] += 1
            return False
        if addr.version != 4:
            self.ignored["invalid_source"] += 1
            return False
        if self._allowed(addr):
            self.ignored["allowlisted"] += 1
            return False
        now = event.ts if event.ts else self.clock()
        record = self._sources.get(event.src_ip)
        if record is None:
            record = SourceRecord(first_seen=now, last_seen=now)
            self._sources[event.src_ip] = record
            while len(self._sources) > self.max_sources:
                self._sources.popitem(last=False)
        record.last_seen = max(record.last_seen, now)
        record.events += 1
        record.services.add(event.service)
        record.ports.add(event.port)
        record.zones.add(event.zone)
        if event.event == "credential_attempt":
            record.credential_attempts += 1
            username = event.data.get("username")
            if username:
                record.usernames.add(str(username))
        if event.event == "request":
            record.requests += 1
            agent = event.data.get("user_agent")
            if agent:
                record.user_agents.add(str(agent))
        self._sources.move_to_end(event.src_ip)
        return True

    def lookup(self, source_ip, now: float = None):
        if source_ip is None:
            return None
        record = self._sources.get(str(source_ip))
        if record is None:
            return None
        now = self.clock() if now is None else now
        if now - record.last_seen > self.ttl_seconds:
            del self._sources[str(source_ip)]
            return None
        return {
            "level": record.level(), "credential_attempts": record.credential_attempts, "events": record.events,
            "services": sorted(record.services), "ports": sorted(record.ports), "zones": sorted(record.zones),
            "first_seen": record.first_seen, "last_seen": record.last_seen, "usernames": sorted(record.usernames)[:10],
        }

    def hostile_sources(self, now: float = None) -> list:
        now = self.clock() if now is None else now
        return [ip for ip, r in self._sources.items() if r.level() == 2 and now - r.last_seen <= self.ttl_seconds]

    def __len__(self) -> int:
        return len(self._sources)


class DecoyEventTailer:
    def __init__(self, path, handler, from_start: bool = True):
        self.path = str(path)
        self.handler = handler
        self._offset = 0 if from_start else (os.path.getsize(self.path) if os.path.exists(self.path) else 0)
        self._inode = None
        self._head = b""
        self._partial = b""
        self.stats = {"lines": 0, "malformed": 0, "rotations": 0}

    def poll(self) -> int:
        try:
            stat = os.stat(self.path)
        except FileNotFoundError:
            return 0
        rotated = self._inode is not None and (stat.st_ino != self._inode or stat.st_size < self._offset)
        if not rotated and self._head and stat.st_size >= len(self._head):
            with open(self.path, "rb") as f:
                rotated = f.read(len(self._head)) != self._head
        if rotated:
            self._offset = 0
            self._partial = b""
            self._head = b""
            self.stats["rotations"] += 1
        self._inode = stat.st_ino
        if stat.st_size == self._offset:
            return 0
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            data = f.read(stat.st_size - self._offset)
            if len(self._head) < HEAD_BYTES:
                f.seek(0)
                self._head = f.read(HEAD_BYTES)
        self._offset += len(data)
        data = self._partial + data
        lines = data.split(b"\n")
        self._partial = lines.pop()
        handled = 0
        for raw in lines:
            if not raw.strip():
                continue
            try:
                event = DecoyEvent.from_json(raw.decode("utf-8"))
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                self.stats["malformed"] += 1
                continue
            self.handler(event)
            handled += 1
            self.stats["lines"] += 1
        return handled


class DecoyEventCollector:
    def __init__(self, intel: DecoyIntel, observations=None, feedback=None):
        self.intel = intel
        self.observations = observations
        self.feedback = feedback
        self.handled = 0

    def handle(self, event: DecoyEvent):
        self.handled += 1
        self.intel.ingest(event)
        if self.observations is not None and event.event in ("credential_attempt", "request", "command"):
            self.observations.record(event.src_ip, f"decoy-{event.service}", ts=event.ts)
        if self.feedback is not None:
            self.feedback(event)


def decoy_flow_indices(flows, decoy_ips) -> list:
    decoys = set(decoy_ips)
    return [i for i, ip in enumerate(flows["dst_ip"].tolist()) if ip in decoys]


def hostile_source_flow_indices(flows, intel: DecoyIntel, now: float = None) -> list:
    hostile = set(intel.hostile_sources(now))
    return [i for i, ip in enumerate(flows["src_ip"].tolist()) if ip in hostile]
