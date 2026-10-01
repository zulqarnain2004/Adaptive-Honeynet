import csv
import io
import ipaddress
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

STIX_NAMESPACE = uuid.UUID("5f9b7c1e-2d34-4c6a-9a11-0adf00d1e5ce")
STIX_IP_PATTERN = re.compile(r"ipv4-addr:value\s*(?:=|ISSUBSET)\s*'([^']+)'", re.IGNORECASE)
TAXII_ACCEPT = "application/taxii+json;version=2.1"


class FeedError(RuntimeError):
    pass


@dataclass
class Indicator:
    value: str
    source: str
    confidence: int = 50
    first_seen: float = 0.0
    expires: float = float("inf")
    tags: tuple = ()
    stix_id: str = ""

    @property
    def network(self):
        return ipaddress.ip_network(self.value, strict=False)


def _parse_iso(value, default):
    if not value:
        return default
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return default


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parse_stix_bundle(bundle: dict, source: str, now: float = None) -> list:
    now = time.time() if now is None else now
    objects = bundle.get("objects", []) if isinstance(bundle, dict) else []
    out = []
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("type") != "indicator" or obj.get("revoked"):
            continue
        pattern = obj.get("pattern", "")
        values = STIX_IP_PATTERN.findall(pattern)
        if not values:
            continue
        valid_from = _parse_iso(obj.get("valid_from") or obj.get("created"), now)
        valid_until = _parse_iso(obj.get("valid_until"), float("inf"))
        confidence = int(obj.get("confidence", 50))
        tags = tuple(obj.get("labels", []) or obj.get("indicator_types", []) or [])
        for value in values:
            out.append(Indicator(value=value, source=source, confidence=max(0, min(100, confidence)),
                                 first_seen=valid_from, expires=valid_until, tags=tags, stix_id=obj.get("id", "")))
    return out


def parse_plain_list(text: str, source: str, confidence: int = 50, ttl_seconds: float = 7 * 86400, now: float = None) -> list:
    now = time.time() if now is None else now
    out = []
    for line in text.splitlines():
        token = line.split("#", 1)[0].split(";", 1)[0].strip().split()
        if not token:
            continue
        try:
            ipaddress.ip_network(token[0], strict=False)
        except ValueError:
            continue
        out.append(Indicator(value=token[0], source=source, confidence=confidence, first_seen=now, expires=now + ttl_seconds))
    return out


def parse_csv_feed(text: str, source: str, ip_column: str = "ipAddress", confidence_column: str = "abuseConfidenceScore",
                   ttl_seconds: float = 7 * 86400, now: float = None) -> list:
    now = time.time() if now is None else now
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or ip_column not in reader.fieldnames:
        raise FeedError(f"csv feed has no column {ip_column!r}; columns: {reader.fieldnames}")
    out = []
    for row in reader:
        raw = (row.get(ip_column) or "").strip()
        try:
            ipaddress.ip_network(raw, strict=False)
        except ValueError:
            continue
        try:
            confidence = int(float(row.get(confidence_column, 50) or 50))
        except ValueError:
            confidence = 50
        out.append(Indicator(value=raw, source=source, confidence=max(0, min(100, confidence)),
                             first_seen=now, expires=now + ttl_seconds))
    return out


def parse_otx_pulses(payload: dict, source: str = "otx", now: float = None) -> list:
    now = time.time() if now is None else now
    pulses = payload.get("results", []) if isinstance(payload, dict) else []
    out = []
    for pulse in pulses:
        tags = tuple(pulse.get("tags", []))
        for ind in pulse.get("indicators", []):
            if str(ind.get("type", "")).lower() not in ("ipv4", "cidr"):
                continue
            expires = _parse_iso(ind.get("expiration"), now + 30 * 86400)
            out.append(Indicator(value=ind.get("indicator", ""), source=source, confidence=60, first_seen=now,
                                 expires=expires, tags=tags))
    return out


@dataclass
class StorePolicy:
    protected_networks: list = field(default_factory=list)
    allowlist: list = field(default_factory=list)
    min_prefix: int = 16
    allow_private: bool = False
    max_indicators: int = 500_000
    default_ttl_seconds: float = 30 * 86400
    max_ttl_seconds: float = 90 * 86400

    def __post_init__(self):
        self.protected_networks = [ipaddress.ip_network(n, strict=False) for n in self.protected_networks]
        self.allowlist = [ipaddress.ip_network(n, strict=False) for n in self.allowlist]


class IndicatorStore:
    def __init__(self, policy: StorePolicy = None, clock=time.time):
        self.policy = policy or StorePolicy()
        self.clock = clock
        self._exact = {}
        self._cidr = {}
        self.rejected = {}

    def _reject(self, reason: str):
        self.rejected[reason] = self.rejected.get(reason, 0) + 1
        return False

    def _validate(self, ind: Indicator):
        try:
            net = ipaddress.ip_network(ind.value, strict=False)
        except ValueError:
            return self._reject("malformed"), None
        if net.version != 4:
            return self._reject("not_ipv4"), None
        if net.prefixlen < self.policy.min_prefix:
            return self._reject("prefix_too_broad"), None
        if not self.policy.allow_private and (net.is_private or net.is_loopback or net.is_multicast
                                              or net.is_link_local or net.is_reserved or net.is_unspecified):
            return self._reject("non_public_address"), None
        for protected in self.policy.protected_networks + self.policy.allowlist:
            if net.overlaps(protected):
                return self._reject("overlaps_protected_or_allowlisted"), None
        return True, net

    def __len__(self) -> int:
        return len(self._exact) + sum(len(v) for v in self._cidr.values())

    def add(self, ind: Indicator) -> bool:
        ok, net = self._validate(ind)
        if not ok:
            return False
        now = self.clock()
        expires = ind.expires
        if expires == float("inf"):
            expires = now + self.policy.default_ttl_seconds
        expires = min(expires, now + self.policy.max_ttl_seconds)
        ind = Indicator(ind.value, ind.source, ind.confidence, ind.first_seen, expires, tuple(ind.tags), ind.stix_id)
        key = int(net.network_address)
        table = self._exact if net.prefixlen == 32 else self._cidr.setdefault(net.prefixlen, {})
        existing = table.get(key)
        if existing is not None:
            existing.confidence = max(existing.confidence, ind.confidence)
            existing.expires = max(existing.expires, ind.expires)
            existing.tags = tuple(sorted(set(existing.tags) | set(ind.tags)))
            if ind.source not in existing.source.split("+"):
                existing.source = existing.source + "+" + ind.source
            return True
        if len(self) >= self.policy.max_indicators:
            self._evict_one()
        stored = Indicator(value=str(net), source=ind.source, confidence=ind.confidence, first_seen=ind.first_seen,
                           expires=ind.expires, tags=tuple(ind.tags), stix_id=ind.stix_id)
        table[key] = stored
        return True

    def add_many(self, indicators: list) -> dict:
        added = sum(1 for i in indicators if self.add(i))
        return {"received": len(indicators), "added": added, "rejected": len(indicators) - added}

    def _evict_one(self):
        worst, worst_table, worst_key = None, None, None
        for table in [self._exact, *self._cidr.values()]:
            for key, ind in table.items():
                if worst is None or (ind.confidence, ind.first_seen) < (worst.confidence, worst.first_seen):
                    worst, worst_table, worst_key = ind, table, key
        if worst is not None:
            del worst_table[worst_key]

    def purge(self) -> int:
        now = self.clock()
        removed = 0
        for table in [self._exact, *self._cidr.values()]:
            for key in [k for k, v in table.items() if v.expires <= now]:
                del table[key]
                removed += 1
        self._cidr = {k: v for k, v in self._cidr.items() if v}
        return removed

    def lookup(self, ip: str) -> list:
        try:
            addr = ipaddress.ip_address(str(ip).strip())
        except ValueError:
            return []
        if addr.version != 4:
            return []
        value = int(addr)
        now = self.clock()
        matches = []
        hit = self._exact.get(value)
        if hit is not None and hit.expires > now:
            matches.append(hit)
        for plen, table in self._cidr.items():
            mask = (0xFFFFFFFF << (32 - plen)) & 0xFFFFFFFF
            hit = table.get(value & mask)
            if hit is not None and hit.expires > now:
                matches.append(hit)
        return matches

    def all_indicators(self) -> list:
        return list(self._exact.values()) + [i for t in self._cidr.values() for i in t.values()]


class ThreatIntelEnricher:
    def __init__(self, store: IndicatorStore, min_confidence: int = 50):
        self.store = store
        self.min_confidence = min_confidence

    def enrich(self, source_ip) -> dict:
        if source_ip is None:
            return {"matched": False}
        matches = [m for m in self.store.lookup(source_ip) if m.confidence >= self.min_confidence]
        if not matches:
            return {"matched": False}
        return {
            "matched": True, "max_confidence": max(m.confidence for m in matches),
            "sources": sorted({s for m in matches for s in m.source.split("+")}),
            "tags": sorted({t for m in matches for t in m.tags}), "indicators": len(matches),
        }


class HoneypotObservations:
    def __init__(self, protected_networks=(), clock=time.time):
        self.protected = [ipaddress.ip_network(n, strict=False) for n in protected_networks]
        self.clock = clock
        self._seen = {}

    def record(self, ip: str, tag: str = "malicious-activity", ts: float = None) -> bool:
        try:
            addr = ipaddress.ip_address(str(ip).strip())
        except ValueError:
            return False
        if addr.version != 4 or addr.is_private or addr.is_loopback or addr.is_multicast or addr.is_reserved \
                or addr.is_link_local or addr.is_unspecified:
            return False
        if any(addr in n for n in self.protected):
            return False
        ts = self.clock() if ts is None else ts
        entry = self._seen.setdefault(str(addr), {"first": ts, "last": ts, "count": 0, "tags": set()})
        entry["first"], entry["last"] = min(entry["first"], ts), max(entry["last"], ts)
        entry["count"] += 1
        entry["tags"].add(tag)
        return True

    def ingest_redirect_audit(self, audit: list, tag: str = "redirected-to-honeypot") -> int:
        return sum(1 for e in audit if e.get("success") and self.record(e.get("source", ""), tag))

    def observations(self, min_events: int = 3) -> list:
        return [{"ip": ip, **{k: (sorted(v) if isinstance(v, set) else v) for k, v in e.items()}}
                for ip, e in sorted(self._seen.items()) if e["count"] >= min_events]


def build_stix_bundle(observations: list, producer: str = "adaptive-deception-mesh", valid_days: int = 30,
                      now: float = None) -> dict:
    now = time.time() if now is None else now
    identity_id = f"identity--{uuid.uuid5(STIX_NAMESPACE, producer)}"
    created = _iso(now)
    objects = [{
        "type": "identity", "spec_version": "2.1", "id": identity_id, "created": created, "modified": created,
        "name": producer, "identity_class": "system",
    }]
    for obs in observations:
        ip = obs["ip"]
        confidence = min(95, 40 + 5 * int(obs.get("count", 1)))
        objects.append({
            "type": "indicator", "spec_version": "2.1", "id": f"indicator--{uuid.uuid5(STIX_NAMESPACE, producer + ip)}",
            "created": created, "modified": created, "created_by_ref": identity_id,
            "name": f"Honeypot observed source {ip}", "indicator_types": ["malicious-activity"],
            "pattern": f"[ipv4-addr:value = '{ip}']", "pattern_type": "stix",
            "valid_from": _iso(obs.get("first", now)), "valid_until": _iso(now + valid_days * 86400),
            "confidence": confidence, "labels": list(obs.get("tags", [])),
        })
    return {"type": "bundle", "id": f"bundle--{uuid.uuid5(STIX_NAMESPACE, producer + created + str(len(objects)))}", "objects": objects}


def default_http(method: str, url: str, headers: dict, body: bytes = None, timeout: float = 15.0):
    import urllib.request

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode() or "{}")


class TaxiiClient:
    def __init__(self, base_url: str, api_root: str, collection_id: str, token: str = None, http=default_http,
                 allow_http: bool = False, max_objects: int = 50_000, page_size: int = 1000, max_pages: int = 100):
        if not base_url.startswith("https://") and not allow_http:
            raise FeedError("TAXII base url must use https")
        self.base = base_url.rstrip("/")
        self.api_root = api_root.strip("/")
        self.collection_id = collection_id
        self.token = token
        self.http = http
        self.max_objects = max_objects
        self.page_size = page_size
        self.max_pages = max_pages

    def _headers(self, content_type: bool = False) -> dict:
        headers = {"Accept": TAXII_ACCEPT}
        if content_type:
            headers["Content-Type"] = TAXII_ACCEPT
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _objects_url(self) -> str:
        return f"{self.base}/{self.api_root}/collections/{self.collection_id}/objects/"

    def fetch_objects(self, added_after: str = None) -> list:
        objects, next_token = [], None
        for _ in range(self.max_pages):
            params = [f"limit={self.page_size}"]
            if added_after:
                params.append(f"added_after={added_after}")
            if next_token:
                params.append(f"next={next_token}")
            try:
                status, payload = self.http("GET", self._objects_url() + "?" + "&".join(params), self._headers())
            except Exception as exc:
                raise FeedError(f"TAXII request failed: {exc}") from exc
            if status != 200:
                raise FeedError(f"TAXII server returned {status}")
            objects.extend(payload.get("objects", []))
            if len(objects) >= self.max_objects:
                return objects[:self.max_objects]
            if not payload.get("more"):
                return objects
            next_token = payload.get("next")
            if not next_token:
                return objects
        return objects

    def push_bundle(self, bundle: dict) -> dict:
        body = json.dumps({"objects": bundle["objects"]}).encode()
        try:
            status, payload = self.http("POST", self._objects_url(), self._headers(content_type=True), body)
        except Exception as exc:
            raise FeedError(f"TAXII publish failed: {exc}") from exc
        if status not in (200, 201, 202):
            raise FeedError(f"TAXII server returned {status}")
        return payload


class FeedManager:
    def __init__(self, store: IndicatorStore, clock=time.time):
        self.store = store
        self.clock = clock
        self.feeds = {}
        self.status = {}

    def add_feed(self, name: str, fetch, parse):
        self.feeds[name] = (fetch, parse)

    def refresh(self) -> dict:
        for name, (fetch, parse) in self.feeds.items():
            try:
                indicators = parse(fetch(), name)
                self.status[name] = {"ok": True, "ts": self.clock(), **self.store.add_many(indicators)}
            except Exception as exc:
                self.status[name] = {"ok": False, "ts": self.clock(), "error": str(exc)}
        self.store.purge()
        return dict(self.status)
