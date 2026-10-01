import ipaddress
import json
from dataclasses import dataclass, field


class ZoneConfigError(ValueError):
    pass


@dataclass
class Zone:
    zone_id: int
    name: str
    networks: list
    decoy_ip: str
    ports: list = field(default_factory=list)
    protected: bool = False
    capacity: dict = None
    criticality: str = "medium"

    def contains(self, ip) -> bool:
        return any(ip in net for net in self.networks)


class ZoneMap:
    def __init__(self, zones: list):
        if not zones:
            raise ZoneConfigError("at least one zone is required")
        ids = [z.zone_id for z in zones]
        if len(set(ids)) != len(ids):
            raise ZoneConfigError("zone ids must be unique")
        if sorted(ids) != list(range(len(ids))):
            raise ZoneConfigError("zone ids must be consecutive integers starting at 0")
        self.zones = {z.zone_id: z for z in sorted(zones, key=lambda z: z.zone_id)}
        self._validate()
        self._nets = sorted(
            ((net, z.zone_id) for z in self.zones.values() for net in z.networks),
            key=lambda t: -t[0].prefixlen,
        )

    def _validate(self):
        decoys = {}
        for z in self.zones.values():
            try:
                addr = ipaddress.ip_address(z.decoy_ip)
            except ValueError as exc:
                raise ZoneConfigError(f"zone {z.zone_id}: decoy address {z.decoy_ip!r} is not an IP") from exc
            if addr.version != 4:
                raise ZoneConfigError(f"zone {z.zone_id}: only IPv4 decoys are supported")
            if addr in decoys:
                raise ZoneConfigError(f"zone {z.zone_id}: decoy {addr} already used by zone {decoys[addr]}")
            decoys[addr] = z.zone_id
            for port in z.ports:
                if not isinstance(port, int) or not 1 <= port <= 65535:
                    raise ZoneConfigError(f"zone {z.zone_id}: invalid port {port!r}")
            if z.criticality not in ("low", "medium", "high"):
                raise ZoneConfigError(f"zone {z.zone_id}: criticality must be low, medium or high")
        all_nets = [(net, z.zone_id) for z in self.zones.values() for net in z.networks]
        for i, (a, za) in enumerate(all_nets):
            for b, zb in all_nets[i + 1:]:
                if a.overlaps(b):
                    raise ZoneConfigError(f"network {a} of zone {za} overlaps {b} of zone {zb}")
        for addr, zid in decoys.items():
            for net, other in all_nets:
                if addr in net:
                    raise ZoneConfigError(f"decoy {addr} of zone {zid} lies inside real network {net} of zone {other}")

    @classmethod
    def from_config(cls, config: dict) -> "ZoneMap":
        entries = config.get("zones")
        if entries is None and "zone_honeypots" in config:
            entries = [
                {"id": int(k), "name": f"zone{k}", "networks": [], "decoy": v}
                for k, v in sorted(config["zone_honeypots"].items(), key=lambda kv: int(kv[0]))
            ]
        if not entries:
            raise ZoneConfigError("config has no zones")
        zones = []
        for e in entries:
            try:
                nets = [ipaddress.ip_network(n, strict=False) for n in e.get("networks", [])]
            except ValueError as exc:
                raise ZoneConfigError(f"zone {e.get('id')}: {exc}") from exc
            if any(n.version != 4 for n in nets):
                raise ZoneConfigError(f"zone {e.get('id')}: only IPv4 networks are supported")
            zones.append(Zone(
                zone_id=int(e["id"]), name=str(e.get("name", f"zone{e['id']}")), networks=nets,
                decoy_ip=str(e["decoy"]), ports=[int(p) for p in e.get("ports", [])],
                protected=bool(e.get("protected", False)), capacity=dict(e["capacity"]) if e.get("capacity") else None,
                criticality=str(e.get("criticality", "medium")),
            ))
        return cls(zones)

    @classmethod
    def from_file(cls, path) -> "ZoneMap":
        with open(path) as f:
            return cls.from_config(json.load(f))

    def __len__(self) -> int:
        return len(self.zones)

    def zone_of(self, ip):
        try:
            addr = ipaddress.ip_address(str(ip).strip())
        except ValueError:
            return None
        if addr.version != 4:
            return None
        for net, zid in self._nets:
            if addr in net:
                return zid
        return None

    def zone_of_decoy(self, ip):
        for z in self.zones.values():
            if z.decoy_ip == str(ip).strip():
                return z.zone_id
        return None

    def decoy_for(self, zone_id: int) -> str:
        return self.zones[int(zone_id)].decoy_ip

    def decoy_ips(self) -> list:
        return [z.decoy_ip for z in self.zones.values()]

    def real_networks(self) -> list:
        return [n for z in self.zones.values() for n in z.networks]

    def zone_networks(self, zone_id: int) -> list:
        return list(self.zones[int(zone_id)].networks)

    def describe(self) -> list:
        return [
            {"zone": z.zone_id, "name": z.name, "networks": [str(n) for n in z.networks], "decoy": z.decoy_ip,
             "ports": list(z.ports)}
            for z in self.zones.values()
        ]
