import argparse
import ipaddress
import json
import socket
import subprocess
import time
from dataclasses import dataclass, field

from src.remediation_engine import ActionType, Executor, NetworkState

NAT_TABLE = "adm_nat"
FW_TABLE = "adm_fw"
DEFAULT_REDIRECT_TTL = 900
DEFAULT_BLOCK_TTL = 3600
DEFAULT_LIMIT_TTL = 600
DEFAULT_ZONE_LIMIT_RATE = 300
DEFAULT_ZONE_LIMIT_BURST = 100


class EnforcementError(RuntimeError):
    pass


class UnsafeTargetError(ValueError):
    pass


def _network_list(values) -> list:
    return [ipaddress.ip_network(v, strict=False) for v in (values or [])]


def _ipv4(value: str) -> ipaddress.IPv4Address:
    try:
        addr = ipaddress.ip_address(str(value).strip())
    except ValueError as exc:
        raise UnsafeTargetError(f"not an IP address: {value!r}") from exc
    if addr.version != 4:
        raise UnsafeTargetError(f"only IPv4 is supported for enforcement, got {addr}")
    return addr


def default_runner(argv: list, stdin: str = None):
    proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=15)
    return proc.returncode, proc.stdout, proc.stderr


@dataclass
class SafetyPolicy:
    protected_networks: list = field(default_factory=list)
    max_active_redirects: int = 256
    max_active_blocks: int = 1024
    max_active_limits: int = 64

    def __post_init__(self):
        self.protected_networks = _network_list(self.protected_networks)

    def check_target(self, ip: str) -> ipaddress.IPv4Address:
        addr = _ipv4(ip)
        if addr.is_loopback or addr.is_multicast or addr.is_unspecified or addr.is_link_local or addr.is_reserved:
            raise UnsafeTargetError(f"{addr} is a special purpose address")
        if str(addr) == "255.255.255.255":
            raise UnsafeTargetError("broadcast address")
        for net in self.protected_networks:
            if addr in net:
                raise UnsafeTargetError(f"{addr} is inside protected network {net}")
        return addr


def base_ruleset(real_networks=(), mgmt_networks=(), honeypots=(), zone_limit_rate: int = DEFAULT_ZONE_LIMIT_RATE,
                 zone_limit_burst: int = DEFAULT_ZONE_LIMIT_BURST) -> str:
    def elements(values):
        values = [str(v) for v in values]
        return f"elements = {{ {', '.join(values)} }}" if values else ""

    real = elements(_network_list(real_networks))
    mgmt = elements(_network_list(mgmt_networks))
    hps = elements([_ipv4(h) for h in honeypots])
    return f"""add table ip {NAT_TABLE}
delete table ip {NAT_TABLE}
add table inet {FW_TABLE}
delete table inet {FW_TABLE}
table ip {NAT_TABLE} {{
  map redirect_map {{
    type ipv4_addr : ipv4_addr
    flags timeout
  }}
  chain prerouting {{
    type nat hook prerouting priority dstnat; policy accept;
    dnat to ip saddr map @redirect_map
  }}
}}
table inet {FW_TABLE} {{
  set blocked_src {{
    type ipv4_addr
    flags timeout
  }}
  set honeypots {{
    type ipv4_addr
    {hps}
  }}
  set real_nets {{
    type ipv4_addr
    flags interval
    {real}
  }}
  set mgmt_nets {{
    type ipv4_addr
    flags interval
    {mgmt}
  }}
  set isolated {{
    type ipv4_addr
    flags timeout
  }}
  set limited_dst {{
    type ipv4_addr
    flags interval, timeout
  }}
  chain rpf {{
    type filter hook prerouting priority raw; policy accept;
    ip saddr 0.0.0.0 accept
    fib saddr . iif oif missing drop
  }}
  chain input {{
    type filter hook input priority filter; policy accept;
    ip saddr @mgmt_nets accept
    ip saddr @blocked_src drop
  }}
  chain forward {{
    type filter hook forward priority filter; policy accept;
    ip saddr @mgmt_nets ip daddr @isolated accept
    ip saddr @isolated ip daddr @mgmt_nets accept
    ip saddr @isolated drop
    ip daddr @isolated drop
    ct state invalid drop
    ip saddr @blocked_src drop
    ip daddr @limited_dst ip saddr != @mgmt_nets ct state new meter dst_new_conn {{ ip daddr timeout 60s limit rate over {int(zone_limit_rate)}/second burst {int(zone_limit_burst)} packets }} drop
    ip saddr @honeypots ip daddr @real_nets drop
    ip daddr @honeypots ip saddr @real_nets drop
    ip saddr @honeypots ct state new drop
  }}
}}
"""


class NftablesEnforcer:
    def __init__(self, dry_run: bool = True, runner=None, safety: SafetyPolicy = None,
                 clock=time.monotonic, real_networks=(), mgmt_networks=(), honeypots=(),
                 zone_limit_rate: int = DEFAULT_ZONE_LIMIT_RATE, zone_limit_burst: int = DEFAULT_ZONE_LIMIT_BURST):
        self.dry_run = dry_run
        self.runner = runner or default_runner
        self.safety = safety or SafetyPolicy(protected_networks=list(mgmt_networks))
        self.clock = clock
        self.real_networks = list(real_networks)
        self.mgmt_networks = list(mgmt_networks)
        self.honeypots = set(str(_ipv4(h)) for h in honeypots)
        self.redirects = {}
        self.blocked = {}
        self.isolated = {}
        self.limited = {}
        self.zone_limit_rate = zone_limit_rate
        self.zone_limit_burst = zone_limit_burst
        self.history = []

    def _run(self, op: str, script: str, tolerate_failure: bool = False) -> bool:
        entry = {"op": op, "script": script, "applied": False, "dry_run": self.dry_run, "ok": True}
        if not self.dry_run:
            code, out, err = self.runner(["nft", "-f", "-"], script)
            entry["applied"] = True
            entry["ok"] = code == 0
            entry["stderr"] = err
            if code != 0 and not tolerate_failure:
                self.history.append(entry)
                raise EnforcementError(f"nft failed for {op}: {err.strip()}")
        self.history.append(entry)
        return entry["ok"]

    def _expire_state(self):
        now = self.clock()
        for table in (self.redirects, self.blocked, self.isolated, self.limited):
            for key in [k for k, v in table.items() if v["expires"] <= now]:
                del table[key]

    def install_base(self) -> str:
        script = base_ruleset(self.real_networks, self.mgmt_networks, sorted(self.honeypots),
                              self.zone_limit_rate, self.zone_limit_burst)
        self._run("install_base", script)
        self.redirects.clear()
        self.blocked.clear()
        self.isolated.clear()
        self.limited.clear()
        return script

    def flush(self):
        script = f"add table ip {NAT_TABLE}\ndelete table ip {NAT_TABLE}\nadd table inet {FW_TABLE}\ndelete table inet {FW_TABLE}\n"
        self._run("flush", script)
        self.redirects.clear()
        self.blocked.clear()
        self.isolated.clear()
        self.limited.clear()

    def register_honeypot(self, honeypot_ip: str):
        addr = str(_ipv4(honeypot_ip))
        if addr not in self.honeypots:
            self._run("register_honeypot", f"add element inet {FW_TABLE} honeypots {{ {addr} }}\n")
            self.honeypots.add(addr)

    def redirect(self, source_ip: str, honeypot_ip: str, ttl: int = DEFAULT_REDIRECT_TTL) -> dict:
        self._expire_state()
        source = str(self.safety.check_target(source_ip))
        honeypot = str(_ipv4(honeypot_ip))
        if source == honeypot:
            raise UnsafeTargetError("source and honeypot are the same address")
        if honeypot not in self.honeypots:
            raise UnsafeTargetError(f"{honeypot} is not a registered honeypot")
        if source in self.honeypots:
            raise UnsafeTargetError("refusing to redirect traffic from a honeypot")
        if source not in self.redirects and len(self.redirects) >= self.safety.max_active_redirects:
            raise UnsafeTargetError(f"active redirect cap reached ({self.safety.max_active_redirects})")

        if source in self.redirects:
            self._run("redirect_refresh_delete", f"delete element ip {NAT_TABLE} redirect_map {{ {source} }}\n", tolerate_failure=True)
        self._run("redirect", f"add element ip {NAT_TABLE} redirect_map {{ {source} timeout {int(ttl)}s : {honeypot} }}\n")
        self.redirects[source] = {"honeypot": honeypot, "expires": self.clock() + ttl, "ttl": int(ttl)}
        return {"source": source, "honeypot": honeypot, "ttl": int(ttl)}

    def unredirect(self, source_ip: str) -> bool:
        source = str(_ipv4(source_ip))
        if source not in self.redirects:
            return False
        self._run("unredirect", f"delete element ip {NAT_TABLE} redirect_map {{ {source} }}\n", tolerate_failure=True)
        del self.redirects[source]
        return True

    def block(self, ip: str, ttl: int = DEFAULT_BLOCK_TTL) -> dict:
        self._expire_state()
        target = str(self.safety.check_target(ip))
        if target in self.honeypots:
            raise UnsafeTargetError("refusing to block a honeypot address")
        if target not in self.blocked and len(self.blocked) >= self.safety.max_active_blocks:
            raise UnsafeTargetError(f"active block cap reached ({self.safety.max_active_blocks})")
        if target in self.blocked:
            self._run("block_refresh_delete", f"delete element inet {FW_TABLE} blocked_src {{ {target} }}\n", tolerate_failure=True)
        self._run("block", f"add element inet {FW_TABLE} blocked_src {{ {target} timeout {int(ttl)}s }}\n")
        self.blocked[target] = {"expires": self.clock() + ttl, "ttl": int(ttl)}
        return {"ip": target, "ttl": int(ttl)}

    def unblock(self, ip: str) -> bool:
        target = str(_ipv4(ip))
        if target not in self.blocked:
            return False
        self._run("unblock", f"delete element inet {FW_TABLE} blocked_src {{ {target} }}\n", tolerate_failure=True)
        del self.blocked[target]
        return True

    def isolate(self, ip: str, ttl: int = DEFAULT_BLOCK_TTL) -> dict:
        self._expire_state()
        target = str(self.safety.check_target(ip))
        if target in self.isolated:
            self._run("isolate_refresh_delete", f"delete element inet {FW_TABLE} isolated {{ {target} }}\n", tolerate_failure=True)
        self._run("isolate", f"add element inet {FW_TABLE} isolated {{ {target} timeout {int(ttl)}s }}\n")
        self.isolated[target] = {"expires": self.clock() + ttl, "ttl": int(ttl)}
        return {"ip": target, "ttl": int(ttl)}

    def release(self, ip: str) -> bool:
        target = str(_ipv4(ip))
        if target not in self.isolated:
            return False
        self._run("release", f"delete element inet {FW_TABLE} isolated {{ {target} }}\n", tolerate_failure=True)
        del self.isolated[target]
        return True

    def limit_destination(self, network: str, ttl: int = DEFAULT_LIMIT_TTL) -> dict:
        self._expire_state()
        try:
            net = ipaddress.ip_network(str(network).strip(), strict=False)
        except ValueError as exc:
            raise UnsafeTargetError(f"not a network: {network!r}") from exc
        if net.version != 4:
            raise UnsafeTargetError("only IPv4 is supported for enforcement")
        if net.prefixlen < 8:
            raise UnsafeTargetError(f"{net} is too broad to rate limit")
        for protected in self.safety.protected_networks:
            if net.overlaps(protected):
                raise UnsafeTargetError(f"{net} overlaps protected network {protected}")
        for honeypot in self.honeypots:
            if ipaddress.ip_address(honeypot) in net:
                raise UnsafeTargetError(f"{net} contains honeypot {honeypot}")
        key = str(net)
        if key not in self.limited and len(self.limited) >= self.safety.max_active_limits:
            raise UnsafeTargetError(f"active limit cap reached ({self.safety.max_active_limits})")
        if key in self.limited:
            self._run("limit_refresh_delete", f"delete element inet {FW_TABLE} limited_dst {{ {key} }}\n", tolerate_failure=True)
        self._run("limit", f"add element inet {FW_TABLE} limited_dst {{ {key} timeout {int(ttl)}s }}\n")
        self.limited[key] = {"expires": self.clock() + ttl, "ttl": int(ttl)}
        return {"network": key, "ttl": int(ttl), "rate": self.zone_limit_rate}

    def unlimit_destination(self, network: str) -> bool:
        key = str(ipaddress.ip_network(str(network).strip(), strict=False))
        if key not in self.limited:
            return False
        self._run("unlimit", f"delete element inet {FW_TABLE} limited_dst {{ {key} }}\n", tolerate_failure=True)
        del self.limited[key]
        return True

    def is_limited(self, network: str) -> bool:
        self._expire_state()
        return str(ipaddress.ip_network(str(network).strip(), strict=False)) in self.limited

    def kill_session(self, src_ip: str, dst_ip: str = None) -> bool:
        src = str(self.safety.check_target(src_ip))
        argv = ["conntrack", "-D", "-s", src]
        if dst_ip:
            argv += ["-d", str(_ipv4(dst_ip))]
        entry = {"op": "kill_session", "script": " ".join(argv), "applied": False, "dry_run": self.dry_run, "ok": True}
        if not self.dry_run:
            code, _, err = self.runner(argv, None)
            entry["applied"] = True
            entry["ok"] = code == 0
            entry["stderr"] = err
        self.history.append(entry)
        return entry["ok"]

    def is_redirected(self, source_ip: str) -> bool:
        self._expire_state()
        return str(_ipv4(source_ip)) in self.redirects

    def is_blocked(self, ip: str) -> bool:
        self._expire_state()
        return str(_ipv4(ip)) in self.blocked

    def is_isolated(self, ip: str) -> bool:
        self._expire_state()
        return str(_ipv4(ip)) in self.isolated

    def verify_live(self, kind: str, ip: str) -> bool:
        if self.dry_run:
            return {"redirect": self.is_redirected, "block": self.is_blocked, "isolate": self.is_isolated,
                    "limit": self.is_limited}[kind](ip)
        listing = {
            "redirect": ["nft", "list", "map", "ip", NAT_TABLE, "redirect_map"],
            "block": ["nft", "list", "set", "inet", FW_TABLE, "blocked_src"],
            "isolate": ["nft", "list", "set", "inet", FW_TABLE, "isolated"],
            "limit": ["nft", "list", "set", "inet", FW_TABLE, "limited_dst"],
        }[kind]
        code, out, _ = self.runner(listing, None)
        needle = str(ipaddress.ip_network(str(ip), strict=False)) if kind == "limit" else str(_ipv4(ip))
        return code == 0 and needle in out

    def last_script(self) -> str:
        return self.history[-1]["script"] if self.history else ""


class TcpHealthCheck:
    def __init__(self, ports, timeout: float = 1.0, cache_seconds: float = 5.0, clock=time.monotonic, connect=None):
        self.ports = list(ports)
        self.timeout = timeout
        self.cache_seconds = cache_seconds
        self.clock = clock
        self.connect = connect or self._connect
        self._cache = {}

    @staticmethod
    def _connect(host: str, port: int, timeout: float) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def __call__(self, decoy_ip: str) -> bool:
        now = self.clock()
        cached = self._cache.get(decoy_ip)
        if cached is not None and now - cached[1] < self.cache_seconds:
            return cached[0]
        ok = any(self.connect(decoy_ip, port, self.timeout) for port in self.ports)
        self._cache[decoy_ip] = (ok, now)
        return ok


class RedirectController:
    def __init__(self, enforcer: NftablesEnforcer, zone_honeypots: dict = None, redirect_ttl: int = DEFAULT_REDIRECT_TTL,
                 zone_map=None, health_check=None, require_verified: bool = True):
        if zone_honeypots is None and zone_map is None:
            raise ValueError("zone_honeypots or zone_map is required")
        self.enforcer = enforcer
        if zone_map is not None:
            zone_honeypots = {z.zone_id: z.decoy_ip for z in zone_map.zones.values()}
        self.zone_map = zone_map
        self.zone_honeypots = {int(z): str(_ipv4(ip)) for z, ip in zone_honeypots.items()}
        self.redirect_ttl = redirect_ttl
        self.health_check = health_check
        self.require_verified = require_verified
        for ip in self.zone_honeypots.values():
            enforcer.register_honeypot(ip)
        self.audit = []

    def _log(self, event: dict) -> dict:
        self.audit.append(event)
        if len(self.audit) > 5000:
            del self.audit[:1000]
        return event

    def redirect(self, source_ip: str, zone, verified=None) -> dict:
        if zone is None:
            return self._log({"success": False, "reason": "target zone unknown", "source": source_ip})
        if self.require_verified and verified is not True:
            return self._log({"success": False, "reason": "source_not_verified", "source": source_ip, "zone": zone})
        honeypot = self.zone_honeypots.get(int(zone))
        if honeypot is None:
            return self._log({"success": False, "reason": f"no honeypot configured for zone {zone}", "source": source_ip})
        if self.health_check is not None and not self.health_check(honeypot):
            return self._log({"success": False, "reason": "decoy_unreachable", "source": source_ip, "zone": zone,
                              "honeypot": honeypot})
        try:
            info = self.enforcer.redirect(source_ip, honeypot, ttl=self.redirect_ttl)
            verified_rule = self.enforcer.verify_live("redirect", info["source"])
        except UnsafeTargetError as exc:
            return self._log({"success": False, "reason": str(exc), "source": source_ip, "zone": zone})
        except EnforcementError as exc:
            return self._log({"success": False, "reason": str(exc), "source": source_ip, "zone": zone})
        return self._log({
            "success": True, "verified": verified_rule, "source_verified": bool(verified), "source": info["source"],
            "honeypot": honeypot, "zone": int(zone), "ttl": info["ttl"], "dry_run": self.enforcer.dry_run,
        })

    def on_honeypot_moved(self, old_zone: int, new_zone: int) -> list:
        old_ip = self.zone_honeypots.get(int(old_zone))
        results = []
        for source, entry in list(self.enforcer.redirects.items()):
            if entry["honeypot"] == old_ip:
                remaining = max(1, int(entry["expires"] - self.enforcer.clock()))
                honeypot = self.zone_honeypots.get(int(new_zone))
                if honeypot is None:
                    results.append(self._log({"success": False, "reason": f"no honeypot for zone {new_zone}", "source": source}))
                    continue
                try:
                    self.enforcer.redirect(source, honeypot, ttl=remaining)
                    results.append(self._log({"success": True, "source": source, "honeypot": honeypot, "moved_from": int(old_zone)}))
                except (UnsafeTargetError, EnforcementError) as exc:
                    results.append(self._log({"success": False, "reason": str(exc), "source": source}))
        return results

    def release(self, source_ip: str) -> bool:
        return self.enforcer.unredirect(source_ip)


class NftExecutor(Executor):
    def __init__(self, enforcer: NftablesEnforcer, node_ips: dict = None, network_state: NetworkState = None,
                 block_ttl: int = DEFAULT_BLOCK_TTL):
        self.enforcer = enforcer
        self.node_ips = dict(node_ips or {})
        self.state = network_state or NetworkState()
        self.block_ttl = block_ttl

    def _resolve(self, node_id: str) -> str:
        return self.node_ips.get(node_id, node_id)

    def isolate_node(self, node_id: str) -> bool:
        try:
            info = self.enforcer.isolate(self._resolve(node_id), ttl=self.block_ttl)
        except (UnsafeTargetError, EnforcementError):
            return False
        if self.enforcer.verify_live("isolate", info["ip"]):
            self.state.isolated_nodes.add(node_id)
            return True
        return False

    def kill_session(self, session_id: str) -> bool:
        src, _, dst = str(session_id).partition(">")
        try:
            ok = self.enforcer.kill_session(src, dst or None)
        except (UnsafeTargetError, EnforcementError):
            return False
        if ok:
            self.state.killed_sessions.add(session_id)
        return ok

    def block_ip(self, ip: str) -> bool:
        try:
            info = self.enforcer.block(ip, ttl=self.block_ttl)
        except (UnsafeTargetError, EnforcementError):
            return False
        if self.enforcer.verify_live("block", info["ip"]):
            self.state.blocked_ips.add(ip)
            return True
        return False

    def undo(self, action) -> bool:
        target = self._resolve(action.target)
        try:
            if action.action_type == ActionType.ISOLATE_NODE:
                self.state.isolated_nodes.discard(action.target)
                return self.enforcer.release(target)
            if action.action_type == ActionType.BLOCK_IP:
                self.state.blocked_ips.discard(action.target)
                return self.enforcer.unblock(target)
            if action.action_type == ActionType.KILL_SESSION:
                self.state.killed_sessions.discard(action.target)
                return True
        except (UnsafeTargetError, EnforcementError):
            return False
        return False


def _load_config(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install or remove the gateway nftables ruleset")
    parser.add_argument("command", choices=["install", "flush", "print"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    from src.zones import ZoneMap

    config = _load_config(args.config)
    zone_map = ZoneMap.from_config(config)
    enforcer = NftablesEnforcer(
        dry_run=not args.apply, real_networks=[str(n) for n in zone_map.real_networks()] or config.get("real_networks", []),
        mgmt_networks=config.get("mgmt_networks", []), honeypots=zone_map.decoy_ips(),
    )
    if args.command == "flush":
        enforcer.flush()
    else:
        enforcer.install_base()
    print(enforcer.last_script())
    if not args.apply:
        print("dry run: nothing was applied, pass --apply to change the firewall")


if __name__ == "__main__":
    main()
