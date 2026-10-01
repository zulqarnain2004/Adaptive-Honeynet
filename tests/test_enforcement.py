import json
import shutil
import subprocess

import numpy as np
import pytest

from src.enforcement import (
    EnforcementError, NftExecutor, NftablesEnforcer, RedirectController, SafetyPolicy, UnsafeTargetError,
    base_ruleset, main,
)
from src.remediation_engine import (
    ActionType, AssetCriticality, RemediationEngine, RemediationPolicy,
)

HAS_NFT = shutil.which("nft") is not None
REAL = ["10.10.0.0/24"]
MGMT = ["10.99.0.0/24"]
HPS = {0: "10.20.0.10", 1: "10.20.0.11", 2: "10.20.0.12"}


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _enforcer(**kwargs):
    kwargs.setdefault("real_networks", REAL)
    kwargs.setdefault("mgmt_networks", MGMT)
    kwargs.setdefault("honeypots", list(HPS.values()))
    return NftablesEnforcer(**kwargs)


def _nft_check(script):
    proc = subprocess.run(["nft", "-c", "-f", "-"], input=script, capture_output=True, text=True)
    return proc.returncode, proc.stderr


def _replay(enforcer):
    script = base_ruleset(REAL, MGMT, HPS.values())
    for entry in enforcer.history:
        if entry["op"] in ("install_base", "flush") or not entry["script"].startswith(("add element", "delete element")):
            continue
        script += entry["script"]
    return script


@pytest.mark.skipif(not HAS_NFT, reason="nft binary not available")
def test_base_ruleset_is_valid_nft_syntax():
    code, err = _nft_check(base_ruleset(REAL, MGMT, HPS.values()))
    assert code == 0, err


@pytest.mark.skipif(not HAS_NFT, reason="nft binary not available")
def test_empty_ruleset_and_ruleset_without_optional_lists_are_valid():
    assert _nft_check(base_ruleset())[0] == 0
    assert _nft_check(base_ruleset(REAL))[0] == 0


@pytest.mark.skipif(not HAS_NFT, reason="nft binary not available")
def test_full_operation_sequence_replays_cleanly_through_nft_check():
    enf = _enforcer()
    enf.redirect("10.30.0.5", HPS[0], ttl=600)
    enf.redirect("10.30.0.5", HPS[1], ttl=300)
    enf.block("203.0.113.9")
    enf.isolate("10.10.0.7")
    enf.unredirect("10.30.0.5")
    enf.unblock("203.0.113.9")
    enf.release("10.10.0.7")
    code, err = _nft_check(_replay(enf))
    assert code == 0, err


def test_dry_run_is_default_and_never_calls_runner():
    calls = []
    enf = _enforcer(runner=lambda argv, stdin=None: calls.append(argv) or (0, "", ""))
    assert enf.dry_run is True
    enf.install_base()
    enf.redirect("10.30.0.5", HPS[0])
    enf.block("203.0.113.9")
    enf.kill_session("10.30.0.5", "10.10.0.5")
    assert calls == []
    assert all(entry["applied"] is False for entry in enf.history)


def test_live_mode_sends_scripts_to_nft_on_stdin():
    calls = []

    def runner(argv, stdin=None):
        calls.append((argv, stdin))
        return 0, "", ""

    enf = _enforcer(dry_run=False, runner=runner)
    enf.redirect("10.30.0.5", HPS[0], ttl=120)
    argv, stdin = calls[-1]
    assert argv == ["nft", "-f", "-"]
    assert "10.30.0.5 timeout 120s : 10.20.0.10" in stdin


def test_live_failure_raises_enforcement_error_and_keeps_state_clean():
    enf = _enforcer(dry_run=False, runner=lambda argv, stdin=None: (1, "", "boom"))
    with pytest.raises(EnforcementError, match="boom"):
        enf.redirect("10.30.0.5", HPS[0])
    assert not enf.redirects


def test_redirect_generates_expected_map_element():
    enf = _enforcer()
    info = enf.redirect("10.30.0.5", HPS[1], ttl=900)
    assert info == {"source": "10.30.0.5", "honeypot": "10.20.0.11", "ttl": 900}
    assert enf.last_script() == "add element ip adm_nat redirect_map { 10.30.0.5 timeout 900s : 10.20.0.11 }\n"
    assert enf.is_redirected("10.30.0.5")


@pytest.mark.parametrize("bad", ["127.0.0.1", "0.0.0.0", "224.0.0.1", "169.254.1.1", "255.255.255.255",
                                 "10.99.0.5", "not-an-ip", "2001:db8::1", "10.30.0.5; flush ruleset", "", "1.2.3"])
def test_unsafe_or_malformed_sources_are_rejected(bad):
    enf = _enforcer()
    with pytest.raises(UnsafeTargetError):
        enf.redirect(bad, HPS[0])
    with pytest.raises(UnsafeTargetError):
        enf.block(bad)
    assert enf.history == []


def test_injection_strings_never_reach_generated_scripts():
    enf = _enforcer()
    for payload in ["1.2.3.4 }; flush ruleset; {", "1.2.3.4\nflush ruleset", "$(reboot)"]:
        with pytest.raises(UnsafeTargetError):
            enf.block(payload)
    assert all("flush ruleset" not in e["script"] for e in enf.history)


def test_cannot_redirect_to_unregistered_honeypot_or_from_honeypot_or_to_self():
    enf = _enforcer()
    with pytest.raises(UnsafeTargetError, match="not a registered honeypot"):
        enf.redirect("10.30.0.5", "10.55.0.1")
    with pytest.raises(UnsafeTargetError, match="honeypot"):
        enf.redirect(HPS[1], HPS[0])
    with pytest.raises(UnsafeTargetError):
        enf.block(HPS[0])


def test_protected_networks_cannot_be_blocked_isolated_or_redirected():
    enf = _enforcer(safety=SafetyPolicy(protected_networks=["10.10.0.0/24", "10.99.0.0/24"]))
    for ip in ["10.10.0.5", "10.99.0.1"]:
        with pytest.raises(UnsafeTargetError):
            enf.block(ip)
        with pytest.raises(UnsafeTargetError):
            enf.redirect(ip, HPS[0])


def test_redirect_cap_and_block_cap_enforced_but_refresh_allowed():
    enf = _enforcer(safety=SafetyPolicy(max_active_redirects=2, max_active_blocks=1))
    enf.redirect("10.30.0.1", HPS[0])
    enf.redirect("10.30.0.2", HPS[0])
    with pytest.raises(UnsafeTargetError, match="cap"):
        enf.redirect("10.30.0.3", HPS[0])
    enf.redirect("10.30.0.1", HPS[1])
    enf.block("203.0.113.1")
    with pytest.raises(UnsafeTargetError, match="cap"):
        enf.block("203.0.113.2")


def test_entries_expire_in_python_state_matching_kernel_timeouts():
    clock = _Clock()
    enf = _enforcer(clock=clock)
    enf.redirect("10.30.0.5", HPS[0], ttl=100)
    enf.block("203.0.113.9", ttl=50)
    assert enf.is_redirected("10.30.0.5") and enf.is_blocked("203.0.113.9")
    clock.t = 60
    assert enf.is_redirected("10.30.0.5") and not enf.is_blocked("203.0.113.9")
    clock.t = 101
    assert not enf.is_redirected("10.30.0.5")


def test_expired_entries_free_capacity_under_the_cap():
    clock = _Clock()
    enf = _enforcer(clock=clock, safety=SafetyPolicy(max_active_redirects=1))
    enf.redirect("10.30.0.1", HPS[0], ttl=10)
    clock.t = 20
    enf.redirect("10.30.0.2", HPS[0], ttl=10)
    assert enf.is_redirected("10.30.0.2")


def test_refresh_deletes_then_adds_and_tolerates_missing_delete():
    calls = []

    def runner(argv, stdin=None):
        calls.append(stdin)
        return (1, "", "No such file") if stdin.startswith("delete") else (0, "", "")

    enf = _enforcer(dry_run=False, runner=runner)
    enf.redirect("10.30.0.5", HPS[0])
    enf.redirect("10.30.0.5", HPS[1])
    assert calls[-2].startswith("delete element")
    assert "10.20.0.11" in calls[-1]
    assert enf.redirects["10.30.0.5"]["honeypot"] == "10.20.0.11"


def test_unredirect_unblock_release_are_idempotent():
    enf = _enforcer()
    enf.redirect("10.30.0.5", HPS[0])
    assert enf.unredirect("10.30.0.5") is True
    assert enf.unredirect("10.30.0.5") is False
    enf.block("203.0.113.9")
    assert enf.unblock("203.0.113.9") is True and enf.unblock("203.0.113.9") is False
    enf.isolate("10.10.0.7")
    assert enf.release("10.10.0.7") is True and enf.release("10.10.0.7") is False


def test_kill_session_builds_conntrack_command_and_validates_addresses():
    calls = []
    enf = _enforcer(dry_run=False, runner=lambda argv, stdin=None: calls.append(argv) or (0, "", ""))
    assert enf.kill_session("10.30.0.5", "10.10.0.5") is True
    assert calls[-1] == ["conntrack", "-D", "-s", "10.30.0.5", "-d", "10.10.0.5"]
    with pytest.raises(UnsafeTargetError):
        enf.kill_session("10.30.0.5", "bad")


def test_verify_live_reads_nft_listing_when_not_dry_run():
    def runner(argv, stdin=None):
        if argv[:2] == ["nft", "list"]:
            return 0, "elements = { 10.30.0.5 timeout 900s : 10.20.0.10 }", ""
        return 0, "", ""

    enf = _enforcer(dry_run=False, runner=runner)
    enf.redirect("10.30.0.5", HPS[0])
    assert enf.verify_live("redirect", "10.30.0.5") is True
    assert enf.verify_live("redirect", "10.30.0.6") is False


def test_ruleset_isolates_honeypots_from_real_and_management_paths():
    rules = base_ruleset(REAL, MGMT, HPS.values())
    assert "ip saddr @honeypots ip daddr @real_nets drop" in rules
    assert "ip daddr @honeypots ip saddr @real_nets drop" in rules
    assert "ip saddr @honeypots ct state new drop" in rules
    assert rules.index("ip saddr @mgmt_nets ip daddr @isolated accept") < rules.index("ip daddr @isolated drop")
    assert "10.20.0.10" in rules and "10.10.0.0/24" in rules


def test_redirect_controller_registers_honeypots_and_redirects_by_zone():
    enf = NftablesEnforcer(dry_run=True, real_networks=REAL, mgmt_networks=MGMT)
    controller = RedirectController(enf, HPS)
    assert set(enf.honeypots) == set(HPS.values())
    out = controller.redirect("10.30.0.5", 1, verified=True)
    assert out["success"] and out["honeypot"] == "10.20.0.11" and out["verified"] and out["dry_run"]


def test_redirect_controller_reports_failures_instead_of_raising():
    enf = _enforcer()
    controller = RedirectController(enf, HPS)
    assert controller.redirect("10.30.0.5", 9, verified=True)["success"] is False
    bad = controller.redirect("127.0.0.1", 0, verified=True)
    assert bad["success"] is False and "special purpose" in bad["reason"]
    failing = _enforcer(dry_run=False, runner=lambda argv, stdin=None: (1, "", "denied"))
    assert RedirectController(failing, HPS).redirect("10.30.0.5", 0, verified=True)["success"] is False


def test_active_redirects_follow_the_honeypot_when_it_moves():
    clock = _Clock()
    enf = _enforcer(clock=clock)
    controller = RedirectController(enf, HPS, redirect_ttl=600)
    controller.redirect("10.30.0.5", 0, verified=True)
    controller.redirect("10.30.0.6", 0, verified=True)
    controller.redirect("10.30.0.7", 1, verified=True)
    clock.t = 100
    results = controller.on_honeypot_moved(0, 2)
    assert len(results) == 2 and all(r["success"] for r in results)
    assert enf.redirects["10.30.0.5"]["honeypot"] == HPS[2]
    assert enf.redirects["10.30.0.7"]["honeypot"] == HPS[1]
    assert enf.redirects["10.30.0.5"]["ttl"] == 500


@pytest.mark.skipif(not HAS_NFT, reason="nft binary not available")
def test_controller_flow_with_moves_replays_through_nft_check():
    enf = _enforcer()
    controller = RedirectController(enf, HPS)
    controller.redirect("10.30.0.5", 0, verified=True)
    controller.on_honeypot_moved(0, 1)
    controller.release("10.30.0.5")
    code, err = _nft_check(_replay(enf))
    assert code == 0, err


def test_nft_executor_supports_remediation_engine_end_to_end():
    enf = _enforcer()
    executor = NftExecutor(enf, node_ips={"web-01": "10.10.0.5"})
    engine = RemediationEngine(
        policy=RemediationPolicy(), executor=executor, network_state=executor.state,
    )
    record = engine.handle_event("203.0.113.9", 0.99, AssetCriticality.LOW, "bruteforce")
    assert record.action_type == ActionType.BLOCK_IP and record.executed and record.verified
    assert enf.is_blocked("203.0.113.9")
    assert engine.rollback(record.record_id) is True
    assert not enf.is_blocked("203.0.113.9")


def test_nft_executor_refuses_protected_targets_and_reports_not_executed():
    enf = _enforcer()
    executor = NftExecutor(enf)
    assert executor.block_ip("10.99.0.5") is False
    assert executor.isolate_node("127.0.0.1") is False
    assert executor.state.blocked_ips == set()


def test_nft_executor_isolate_maps_node_ids_to_addresses():
    enf = _enforcer()
    executor = NftExecutor(enf, node_ips={"db-01": "10.10.0.20"})
    assert executor.isolate_node("db-01") is True
    assert enf.is_isolated("10.10.0.20") and executor.state.is_isolated("db-01")
    assert executor.kill_session("10.30.0.5>10.10.0.20") is True
    assert executor.state.is_session_killed("10.30.0.5>10.10.0.20")


def test_cli_prints_ruleset_and_never_applies_without_flag(tmp_path, capsys):
    config = tmp_path / "lab.json"
    config.write_text(json.dumps({"real_networks": REAL, "mgmt_networks": MGMT, "zone_honeypots": {"0": HPS[0]}}))
    main(["print", "--config", str(config)])
    out = capsys.readouterr().out
    assert "table ip adm_nat" in out and "dry run: nothing was applied" in out
    main(["flush", "--config", str(config)])
    assert "delete table" in capsys.readouterr().out


from src.enforcement import TcpHealthCheck
from src.zones import ZoneMap

ZM = ZoneMap.from_config({"zones": [
    {"id": 0, "name": "web", "networks": ["10.10.0.0/28"], "decoy": "10.20.0.10"},
    {"id": 1, "name": "db", "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11"},
]})


def test_ruleset_contains_reverse_path_filter_invalid_drop_and_destination_limit():
    rules = base_ruleset(REAL, MGMT, HPS.values(), zone_limit_rate=250, zone_limit_burst=40)
    assert "fib saddr . iif oif missing drop" in rules and "ip saddr 0.0.0.0 accept" in rules
    assert "ct state invalid drop" in rules
    assert "limit rate over 250/second burst 40 packets" in rules and "ip saddr != @mgmt_nets" in rules
    assert rules.index("hook prerouting priority raw") < rules.index("hook forward")


@pytest.mark.skipif(not HAS_NFT, reason="nft binary not available")
def test_new_ruleset_and_limit_operations_pass_nft_check():
    enf = _enforcer()
    enf.limit_destination("10.10.0.0/28", ttl=120)
    enf.limit_destination("10.10.0.0/28", ttl=60)
    enf.unlimit_destination("10.10.0.0/28")
    enf.limit_destination("10.10.0.16/28")
    ops = [e["script"] for e in enf.history]
    assert [o.split(" ")[0] for o in ops] == ["add", "delete", "add", "delete", "add"]
    base = base_ruleset(REAL, MGMT, HPS.values())
    for script in (base + ops[0], base + ops[0] + ops[1] + ops[2], base + ops[0] + ops[3], base + ops[4]):
        code, err = _nft_check(script)
        assert code == 0, err


def test_limit_destination_records_state_expires_and_is_idempotent():
    clock = _Clock()
    enf = _enforcer(clock=clock)
    info = enf.limit_destination("10.10.0.16/28", ttl=100)
    assert info == {"network": "10.10.0.16/28", "ttl": 100, "rate": 300}
    assert enf.last_script() == "add element inet adm_fw limited_dst { 10.10.0.16/28 timeout 100s }\n"
    assert enf.is_limited("10.10.0.16/28")
    clock.t = 101
    assert not enf.is_limited("10.10.0.16/28")
    enf.limit_destination("10.10.0.16/28")
    assert enf.unlimit_destination("10.10.0.16/28") is True and enf.unlimit_destination("10.10.0.16/28") is False


@pytest.mark.parametrize("bad", ["0.0.0.0/0", "10.0.0.0/7", "garbage", "2001:db8::/64", "10.99.0.0/24", "10.20.0.0/24"])
def test_unsafe_limit_targets_are_refused(bad):
    enf = _enforcer()
    with pytest.raises(UnsafeTargetError):
        enf.limit_destination(bad)
    assert enf.history == []


def test_limit_cap_and_live_verification():
    enf = _enforcer(safety=SafetyPolicy(protected_networks=MGMT, max_active_limits=1))
    enf.limit_destination("10.10.0.0/28")
    with pytest.raises(UnsafeTargetError, match="cap"):
        enf.limit_destination("10.10.0.16/28")
    enf.limit_destination("10.10.0.0/28")

    def runner(argv, stdin=None):
        if argv[:2] == ["nft", "list"]:
            return 0, "elements = { 10.10.0.0/28 timeout 5m }", ""
        return 0, "", ""

    live = _enforcer(dry_run=False, runner=runner)
    live.limit_destination("10.10.0.0/28")
    assert live.verify_live("limit", "10.10.0.0/28") is True and live.verify_live("limit", "10.10.0.16/28") is False


def test_controller_from_zone_map_requires_verified_source():
    enf = NftablesEnforcer(dry_run=True, real_networks=REAL, mgmt_networks=MGMT)
    controller = RedirectController(enf, zone_map=ZM)
    assert set(enf.honeypots) == {"10.20.0.10", "10.20.0.11"}
    for verified in (None, False):
        out = controller.redirect("10.30.0.5", 0, verified=verified)
        assert out["success"] is False and out["reason"] == "source_not_verified"
    assert not enf.redirects
    ok = controller.redirect("10.30.0.5", 1, verified=True)
    assert ok["success"] and ok["honeypot"] == "10.20.0.11" and ok["source_verified"] is True
    assert controller.redirect("10.30.0.6", None, verified=True)["reason"] == "target zone unknown"


def test_controller_can_disable_verification_explicitly():
    enf = NftablesEnforcer(dry_run=True, real_networks=REAL, mgmt_networks=MGMT)
    controller = RedirectController(enf, zone_map=ZM, require_verified=False)
    assert controller.redirect("10.30.0.5", 0)["success"] is True


def test_controller_refuses_to_redirect_into_a_dead_decoy():
    enf = NftablesEnforcer(dry_run=True, real_networks=REAL, mgmt_networks=MGMT)
    alive = {"10.20.0.10": True, "10.20.0.11": False}
    controller = RedirectController(enf, zone_map=ZM, health_check=lambda ip: alive[ip])
    assert controller.redirect("10.30.0.5", 0, verified=True)["success"] is True
    down = controller.redirect("10.30.0.6", 1, verified=True)
    assert down["success"] is False and down["reason"] == "decoy_unreachable"
    assert "10.30.0.6" not in enf.redirects


def test_controller_requires_a_zone_source():
    enf = NftablesEnforcer(dry_run=True)
    with pytest.raises(ValueError):
        RedirectController(enf)


def test_tcp_health_check_probes_ports_and_caches_results():
    calls = []
    clock = _Clock()

    def connect(host, port, timeout):
        calls.append((host, port))
        return port == 2222

    check = TcpHealthCheck([22, 2222], cache_seconds=10, clock=clock, connect=connect)
    assert check("10.20.0.10") is True and calls == [("10.20.0.10", 22), ("10.20.0.10", 2222)]
    assert check("10.20.0.10") is True and len(calls) == 2
    clock.t = 11
    assert check("10.20.0.10") is True and len(calls) == 4
    assert TcpHealthCheck([80], connect=lambda h, p, t: False)("10.0.0.1") is False


def test_tcp_health_check_against_a_real_listening_socket():
    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        assert TcpHealthCheck([port], timeout=1.0)("127.0.0.1") is True
    finally:
        server.close()
    assert TcpHealthCheck([port], timeout=0.5)("127.0.0.1") is False
