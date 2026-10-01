import pytest

from src.enforcement import NftablesEnforcer, SafetyPolicy
from src.message_bus import MessageBus
from src.zone_defense import DISTRIBUTED, NORMAL, ZoneDefense, ZoneDefenseConfig
from src.zones import ZoneMap

ZM = ZoneMap.from_config({"zones": [
    {"id": 0, "name": "web", "networks": ["10.10.0.0/28", "10.10.1.0/28"], "decoy": "10.20.0.10"},
    {"id": 1, "name": "db", "networks": ["10.10.0.16/28"], "decoy": "10.20.0.11"},
]})
CFG = ZoneDefenseConfig(window_seconds=60, distinct_source_threshold=5, flagged_flow_threshold=50, cooldown_seconds=100,
                        refresh_seconds=200, retry_seconds=10, limit_ttl_seconds=300)


def _defense(config=CFG, enforcer=None, bus=None):
    enforcer = enforcer or NftablesEnforcer(dry_run=True, real_networks=["10.10.0.0/16"], mgmt_networks=["10.99.0.0/24"])
    return ZoneDefense(ZM, enforcer, config, bus=bus, clock=lambda: 0.0), enforcer


def test_many_distinct_sources_trigger_zone_limits_on_every_zone_network():
    defense, enforcer = _defense()
    result = None
    for i in range(5):
        result = defense.record(0, f"198.51.100.{i}", ts=100.0 + i)
    assert result["state"] == DISTRIBUTED and result["event"] == "entered"
    assert enforcer.is_limited("10.10.0.0/28") and enforcer.is_limited("10.10.1.0/28") and not enforcer.is_limited("10.10.0.16/28")
    assert defense.should_skip_per_ip_rules(0) is True and defense.should_skip_per_ip_rules(1) is False


def test_one_source_repeating_does_not_trigger_distinct_threshold_but_volume_does():
    defense, enforcer = _defense()
    for i in range(40):
        result = defense.record(0, "198.51.100.1", ts=100.0 + i * 0.1)
    assert result["state"] == NORMAL and result["distinct_sources"] == 1
    for i in range(20):
        result = defense.record(0, "198.51.100.1", ts=105.0 + i * 0.1)
    assert result["state"] == DISTRIBUTED and result["flagged_flows"] >= 50


def test_old_events_fall_out_of_the_window():
    defense, _ = _defense()
    for i in range(4):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    assert defense.record(0, "1.1.1.9", ts=300.0)["state"] == NORMAL


def test_limits_are_removed_only_after_a_calm_cooldown():
    defense, enforcer = _defense()
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    assert defense.tick(now=200.0)[0] == DISTRIBUTED
    assert defense.tick(now=290.0)[0] == DISTRIBUTED
    assert enforcer.is_limited("10.10.0.0/28")
    assert defense.tick(now=301.0)[0] == NORMAL
    assert not enforcer.is_limited("10.10.0.0/28") and not enforcer.is_limited("10.10.1.0/28")
    assert defense.status(now=301.0)[0]["times_entered"] == 1


def test_renewed_pressure_resets_the_cooldown_and_refreshes_the_limit():
    defense, enforcer = _defense()
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    before = len(enforcer.history)
    for i in range(5):
        defense.record(0, f"2.2.2.{i}", ts=330.0)
    assert defense.is_distributed(0)
    assert len(enforcer.history) > before
    assert defense.tick(now=430.0)[0] == DISTRIBUTED


def test_bus_events_and_ignored_zones():
    bus = MessageBus()
    defense, _ = _defense(bus=bus)
    assert defense.record(None, "1.1.1.1")["state"] is None and defense.record(9, "1.1.1.1")["state"] is None
    for i in range(5):
        defense.record(1, f"1.1.1.{i}", ts=100.0)
    entered = bus.history("zone.distributed_attack")
    assert len(entered) == 1 and entered[0]["zone"] == 1 and entered[0]["limited"] == ["10.10.0.16/28"]
    defense.tick(now=200.0)
    defense.tick(now=310.0)
    assert len(bus.history("zone.attack_ended")) == 1


def test_zones_are_independent():
    defense, enforcer = _defense()
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    defense.record(1, "1.1.1.1", ts=100.0)
    states = {s["zone"]: s["state"] for s in defense.status(now=100.0)}
    assert states == {0: DISTRIBUTED, 1: NORMAL}


def test_enforcement_failure_is_recorded_and_retried():
    enforcer = NftablesEnforcer(dry_run=True, safety=SafetyPolicy(protected_networks=["10.10.0.0/28"], max_active_limits=64))
    defense, _ = _defense(enforcer=enforcer)
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    status = defense.status(now=100.0)[0]
    assert status["state"] == DISTRIBUTED and status["limited_networks"] == ["10.10.1.0/28"]
    assert "protected" in status["last_error"]


def test_total_failure_keeps_state_but_no_limits_and_retries_later():
    calls = {"n": 0}

    class Broken:
        def limit_destination(self, network, ttl):
            calls["n"] += 1
            from src.enforcement import EnforcementError
            raise EnforcementError("nft down")

        def unlimit_destination(self, network):
            return False

    defense = ZoneDefense(ZM, Broken(), CFG, clock=lambda: 0.0)
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    assert defense.is_distributed(0) and defense.status(now=100.0)[0]["limited_networks"] == []
    first = calls["n"]
    defense.record(0, "1.1.1.9", ts=105.0)
    assert calls["n"] == first
    defense.record(0, "1.1.1.10", ts=115.0)
    assert calls["n"] > first


def test_zone_without_networks_tracks_state_but_enforces_nothing():
    zm = ZoneMap.from_config({"zone_honeypots": {"0": "10.20.0.10"}})
    enforcer = NftablesEnforcer(dry_run=True)
    defense = ZoneDefense(zm, enforcer, CFG, clock=lambda: 0.0)
    for i in range(5):
        defense.record(0, f"1.1.1.{i}", ts=100.0)
    assert defense.is_distributed(0) and enforcer.limited == {}
