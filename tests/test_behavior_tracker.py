import pytest

from src.behavior_tracker import BehaviorConfig, SourceBehaviorTracker

T0 = 1_000_000.0
SRC = "93.184.216.34"


def _tracker(**kw):
    return SourceBehaviorTracker(BehaviorConfig(recompute_seconds=0.0, **kw), clock=lambda: T0)


def test_fast_port_scan_is_detected_within_ten_minutes():
    t = _tracker()
    for i in range(30):
        t.update(SRC, T0 + i, "10.10.0.5", 1000 + i, one_way=True)
    a = t.assess(SRC, now=T0 + 30)
    assert a["suspicious"] and a["slow"] is False and a["severity"] == "high"
    assert {r["rule"] for r in a["rules"]} >= {"port_sweep", "unanswered_probing"}


def test_slow_scan_below_any_per_minute_rate_is_caught_only_by_long_windows():
    t = _tracker()
    for i in range(45):
        t.update(SRC, T0 + i * 1500.0, "10.10.0.5", 2000 + i, one_way=False)
    a = t.assess(SRC, now=T0 + 45 * 1500.0)
    assert a["suspicious"] and a["slow"] is True
    assert all(r["window"] > 600 for r in a["rules"]) and a["windows"][0]["flows"] <= 1
    early_tracker = _tracker()
    for i in range(10):
        early_tracker.update(SRC, T0 + i * 1500.0, "10.10.0.5", 2000 + i)
    assert early_tracker.assess(SRC, now=T0 + 10 * 1500.0)["suspicious"] is False


def test_horizontal_sweep_across_many_hosts_on_one_port():
    t = _tracker()
    for i in range(14):
        t.update(SRC, T0 + i * 200.0, f"10.10.0.{i + 1}", 22)
    a = t.assess(SRC, now=T0 + 14 * 200.0)
    assert a["suspicious"] and any(r["rule"] == "host_sweep" for r in a["rules"])


def test_ordinary_client_is_not_flagged():
    t = _tracker()
    for i in range(200):
        t.update("198.51.100.20", T0 + i * 60.0, "10.10.0.5", 443 if i % 3 else 80, one_way=False)
    a = t.assess("198.51.100.20", now=T0 + 200 * 60.0)
    assert a["suspicious"] is False and a["severity"] == "none" and a["rules"] == []


def test_unanswered_probing_needs_volume_and_ratio():
    t = _tracker()
    for i in range(10):
        t.update(SRC, T0 + i, "10.10.0.5", 80, one_way=True)
    assert t.assess(SRC, now=T0 + 10)["suspicious"] is False
    for i in range(10, 40):
        t.update("1.1.1.1", T0 + i, "10.10.0.5", 80, one_way=(i % 2 == 0))
    assert t.assess("1.1.1.1", now=T0 + 40)["suspicious"] is False


def test_events_expire_out_of_the_longest_window_and_sources_can_be_pruned():
    t = _tracker()
    for i in range(30):
        t.update(SRC, T0 + i, "10.10.0.5", 1000 + i)
    assert t.assess(SRC, now=T0 + 30)["suspicious"]
    assert t.assess(SRC, now=T0 + 90000)["suspicious"] is False
    assert t.prune(now=T0 + 200000) == 1 and len(t) == 0


def test_memory_is_bounded_per_source_and_overall():
    t = _tracker(max_entries_per_source=100, max_sources=5)
    for i in range(1000):
        t.update(SRC, T0 + i, "10.10.0.5", i)
    assert t.tracked_entries() == 100
    for i in range(20):
        t.update(f"8.8.8.{i}", T0, "10.10.0.5", 80)
    assert len(t) == 5


def test_allowlisted_scanners_are_never_tracked():
    t = SourceBehaviorTracker(BehaviorConfig(allowlist=("10.99.0.0/24",)), clock=lambda: T0)
    assert t.update("10.99.0.7", T0, "10.10.0.5", 22) is False and t.ignored == 1 and len(t) == 0
    assert t.assess("10.99.0.7")["suspicious"] is False


def test_invalid_inputs_are_ignored():
    t = _tracker()
    assert t.update(None, T0, "10.10.0.5", 22) is False and t.update("bad", T0, "10.10.0.5", 22) is False
    assert t.update(SRC, T0, None, 22) is False and len(t) == 0
    assert t.assess(None)["suspicious"] is False and t.assess("9.9.9.9")["windows"] == []


def test_results_are_cached_until_new_data_or_timeout():
    t = SourceBehaviorTracker(BehaviorConfig(recompute_seconds=100.0), clock=lambda: T0)
    for i in range(30):
        t.update(SRC, T0 + i, "10.10.0.5", 1000 + i, one_way=True)
    first = t.assess(SRC, now=T0 + 30)
    assert t.assess(SRC, now=T0 + 31) is first
    t.update(SRC, T0 + 32, "10.10.0.5", 5000)
    assert t.assess(SRC, now=T0 + 33) is not first


def test_config_validation():
    with pytest.raises(ValueError):
        SourceBehaviorTracker(BehaviorConfig(port_thresholds=(1, 2)))


def test_severity_levels():
    t = _tracker()
    for i in range(22):
        t.update(SRC, T0 + i, "10.10.0.5", 3000 + i)
    a = t.assess(SRC, now=T0 + 22)
    assert a["suspicious"] and a["severity"] == "low"
    for i in range(22, 50):
        t.update(SRC, T0 + i, "10.10.0.5", 3000 + i)
    assert t.assess(SRC, now=T0 + 50)["severity"] == "high"
