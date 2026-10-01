import numpy as np
import pytest

from src.rl_environment import HoneypotEnv
from src.rl_state import RLStateTracker, SessionStateStore, SharedRLState, state_dim_for


def test_state_dim_formula():
    assert state_dim_for(5) == 13
    assert RLStateTracker(n_zones=5).vector(0).shape == (13,)


def test_initial_vector_layout():
    tracker = RLStateTracker(n_zones=4)
    vec = tracker.vector(2)
    assert vec.dtype == np.float32
    assert list(vec[:4]) == [0, 0, 1, 0]
    assert list(vec[4:8]) == [0, 0, 0, 0]
    assert list(vec[8:]) == [0.0, 0.0, 1.0]


def test_attack_flows_raise_engagement_confidence_and_zone_heat():
    tracker = RLStateTracker(n_zones=3)
    for _ in range(5):
        tracker.update(0.95, "auto_attack", target_zone=1)
    assert tracker.engagement_steps == 5
    assert tracker.detection_confidence > 0.6
    assert tracker.engagement_fraction == pytest.approx(5 / 50)
    heat = tracker.shared.zone_heat
    assert heat[1] > 0.5 and heat[0] == 0.0 and heat[2] == 0.0


def test_zone_heat_decays_and_is_capped():
    shared = SharedRLState(n_zones=3, heat_gain=0.5, heat_decay=0.5)
    tracker = RLStateTracker(n_zones=3, shared=shared)
    for _ in range(10):
        tracker.update(0.9, "auto_attack", target_zone=0)
    assert shared.zone_heat[0] <= 1.0
    peak = shared.zone_heat[0]
    for _ in range(4):
        tracker.update(0.0, "auto_benign")
    assert shared.zone_heat[0] < peak * 0.1


def test_unknown_target_zone_leaves_heat_unchanged():
    tracker = RLStateTracker(n_zones=3)
    tracker.update(0.9, "auto_attack", target_zone=None)
    assert not tracker.shared.zone_heat.any()


def test_out_of_range_target_zone_rejected():
    tracker = RLStateTracker(n_zones=3)
    with pytest.raises(ValueError):
        tracker.update(0.9, "auto_attack", target_zone=3)


def test_escalated_flows_count_as_engagement():
    tracker = RLStateTracker(n_zones=3)
    tracker.update(0.4, "escalate_hitl")
    assert tracker.engagement_steps == 1


def test_benign_flows_decay_confidence_and_reset_engagement_after_idle():
    tracker = RLStateTracker(n_zones=3, idle_reset_after=4)
    for _ in range(3):
        tracker.update(0.9, "auto_attack")
    conf_after_attack = tracker.detection_confidence
    for _ in range(3):
        tracker.update(0.01, "auto_benign")
    assert tracker.detection_confidence < conf_after_attack
    assert tracker.engagement_steps == 3
    tracker.update(0.01, "auto_benign")
    assert tracker.engagement_steps == 0


def test_attack_flow_interrupts_idle_counter():
    tracker = RLStateTracker(n_zones=3, idle_reset_after=3)
    tracker.update(0.9, "auto_attack")
    tracker.update(0.01, "auto_benign")
    tracker.update(0.01, "auto_benign")
    tracker.update(0.9, "auto_attack")
    tracker.update(0.01, "auto_benign")
    tracker.update(0.01, "auto_benign")
    assert tracker.engagement_steps == 2


def test_engagement_fraction_is_capped_at_one():
    tracker = RLStateTracker(n_zones=3, max_steps=5)
    for _ in range(20):
        tracker.update(0.9, "auto_attack")
    assert tracker.engagement_fraction == 1.0


def test_move_consumes_budget_and_flows_regenerate_it():
    tracker = RLStateTracker(n_zones=3, move_cost=0.1, regen_per_flow=0.01)
    tracker.record_move()
    assert tracker.resource_budget == pytest.approx(0.9)
    tracker.update(0.5, "auto_benign")
    assert tracker.resource_budget == pytest.approx(0.91)


def test_budget_never_below_zero_or_above_one():
    tracker = RLStateTracker(n_zones=3, move_cost=0.4)
    for _ in range(5):
        tracker.record_move()
    assert tracker.resource_budget == 0.0
    for _ in range(500):
        tracker.update(0.5, "auto_benign")
    assert tracker.resource_budget == 1.0


def test_confidence_is_clipped_to_unit_interval():
    tracker = RLStateTracker(n_zones=3, confidence_alpha=1.0)
    tracker.update(7.0, "auto_attack")
    assert tracker.detection_confidence == 1.0
    tracker.update(-3.0, "auto_benign")
    assert tracker.detection_confidence == 0.0


def test_reset_restores_initial_state():
    tracker = RLStateTracker(n_zones=3)
    tracker.update(0.9, "auto_attack", target_zone=1)
    tracker.record_move()
    tracker.reset()
    snap = tracker.snapshot()
    assert snap["detection_confidence"] == 0.0 and snap["engagement_fraction"] == 0.0
    assert snap["resource_budget"] == 1.0 and snap["zone_heat"] == [0.0, 0.0, 0.0]


def test_vector_rejects_out_of_range_zone():
    with pytest.raises(ValueError):
        RLStateTracker(n_zones=3).vector(3)


def test_invalid_constructor_arguments_rejected():
    with pytest.raises(ValueError):
        SharedRLState(n_zones=0)
    with pytest.raises(ValueError):
        RLStateTracker(n_zones=3, confidence_alpha=0.0)
    with pytest.raises(ValueError):
        SessionStateStore(n_zones=3, max_sessions=0)


def test_sessions_are_isolated_but_budget_and_heat_are_shared():
    store = SessionStateStore(n_zones=3)
    a = store.tracker_for("10.0.0.1", now=0.0)
    b = store.tracker_for("10.0.0.2", now=0.0)
    assert a is not b
    for _ in range(4):
        a.update(0.95, "auto_attack", target_zone=2)
    assert a.engagement_steps == 4 and b.engagement_steps == 0
    assert b.detection_confidence == 0.0
    assert b.shared.zone_heat[2] > 0.0
    a.record_move()
    assert b.resource_budget == a.resource_budget < 1.0


def test_same_source_returns_same_tracker():
    store = SessionStateStore(n_zones=3)
    assert store.tracker_for("x", now=0.0) is store.tracker_for("x", now=1.0)
    assert store.tracker_for(None, now=0.0) is store.tracker_for(None, now=1.0)
    assert len(store) == 2


def test_idle_sessions_expire_after_ttl_and_restart_fresh():
    store = SessionStateStore(n_zones=3, ttl_seconds=100.0)
    tracker = store.tracker_for("x", now=0.0)
    tracker.update(0.95, "auto_attack")
    assert store.tracker_for("x", now=50.0).engagement_steps == 1
    assert "x" in store
    fresh = store.tracker_for("x", now=200.0)
    assert fresh.engagement_steps == 0


def test_session_cap_evicts_least_recently_used():
    store = SessionStateStore(n_zones=3, max_sessions=3, ttl_seconds=1e9)
    for i in range(3):
        store.tracker_for(f"s{i}", now=float(i))
    store.tracker_for("s0", now=10.0)
    store.tracker_for("s3", now=11.0)
    assert len(store) == 3
    assert "s1" not in store and "s0" in store and "s3" in store


def test_store_reset_clears_everything():
    store = SessionStateStore(n_zones=3)
    store.tracker_for("a", now=0.0).update(0.9, "auto_attack", target_zone=0)
    store.record_move()
    store.reset()
    assert len(store) == 0 and store.resource_budget == 1.0 and not store.shared.zone_heat.any()
