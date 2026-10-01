import numpy as np
import pytest

from src.csp_astar_planner import CSPAStarPlanner, NetworkTopology
from src.pipeline_orchestrator import IntegratedPipeline
from src.rl_state import SessionStateStore


class _SettableModel:
    def __init__(self):
        self.confidence = 0.0

    def predict_proba_calibrated(self, X):
        return np.full(X.shape[0], self.confidence, dtype="float32")


class _StubAnomalyModel:
    def flag(self, X):
        return np.zeros(X.shape[0], dtype="int8")


class _StubExplainer:
    def explain(self, X, top_k=5):
        return [[{"feature": "f0", "shap_value": 0.1, "feature_value": 1.0}] for _ in range(X.shape[0])]


class _RecordingAgent:
    action_dim = 3

    def __init__(self, action=1):
        self.action = action
        self.states = []

    def act_greedy(self, state):
        self.states.append(state.copy())
        return self.action

    def act(self, state):
        raise AssertionError("pipeline must use greedy inference when available")


class _LegacyAgent:
    action_dim = 3

    def __init__(self):
        self.states = []

    def act(self, state):
        self.states.append(state.copy())
        return 0


class _StubPlanner:
    def plan_move(self, current_zone, target_zone, requirements, min_stealth):
        return {"success": True, "path": [current_zone, target_zone]}


def _pipeline(agent, model=None, store=None, planner=None):
    model = model or _SettableModel()
    return model, IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(),
        csp_planner=planner or _StubPlanner(), rl_agent=agent, hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=["f0", "f1"], rl_state_store=store,
    )


def _flow(pipeline, **kwargs):
    return pipeline.process_flow(np.zeros(2, dtype="float32"), **kwargs)


def test_agent_state_carries_real_signals_not_placeholders():
    agent = _RecordingAgent(action=0)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    _flow(pipeline, target_zone=2)
    state = agent.states[0]
    assert state.shape == (9,)
    assert state[6] > 0.0
    assert state[3 + 2] > 0.0
    assert state[3] == 0.0 and state[4] == 0.0


def test_repeated_attacks_increase_engagement_and_heat_seen_by_agent():
    agent = _RecordingAgent(action=0)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    for _ in range(4):
        _flow(pipeline, source_id="a", target_zone=1)
    engagement = [s[7] for s in agent.states]
    heat = [s[4] for s in agent.states]
    assert engagement == sorted(engagement) and engagement[-1] > engagement[0]
    assert heat[-1] > heat[0]


def test_two_sources_do_not_share_engagement_or_confidence():
    agent = _RecordingAgent(action=0)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    for _ in range(5):
        _flow(pipeline, source_id="attacker-1", target_zone=0)
    _flow(pipeline, source_id="attacker-2", target_zone=0)
    first_of_second = agent.states[-1]
    assert first_of_second[7] == pytest.approx(1 / 50)
    assert first_of_second[6] == pytest.approx(0.3 * 0.95)
    assert agent.states[4][7] == pytest.approx(5 / 50)


def test_benign_session_traffic_does_not_reset_other_attackers():
    agent = _RecordingAgent(action=0)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    for _ in range(3):
        _flow(pipeline, source_id="bad")
    model.confidence = 0.01
    for _ in range(40):
        _flow(pipeline, source_id="good")
    model.confidence = 0.95
    _flow(pipeline, source_id="bad")
    assert agent.states[-1][7] == pytest.approx(4 / 50)


def test_low_confidence_escalation_reaches_agent():
    agent = _RecordingAgent(action=0)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.5
    result = _flow(pipeline)
    assert result["stages"]["hitl_routing"] == "escalate_hitl"
    assert agent.states[0][6] == pytest.approx(0.15)


def test_benign_traffic_does_not_call_agent_but_still_updates_tracker():
    agent = _RecordingAgent()
    model, pipeline = _pipeline(agent)
    model.confidence = 0.01
    result = _flow(pipeline, source_id="x")
    assert agent.states == []
    assert result["stages"]["rl_action"] is None
    assert result["stages"]["rl_state"]["detection_confidence"] == pytest.approx(0.003)


def test_move_costs_budget_and_staying_is_free():
    agent = _RecordingAgent(action=1)
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    _flow(pipeline)
    assert pipeline.current_zone == 1
    assert pipeline.rl_state.resource_budget == pytest.approx(0.9)
    _flow(pipeline)
    assert pipeline.current_zone == 1
    assert pipeline.rl_state.resource_budget == pytest.approx(0.905)


def test_idle_benign_period_resets_engagement_for_that_session():
    agent = _RecordingAgent(action=0)
    store = SessionStateStore(n_zones=3, idle_reset_after=3)
    model, pipeline = _pipeline(agent, store=store)
    model.confidence = 0.95
    _flow(pipeline, source_id="a")
    _flow(pipeline, source_id="a")
    model.confidence = 0.01
    for _ in range(3):
        _flow(pipeline, source_id="a")
    model.confidence = 0.95
    _flow(pipeline, source_id="a")
    assert agent.states[-1][7] == pytest.approx(1 / 50)


def test_agents_without_greedy_method_still_work():
    agent = _LegacyAgent()
    model, pipeline = _pipeline(agent)
    model.confidence = 0.95
    result = _flow(pipeline)
    assert len(agent.states) == 1
    assert result["stages"]["rl_action"] == 0


def test_result_always_carries_rl_state_snapshot():
    agent = _RecordingAgent()
    model, pipeline = _pipeline(agent)
    model.confidence = 0.01
    result = _flow(pipeline)
    assert {"detection_confidence", "engagement_fraction", "resource_budget", "zone_heat",
            "active_sessions"} <= set(result["stages"]["rl_state"])


def test_agent_with_wrong_state_dim_is_rejected_at_construction():
    from src.dqn_agent import DQNAgent

    with pytest.raises(ValueError, match="state dim"):
        _pipeline(DQNAgent(state_dim=8, action_dim=3))


def _real_topology_pipeline(action):
    topology = NetworkTopology(n_zones=3, seed=7)
    planner = CSPAStarPlanner(topology)
    agent = _RecordingAgent(action=action)
    model, pipeline = _pipeline(agent, planner=planner)
    return model, pipeline, topology


def test_initial_honeypot_reserves_capacity_in_starting_zone():
    model, pipeline, topology = _real_topology_pipeline(0)
    assert pipeline.zone_allocated
    assert topology.used["cpu"][0] == pytest.approx(1.0)
    assert topology.used["cpu"][1:].sum() == 0.0


def test_move_transfers_reservation_between_zones():
    model, pipeline, topology = _real_topology_pipeline(1)
    model.confidence = 0.95
    _flow(pipeline)
    if pipeline.current_zone == 1:
        assert topology.used["cpu"][0] == pytest.approx(0.0)
        assert topology.used["cpu"][1] == pytest.approx(1.0)
    else:
        assert topology.used["cpu"][0] == pytest.approx(1.0)


def test_move_is_refused_when_target_zone_has_no_capacity():
    model, pipeline, topology = _real_topology_pipeline(2)
    topology.used["cpu"][2] = topology.capacity["cpu"][2]
    model.confidence = 0.95
    result = _flow(pipeline)
    assert pipeline.current_zone == 0
    assert result["stages"]["csp_astar"]["success"] is False
    assert pipeline.rl_state.resource_budget == pytest.approx(1.0)
    assert topology.used["cpu"][0] == pytest.approx(1.0)


def test_staying_in_place_does_not_consume_extra_capacity():
    model, pipeline, topology = _real_topology_pipeline(0)
    model.confidence = 0.95
    for _ in range(5):
        result = _flow(pipeline)
    assert topology.used["cpu"][0] == pytest.approx(1.0)
    assert result["stages"]["csp_astar"]["stayed"] is True


def test_repeated_moves_never_leak_capacity():
    topology = NetworkTopology(n_zones=3, seed=7)
    planner = CSPAStarPlanner(topology)

    class _Cycler:
        action_dim = 3

        def __init__(self):
            self.i = 0

        def act_greedy(self, state):
            self.i += 1
            return self.i % 3

    model, pipeline = _pipeline(_Cycler(), planner=planner)
    model.confidence = 0.95
    for _ in range(30):
        _flow(pipeline)
    assert topology.used["cpu"].sum() == pytest.approx(1.0)
    assert topology.used["ram_gb"].sum() == pytest.approx(1.0)
    assert topology.used["bandwidth_mbps"].sum() == pytest.approx(10.0)
    assert topology.used["cpu"][pipeline.current_zone] == pytest.approx(1.0)


def _redirect_pipeline(action):
    from src.enforcement import NftablesEnforcer, RedirectController

    enforcer = NftablesEnforcer(dry_run=True, real_networks=["10.10.0.0/24"], mgmt_networks=["10.99.0.0/24"])
    controller = RedirectController(enforcer, {0: "10.20.0.10", 1: "10.20.0.11", 2: "10.20.0.12"})
    agent = _RecordingAgent(action=action)
    model = _SettableModel()
    pipeline = IntegratedPipeline(
        ensemble_model=model, anomaly_model=_StubAnomalyModel(), explainer=_StubExplainer(),
        csp_planner=_StubPlanner(), rl_agent=agent, hitl_policy={"t_low": 0.3, "t_high": 0.9},
        feature_names=["f0", "f1"], redirector=controller,
    )
    return model, pipeline, enforcer


def test_auto_attack_redirects_source_to_current_honeypot():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.95
    result = _flow(pipeline, source_id="10.30.0.5", source_verified=True)
    assert result["stages"]["redirect"]["success"] is True
    assert enforcer.redirects["10.30.0.5"]["honeypot"] == "10.20.0.10"


def test_uncertain_flow_is_queued_not_redirected():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.5
    result = _flow(pipeline, source_id="10.30.0.5")
    assert result["stages"]["redirect"] == {"action": "pending_hitl_approval", "source": "10.30.0.5"}
    assert not enforcer.redirects
    approval = pipeline.approve_redirect("10.30.0.5")
    assert approval["success"] and "10.30.0.5" in enforcer.redirects


def test_benign_flow_never_redirects():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.01
    result = _flow(pipeline, source_id="10.30.0.5")
    assert result["stages"]["redirect"] is None and not enforcer.redirects


def test_redirect_follows_honeypot_after_rl_move():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.95
    _flow(pipeline, source_id="10.30.0.5", source_verified=True)
    pipeline.rl_agent.action = 2
    result = _flow(pipeline, source_id="10.30.0.9", source_verified=True)
    assert pipeline.current_zone == 2
    assert result["stages"]["redirect_follow"][0]["success"] is True
    assert enforcer.redirects["10.30.0.5"]["honeypot"] == "10.20.0.12"
    assert enforcer.redirects["10.30.0.9"]["honeypot"] == "10.20.0.12"


def test_unsafe_source_is_reported_not_crashing_the_pipeline():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.95
    result = _flow(pipeline, source_id="10.99.0.5", source_verified=True)
    assert result["stages"]["redirect"]["success"] is False
    assert "protected" in result["stages"]["redirect"]["reason"] or "special" in result["stages"]["redirect"]["reason"]
    assert result["stages"]["remediation"] is not None


def test_flow_without_source_id_skips_redirect():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.95
    assert _flow(pipeline)["stages"]["redirect"] is None


def test_unverified_source_is_never_redirected_even_at_high_confidence():
    model, pipeline, enforcer = _redirect_pipeline(action=0)
    model.confidence = 0.95
    for verified in (None, False):
        result = _flow(pipeline, source_id="10.30.0.5", source_verified=verified)
        assert result["stages"]["redirect"]["success"] is False
        assert result["stages"]["redirect"]["reason"] == "source_not_verified"
    assert not enforcer.redirects
