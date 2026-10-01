import numpy as np


def run_move_bait_probe(pipeline, X_attack_row: np.ndarray, n_flows: int = 200, n_zones: int = 5,
                        bait_period: int = 1, source_pool: int = 8) -> dict:
    moves = 0
    min_budget = 1.0
    previous_zone = pipeline.current_zone
    refused = 0
    for i in range(n_flows):
        target_zone = (i // bait_period) % n_zones
        result = pipeline.process_flow(
            np.asarray(X_attack_row, dtype="float32"), source_id=f"192.0.2.{i % source_pool + 1}", target_zone=target_zone,
        )
        stage = result["stages"].get("csp_astar") or {}
        if stage.get("reason") in ("move_cooldown", "budget_reserve"):
            refused += 1
        if pipeline.current_zone != previous_zone:
            moves += 1
            previous_zone = pipeline.current_zone
        min_budget = min(min_budget, pipeline.rl_state.resource_budget)
    return {
        "flows": n_flows, "moves": moves, "moves_per_100_flows": 100.0 * moves / n_flows,
        "min_resource_budget": float(min_budget), "moves_refused_by_guard": refused,
    }


def compare_move_bait(build_pipeline, X_attack_row, cooldowns=(0, 10, 25), n_flows: int = 200,
                      n_zones: int = 5, reserves=(0.0, 0.3)) -> dict:
    out = {}
    for cooldown in cooldowns:
        for reserve in reserves:
            pipeline = build_pipeline(cooldown, reserve)
            out[f"cooldown={cooldown},reserve={reserve}"] = run_move_bait_probe(pipeline, X_attack_row, n_flows, n_zones)
    return out


class FixedConfidenceModel:
    def __init__(self, confidence: float = 0.95):
        self.confidence = confidence

    def predict_proba_calibrated(self, X):
        return np.full(len(X), self.confidence, dtype="float32")


class NullAnomaly:
    def flag(self, X):
        return np.zeros(len(X), dtype="int8")


class NullExplainer:
    def explain(self, X, top_k=5):
        return [[] for _ in range(len(X))]


class HeatFollowingAgent:
    def __init__(self, n_zones: int):
        self.action_dim = n_zones
        self.n_zones = n_zones

    def act_greedy(self, state):
        heat = state[self.n_zones:2 * self.n_zones]
        return int(np.argmax(heat)) if heat.max() > 0 else int(np.argmax(state[:self.n_zones]))


def build_probe_pipeline(cooldown: int, reserve: float, n_zones: int = 5, seed: int = 3):
    from src.csp_astar_planner import CSPAStarPlanner, NetworkTopology
    from src.pipeline_orchestrator import IntegratedPipeline

    return IntegratedPipeline(
        ensemble_model=FixedConfidenceModel(0.95), anomaly_model=NullAnomaly(), explainer=NullExplainer(),
        csp_planner=CSPAStarPlanner(NetworkTopology(n_zones=n_zones, seed=seed)), rl_agent=HeatFollowingAgent(n_zones),
        hitl_policy={"t_low": 0.3, "t_high": 0.9}, feature_names=["f0"], min_flows_between_moves=cooldown,
        min_budget_to_move=reserve,
    )
