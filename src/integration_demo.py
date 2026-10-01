"""
Adaptive Deception Mesh — End-to-End Pipeline Integration Demo (Phase 3)

Loads the actual trained Phase 2 artifacts (classifier, anomaly model,
HITL thresholds) and wires them through IntegratedPipeline, then:

1. Runs real UNSW-NB15 test rows through the full pipeline
2. Demonstrates the fail-safe activating when a stage is deliberately
   broken (proves the pipeline degrades gracefully, not silently)
3. Demonstrates drift detection against a shifted feature distribution
4. Demonstrates checkpoint/rollback behavior
"""

import pickle
import numpy as np
from pathlib import Path

from src.pipeline_orchestrator import IntegratedPipeline
from src.explainability import ExplainabilityModule
from src.csp_astar_planner import NetworkTopology, CSPAStarPlanner
from src.dqn_agent import DQNAgent
from src.rl_environment import HoneypotEnv
from src.drift_detection import DriftDetector
from src.checkpoint_manager import ModelCheckpointManager

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def build_pipeline(dataset: str = "unsw") -> IntegratedPipeline:
    with open(PROCESSED_DIR / f"{dataset}_ensemble_model.pkl", "rb") as f:
        ensemble_model = pickle.load(f)
    with open(PROCESSED_DIR / f"{dataset}_anomaly_model.pkl", "rb") as f:
        anomaly_model = pickle.load(f)

    with open(PROCESSED_DIR / f"{dataset}_selected_features.txt") as f:
        feature_names = [l.strip() for l in f if l.strip()]

    explainer = ExplainabilityModule(ensemble_model, feature_names)

    n_zones = 5
    topology = NetworkTopology(n_zones=n_zones, seed=42)
    csp_planner = CSPAStarPlanner(topology)

    env = HoneypotEnv(n_zones=n_zones)
    rl_agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size)
    # Quick pretraining so the agent isn't purely random for the demo
    for _ in range(50):
        state = env.reset()
        done = False
        while not done:
            action = rl_agent.act(state)
            next_state, reward, done, _ = env.step(action)
            rl_agent.remember(state, action, reward, next_state, done)
            rl_agent.train_step()
            state = next_state

    # HITL policy — derived values from the actual Step-7-fix run
    hitl_policy = {"t_low": 0.349, "t_high": 0.500} if dataset == "unsw" else {"t_low": 0.050, "t_high": 0.133}

    X_train = np.load(PROCESSED_DIR / f"{dataset}_X_train.npy")
    drift_detector = DriftDetector(X_train[:5000], feature_names=feature_names)

    return IntegratedPipeline(
        ensemble_model=ensemble_model, anomaly_model=anomaly_model, explainer=explainer,
        csp_planner=csp_planner, rl_agent=rl_agent, hitl_policy=hitl_policy,
        feature_names=feature_names, drift_detector=drift_detector,
    )


if __name__ == "__main__":
    print("=== Building integrated pipeline (UNSW-NB15) ===")
    pipeline = build_pipeline("unsw")
    print("Pipeline built.\n")

    X_test = np.load(PROCESSED_DIR / "unsw_X_final_test.npy")
    y_test = np.load(PROCESSED_DIR / "unsw_y_final_test.npy")
    with open(PROCESSED_DIR / "unsw_selected_features.txt") as f:
        feature_names = [l.strip() for l in f if l.strip()]

    print("=== Running 5 real test flows through the full pipeline ===")
    for i in range(5):
        X_row = X_test[i]
        raw_dict = dict(zip(feature_names, X_row.tolist()))
        result = pipeline.process_flow(X_row, raw_feature_dict=raw_dict)
        print(f"\nFlow {i} (true label: {'ATTACK' if y_test[i]==1 else 'BENIGN'}):")
        print(f"  classification: {result['stages']['classification']}")
        print(f"  hitl_routing: {result['stages']['hitl_routing']}")
        print(f"  rl_action (target zone): {result['stages']['rl_action']}")
        print(f"  csp_astar: {result['stages']['csp_astar']}")

    print("\n\n=== Demonstrating FAIL-SAFE: breaking the classifier deliberately ===")
    def broken_classify(X_row_2d):
        raise RuntimeError("simulated classifier crash")
    pipeline._classify = broken_classify

    X_row = X_test[0]
    raw_dict = dict(zip(feature_names, X_row.tolist()))
    result = pipeline.process_flow(X_row, raw_feature_dict=raw_dict)
    print(f"Result with broken classifier: {result['stages']['classification']}")
    print(f"Fallback activated: {result['used_fallback_anywhere']}")
    print(f"Fallback log: {pipeline.fail_safe.fallback_log}")
    assert result["used_fallback_anywhere"] is True
    assert result["stages"]["classification"]["source"] == "fallback_static_rule"
    print("CONFIRMED: pipeline degraded to static rule instead of crashing.")

    print("\n\n=== Demonstrating DRIFT DETECTION ===")
    pipeline2 = build_pipeline("unsw")
    X_train = np.load(PROCESSED_DIR / "unsw_X_train.npy")

    print("Checking drift against the SAME distribution (should be stable):")
    same_dist_check = pipeline2.check_drift(X_train[5000:10000])
    print(f"  verdict: {same_dist_check['verdict']}, max_psi: {same_dist_check['max_psi']:.4f}")

    print("\nChecking drift against an ARTIFICIALLY SHIFTED distribution:")
    shifted = X_train[5000:10000].copy()
    shifted = shifted * 3.0 + 50.0  # simulate a real distribution shift
    shifted_check = pipeline2.check_drift(shifted)
    print(f"  verdict: {shifted_check['verdict']}, max_psi: {shifted_check['max_psi']:.4f}")
    assert shifted_check["max_psi"] > same_dist_check["max_psi"]
    print("CONFIRMED: drift detector correctly distinguishes shifted vs. stable distributions.")

    print("\n\n=== Demonstrating CHECKPOINT/ROLLBACK ===")
    ckpt_dir = PROCESSED_DIR / "checkpoints"
    manager = ModelCheckpointManager(ckpt_dir, "unsw_classifier")

    with open(PROCESSED_DIR / "unsw_ensemble_model.pkl", "rb") as f:
        good_model = pickle.load(f)

    v1 = manager.save_checkpoint(good_model, metrics={"accuracy": 0.9919, "false_positive_rate": 0.0057})
    print(f"Saved checkpoint v{v1} (accuracy=0.9919)")

    # Simulate a bad retrain (degraded accuracy)
    v2 = manager.save_checkpoint(good_model, metrics={"accuracy": 0.90, "false_positive_rate": 0.05}, set_as_current=False)
    print(f"Saved checkpoint v{v2} (simulated degraded accuracy=0.90)")

    rollback_result = manager.rollback_if_degraded(v2, metric_name="accuracy", max_allowed_drop=0.02)
    print(f"Rollback check: {rollback_result}")
    assert rollback_result["rolled_back"] is True
    print("CONFIRMED: degraded model correctly triggered automatic rollback.")

    print("\n\n=== Phase 3 integration demo complete ===")
