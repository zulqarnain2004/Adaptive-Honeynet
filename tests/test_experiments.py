import json

import numpy as np

from src.experiments import (
    default_trainer, format_markdown, main, run_deception_experiment, run_unseen_attack_experiment,
    synthetic_unseen_data,
)


def test_deception_experiment_structure_and_ordering_with_tiny_budget():
    result = run_deception_experiment(train_episodes=30, eval_episodes=15, seeds=(0, 1))
    assert set(result["results"]) == {"baseline_attacker", "hopping_attacker", "cautious_attacker"}
    for rows in result["results"].values():
        assert set(rows) == {"never_move", "random", "follow_heat_heuristic", "dqn_agent"}
        assert rows["follow_heat_heuristic"]["mean_reward"] > rows["never_move"]["mean_reward"]
        assert rows["never_move"]["mean_reward"] > rows["random"]["mean_reward"]
        assert len(rows["dqn_agent"]["per_seed_rewards"]) == 2
        assert rows["dqn_agent"]["ci95"] >= 0.0


def test_deception_experiment_is_reproducible():
    a = run_deception_experiment(train_episodes=10, eval_episodes=8, seeds=(0,))
    b = run_deception_experiment(train_episodes=10, eval_episodes=8, seeds=(0,))
    assert a == b


def test_unseen_attack_recovery_on_synthetic_data():
    result = run_unseen_attack_experiment()
    assert result["before"]["new_attack"]["recall"] < 0.2
    assert result["gate_status"] == "pending_approval"
    assert result["after"]["new_attack"]["recall"] > 0.9
    assert result["after"]["reference"]["f1"] >= result["before"]["reference"]["f1"] - 0.02
    poisoned = result["poisoned_run"]
    assert poisoned["gate_status"] == "rejected_by_gate"
    assert poisoned["current_version_unchanged"] is True
    assert any("reference" in c for c in poisoned["checks_failed"])


def test_unseen_experiment_accepts_external_arrays_and_custom_trainer():
    data = synthetic_unseen_data(seed=5)
    calls = []

    def trainer(X, y):
        calls.append(len(X))
        return default_trainer(X, y)

    result = run_unseen_attack_experiment(data, trainer=trainer)
    assert result["gate_status"] == "pending_approval" and len(calls) >= 3


def test_markdown_report_contains_all_sections():
    deception = run_deception_experiment(train_episodes=5, eval_episodes=5, seeds=(0,))
    unseen = run_unseen_attack_experiment()
    text = format_markdown(deception, unseen)
    assert "Static versus adaptive honeypot" in text and "Unseen attack recovery" in text
    assert "| dqn_agent |" in text and "Poisoned batch" in text


def test_cli_writes_json_and_markdown(tmp_path):
    main(["unseen", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "unseen_attack.json").read_text())["gate_status"] == "pending_approval"
    assert "Unseen attack recovery" in (tmp_path / "report.md").read_text()


def test_cli_accepts_npz_input(tmp_path):
    data = synthetic_unseen_data(seed=2)
    np.savez(tmp_path / "data.npz", **data)
    main(["unseen", "--out", str(tmp_path / "o"), "--npz", str(tmp_path / "data.npz")])
    assert (tmp_path / "o" / "unseen_attack.json").exists()


def test_adversarial_experiment_structure_and_key_claims():
    from src.experiments import format_adversarial_markdown, run_adversarial_experiment

    result = run_adversarial_experiment()
    rob = result["robustness"]
    assert rob["2.0"]["pgd_transfer"]["evasion_rate"] > rob["0.25"]["pgd_transfer"]["evasion_rate"]
    defense = result["adversarial_training"]["0.5"]
    assert defense["adversarially_trained"]["worst_recall_after_attack"] > defense["baseline"]["worst_recall_after_attack"]
    bait = result["move_bait_probe"]
    assert bait["cooldown=25,reserve=0.0"]["moves"] < bait["cooldown=0,reserve=0.0"]["moves"]
    assert "Move bait probe" in format_adversarial_markdown(result)


def test_combined_report_assembles_available_sections(tmp_path):
    from src.experiments import build_combined_report
    from src.federated import run_federated_experiment as run_fed

    (tmp_path / "unseen_attack.json").write_text(json.dumps(run_unseen_attack_experiment(), default=float))
    (tmp_path / "federated.json").write_text(json.dumps(run_fed(rounds=5), default=float))
    report = build_combined_report(tmp_path)
    assert "Unseen attack recovery" in report and "Federated learning" in report
    assert "Static versus adaptive honeypot" not in report
    assert (tmp_path / "report.md").read_text() == report
    main(["report", "--out", str(tmp_path)])
