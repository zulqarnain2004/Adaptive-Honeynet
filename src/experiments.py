import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.checkpoint_manager import ModelCheckpointManager
from src.csp_astar_planner import NetworkTopology
from src.dqn_agent import DQNAgent
from src.retraining_gate import (
    GateThresholds, PoisoningFilter, RetrainingGate, StagingStore, TriggerConfig, evaluate_model,
)
from src.rl_session_env import (
    SessionHoneypotEnv, evaluate_policy, follow_heat_policy, never_move_policy, random_policy,
)
from src.rl_training import DEFAULT_AGENT_KWARGS, train_dqn

CONDITIONS = {
    "baseline_attacker": {},
    "hopping_attacker": {"attacker_hop_prob": 0.25},
    "cautious_attacker": {"aware_duration": 40, "fingerprint_scale": None},
}


def _ci95(values) -> float:
    values = np.asarray(values, dtype="float64")
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def run_deception_experiment(train_episodes: int = 800, eval_episodes: int = 100, seeds=(0, 1, 2),
                             n_zones: int = 5, topology_seed: int = 42) -> dict:
    stealth = NetworkTopology(n_zones=n_zones, seed=topology_seed).stealth_score
    conditions = {k: {kk: vv for kk, vv in v.items() if vv is not None and kk != "fingerprint_scale"}
                  for k, v in CONDITIONS.items()}
    trained = []
    for seed in seeds:
        env = SessionHoneypotEnv(n_zones=n_zones, stealth=stealth, seed=seed + 1000)
        agent = DQNAgent(env.state_dim, env.action_space_size, seed=seed, **DEFAULT_AGENT_KWARGS)
        train_dqn(agent, env, train_episodes, guide_policy=follow_heat_policy, guide_prob=0.5, epsilon_fraction=0.6)
        trained.append(agent)

    results = {}
    for cond_name, env_kwargs in conditions.items():
        def factory(seed, env_kwargs=env_kwargs):
            return SessionHoneypotEnv(n_zones=n_zones, stealth=stealth, seed=seed, **env_kwargs)

        rows = {}
        for name, policy in (("never_move", never_move_policy), ("random", random_policy),
                             ("follow_heat_heuristic", follow_heat_policy)):
            per = [evaluate_policy(policy, factory, eval_episodes, seed=50_000 + 1000 * s) for s in seeds]
            rows[name] = per
        dqn_per = []
        for agent, s in zip(trained, seeds):
            policy = lambda env, state, agent=agent: agent.act_greedy(state.astype("float32"))
            dqn_per.append(evaluate_policy(policy, factory, eval_episodes, seed=50_000 + 1000 * s))
        rows["dqn_agent"] = dqn_per

        results[cond_name] = {}
        for name, per in rows.items():
            rewards = [r["mean_reward"] for r in per]
            results[cond_name][name] = {
                "mean_reward": float(np.mean(rewards)),
                "ci95": _ci95(rewards) if len(rewards) > 1 else 0.0,
                "mean_engaged_steps": float(np.mean([r["mean_engaged_steps"] for r in per])),
                "mean_fingerprints": float(np.mean([r["mean_fingerprints"] for r in per])),
                "mean_moves": float(np.mean([r["mean_moves"] for r in per])),
                "per_seed_rewards": rewards,
            }
    return {
        "experiment": "static_vs_adaptive_honeypot", "train_episodes": train_episodes,
        "eval_episodes_per_seed": eval_episodes, "seeds": list(seeds), "results": results,
    }


def _synthetic_attack(kind: str, n: int, rng, d: int = 6):
    X = rng.randn(n, d).astype("float32")
    if kind == "A":
        X[:, 0] += 5.0
    else:
        X[:, 1] += 5.0
        X[:, 2] -= 4.0
    return X


def synthetic_unseen_data(seed: int = 0, d: int = 6) -> dict:
    rng = np.random.RandomState(seed)

    def make(n_benign, n_attack, kind):
        X = np.vstack([rng.randn(n_benign, d).astype("float32"), _synthetic_attack(kind, n_attack, rng, d)])
        y = np.array([0] * n_benign + [1] * n_attack, dtype="int8")
        order = rng.permutation(len(y))
        return X[order], y[order]

    base = make(600, 300, "A")
    reference = make(400, 200, "A")
    new = make(300, 300, "B")
    test_b = make(300, 300, "B")
    return {"X_base": base[0], "y_base": base[1], "X_ref": reference[0], "y_ref": reference[1],
            "X_new": new[0], "y_new": new[1], "X_test_new": test_b[0], "y_test_new": test_b[1]}


def default_trainer(X, y):
    return HistGradientBoostingClassifier(max_iter=80, random_state=0).fit(X, y)


def run_unseen_attack_experiment(data: dict = None, trainer=default_trainer, seed: int = 0) -> dict:
    data = data or synthetic_unseen_data(seed)
    d = data["X_base"].shape[1]

    def build_gate(tmp, model):
        return RetrainingGate(
            current_model=model, trainer=trainer, checkpoint=ModelCheckpointManager(tmp, "clf"),
            base_data=(data["X_base"], data["y_base"]), reference_sets={"reference": (data["X_ref"], data["y_ref"])},
            staging=StagingStore(d), poison_filter=PoisoningFilter(data["X_base"]), thresholds=GateThresholds(),
            trigger=TriggerConfig(min_new_samples=1), mode="manual",
        )

    baseline = trainer(data["X_base"], data["y_base"])
    before_new = evaluate_model(baseline, data["X_test_new"], data["y_test_new"])
    before_ref = evaluate_model(baseline, data["X_ref"], data["y_ref"])
    out = {"experiment": "unseen_attack_recovery", "before": {"new_attack": before_new, "reference": before_ref}}

    with tempfile.TemporaryDirectory() as tmp:
        gate = build_gate(tmp, baseline)
        y_new = data["y_new"]
        X_new = data["X_new"]
        gate.staging.add(X_new[y_new == 1], np.ones(int((y_new == 1).sum())), "honeypot",
                         source_ids=[f"10.7.{i % 60}.{i % 250}" for i in range(int((y_new == 1).sum()))])
        gate.staging.add(X_new[y_new == 0], np.zeros(int((y_new == 0).sum())), "client")
        report = gate.run_cycle()
        out["gate_status"] = report["status"]
        out["gate_checks"] = {k: bool(v["passed"]) for k, v in report.get("checks", {}).items()}
        if report["status"] == "pending_approval":
            gate.approve(report["version"], analyst="experiment")
            after = gate.current_model
            out["after"] = {
                "new_attack": evaluate_model(after, data["X_test_new"], data["y_test_new"]),
                "reference": evaluate_model(after, data["X_ref"], data["y_ref"]),
            }

    with tempfile.TemporaryDirectory() as tmp:
        gate = build_gate(tmp, baseline)
        rng = np.random.RandomState(seed + 99)
        n = 300
        gate.staging.add(_synthetic_attack("A", n, rng, d), np.zeros(n), "hitl",
                         source_ids=[f"11.1.{i % 200}.{i % 250}" for i in range(n)])
        gate.staging.add(rng.randn(n, d).astype("float32"), np.zeros(n), "client")
        gate.staging.add(_synthetic_attack("B", 60, rng, d), np.ones(60), "honeypot",
                         source_ids=[f"12.1.{i}.1" for i in range(60)])
        poisoned = gate.run_cycle()
        out["poisoned_run"] = {
            "gate_status": poisoned["status"],
            "checks_failed": [k for k, v in poisoned.get("checks", {}).items() if not v["passed"]],
            "current_version_unchanged": gate.checkpoint.manifest["current_version"] == 1,
        }
    return out


def run_multi_agent_experiment(train_episodes: int = 600, eval_episodes: int = 60, seeds=(0, 1), n_zones: int = 6,
                               n_attackers: int = 3, topology_seed: int = 42) -> dict:
    from src.multi_agent import (
        MultiAgentDQN, MultiHoneypotEnv, coordinated_policy, evaluate_multi, greedy_all_policy, masked_greedy_policy,
        never_move_policy as mnever, train_multi_agent,
    )

    stealth = NetworkTopology(n_zones=n_zones, seed=topology_seed).stealth_score
    results = {}
    for n_agents in (1, 3):
        def factory(seed, n_agents=n_agents):
            return MultiHoneypotEnv(n_zones, n_agents, n_attackers, stealth=stealth, seed=seed)

        rows = {}
        for name, policy in (("never_move", mnever), ("greedy_all_follow_hottest", greedy_all_policy),
                             ("coordinated_heuristic", coordinated_policy)):
            per = [evaluate_multi(policy, factory, eval_episodes, seed=70_000 + 1000 * s) for s in seeds]
            rows[name] = per
        learned, masked = [], []
        for s in seeds:
            env = factory(s + 1000)
            learner = MultiAgentDQN(n_agents, env.obs_dim, env.action_space_size, mode="shared", seed=s, **DEFAULT_AGENT_KWARGS)
            train_multi_agent(env, learner, train_episodes, guide_policy=coordinated_policy, guide_prob=0.7)
            learned.append(evaluate_multi(lambda e, o, l=learner: l.act(o, greedy=True), factory, eval_episodes, seed=70_000 + 1000 * s))
            masked.append(evaluate_multi(masked_greedy_policy(learner), factory, eval_episodes, seed=70_000 + 1000 * s))
        rows["dqn_shared"] = learned
        rows["dqn_shared_masked"] = masked

        results[f"{n_agents}_honeypots"] = {}
        for name, per in rows.items():
            rewards = [r["mean_team_reward"] for r in per]
            results[f"{n_agents}_honeypots"][name] = {
                "mean_team_reward": float(np.mean(rewards)), "ci95": _ci95(rewards),
                "mean_engaged_per_step": float(np.mean([r["mean_engaged_per_step"] for r in per])),
                "mean_fingerprints": float(np.mean([r["mean_fingerprints"] for r in per])),
                "mean_moves": float(np.mean([r["mean_moves"] for r in per])),
                "mean_refused_moves": float(np.mean([r["mean_refused_moves"] for r in per])),
            }
    return {"experiment": "multi_agent_honeypots", "train_episodes": train_episodes, "eval_episodes_per_seed": eval_episodes,
            "seeds": list(seeds), "attackers": n_attackers, "zones": n_zones, "results": results}


def format_multi_agent_markdown(result: dict) -> str:
    lines = ["## Multi agent honeypot placement", "",
             f"Zones: {result['zones']}, simultaneous attackers: {result['attackers']}, training episodes per seed: "
             f"{result['train_episodes']}, seeds: {result['seeds']}"]
    for setting, rows in result["results"].items():
        lines += ["", f"Setting: {setting}", "", "| policy | team reward | 95% CI | attackers engaged per step | fingerprints | moves | refused moves |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, r in rows.items():
            lines.append(f"| {name} | {r['mean_team_reward']:.2f} | {r['ci95']:.2f} | {r['mean_engaged_per_step']:.2f} | "
                         f"{r['mean_fingerprints']:.2f} | {r['mean_moves']:.1f} | {r['mean_refused_moves']:.1f} |")
    return "\n".join(lines) + "\n"


def run_adversarial_experiment(seed: int = 0) -> dict:
    from src.adversarial_eval import FeatureConstraints, compare_defense, run_robustness_suite, train_surrogate
    from src.rl_probe import build_probe_pipeline, compare_move_bait

    rng = np.random.RandomState(seed)
    d = 8

    def make(n_b, n_a):
        Xb = rng.randn(n_b, d)
        Xa = rng.randn(n_a, d)
        Xa[:, 0] += 3.0
        Xa[:, 1] += 2.0
        Xa[:, 2] -= 1.5
        return np.vstack([Xb, Xa]).astype("float32"), np.array([0] * n_b + [1] * n_a)

    X_train, y_train = make(1500, 750)
    X_test, y_test = make(500, 300)
    names = [f"f{i}" for i in range(d)]
    constraints = FeatureConstraints.from_data(names, X_train, increase_only=[])
    model = default_trainer(X_train, y_train)
    surrogate = train_surrogate(X_train, y_train, seed=seed)
    attacks = X_test[y_test == 1]
    suite = run_robustness_suite(model, attacks, constraints, surrogate, eps_list=(0.25, 0.5, 1.0, 2.0), queries=120, seed=seed)
    defense = compare_defense(default_trainer, X_train, y_train, attacks, constraints, surrogate, eps_list=(0.5, 1.0), seed=seed)
    bait = compare_move_bait(build_probe_pipeline, np.zeros(1, dtype="float32"), cooldowns=(0, 10, 25), reserves=(0.0, 0.3), n_flows=200)
    return {"experiment": "adversarial_robustness_synthetic", "robustness": suite, "adversarial_training": defense,
            "move_bait_probe": bait}


def format_adversarial_markdown(result: dict) -> str:
    lines = ["## Adversarial robustness (synthetic detector)", "",
             "Evasion rate is the share of detected attacks that become undetected after the perturbation, budget in feature standard deviations.",
             "", "| budget | fgsm transfer | pgd transfer | black box search |", "| --- | --- | --- | --- |"]
    for eps, row in result["robustness"].items():
        lines.append(f"| {eps} | {row['fgsm_transfer']['evasion_rate']:.2f} | {row['pgd_transfer']['evasion_rate']:.2f} | "
                     f"{row['blackbox_search']['evasion_rate']:.2f} |")
    lines += ["", "Adversarial training, worst case recall after attack:", "",
              "| budget | baseline | adversarially trained | clean recall baseline | clean recall hardened |", "| --- | --- | --- | --- | --- |"]
    for eps, row in result["adversarial_training"].items():
        b, h = row["baseline"], row["adversarially_trained"]
        lines.append(f"| {eps} | {b['worst_recall_after_attack']:.2f} | {h['worst_recall_after_attack']:.2f} | "
                     f"{b['recall_clean']:.2f} | {h['recall_clean']:.2f} |")
    lines += ["", "Move bait probe (attacker cycles target zones to force honeypot moves):", "",
              "| guard | moves per 100 flows | lowest resource budget | moves refused |", "| --- | --- | --- | --- |"]
    for name, r in result["move_bait_probe"].items():
        lines.append(f"| {name} | {r['moves_per_100_flows']:.1f} | {r['min_resource_budget']:.2f} | {r['moves_refused_by_guard']} |")
    return "\n".join(lines) + "\n"


def format_markdown(deception: dict = None, unseen: dict = None) -> str:
    lines = []
    if deception:
        lines.append("## Static versus adaptive honeypot")
        lines.append("")
        lines.append(f"Training episodes per seed: {deception['train_episodes']}, evaluation episodes per seed: "
                     f"{deception['eval_episodes_per_seed']}, seeds: {deception['seeds']}")
        for cond, rows in deception["results"].items():
            lines.append("")
            lines.append(f"Condition: {cond}")
            lines.append("")
            lines.append("| policy | mean reward | 95% CI | engaged steps | fingerprints | moves |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for name, r in rows.items():
                lines.append(f"| {name} | {r['mean_reward']:.2f} | {r['ci95']:.2f} | {r['mean_engaged_steps']:.1f} | "
                             f"{r['mean_fingerprints']:.2f} | {r['mean_moves']:.1f} |")
    if unseen:
        lines.append("")
        lines.append("## Unseen attack recovery")
        lines.append("")
        b, a = unseen["before"], unseen.get("after")
        lines.append(f"Gate status: {unseen['gate_status']}")
        lines.append("")
        lines.append("| stage | new attack recall | new attack f1 | reference recall | reference f1 |")
        lines.append("| --- | --- | --- | --- | --- |")
        lines.append(f"| before retraining | {b['new_attack']['recall']:.3f} | {b['new_attack']['f1']:.3f} | "
                     f"{b['reference']['recall']:.3f} | {b['reference']['f1']:.3f} |")
        if a:
            lines.append(f"| after gated retraining | {a['new_attack']['recall']:.3f} | {a['new_attack']['f1']:.3f} | "
                         f"{a['reference']['recall']:.3f} | {a['reference']['f1']:.3f} |")
        p = unseen["poisoned_run"]
        lines.append("")
        lines.append(f"Poisoned batch: gate status {p['gate_status']}, failed checks {p['checks_failed']}, "
                     f"current model unchanged {p['current_version_unchanged']}")
    return "\n".join(lines) + "\n"


def build_combined_report(out: Path) -> str:
    out = Path(out)
    parts = []

    def load(name):
        path = out / name
        return json.loads(path.read_text()) if path.exists() else None

    deception, unseen = load("deception.json"), load("unseen_attack.json")
    if deception or unseen:
        parts.append(format_markdown(deception, unseen))
    multi = load("multi_agent.json")
    if multi:
        parts.append(format_multi_agent_markdown(multi))
    adversarial = load("adversarial.json")
    if adversarial:
        parts.append(format_adversarial_markdown(adversarial))
    federated = load("federated.json")
    if federated:
        from src.federated import format_markdown as format_federated

        parts.append(format_federated(federated))
    report = "\n".join(parts)
    (out / "report.md").write_text(report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the adaptiveness experiments")
    parser.add_argument("which", choices=["deception", "unseen", "multiagent", "adversarial", "all", "report"])
    parser.add_argument("--out", default="results/experiments")
    parser.add_argument("--train-episodes", type=int, default=800)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--npz", default=None)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.which == "report":
        print(build_combined_report(out))
        return
    deception = unseen = None
    if args.which in ("deception", "all"):
        deception = run_deception_experiment(args.train_episodes, args.eval_episodes, tuple(args.seeds))
        (out / "deception.json").write_text(json.dumps(deception, indent=2))
    if args.which in ("unseen", "all"):
        data = dict(np.load(args.npz)) if args.npz else None
        unseen = run_unseen_attack_experiment(data)
        (out / "unseen_attack.json").write_text(json.dumps(unseen, indent=2, default=float))
    report = format_markdown(deception, unseen)
    if args.which in ("multiagent", "all"):
        multi = run_multi_agent_experiment(min(args.train_episodes, 600), min(args.eval_episodes, 60), tuple(args.seeds[:2]))
        (out / "multi_agent.json").write_text(json.dumps(multi, indent=2))
        report += "\n" + format_multi_agent_markdown(multi)
    if args.which in ("adversarial", "all"):
        adv = run_adversarial_experiment()
        (out / "adversarial.json").write_text(json.dumps(adv, indent=2, default=float))
        report += "\n" + format_adversarial_markdown(adv)
    (out / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
