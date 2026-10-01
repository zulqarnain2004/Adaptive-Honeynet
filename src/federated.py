import json
from dataclasses import dataclass, field

import numpy as np

from src.numpy_mlp import NumpyMLP


def flatten(params: list) -> np.ndarray:
    return np.concatenate([p.ravel() for p in params])


def unflatten(vector: np.ndarray, template: list) -> list:
    out, start = [], 0
    for t in template:
        size = t.size
        out.append(vector[start:start + size].reshape(t.shape))
        start += size
    return out


def encode_update(update: list) -> dict:
    return {"shapes": [list(u.shape) for u in update], "data": flatten(update).tolist()}


def decode_update(payload: dict) -> list:
    flat = np.asarray(payload["data"], dtype="float64")
    out, start = [], 0
    for shape in payload["shapes"]:
        size = int(np.prod(shape))
        out.append(flat[start:start + size].reshape(shape))
        start += size
    if start != len(flat):
        raise ValueError("payload length does not match declared shapes")
    return out


def partition_non_iid(groups: np.ndarray, n_clients: int, alpha: float, seed: int = 0, min_size: int = 10) -> list:
    groups = np.asarray(groups)
    rng = np.random.RandomState(seed)
    for _ in range(100):
        parts = [[] for _ in range(n_clients)]
        for g in np.unique(groups):
            idx = rng.permutation(np.where(groups == g)[0])
            shares = rng.dirichlet(alpha * np.ones(n_clients))
            cuts = (np.cumsum(shares) * len(idx)).astype(int)[:-1]
            for client, chunk in enumerate(np.split(idx, cuts)):
                parts[client].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
    raise ValueError("could not build a partition with every client above min_size; raise alpha or lower min_size")


def federated_scaler(client_data: list) -> tuple:
    n = sum(len(X) for X in client_data)
    total = sum(X.sum(axis=0) for X in client_data)
    total_sq = sum((X.astype("float64") ** 2).sum(axis=0) for X in client_data)
    mean = total / n
    var = np.maximum(total_sq / n - mean ** 2, 0.0)
    return mean, np.sqrt(var)


def fedavg(updates: list, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype="float64")
    return (np.stack(updates) * (weights / weights.sum())[:, None]).sum(axis=0)


def coordinate_median(updates: list, weights=None) -> np.ndarray:
    return np.median(np.stack(updates), axis=0)


def trimmed_mean(updates: list, weights=None, trim_ratio: float = 0.2) -> np.ndarray:
    stacked = np.sort(np.stack(updates), axis=0)
    k = int(np.floor(trim_ratio * len(updates)))
    if 2 * k >= len(updates):
        k = max(0, (len(updates) - 1) // 2)
    return stacked[k:len(updates) - k].mean(axis=0)


def krum(updates: list, weights=None, n_byzantine: int = 1) -> np.ndarray:
    stacked = np.stack(updates)
    n = len(stacked)
    m = max(1, n - n_byzantine - 2)
    dists = ((stacked[:, None, :] - stacked[None, :, :]) ** 2).sum(axis=2)
    scores = [np.sort(np.delete(dists[i], i))[:m].sum() for i in range(n)]
    return stacked[int(np.argmin(scores))]


def clip_norms(updates: list, max_norm: float) -> list:
    clipped = []
    for u in updates:
        norm = np.linalg.norm(u)
        clipped.append(u * (max_norm / norm) if norm > max_norm else u)
    return clipped


AGGREGATORS = {"fedavg": fedavg, "median": coordinate_median, "trimmed_mean": trimmed_mean, "krum": krum}


@dataclass
class FederatedClient:
    client_id: str
    X: np.ndarray
    y: np.ndarray
    behavior: str = "honest"
    scale: float = 20.0
    seed: int = 0

    def local_update(self, global_model: NumpyMLP, epochs: int, lr: float, batch_size: int = 64,
                     prox_mu: float = 0.0) -> tuple:
        model = global_model.clone()
        before = flatten(model.get_params())
        y = self.y
        if self.behavior == "label_flip":
            y = 1 - y
        model.fit(self.X, y, epochs=epochs, lr=lr, batch_size=batch_size, seed=self.seed,
                  prox_center=global_model.get_params(), prox_mu=prox_mu)
        delta = flatten(model.get_params()) - before
        if self.behavior == "scale":
            delta = delta * self.scale
        elif self.behavior == "noise":
            delta = np.random.RandomState(self.seed).randn(len(delta)) * np.abs(delta).mean() * 50
        return delta, len(self.X)


class FederatedServer:
    def __init__(self, model: NumpyMLP, aggregator: str = "fedavg", clip: float = None, server_lr: float = 1.0,
                 **aggregator_kwargs):
        if aggregator not in AGGREGATORS:
            raise ValueError(f"unknown aggregator {aggregator}; choose from {sorted(AGGREGATORS)}")
        self.model = model
        self.aggregator_name = aggregator
        self.aggregator_kwargs = aggregator_kwargs
        self.clip = clip
        self.server_lr = server_lr
        self.round_buffer = {}
        self.rounds_done = 0

    def receive(self, client_id: str, delta: np.ndarray, n_samples: int):
        if delta.shape != flatten(self.model.get_params()).shape:
            raise ValueError("update has the wrong size for this model")
        if not np.isfinite(delta).all():
            raise ValueError("update contains non finite values")
        self.round_buffer[client_id] = (np.asarray(delta, dtype="float64"), int(n_samples))

    def attach(self, bus, topic: str = "fed.update"):
        def handler(message):
            self.receive(message["client_id"], flatten(decode_update(message["update"])), message["n_samples"])
        bus.subscribe(topic, handler)

    def aggregate(self) -> dict:
        if not self.round_buffer:
            raise ValueError("no updates received this round")
        ids = sorted(self.round_buffer)
        updates = [self.round_buffer[i][0] for i in ids]
        weights = np.array([self.round_buffer[i][1] for i in ids], dtype="float64")
        if self.clip is not None:
            updates = clip_norms(updates, self.clip)
        fn = AGGREGATORS[self.aggregator_name]
        merged = fn(updates, weights, **self.aggregator_kwargs) if self.aggregator_name != "fedavg" else fn(updates, weights)
        current = self.model.get_params()
        new_flat = flatten(current) + self.server_lr * merged
        self.model.set_params(unflatten(new_flat, current))
        self.round_buffer = {}
        self.rounds_done += 1
        return {"round": self.rounds_done, "clients": ids, "update_norm": float(np.linalg.norm(merged))}


def evaluate_binary(model: NumpyMLP, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / max(1, len(y)), "precision": precision, "recall": recall, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def run_federated(clients: list, input_dim: int, X_eval, y_eval, aggregator: str = "fedavg", rounds: int = 15,
                  local_epochs: int = 3, lr: float = 0.003, clip: float = None, seed: int = 0,
                  hidden=(32, 16), prox_mu: float = 0.0, server_lr: float = 1.0, **aggregator_kwargs) -> dict:
    model = NumpyMLP(input_dim, hidden=hidden, seed=seed)
    mean, std = federated_scaler([c.X for c in clients])
    model.set_scaler(mean, std)
    server = FederatedServer(model, aggregator, clip=clip, server_lr=server_lr, **aggregator_kwargs)
    history = []
    for r in range(rounds):
        for client in clients:
            delta, n = client.local_update(server.model, local_epochs, lr, prox_mu=prox_mu)
            server.receive(client.client_id, delta, n)
        server.aggregate()
        history.append(evaluate_binary(server.model, X_eval, y_eval))
    return {"model": server.model, "history": history, "final": history[-1]}


def train_local_only(clients: list, input_dim: int, X_eval, y_eval, epochs: int = 30, lr: float = 0.003, seed: int = 0,
                     hidden=(32, 16)) -> dict:
    mean, std = federated_scaler([c.X for c in clients])
    results = []
    for c in clients:
        model = NumpyMLP(input_dim, hidden=hidden, seed=seed)
        model.set_scaler(mean, std)
        model.fit(c.X, c.y, epochs=epochs, lr=lr)
        results.append(evaluate_binary(model, X_eval, y_eval))
    return {"per_client": results, "mean_f1": float(np.mean([r["f1"] for r in results])),
            "mean_recall": float(np.mean([r["recall"] for r in results]))}


def train_centralized(clients: list, input_dim: int, X_eval, y_eval, epochs: int = 30, lr: float = 0.003, seed: int = 0,
                      hidden=(32, 16)) -> dict:
    X = np.vstack([c.X for c in clients])
    y = np.concatenate([c.y for c in clients])
    model = NumpyMLP(input_dim, hidden=hidden, seed=seed)
    model.fit(X, y, epochs=epochs, lr=lr)
    return evaluate_binary(model, X_eval, y_eval)


def synthetic_world(n_nodes: int = 5, alpha: float = 0.5, seed: int = 0, d: int = 8, n_types: int = 5,
                    n_benign: int = 1500, per_type: int = 250):
    rng = np.random.RandomState(seed)

    def pooled(nb, npt):
        Xs, ys, gs = [rng.randn(nb, d)], [np.zeros(nb)], [np.zeros(nb, dtype=int)]
        for k in range(n_types):
            shift = np.zeros(d)
            shift[k % d] = 4.0
            shift[(k + 3) % d] = -2.5
            Xs.append(rng.randn(npt, d) + shift)
            ys.append(np.ones(npt))
            gs.append(np.full(npt, k + 1))
        return np.vstack(Xs).astype("float32"), np.concatenate(ys).astype(int), np.concatenate(gs)

    X, y, groups = pooled(n_benign, per_type)
    X_eval, y_eval, _ = pooled(n_benign // 2, per_type // 2)
    parts = partition_non_iid(groups, n_nodes, alpha, seed=seed + 1, min_size=10)
    clients = [FederatedClient(f"node-{i}", X[idx], y[idx], seed=i) for i, idx in enumerate(parts)]
    return clients, X_eval, y_eval


def _final(clients, d, X_eval, y_eval, aggregator, rounds, seed, **kwargs):
    return run_federated(clients, d, X_eval, y_eval, aggregator, rounds=rounds, local_epochs=2, seed=seed, **kwargs)["final"]


def run_federated_experiment(seed: int = 0, rounds: int = 30, n_nodes: int = 5) -> dict:
    out = {"experiment": "federated_learning", "nodes": n_nodes, "rounds": rounds, "scenarios": {}}
    for label, alpha in (("moderate_non_iid", 0.5), ("extreme_non_iid", 0.05)):
        clients, X_eval, y_eval = synthetic_world(n_nodes=n_nodes, alpha=alpha, seed=seed)
        d = X_eval.shape[1]
        scenario = {
            "alpha": alpha,
            "attack_types_per_node": [int(len(set(c.y))) for c in clients],
            "local_only": train_local_only(clients, d, X_eval, y_eval, seed=seed),
            "centralized": train_centralized(clients, d, X_eval, y_eval, seed=seed),
            "fedavg_clean": _final(clients, d, X_eval, y_eval, "fedavg", rounds, seed),
        }
        if label == "moderate_non_iid":
            for behavior in ("scale", "label_flip"):
                poisoned = [FederatedClient(c.client_id, c.X, c.y, behavior=("honest" if i else behavior), seed=c.seed)
                            for i, c in enumerate(clients)]
                scenario[f"poisoned_{behavior}"] = {
                    "fedavg": _final(poisoned, d, X_eval, y_eval, "fedavg", rounds, seed),
                    "fedavg_clipped": _final(poisoned, d, X_eval, y_eval, "fedavg", rounds, seed, clip=2.0),
                    "median": _final(poisoned, d, X_eval, y_eval, "median", rounds, seed),
                    "trimmed_mean": _final(poisoned, d, X_eval, y_eval, "trimmed_mean", rounds, seed),
                    "krum": _final(poisoned, d, X_eval, y_eval, "krum", rounds, seed, n_byzantine=1),
                }
        out["scenarios"][label] = scenario
    return out


def format_markdown(result: dict) -> str:
    lines = ["## Federated learning", "", f"Nodes: {result['nodes']}, rounds: {result['rounds']}"]
    for label, sc in result["scenarios"].items():
        lines += ["", f"Scenario: {label} (Dirichlet alpha {sc['alpha']})", "",
                  "| setting | f1 | recall | fpr |", "| --- | --- | --- | --- |"]
        lo = sc["local_only"]
        lines.append(f"| local only (mean over nodes) | {lo['mean_f1']:.3f} | {lo['mean_recall']:.3f} | n/a |")
        for name, r in (("centralized", sc["centralized"]), ("fedavg, all honest", sc["fedavg_clean"])):
            lines.append(f"| {name} | {r['f1']:.3f} | {r['recall']:.3f} | {r['fpr']:.3f} |")
        for behavior in ("scale", "label_flip"):
            for agg, r in sc.get(f"poisoned_{behavior}", {}).items():
                lines.append(f"| one attacker ({behavior}), {agg} | {r['f1']:.3f} | {r['recall']:.3f} | {r['fpr']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run the federated learning simulation")
    parser.add_argument("--out", default="results/experiments")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = run_federated_experiment(seed=args.seed, rounds=args.rounds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "federated.json").write_text(json.dumps(result, indent=2, default=float))
    report = format_markdown(result)
    (out / "federated.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
