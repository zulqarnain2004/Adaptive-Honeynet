import json

import numpy as np
import pytest

from src.federated import (
    FederatedClient, FederatedServer, clip_norms, coordinate_median, decode_update, encode_update, fedavg,
    federated_scaler, flatten, format_markdown, krum, main, partition_non_iid, run_federated,
    run_federated_experiment, synthetic_world, train_centralized, train_local_only, trimmed_mean, unflatten,
)
from src.message_bus import MessageBus
from src.numpy_mlp import NumpyMLP


def test_flatten_unflatten_roundtrip_and_wire_encoding():
    params = NumpyMLP(4, hidden=(3,), seed=1).get_params()
    assert all(np.array_equal(a, b) for a, b in zip(params, unflatten(flatten(params), params)))
    decoded = decode_update(json.loads(json.dumps(encode_update(params))))
    assert all(np.allclose(a, b) for a, b in zip(params, decoded))
    bad = encode_update(params)
    bad["data"] = bad["data"][:-1]
    with pytest.raises(ValueError):
        decode_update(bad)


def test_partition_covers_every_sample_once_and_respects_min_size():
    groups = np.repeat(np.arange(6), 100)
    parts = partition_non_iid(groups, 4, alpha=0.5, seed=3, min_size=20)
    everything = np.concatenate(parts)
    assert sorted(everything.tolist()) == list(range(600)) and len(set(everything.tolist())) == 600
    assert min(len(p) for p in parts) >= 20


def test_smaller_alpha_gives_more_skewed_partitions():
    groups = np.repeat(np.arange(5), 400)

    def skew(alpha):
        parts = partition_non_iid(groups, 5, alpha, seed=0, min_size=5)
        return np.mean([np.max(np.bincount(groups[p], minlength=5)) / len(p) for p in parts])

    assert skew(0.05) > skew(5.0) + 0.2


def test_partition_raises_when_impossible():
    with pytest.raises(ValueError):
        partition_non_iid(np.zeros(10, dtype=int), 5, alpha=0.01, seed=0, min_size=9)


def test_federated_scaler_matches_pooled_statistics():
    rng = np.random.RandomState(0)
    parts = [rng.randn(50, 3) * 2 + 1, rng.randn(80, 3) * 5 - 3, rng.randn(20, 3)]
    mean, std = federated_scaler(parts)
    pooled = np.vstack(parts)
    assert np.allclose(mean, pooled.mean(axis=0)) and np.allclose(std, pooled.std(axis=0))


def test_aggregators_on_known_inputs():
    updates = [np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.array([3.0, 3.0]), np.array([100.0, -100.0])]
    assert np.allclose(fedavg(updates[:3], np.array([1, 1, 2])), [2.25, 2.25])
    assert np.allclose(coordinate_median(updates), [2.5, 1.5])
    assert np.allclose(trimmed_mean(updates, trim_ratio=0.25), [2.5, 1.5])
    honest = [np.array([1.0, 1.0]) + 0.01 * i for i in range(5)] + [np.array([50.0, 50.0])]
    assert np.linalg.norm(krum(honest, n_byzantine=1) - np.array([1.0, 1.0])) < 0.1


def test_trimmed_mean_degrades_gracefully_with_few_updates():
    assert np.allclose(trimmed_mean([np.array([1.0]), np.array([3.0])], trim_ratio=0.5), [2.0])


def test_clip_norms_bounds_only_large_updates():
    small, big = np.array([0.3, 0.4]), np.array([30.0, 40.0])
    out = clip_norms([small, big], 1.0)
    assert np.allclose(out[0], small) and np.linalg.norm(out[1]) == pytest.approx(1.0)


def test_server_validates_updates_and_aggregates_weighted():
    model = NumpyMLP(3, hidden=(2,), seed=0)
    server = FederatedServer(model)
    size = flatten(model.get_params()).size
    with pytest.raises(ValueError, match="wrong size"):
        server.receive("a", np.zeros(size + 1), 10)
    with pytest.raises(ValueError, match="non finite"):
        server.receive("a", np.full(size, np.nan), 10)
    with pytest.raises(ValueError, match="no updates"):
        server.aggregate()
    before = flatten(model.get_params())
    server.receive("a", np.ones(size), 10)
    server.receive("b", np.ones(size) * 4, 30)
    info = server.aggregate()
    assert info["clients"] == ["a", "b"] and server.round_buffer == {}
    assert np.allclose(flatten(model.get_params()) - before, 3.25)


def test_unknown_aggregator_rejected():
    with pytest.raises(ValueError):
        FederatedServer(NumpyMLP(3), aggregator="magic")


def test_server_collects_updates_over_the_message_bus():
    bus = MessageBus()
    model = NumpyMLP(3, hidden=(2,), seed=0)
    server = FederatedServer(model)
    server.attach(bus)
    template = model.get_params()
    for i in range(3):
        update = unflatten(np.full(flatten(template).size, float(i)), template)
        bus.publish("fed.update", {"client_id": f"n{i}", "update": encode_update(update), "n_samples": 10 + i})
    assert set(server.round_buffer) == {"n0", "n1", "n2"}
    server.aggregate()
    assert server.rounds_done == 1


def test_honest_client_update_moves_model_and_attack_behaviors_differ():
    rng = np.random.RandomState(0)
    X = rng.randn(200, 4).astype("float32")
    y = (X[:, 0] > 0).astype(int)
    model = NumpyMLP(4, hidden=(4,), seed=0)
    model.fit_scaler(X)
    honest, n = FederatedClient("h", X, y).local_update(model, epochs=2, lr=0.01)
    scaled, _ = FederatedClient("s", X, y, behavior="scale", scale=10).local_update(model, epochs=2, lr=0.01)
    flipped, _ = FederatedClient("f", X, y, behavior="label_flip").local_update(model, epochs=2, lr=0.01)
    noisy, _ = FederatedClient("n", X, y, behavior="noise").local_update(model, epochs=2, lr=0.01)
    assert n == 200 and np.linalg.norm(honest) > 0
    assert np.linalg.norm(scaled) == pytest.approx(10 * np.linalg.norm(honest), rel=1e-6)
    assert np.dot(honest, flipped) < np.dot(honest, honest)
    assert np.linalg.norm(noisy) > np.linalg.norm(honest)


def test_local_update_does_not_mutate_the_global_model():
    rng = np.random.RandomState(0)
    X = rng.randn(100, 3).astype("float32")
    y = (X[:, 0] > 0).astype(int)
    model = NumpyMLP(3, hidden=(3,), seed=0)
    model.fit_scaler(X)
    before = flatten(model.get_params())
    FederatedClient("c", X, y).local_update(model, epochs=2, lr=0.01)
    assert np.array_equal(before, flatten(model.get_params()))


@pytest.fixture(scope="module")
def world():
    return synthetic_world(n_nodes=5, alpha=0.5, seed=0)


def test_federation_beats_isolated_nodes_and_approaches_centralized(world):
    clients, X_eval, y_eval = world
    d = X_eval.shape[1]
    local = train_local_only(clients, d, X_eval, y_eval)["mean_f1"]
    central = train_centralized(clients, d, X_eval, y_eval)["f1"]
    fed = run_federated(clients, d, X_eval, y_eval, "fedavg", rounds=30, local_epochs=2)["final"]["f1"]
    assert fed > local + 0.15
    assert fed > central - 0.1


def test_history_records_every_round(world):
    clients, X_eval, y_eval = world
    out = run_federated(clients, X_eval.shape[1], X_eval, y_eval, rounds=4, local_epochs=1)
    assert len(out["history"]) == 4 and out["final"] == out["history"][-1]


def test_scaled_poisoner_breaks_fedavg_but_clipping_and_trimming_recover(world):
    clients, X_eval, y_eval = world
    d = X_eval.shape[1]
    poisoned = [FederatedClient(c.client_id, c.X, c.y, behavior=("scale" if i == 0 else "honest"), seed=c.seed)
                for i, c in enumerate(clients)]
    kw = dict(rounds=30, local_epochs=2)
    plain = run_federated(poisoned, d, X_eval, y_eval, "fedavg", **kw)["final"]["f1"]
    clipped = run_federated(poisoned, d, X_eval, y_eval, "fedavg", clip=2.0, **kw)["final"]["f1"]
    trimmed = run_federated(poisoned, d, X_eval, y_eval, "trimmed_mean", **kw)["final"]["f1"]
    assert plain < 0.6
    assert clipped > plain + 0.3 and trimmed > plain + 0.3


def test_experiment_structure_and_extreme_non_iid_is_harder():
    result = run_federated_experiment(seed=0, rounds=20)
    moderate, extreme = result["scenarios"]["moderate_non_iid"], result["scenarios"]["extreme_non_iid"]
    assert extreme["fedavg_clean"]["f1"] < moderate["fedavg_clean"]["f1"]
    assert set(moderate["poisoned_scale"]) == {"fedavg", "fedavg_clipped", "median", "trimmed_mean", "krum"}
    assert "poisoned_scale" not in extreme
    assert "Scenario: moderate_non_iid" in format_markdown(result)


def test_cli_writes_outputs(tmp_path):
    main(["--out", str(tmp_path), "--rounds", "5"])
    assert json.loads((tmp_path / "federated.json").read_text())["nodes"] == 5
    assert "Federated learning" in (tmp_path / "federated.md").read_text()
