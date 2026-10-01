import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class NumpyMLP:
    def __init__(self, input_dim: int, hidden=(32, 16), seed: int = 0):
        self.input_dim = input_dim
        self.hidden = tuple(hidden)
        self.seed = seed
        rng = np.random.RandomState(seed)
        sizes = [input_dim, *self.hidden, 1]
        self.W = [rng.randn(a, b) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mean = np.zeros(input_dim)
        self.std = np.ones(input_dim)
        self._scaler_fixed = False

    def set_scaler(self, mean, std):
        self.mean = np.asarray(mean, dtype="float64")
        self.std = np.where(np.asarray(std, dtype="float64") > 1e-9, np.asarray(std, dtype="float64"), 1.0)
        self._scaler_fixed = True

    def fit_scaler(self, X):
        X = np.asarray(X, dtype="float64")
        self.set_scaler(X.mean(axis=0), X.std(axis=0))

    def _forward(self, Z):
        acts = [Z]
        pre = []
        a = Z
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            pre.append(z)
            a = np.maximum(z, 0.0) if i < len(self.W) - 1 else z
            acts.append(a)
        return acts, pre

    def _standardize(self, X):
        return (np.asarray(X, dtype="float64") - self.mean) / self.std

    def decision_logit(self, X) -> np.ndarray:
        acts, _ = self._forward(self._standardize(X))
        return acts[-1][:, 0]

    def predict_proba(self, X) -> np.ndarray:
        p = _sigmoid(self.decision_logit(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.decision_logit(X) >= 0).astype(int)

    def input_gradient(self, X) -> np.ndarray:
        acts, pre = self._forward(self._standardize(X))
        grad = np.ones((len(acts[-1]), 1))
        for i in range(len(self.W) - 1, -1, -1):
            if i < len(self.W) - 1:
                grad = grad * (pre[i] > 0)
            grad = grad @ self.W[i].T
        return grad / self.std

    def fit(self, X, y, epochs: int = 30, batch_size: int = 128, lr: float = 0.003, weight_decay: float = 1e-5,
            sample_weight=None, seed: int = None, prox_center: list = None, prox_mu: float = 0.0):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64")
        if not self._scaler_fixed:
            self.fit_scaler(X)
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype="float64")
        rng = np.random.RandomState(self.seed if seed is None else seed)
        m = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        v = [np.zeros_like(w) for w in self.W] + [np.zeros_like(b) for b in self.b]
        step = 0
        Z_all = self._standardize(X)
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                idx = order[start:start + batch_size]
                Z, target, w = Z_all[idx], y[idx], weights[idx]
                acts, pre = self._forward(Z)
                p = _sigmoid(acts[-1][:, 0])
                delta = ((p - target) * w / max(w.sum(), 1e-9))[:, None]
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
                n_layers = len(self.W)
                for i in range(len(self.W) - 1, -1, -1):
                    grads_W[i] = acts[i].T @ delta + weight_decay * self.W[i]
                    grads_b[i] = delta.sum(axis=0)
                    if prox_center is not None and prox_mu > 0.0:
                        grads_W[i] = grads_W[i] + prox_mu * (self.W[i] - prox_center[i])
                        grads_b[i] = grads_b[i] + prox_mu * (self.b[i] - prox_center[n_layers + i])
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (pre[i - 1] > 0)
                step += 1
                params = self.W + self.b
                grads = grads_W + grads_b
                for j, (param, grad) in enumerate(zip(params, grads)):
                    m[j] = 0.9 * m[j] + 0.1 * grad
                    v[j] = 0.999 * v[j] + 0.001 * grad * grad
                    m_hat = m[j] / (1 - 0.9 ** step)
                    v_hat = v[j] / (1 - 0.999 ** step)
                    param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return self

    def get_params(self) -> list:
        return [w.copy() for w in self.W] + [b.copy() for b in self.b]

    def set_params(self, params: list):
        n = len(self.W)
        if len(params) != 2 * n:
            raise ValueError(f"expected {2 * n} parameter arrays, got {len(params)}")
        for i in range(n):
            if params[i].shape != self.W[i].shape or params[n + i].shape != self.b[i].shape:
                raise ValueError("parameter shape mismatch")
        self.W = [np.array(p, dtype="float64") for p in params[:n]]
        self.b = [np.array(p, dtype="float64") for p in params[n:]]

    def clone(self):
        other = NumpyMLP(self.input_dim, self.hidden, self.seed)
        other.set_params(self.get_params())
        other.mean, other.std, other._scaler_fixed = self.mean.copy(), self.std.copy(), self._scaler_fixed
        return other
