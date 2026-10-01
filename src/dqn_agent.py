"""
Adaptive Deception Mesh — DQN Agent Skeleton (Phase 2, Step 10)

Pure NumPy implementation (no PyTorch/TensorFlow dependency) — a
deliberate choice for this SKELETON stage given this development
environment's disk constraints; the architecture (2-layer MLP Q-network,
experience replay, epsilon-greedy, target network) ports directly to
PyTorch later with no design changes needed once on a normal machine.

This is intentionally simple: proves the agent can learn a sensible
policy on the toy HoneypotEnv (Step 10 scope), not a production RL
implementation. Full integration with the real classifier's detection
events and the CSP/A* planner's constraints happens in a later
integration phase, per the project roadmap.
"""

import numpy as np
from collections import deque


class QNetwork:
    """Simple 2-layer MLP: state_dim -> hidden -> action_dim, manual forward/backward."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 32, lr: float = 0.01, seed: int = 42):
        rng = np.random.RandomState(seed)
        self.lr = lr
        self.W1 = rng.randn(state_dim, hidden_dim) * np.sqrt(2.0 / state_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.randn(hidden_dim, action_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(action_dim)

    def forward(self, X: np.ndarray):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        q = a1 @ self.W2 + self.b2
        cache = (X, z1, a1)
        return q, cache

    def backward(self, cache, grad_q: np.ndarray):
        X, z1, a1 = cache
        batch = X.shape[0]

        dW2 = a1.T @ grad_q / batch
        db2 = grad_q.mean(axis=0)

        da1 = grad_q @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1 / batch
        db1 = dz1.mean(axis=0)

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def copy_from(self, other: "QNetwork"):
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, gamma: float = 0.95,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.05, epsilon_decay: float = 0.995,
                 buffer_size: int = 5000, batch_size: int = 32, target_update_every: int = 20, seed: int = 42,
                 hidden_dim: int = 32, lr: float = 0.01):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.rng = np.random.RandomState(seed)

        self.q_net = QNetwork(state_dim, action_dim, hidden_dim=hidden_dim, lr=lr, seed=seed)
        self.target_net = QNetwork(state_dim, action_dim, hidden_dim=hidden_dim, lr=lr, seed=seed)
        self.target_net.copy_from(self.q_net)

        self.buffer = deque(maxlen=buffer_size)
        self.train_step_count = 0

    def act(self, state: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.randint(self.action_dim)
        q, _ = self.q_net.forward(state[None, :])
        return int(np.argmax(q[0]))

    def act_greedy(self, state: np.ndarray) -> int:
        q, _ = self.q_net.forward(state[None, :])
        return int(np.argmax(q[0]))

    def save(self, path) -> None:
        np.savez(
            path,
            W1=self.q_net.W1, b1=self.q_net.b1, W2=self.q_net.W2, b2=self.q_net.b2,
            epsilon=np.array(self.epsilon),
            state_dim=np.array(self.q_net.W1.shape[0]),
            action_dim=np.array(self.action_dim),
        )

    @classmethod
    def load(cls, path) -> "DQNAgent":
        data = np.load(path)
        agent = cls(state_dim=int(data["state_dim"]), action_dim=int(data["action_dim"]))
        agent.q_net.W1 = data["W1"].copy()
        agent.q_net.b1 = data["b1"].copy()
        agent.q_net.W2 = data["W2"].copy()
        agent.q_net.b2 = data["b2"].copy()
        agent.target_net.copy_from(agent.q_net)
        agent.epsilon = float(data["epsilon"])
        return agent

    def remember(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return None

        batch_idx = self.rng.choice(len(self.buffer), size=self.batch_size, replace=False)
        batch = [self.buffer[i] for i in batch_idx]
        states = np.stack([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch], dtype="float32")
        next_states = np.stack([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype="float32")

        q_current, cache = self.q_net.forward(states)
        q_next, _ = self.target_net.forward(next_states)
        target = q_current.copy()

        max_next_q = q_next.max(axis=1)
        target_values = rewards + self.gamma * max_next_q * (1 - dones)
        target[np.arange(len(batch)), actions] = target_values

        grad_q = (q_current - target) * 2
        loss = np.mean((q_current[np.arange(len(batch)), actions] - target_values) ** 2)

        self.q_net.backward(cache, grad_q)

        self.train_step_count += 1
        if self.train_step_count % self.target_update_every == 0:
            self.target_net.copy_from(self.q_net)

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return loss


if __name__ == "__main__":
    from src.rl_environment import HoneypotEnv

    print("=== DQN skeleton training on HoneypotEnv (toy simulation) ===")
    env = HoneypotEnv(n_zones=5, max_steps=50)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size)

    n_episodes = 200
    episode_rewards = []

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
        episode_rewards.append(total_reward)

        if (ep + 1) % 20 == 0:
            avg_recent = np.mean(episode_rewards[-20:])
            print(f"  Episode {ep+1}/{n_episodes} | avg reward (last 20): {avg_recent:.2f} | epsilon: {agent.epsilon:.3f}")

    print(f"\nFirst 20 episodes avg reward: {np.mean(episode_rewards[:20]):.2f}")
    print(f"Last 20 episodes avg reward:  {np.mean(episode_rewards[-20:]):.2f}")
    print("(an increasing trend confirms the agent is learning a better policy over time)")
