"""Unit tests for src.rl_environment and src.dqn_agent"""

import numpy as np
import pytest
from src.rl_environment import HoneypotEnv
from src.dqn_agent import DQNAgent, QNetwork


def test_env_reset_returns_correct_shape():
    env = HoneypotEnv(n_zones=5)
    state = env.reset()
    assert state.shape == (env.state_dim,)


def test_env_step_returns_valid_tuple():
    env = HoneypotEnv(n_zones=5, max_steps=10)
    env.reset()
    next_state, reward, done, info = env.step(0)
    assert next_state.shape == (env.state_dim,)
    assert isinstance(reward, float)
    assert isinstance(done, (bool, np.bool_))


def test_env_terminates_within_max_steps():
    env = HoneypotEnv(n_zones=5, max_steps=10)
    env.reset()
    done = False
    steps = 0
    while not done and steps < 100:
        _, _, done, _ = env.step(0)
        steps += 1
    assert done
    assert steps <= 10


def test_qnetwork_forward_shape():
    net = QNetwork(state_dim=8, action_dim=5)
    X = np.random.randn(4, 8).astype("float32")
    q, cache = net.forward(X)
    assert q.shape == (4, 5)


def test_qnetwork_backward_updates_weights():
    net = QNetwork(state_dim=8, action_dim=5, lr=0.1)
    X = np.random.randn(4, 8).astype("float32")
    q_before, cache = net.forward(X)
    W1_before = net.W1.copy()

    grad_q = np.ones_like(q_before)
    net.backward(cache, grad_q)

    assert not np.allclose(net.W1, W1_before), "Weights should change after backward()"


def test_dqn_agent_act_returns_valid_action():
    agent = DQNAgent(state_dim=8, action_dim=5)
    state = np.random.randn(8).astype("float32")
    action = agent.act(state)
    assert 0 <= action < 5


def test_dqn_agent_learns_on_toy_env():
    """
    Integration-style sanity check: the agent should improve average
    reward over training on the toy HoneypotEnv, not stay flat/random.
    Mirrors the manual verification we did earlier, but as a repeatable test.
    """
    env = HoneypotEnv(n_zones=5, max_steps=30, seed=1)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size, seed=1)

    def run_episodes(n):
        rewards = []
        for _ in range(n):
            state = env.reset()
            total = 0.0
            done = False
            while not done:
                action = agent.act(state)
                next_state, reward, done, _ = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                agent.train_step()
                state = next_state
                total += reward
            rewards.append(total)
        return np.mean(rewards)

    early_avg = run_episodes(20)
    later_avg = run_episodes(60)

    assert later_avg > early_avg, (
        f"Expected improving average reward, got early={early_avg:.2f}, later={later_avg:.2f}"
    )


def test_dqn_train_step_returns_none_before_buffer_fills():
    agent = DQNAgent(state_dim=6, action_dim=3, batch_size=32)
    state = np.random.randn(6).astype("float32")
    agent.remember(state, 0, 1.0, state, False)  # only 1 sample, batch_size=32
    loss = agent.train_step()
    assert loss is None
