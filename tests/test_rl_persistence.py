import numpy as np

from src.dqn_agent import DQNAgent
from src.rl_environment import HoneypotEnv
from src.rl_training import train_dqn


def test_save_and_load_roundtrip_preserves_policy(tmp_path):
    env = HoneypotEnv(n_zones=4, max_steps=20)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size)
    train_dqn(agent, env, episodes=5)

    path = tmp_path / "policy.npz"
    agent.save(path)
    loaded = DQNAgent.load(path)

    rng = np.random.RandomState(0)
    for _ in range(10):
        state = rng.rand(env.state_dim).astype("float32")
        assert agent.act_greedy(state) == loaded.act_greedy(state)
    assert loaded.action_dim == agent.action_dim
    assert loaded.q_net.W1.shape == agent.q_net.W1.shape
    assert loaded.epsilon == agent.epsilon


def test_loaded_agent_target_network_matches_q_network(tmp_path):
    agent = DQNAgent(state_dim=8, action_dim=5)
    path = tmp_path / "policy.npz"
    agent.save(path)
    loaded = DQNAgent.load(path)
    assert np.allclose(loaded.q_net.W1, loaded.target_net.W1)
    assert np.allclose(loaded.q_net.W2, loaded.target_net.W2)


def test_act_greedy_is_deterministic_regardless_of_epsilon():
    agent = DQNAgent(state_dim=8, action_dim=5, epsilon_start=1.0)
    state = np.random.RandomState(1).rand(8).astype("float32")
    actions = {agent.act_greedy(state) for _ in range(20)}
    assert len(actions) == 1


def test_train_dqn_returns_one_reward_per_episode_and_fills_buffer():
    env = HoneypotEnv(n_zones=3, max_steps=10)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_space_size)
    rewards = train_dqn(agent, env, episodes=4)
    assert len(rewards) == 4
    assert len(agent.buffer) > 0
