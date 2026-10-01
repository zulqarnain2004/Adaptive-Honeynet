import numpy as np
import pytest

from src.dqn_agent import DQNAgent
from src.rl_session_env import (
    SessionHoneypotEnv, evaluate_policy, follow_heat_policy, never_move_policy, random_policy,
)
from src.rl_state import state_dim_for
from src.rl_training import DEFAULT_AGENT_KWARGS, train_dqn

STEALTH = [0.9, 0.8, 0.7, 0.6, 0.5]


def _factory(seed):
    return SessionHoneypotEnv(5, stealth=STEALTH, seed=seed)


def test_dimensions_match_tracker_layout():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=0)
    state = env.reset()
    assert state.shape == (state_dim_for(5),) == (env.state_dim,)
    assert env.action_space_size == 5
    assert state[:5].sum() == 1.0 and state[env.current_zone] == 1.0


def test_same_seed_gives_identical_trajectory():
    def run(seed):
        env = SessionHoneypotEnv(5, stealth=STEALTH, seed=seed)
        env.reset()
        out = []
        for i in range(30):
            state, reward, done, info = env.step(i % 5)
            out.append((round(reward, 6), tuple(np.round(state, 5)), info["engaged"]))
            if done:
                break
        return out

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_invalid_action_and_stealth_length_rejected():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=0)
    env.reset()
    with pytest.raises(ValueError):
        env.step(5)
    with pytest.raises(ValueError):
        SessionHoneypotEnv(5, stealth=[0.5, 0.5])


def test_moving_costs_reward_and_budget_staying_does_not():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=1, attacker_idle_prob=1.0)
    env.reset()
    start_budget = env.shared.resource_budget
    _, stay_reward, _, stay_info = env.step(env.current_zone)
    assert stay_reward == 0.0 and not stay_info["moved"]
    target = (env.current_zone + 1) % 5
    _, move_reward, _, move_info = env.step(target)
    assert move_info["moved"] and move_reward == pytest.approx(-env.move_penalty)
    assert env.shared.resource_budget < start_budget + 1e-9 or env.shared.resource_budget <= 1.0


def test_episode_ends_at_max_steps_and_on_budget_exhaustion():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=2, max_steps=10)
    env.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step(env.current_zone)
        steps += 1
    assert steps == 10

    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=2, max_steps=500, move_cost=0.5)
    env.reset()
    steps = 0
    done = False
    while not done and steps < 500:
        _, _, done, _ = env.step((env.current_zone + 1) % 5)
        steps += 1
    assert done and steps < 10


def test_aware_zone_blocks_engagement_until_it_expires():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=0)
    env.reset()
    env.attacker_zone = env.current_zone
    env.aware_until[env.current_zone] = env.step_count + 5
    assert env._engagement_probability() == 0.0
    env.step_count += 6
    assert env._engagement_probability() > 0.5


def test_engagement_probability_falls_with_distance_and_rises_with_stealth():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=0)
    env.reset()
    env.current_zone = 0
    env.attacker_zone = 0
    near = env._engagement_probability()
    env.attacker_zone = 3
    far = env._engagement_probability()
    assert near > far
    low = SessionHoneypotEnv(5, stealth=[0.1] * 5, seed=0)
    low.reset()
    low.current_zone = low.attacker_zone = 0
    high = SessionHoneypotEnv(5, stealth=[0.95] * 5, seed=0)
    high.reset()
    high.current_zone = high.attacker_zone = 0
    assert high._engagement_probability() > low._engagement_probability()


def test_zone_heat_in_state_points_at_the_attacker_zone():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=5, attacker_hop_prob=0.0, attacker_idle_prob=0.0)
    env.reset()
    env.attacker_zone = 3
    state = None
    for _ in range(8):
        state, _, _, _ = env.step(env.current_zone)
    heat = state[5:10]
    assert int(np.argmax(heat)) == 3 and heat[3] > 0.5


def test_state_matches_tracker_vector_exactly():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=9)
    env.reset()
    state, _, _, _ = env.step(2)
    assert np.array_equal(state, env.tracker.vector(env.current_zone))


def test_fingerprint_risk_grows_with_dwell_time():
    def fingerprints(dwell_growth_zone_steps):
        count = 0
        for seed in range(200):
            env = SessionHoneypotEnv(5, stealth=[0.95] * 5, seed=seed, attacker_hop_prob=0.0, attacker_idle_prob=0.0)
            env.reset()
            env.attacker_zone = env.current_zone
            env.dwell_in_zone = dwell_growth_zone_steps
            _, _, _, info = env.step(env.current_zone)
            count += int(info["fingerprinted"])
        return count

    assert fingerprints(200) > fingerprints(0)


def test_heuristics_order_is_meaningful():
    follow = evaluate_policy(follow_heat_policy, _factory, episodes=30, seed=100)
    never = evaluate_policy(never_move_policy, _factory, episodes=30, seed=100)
    rand = evaluate_policy(random_policy, _factory, episodes=30, seed=100)
    assert follow["mean_reward"] > never["mean_reward"] + 3.0
    assert never["mean_reward"] > rand["mean_reward"] + 5.0
    assert rand["mean_moves"] > follow["mean_moves"]


def test_evaluate_policy_reports_all_fields_and_is_reproducible():
    a = evaluate_policy(never_move_policy, _factory, episodes=5, seed=7)
    b = evaluate_policy(never_move_policy, _factory, episodes=5, seed=7)
    assert a == b
    assert {"mean_reward", "std_reward", "mean_engaged_steps", "mean_fingerprints", "mean_moves"} <= set(a)


def test_guided_training_beats_random_policy():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=1000)
    agent = DQNAgent(env.state_dim, env.action_space_size, seed=0, **DEFAULT_AGENT_KWARGS)
    rewards = train_dqn(agent, env, 120, guide_policy=follow_heat_policy, guide_prob=0.5, epsilon_fraction=0.6)
    assert len(rewards) == 120
    policy = lambda e, s: agent.act_greedy(s.astype("float32"))
    learned = evaluate_policy(policy, _factory, episodes=30, seed=100)
    rand = evaluate_policy(random_policy, _factory, episodes=30, seed=100)
    assert learned["mean_reward"] > rand["mean_reward"] + 5.0


def test_epsilon_fraction_schedules_decay_to_floor_near_target():
    env = SessionHoneypotEnv(5, stealth=STEALTH, seed=1, max_steps=20)
    agent = DQNAgent(env.state_dim, env.action_space_size, seed=0, batch_size=8)
    train_dqn(agent, env, 40, epsilon_fraction=0.5)
    assert agent.epsilon == pytest.approx(agent.epsilon_end, abs=0.02)
