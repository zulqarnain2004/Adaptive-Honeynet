import numpy as np
import pytest

from src.experiments import format_multi_agent_markdown, run_multi_agent_experiment
from src.multi_agent import (
    MultiAgentDQN, MultiHoneypotEnv, coordinated_policy, evaluate_multi, greedy_all_policy, masked_greedy_policy,
    never_move_policy, train_multi_agent,
)
from src.rl_training import DEFAULT_AGENT_KWARGS

STEALTH = [0.9, 0.8, 0.7, 0.85, 0.6, 0.75]


def _env(seed=0, agents=3, attackers=3, **kw):
    return MultiHoneypotEnv(6, agents, attackers, stealth=STEALTH, seed=seed, **kw)


def _factory(agents):
    return lambda seed: _env(seed, agents)


def test_observation_layout_and_dimensions():
    env = _env(1)
    obs = env.reset()
    assert len(obs) == 3 and all(o.shape == (env.obs_dim,) == (21,) for o in obs)
    for i, o in enumerate(obs):
        assert o[:6].sum() == 1.0 and o[env.zones[i]] == 1.0
        others = o[6:12]
        assert others.sum() == 2.0 and others[env.zones[i]] == 0.0
        assert not o[12:18].any() and o[20] == 1.0


def test_initial_placement_respects_capacity_and_rejects_impossible_configs():
    for seed in range(20):
        env = _env(seed)
        assert len(set(env.zones)) == 3
    with pytest.raises(ValueError):
        MultiHoneypotEnv(2, 3, 1, zone_capacity=1)
    with pytest.raises(ValueError):
        MultiHoneypotEnv(6, 2, 1, reward_mix=1.5)
    with pytest.raises(ValueError):
        MultiHoneypotEnv(6, 2, 1, stealth=[0.5])


def test_seed_determinism():
    def run(seed):
        env = _env(seed)
        env.reset()
        out = []
        for i in range(25):
            obs, rewards, done, info = env.step([(i + a) % 6 for a in range(3)])
            out.append((tuple(np.round(rewards, 6)), tuple(env.zones)))
            if done:
                break
        return out

    assert run(4) == run(4) and run(4) != run(5)


def test_collision_is_refused_and_penalized_and_position_unchanged():
    env = _env(2, attacker_idle_prob=1.0)
    env.reset()
    env.zones = [0, 1, 2]
    _, rewards, _, info = env.step([1, 1, 2])
    assert info["refused"] == [True, False, False] and env.zones == [0, 1, 2]
    assert info["local_rewards"][0] == pytest.approx(-env.refusal_penalty)


def test_swap_into_freed_zone_is_processed_in_order():
    env = _env(3, attacker_idle_prob=1.0)
    env.reset()
    env.zones = [0, 1, 2]
    _, _, _, info = env.step([3, 0, 2])
    assert info["moved"] == [True, True, False] and env.zones == [3, 0, 2]


def test_zone_capacity_two_allows_colocation():
    env = MultiHoneypotEnv(6, 3, 1, stealth=STEALTH, seed=1, zone_capacity=2, attacker_idle_prob=1.0)
    env.reset()
    env.zones = [0, 1, 2]
    _, _, _, info = env.step([1, 1, 1])
    assert info["refused"] == [False, False, True]


def test_moves_cost_shared_budget_and_can_end_episode():
    env = _env(4, attacker_idle_prob=1.0, move_cost=0.5)
    env.reset()
    env.zones = [0, 1, 2]
    _, _, done, _ = env.step([3, 4, 5])
    assert done is True


def test_reward_mixing_math():
    env = _env(5, attacker_idle_prob=1.0, reward_mix=0.5)
    env.reset()
    env.zones = [0, 1, 2]
    _, rewards, _, info = env.step([3, 1, 2])
    local = info["local_rewards"]
    assert rewards[0] == pytest.approx(0.5 * local[0] + 0.5 * local.mean())
    selfish = _env(5, attacker_idle_prob=1.0, reward_mix=0.0)
    selfish.reset()
    selfish.zones = [0, 1, 2]
    _, r2, _, i2 = selfish.step([3, 1, 2])
    assert r2 == pytest.approx(list(i2["local_rewards"]))
    team = _env(5, attacker_idle_prob=1.0, reward_mix=1.0)
    team.reset()
    team.zones = [0, 1, 2]
    _, r3, _, i3 = team.step([3, 1, 2])
    assert len(set(np.round(r3, 9))) == 1


def test_only_one_honeypot_captures_each_attacker():
    env = _env(6, attackers=4, attacker_hop_prob=0.0, attacker_idle_prob=0.0)
    env.reset()
    env.zones = [0, 1, 2]
    env.attacker_zones = [1, 1, 1, 1]
    for _ in range(20):
        _, _, done, info = env.step(list(env.zones))
        assert info["captured"].sum() <= 4 and info["engaged_total"] == info["captured"].sum()
        if done:
            break


def test_heat_marks_attacker_zones_and_awareness_blocks_engagement():
    env = _env(7, attackers=1, attacker_hop_prob=0.0, attacker_idle_prob=0.0)
    env.reset()
    env.zones = [0, 1, 2]
    env.attacker_zones = [4]
    obs = None
    for _ in range(6):
        obs, _, _, _ = env.step(list(env.zones))
    assert int(np.argmax(obs[0][12:18])) == 4
    env.aware_until[env.zones[0]] = env.step_count + 10
    env.attacker_zones = [env.zones[0]]
    assert env._engage_prob(0, 0, False) == 0.0


def test_coordinated_policy_never_collides_and_targets_hot_zones():
    env = _env(8, attackers=3, attacker_hop_prob=0.0, attacker_idle_prob=0.0)
    env.reset()
    env.zones = [0, 1, 2]
    env.attacker_zones = [3, 4, 5]
    for _ in range(10):
        env.step(list(env.zones))
    actions = coordinated_policy(env, None)
    assert len(set(actions)) == 3 and set(actions) <= {3, 4, 5}
    assert never_move_policy(env, None) == env.zones
    collide = greedy_all_policy(env, None)
    assert len(set(collide)) == 1


def test_policy_ordering_matches_the_coordination_story():
    rewards = {
        name: evaluate_multi(pol, _factory(3), 30, seed=200)
        for name, pol in (("never", never_move_policy), ("greedy", greedy_all_policy), ("coord", coordinated_policy))
    }
    assert rewards["coord"]["mean_team_reward"] > rewards["never"]["mean_team_reward"] + 10
    assert rewards["coord"]["mean_team_reward"] > rewards["greedy"]["mean_team_reward"] + 10
    assert rewards["greedy"]["mean_refused_moves"] > 20 and rewards["coord"]["mean_refused_moves"] == 0
    assert rewards["coord"]["mean_engaged_per_step"] > rewards["never"]["mean_engaged_per_step"]


def test_more_honeypots_engage_more_attackers_with_a_good_policy():
    one = evaluate_multi(coordinated_policy, _factory(1), 30, seed=300)
    three = evaluate_multi(coordinated_policy, _factory(3), 30, seed=300)
    assert three["mean_engaged_per_step"] > one["mean_engaged_per_step"] + 0.3


@pytest.mark.parametrize("mode", ["shared", "independent"])
def test_training_runs_and_masked_policy_removes_collisions(mode):
    env = _env(1000)
    learner = MultiAgentDQN(3, env.obs_dim, env.action_space_size, mode=mode, seed=0, **DEFAULT_AGENT_KWARGS)
    assert len(learner.agents) == (1 if mode == "shared" else 3)
    rewards = train_multi_agent(env, learner, 15, guide_policy=coordinated_policy)
    assert len(rewards) == 15
    masked = evaluate_multi(masked_greedy_policy(learner), _factory(3), 10, seed=400)
    assert masked["mean_refused_moves"] == 0
    plain = evaluate_multi(lambda e, o: learner.act(o, greedy=True), _factory(3), 10, seed=400)
    assert plain["episodes"] == 10


def test_learner_validates_mode_and_action_counts():
    with pytest.raises(ValueError):
        MultiAgentDQN(3, 21, 6, mode="hive")
    env = _env(0)
    env.reset()
    with pytest.raises(ValueError):
        env.step([0, 1])
    with pytest.raises(ValueError):
        env.step([0, 1, 9])


def test_experiment_structure_with_tiny_budget():
    result = run_multi_agent_experiment(train_episodes=8, eval_episodes=6, seeds=(0,))
    assert set(result["results"]) == {"1_honeypots", "3_honeypots"}
    rows = result["results"]["3_honeypots"]
    assert set(rows) == {"never_move", "greedy_all_follow_hottest", "coordinated_heuristic", "dqn_shared", "dqn_shared_masked"}
    assert rows["dqn_shared_masked"]["mean_refused_moves"] == 0
    assert rows["coordinated_heuristic"]["mean_team_reward"] > rows["never_move"]["mean_team_reward"]
    assert "Multi agent honeypot placement" in format_multi_agent_markdown(result)
