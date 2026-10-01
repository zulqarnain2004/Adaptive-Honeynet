from src.dqn_agent import DQNAgent

DEFAULT_AGENT_KWARGS = dict(
    gamma=0.9, target_update_every=200, buffer_size=30000, batch_size=64, hidden_dim=64, lr=0.005,
)


def train_dqn(agent: DQNAgent, env, episodes: int, guide_policy=None, guide_prob: float = 0.5,
              epsilon_fraction: float = None) -> list:
    if epsilon_fraction is not None:
        total_steps = max(1, episodes * getattr(env, "max_steps", 50))
        agent.epsilon_decay = agent.epsilon_end ** (1.0 / (epsilon_fraction * total_steps))

    episode_rewards = []
    for _ in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            if guide_policy is not None and agent.rng.random() < agent.epsilon:
                if agent.rng.random() < guide_prob:
                    action = int(guide_policy(env, state))
                else:
                    action = int(agent.rng.randint(agent.action_dim))
            else:
                action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
        episode_rewards.append(total_reward)
    return episode_rewards


def build_and_train_session_agent(n_zones: int, stealth, episodes: int, seed: int = 0) -> DQNAgent:
    from src.rl_session_env import SessionHoneypotEnv, follow_heat_policy

    env = SessionHoneypotEnv(n_zones=n_zones, stealth=stealth, seed=seed + 1000)
    agent = DQNAgent(env.state_dim, env.action_space_size, seed=seed, **DEFAULT_AGENT_KWARGS)
    train_dqn(agent, env, episodes, guide_policy=follow_heat_policy, guide_prob=0.5, epsilon_fraction=0.6)
    return agent
