import argparse
import numpy as np
import matplotlib.pyplot as plt
import os
from envs.custom_env import CustomGridEnv
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent

os.makedirs("results", exist_ok=True)


def smooth(data, window=10):
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window) / window, mode="valid").tolist()


def train_dqn(env, episodes=500):
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = DQNAgent(obs_dim, n_actions)
    rewards, losses = [], []

    for ep in range(episodes):
        state = env.reset()
        ep_reward = 0
        ep_loss = []
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store(state, action, reward, next_state, done)
            loss = agent.update()
            if loss is not None:
                ep_loss.append(loss)
            state = next_state
            ep_reward += reward
        rewards.append(ep_reward)
        avg_loss = np.mean(ep_loss) if ep_loss else 0
        losses.append(avg_loss)
        if (ep + 1) % 50 == 0:
            print(f"[DQN] Ep {ep+1}/{episodes} | Reward: {ep_reward:.2f} | ε: {agent.epsilon:.3f} | Loss: {avg_loss:.4f}")

    return rewards, losses


def train_ppo(env, episodes=500, rollout_len=256):
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = PPOAgent(obs_dim, n_actions)
    rewards, losses = [], []
    steps = 0

    for ep in range(episodes):
        state = env.reset()
        ep_reward = 0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store(reward, done)
            state = next_state
            ep_reward += reward
            steps += 1
            if steps % rollout_len == 0:
                loss = agent.update()
                if loss:
                    losses.append(loss)
        rewards.append(ep_reward)
        if (ep + 1) % 50 == 0:
            avg_loss = np.mean(losses[-10:]) if losses else 0
            print(f"[PPO] Ep {ep+1}/{episodes} | Reward: {ep_reward:.2f} | Loss: {avg_loss:.4f}")

    return rewards, losses


def plot_results(dqn_rewards, ppo_rewards, dqn_losses, ppo_losses):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(smooth(dqn_rewards), label="DQN", color="steelblue")
    axes[0].plot(smooth(ppo_rewards), label="PPO", color="coral")
    axes[0].set_title("Episode Rewards (smoothed)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(smooth(dqn_losses), label="DQN Loss", color="steelblue")
    axes[1].plot(smooth(ppo_losses), label="PPO Loss", color="coral")
    axes[1].set_title("Training Loss Convergence")
    axes[1].set_xlabel("Episode / Update Step")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/benchmark.png", dpi=150)
    print("Saved results/benchmark.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--grid_size", type=int, default=8)
    parser.add_argument("--reward_mode", type=str, default="dense",
                        choices=["sparse", "dense", "shaped"])
    args = parser.parse_args()

    print(f"Training on {args.reward_mode} reward, grid={args.grid_size}x{args.grid_size}")
    env = CustomGridEnv(grid_size=args.grid_size, reward_mode=args.reward_mode)

    print("\n=== Training DQN ===")
    dqn_rewards, dqn_losses = train_dqn(env, args.episodes)

    print("\n=== Training PPO ===")
    ppo_rewards, ppo_losses = train_ppo(env, args.episodes)

    plot_results(dqn_rewards, ppo_rewards, dqn_losses, ppo_losses)
    print("\nBenchmark complete!")
