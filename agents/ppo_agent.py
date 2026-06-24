import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.actor(h), self.critic(h)

    def act(self, state):
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze()


class PPOAgent:
    def __init__(self, obs_dim, n_actions, lr=3e-4, gamma=0.99, lam=0.95,
                 eps_clip=0.2, k_epochs=4, batch_size=64):
        self.gamma = gamma
        self.lam = lam
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ActorCritic(obs_dim, n_actions).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.states, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []

    def select_action(self, state):
        s = torch.FloatTensor(state).to(self.device)
        action, log_prob, value = self.model.act(s)
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob.item())
        self.values.append(value.item())
        return action

    def store(self, reward, done):
        self.rewards.append(reward)
        self.dones.append(done)

    def _compute_gae(self):
        advantages, returns = [], []
        gae = 0
        next_value = 0
        for r, v, d in zip(reversed(self.rewards), reversed(self.values), reversed(self.dones)):
            delta = r + self.gamma * next_value * (1 - d) - v
            gae = delta + self.gamma * self.lam * (1 - d) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + v)
            next_value = v
        adv = torch.FloatTensor(advantages).to(self.device)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return adv, torch.FloatTensor(returns).to(self.device)

    def update(self):
        if len(self.rewards) == 0:
            return None

        advantages, returns = self._compute_gae()
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)

        total_loss = 0
        for _ in range(self.k_epochs):
            logits, values = self.model(states)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            s1 = ratio * advantages
            s2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(s1, s2).mean()
            critic_loss = nn.MSELoss()(values.squeeze(), returns)
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()
            total_loss += loss.item()

        self.states, self.actions, self.log_probs = [], [], []
        self.rewards, self.values, self.dones = [], [], []
        return total_loss / self.k_epochs
