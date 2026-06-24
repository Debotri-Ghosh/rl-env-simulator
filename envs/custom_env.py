import gym
from gym import spaces
import numpy as np


class CustomGridEnv(gym.Env):
    """
    Custom RL environment: a configurable grid world.
    Agent navigates to goal, with configurable reward functions.
    """
    metadata = {"render.modes": ["human", "ansi"]}
    REWARD_MODES = ["sparse", "dense", "shaped"]

    def __init__(self, grid_size=8, reward_mode="dense", max_steps=200):
        super().__init__()
        assert reward_mode in self.REWARD_MODES
        self.grid_size = grid_size
        self.reward_mode = reward_mode
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)

        self.agent_pos = None
        self.goal_pos = None
        self.steps = 0
        self._prev_dist = None

    def reset(self):
        self.steps = 0
        self.agent_pos = np.array([0, 0])
        self.goal_pos = np.array([self.grid_size - 1, self.grid_size - 1])
        self._prev_dist = self._manhattan_dist()
        return self._get_obs()

    def step(self, action):
        self.steps += 1
        prev_pos = self.agent_pos.copy()
        moves = {0: [-1, 0], 1: [1, 0], 2: [0, -1], 3: [0, 1]}
        delta = np.array(moves[action])
        self.agent_pos = np.clip(self.agent_pos + delta, 0, self.grid_size - 1)

        done = np.array_equal(self.agent_pos, self.goal_pos)
        reward = self._compute_reward(done, prev_pos)
        if self.steps >= self.max_steps:
            done = True

        self._prev_dist = self._manhattan_dist()
        return self._get_obs(), reward, done, {"steps": self.steps}

    def _manhattan_dist(self):
        return float(np.sum(np.abs(self.agent_pos - self.goal_pos)))

    def _compute_reward(self, done, prev_pos):
        if done:
            return 10.0
        if self.reward_mode == "sparse":
            return -0.01
        elif self.reward_mode == "dense":
            dist = self._manhattan_dist()
            max_dist = 2 * (self.grid_size - 1)
            return 1.0 - dist / max_dist - 0.01
        elif self.reward_mode == "shaped":
            curr_dist = self._manhattan_dist()
            improvement = self._prev_dist - curr_dist
            return improvement * 0.5 - 0.01

    def _get_obs(self):
        g = float(self.grid_size - 1)
        return np.array([
            self.agent_pos[0] / g, self.agent_pos[1] / g,
            self.goal_pos[0] / g, self.goal_pos[1] / g,
        ], dtype=np.float32)

    def render(self, mode="ansi"):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        grid[self.goal_pos[0]][self.goal_pos[1]] = "G"
        grid[self.agent_pos[0]][self.agent_pos[1]] = "A"
        print("\n".join([" ".join(row) for row in grid]) + "\n")
