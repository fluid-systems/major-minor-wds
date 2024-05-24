from typing import Any

import gym
import numpy as np

from major_minor_wds.wn_env import WaterNetworkEnv


class MajorMinorMFCEnv(gym.Env):
    def __init__(self, wn_env: WaterNetworkEnv):
        self.wn_env = wn_env

    def reset(self) -> Any:
        # Reset the environment to its initial state and return the initial observation
        pass

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        actions_minor, actions_major = self.sample_actions(action)
        # TODO move reward function to this class. Makes more sense?!
        xs, reward, dones, _ = self.wn_env.step(actions_minor, actions_major)
        return self.get_observation(), reward, dones["__all__"], {}

    def get_observation(self) -> tuple[np.ndarray, np.ndarray]:
        xs, y = self.wn_env.get_observation()
        obs_agents = self.get_histogram_from(xs)
        if self.obs_time:
            obs_time = np.tile(
                self.get_time_obs(), (self.num_states,) * self.x_dims + (1,)
            )
            return np.concatenate([obs_agents, obs_time], axis=-1), y
        return obs_agents, y

    def get_histogram(self, xs) -> np.ndarray:
        obs = np.zeros((self.num_states,) * self.x_dims + (1,))
        for idx in xs:
            obs[idx] += 1
        obs /= self.env_MARL.num_agents  # if normalizer is None else normalizer
        return obs

    def get_time_obs(self):
        obs = np.zeros((self.num_dims_time,))
        if self.obs_time:
            if self.one_hot_time:
                obs[self.env_MARL.t % self.num_dims_time] = 1
            else:
                obs[0] = (self.env_MARL.t % self.num_dims_time) / self.num_dims_time
        return obs

    def sample_actions(self, action):
        pass

    def render(self, mode: str = "human") -> None:
        # Render the environment for visualization
        pass

    def close(self) -> None:
        # Clean up any resources or connections
        pass
