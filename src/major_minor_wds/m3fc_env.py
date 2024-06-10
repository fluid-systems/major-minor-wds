import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.typing import (
    MultiAgentDict,
)

from major_minor_wds.wn_env import WaterNetworkEnv


class WaterNetworkM3FCEnv(gym.Env):
    def __init__(
        self,
        wn_env: WaterNetworkEnv,
        actual_demand_bins: int = 11,
        water_used_bins: int = 11,
        time_bins: int = 24,
        pump_curves: int = 10,
        max_demand: float = 0.1,
    ):
        self.wn_env = wn_env
        self.num_agents = len(self.wn_env.junctions)
        self.max_time = 24
        max_daily_demand = max_demand * self.max_time

        self.desired_demand_bins = actual_demand_bins

        # here the policy should be the output.
        self.true_action_shape = (
            actual_demand_bins,
            water_used_bins,
            time_bins,
            self.desired_demand_bins,
        )
        self.minor_action_space = Box(
            -1, 1, shape=(np.prod(self.true_action_shape).item(),)
        )

        self.major_action_space = Tuple([Discrete(pump_curves), Discrete(2)])

        self.action_space = Tuple([self.minor_action_space, self.major_action_space])

        self.mean_field_space = Box(
            0, 1, shape=(actual_demand_bins, water_used_bins, time_bins)
        )

        self.bins_demand = np.linspace(0, max_demand, actual_demand_bins)
        self.bins_water_usage = np.linspace(0, max_daily_demand, water_used_bins)
        self.bins_time = np.linspace(0, self.max_time - 1, time_bins)

        self.major_observation_space = Tuple(
            [
                Box(
                    self.wn_env.get_min_flow_rate(),
                    self.wn_env.get_max_flow_rate(),
                    shape=(1,),
                ),
                Box(self.wn_env.get_min_head(), self.wn_env.get_max_head(), shape=(1,)),
                Box(
                    self.wn_env.get_min_tank_level(),
                    self.wn_env.get_max_tank_level(),
                    shape=(1,),
                ),
            ]
        )
        self.observation_space = Tuple(
            [self.mean_field_space, self.major_observation_space]
        )

    def reset(
        self, *, seed: int | None = None, options: MultiAgentDict | None = None
    ) -> tuple[MultiAgentDict, MultiAgentDict]:
        super().reset(seed=seed, options=options)
        return self.wn_env.reset()

    def step(
        self, action_dict: MultiAgentDict | None = None
    ) -> tuple[
        MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict
    ]:
        # policy_minor, actions_major = self._extract_actions(action_dict)
        policy_minor, actions_major = self.action_space.sample()
        actions_minor = self.sample_minor_actions_from_minor_policy(policy_minor)
        (minor_states, major_states), rewards = self.wn_env.step(
            actions_minor, actions_major
        )
        obs = self._extract_obs(minor_states, major_states)
        terminated = {}
        terminated["__all__"] = self.wn_env.time >= self.max_time
        return obs, rewards, terminated, {}, {}

    def _extract_actions(self, action_dict: MultiAgentDict) -> tuple:
        pass

    def _extract_obs(self, minor_states, major_states) -> MultiAgentDict:
        pass

    def get_mean_field(self) -> np.ndarray:
        discretized_minor_states = self._get_discretized_minor_states()
        mean_field = np.zeros(self.mean_field_space.shape)
        for i in range(self.num_agents):
            mean_field[tuple(discretized_minor_states[:, i])] += 1
        mean_field /= self.num_agents
        return mean_field

    def _get_discretized_minor_states(self) -> np.ndarray:
        minor_states = self.wn_env.get_minor_states()
        discretized_minor_states = np.array(
            [
                np.digitize(minor_states[:, 0], self.bins_demand),
                np.digitize(minor_states[:, 1], self.bins_water_usage),
                np.digitize(minor_states[:, 2], self.bins_time),
            ]
        )
        return discretized_minor_states

    def sample_minor_actions_from_minor_policy(
        self, minor_policy: np.ndarray
    ) -> np.ndarray:
        minor_policy = minor_policy.reshape(self.true_action_shape)
        h = minor_policy / np.sum(minor_policy, axis=-1, keepdims=True)
        cum_h = np.cumsum(h, axis=-1)
        cum_ps = np.concatenate(
            [
                np.zeros((self.num_agents, 1)),
                cum_h[tuple(self._get_discretized_minor_states())],
            ],
            axis=-1,
        )
        actions_minor = np.zeros((self.num_agents,), dtype=np.int64)
        idxs = np.tile(
            np.array(list(range(self.desired_demand_bins)), dtype=int),
            (self.num_agents, 1),
        )
        uniform_samples = np.random.uniform(0, 1, size=self.num_agents)
        actions_one_hot = np.zeros(
            (self.num_agents, self.desired_demand_bins), dtype=int
        )
        for idx in range(self.desired_demand_bins):
            actions_one_hot[:, idx] = np.logical_and(
                uniform_samples >= cum_ps[:, idx], uniform_samples < cum_ps[:, idx + 1]
            )
        actions_idxs = np.sum(actions_one_hot * idxs, axis=1)
        actions_minor[:] = self.bins_demand[actions_idxs]
        return actions_minor

    def render(self):
        return super().render()
