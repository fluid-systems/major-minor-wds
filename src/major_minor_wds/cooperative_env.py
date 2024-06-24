import pathlib as pl
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.typing import (
    MultiAgentDict,
)

from major_minor_wds.wn_env import WaterNetworkEnv


class WaterNetworkCooperativeEnv(gym.Env):
    def __init__(
        self,
        env_config: dict[str, Any],
    ):
        wn_env_class: WaterNetworkEnv = env_config["class"]
        network_file: pl.Path = env_config["network_file"]
        pump_curves: list[tuple[float, float]] = env_config["pump_curves"]
        q_bep_global: float = env_config["q_bep_global"]
        n_bep_global: float = env_config["n_bep_global"]
        self.wn_env = wn_env_class.from_file(
            network_file, pump_curves, q_bep_global, n_bep_global
        )
        self.major_time_step: int = env_config.get("major_time_step", 360)
        self.minor_time_step: int = env_config.get("minor_time_step", 3600)
        self.stop_time: int = env_config.get("stop_time", 24 * 3600)
        self.desired_demand_bins: int = env_config.get("desired_demand_bins", 11)
        self.max_demand: float = env_config.get("max_demand", 0.01)
        self.water_usage_bins: int = env_config.get("water_usage_bins", 11)
        self.max_daily_water_usage: float = env_config.get(
            "max_daily_water_usage", self.max_demand * 24 * 3600
        )

        self.num_agents = len(self.wn_env.junctions)

        self.actual_demand_bins = self.desired_demand_bins
        self.bins_demand = np.linspace(0, self.max_demand, self.actual_demand_bins)
        self.water_usage_bins = np.linspace(
            0, self.max_daily_water_usage, self.water_usage_bins
        )

        # here the policy should be the output.
        self.true_action_shape = (
            self.actual_demand_bins,
            self.water_usage_bins,
            self.desired_demand_bins,
        )
        self.minor_action_space = Box(
            -1, 1, shape=(np.prod(self.true_action_shape).item(),)
        )
        # first element pump curve/status. Curve 0 is the off curve
        # second element is the tank status -> open or closed
        self.major_action_space = Tuple([Discrete(len(pump_curves) + 1), Discrete(2)])
        self.action_space = Tuple([self.minor_action_space, self.major_action_space])

        # TODO check dimensions: Should be self.actual_demand_bins+1
        self.mean_field_space = Tuple(
            [
                Box(low=0, high=1, shape=(self.actual_demand_bins,)),
                Box(low=0, high=1, shape=(self.water_usage_bins,)),
            ]
        )

        self.major_observation_space = Box(
            low=np.array([-1, -1, 0, 0]),
            high=np.array([200, 200, 1, 1]),
            shape=(4,),
        )
        self.observation_space = Tuple(
            [self.mean_field_space, self.major_observation_space]
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        # TODO better initial state
        return self.observation_space.sample(), {}

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        actions_minor, actions_major = self._extract_actions(actions)
        self.wn_env.step(actions_minor, actions_major, self.major_time_step)
        obs = self._get_obversations()
        reward = self._get_reward(
            minor_states_t=self.wn_env.get_demand_state(self.wn_env.log_step - 1),
            minor_states_t_1=self.wn_env.get_demand_state(self.wn_env.log_step),
            major_states_t=self.wn_env.get_major_states(self.wn_env.log_step - 1),
            major_states_t_1=self.wn_env.get_major_states(self.wn_env.log_step),
            actions_minor_t=actions_minor,
            actions_major_t=actions_major,
        )
        terminated = truncated = self.wn_env.time >= self.stop_time
        return obs, reward, terminated, truncated, {}

    def _get_obversations(self) -> tuple[np.ndarray, np.ndarray]:
        return self._get_mean_field(), self._get_major_observation()

    def _get_major_observation(self) -> np.ndarray:
        flow_rate, head, n, tank_filled_ratio = self.wn_env.get_major_states()
        flow_rate = max(-1, flow_rate)
        head = max(-1, head)
        return np.array([flow_rate, head, n, tank_filled_ratio])

    def _extract_actions(self, actions: ActType) -> tuple[np.ndarray, np.ndarray]:
        minor_policy, major_actions = actions
        minor_policy = np.reshape(minor_policy, self.true_action_shape) + 1 + 1e-10
        h = minor_policy / np.sum(minor_policy, axis=-1, keepdims=True)
        cum_h = np.cumsum(h, axis=-1)
        cum_ps = np.concatenate(
            [
                np.zeros((self.num_agents, 1)),
                cum_h[tuple(self._get_discretized_minor_states())],
            ],
            axis=-1,
        )
        minor_actions = np.zeros((self.num_agents,), dtype=np.int64)
        idxs = np.tile(
            np.array(list(range(self.u_bins_per_dim)), dtype=int),
            (self.num_agents, 1),
        )
        uniform_samples = np.random.uniform(0, 1, size=self.num_agents)
        actions_one_hot = np.zeros((self.num_agents, self.u_bins_per_dim), dtype=int)
        for idx in range(self.u_bins_per_dim):
            actions_one_hot[:, idx] = np.logical_and(
                uniform_samples >= cum_ps[:, idx], uniform_samples < cum_ps[:, idx + 1]
            )
        actions_idxs = np.sum(actions_one_hot * idxs, axis=1)
        minor_actions[:] = self.u_bin_centers[actions_idxs]
        return minor_actions, major_actions

    def _get_mean_field(self) -> np.ndarray:
        discretized_minor_states = self._get_discretized_minor_states()
        mean_field = np.zeros(self.mean_field_space.shape)
        for i in range(self.num_agents):
            mean_field[discretized_minor_states[i] - 1] += 1
        mean_field /= self.num_agents
        return mean_field

    def _get_discretized_minor_states(self) -> np.ndarray:
        minor_states = self.wn_env.get_minor_states()
        discretized_minor_states = np.array(
            np.digitize(minor_states, self.bins_demand, right=False),
        )
        return discretized_minor_states

    def render(self) -> None:
        pass

    def _get_reward(
        self,
        minor_states_t: np.ndarray,
        minor_states_t_1: np.ndarray,
        major_states_t: np.ndarray,
        major_states_t_1: np.ndarray,
        actions_minor_t: np.ndarray,
        actions_major_t: np.ndarray,
    ) -> float:
        max_demand_cost = self.max_demand * self.num_agents
        demand_cost = (
            min(round((minor_states_t_1 - actions_minor_t).sum(), 10), 0)
            / max_demand_cost
        )
        flow_rate, head, n, tank_filled_ratio = major_states_t_1
        unfeasible_simulation = -float(flow_rate < 0 or head < 0)
        efficiency_cost = self._get_efficiency_cost(unfeasible_simulation, flow_rate, n)
        day_time = self.wn_env.get_formatted_datetime()
        reward = 2 * demand_cost + 2 * unfeasible_simulation + efficiency_cost
        # i need a reward so when the tank is full and demand is 0 the pumps should be off
        print(
            f"{day_time}: {demand_cost = }, {efficiency_cost = }, {unfeasible_simulation = }, {reward = }"
        )
        return reward

    def _get_efficiency_cost(
        self, unfeasible_simulation: float, flow_rate: float, n: float
    ) -> float:
        if unfeasible_simulation < 0:
            return -1
        # if pump is turned off the efficiency cost is 0
        if np.isclose(flow_rate, 0, 1e-6):
            return 0
        return (
            -(self.wn_env.pump_curves.n_max_global - n)
            / self.wn_env.pump_curves.n_max_global
        )
