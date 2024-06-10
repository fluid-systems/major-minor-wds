import pathlib as pl
from typing import Any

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
        self.major_time_step = env_config.get("major_time_step", 360)
        self.minor_time_step = env_config.get("minor_time_step", 3600)
        self.stop_time = env_config.get("stop_time", 24 * 3600)
        self.desired_demand_bins = env_config.get("desired_demand_bins", 11)
        self.max_demand = env_config.get("max_demand", 0.01)

        self.num_agents = len(self.wn_env.junctions)

        self.actual_demand_bins = self.desired_demand_bins
        self.bins_demand = np.linspace(0, self.max_demand, self.actual_demand_bins)

        # first element pump curve/status. Curve 0 is the off curve
        # second element is the tank status -> open or closed
        self.major_action_space = Tuple([Discrete(len(pump_curves) + 1), Discrete(2)])
        self.action_space = self.major_action_space

        self.actions_minor: np.ndarray | None = None

        # TODO check dimensions: Should be self.actual_demand_bins+1
        self.mean_field_space = Box(0, 1, shape=(self.actual_demand_bins,))

        self.major_observation_space = Box(
            low=np.array(
                [
                    -1,
                    -1,
                    0,
                    0,
                ]
            ),
            high=np.array(
                [
                    200,
                    200,
                    1,
                    1,
                ]
            ),
            shape=(4,),
        )
        self.observation_space = Tuple(
            [self.mean_field_space, self.major_observation_space]
        )

    def reset(
        self, *, seed: int | None = None, options: MultiAgentDict | None = None
    ) -> tuple[MultiAgentDict, MultiAgentDict]:
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        return self.observation_space.sample(), {}

    def step(
        self, action_dict: MultiAgentDict | None = None
    ) -> tuple[
        MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict
    ]:
        actions_major = self._extract_actions_major(action_dict)
        if self.wn_env.time % self.minor_time_step == 0:
            self.actions_minor = self._sample_minor_action_from_distribution(
                self.wn_env.time // self.minor_time_step
            )
        actions_minor = self.actions_minor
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
        print(terminated, truncated)
        return obs, reward, terminated, truncated, {}

    def _get_obversations(self) -> tuple[np.ndarray, np.ndarray]:
        return self._get_mean_field(), self._get_major_observation()

    def _get_major_observation(self) -> np.ndarray:
        flow_rate, head, n, tank_filled_ratio = self.wn_env.get_major_states()
        flow_rate = max(-1, flow_rate)
        head = max(-1, head)
        return np.array([flow_rate, head, n, tank_filled_ratio])

    def _extract_actions_major(self, action_dict: MultiAgentDict) -> tuple:
        return action_dict

    def _sample_minor_action_from_distribution(self, time: int) -> np.ndarray:
        normal_water_demand = np.sin(np.pi / 24 * time) * self.max_demand
        desired_demand = np.zeros((self.num_agents,))
        generator = np.random.default_rng()
        for i in range(self.num_agents):
            desired_demand[i] = min(
                max(0, generator.normal(normal_water_demand, self.max_demand / 10)),
                self.max_demand,
            )
        return desired_demand

    def _get_mean_field(self) -> np.ndarray:
        discretized_minor_states = self._get_discretized_minor_states()
        mean_field = np.zeros(self.mean_field_space.shape)
        for i in range(self.num_agents):
            mean_field[discretized_minor_states[i] - 1] += 1
        mean_field /= self.num_agents
        return mean_field

    def _get_discretized_minor_states(self) -> np.ndarray:
        minor_states = self.wn_env.get_demand_state()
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
        # power_consumption = (
        #     -self.wn_env.compute_total_power_consumption()
        #     / self.wn_env.get_max_power_consumption()
        # )
        flow_rate, head, n, _ = major_states_t_1
        unfeasible_simulation = -float(flow_rate < 0 or head < 0)
        if unfeasible_simulation < 0:
            efficiency_cost = -1
        efficiency_cost = (
            -(self.wn_env.pump_curves.n_max_global - n)
            / self.wn_env.pump_curves.n_max_global
        )
        # if pump is turned off the efficiency cost is 0
        if np.isclose(flow_rate, 0, 1e-6) and np.isclose(head, 0, 1e-6):
            efficiency_cost = 0
        reward = (
            2 * demand_cost
            # + power_consumption
            + 2 * unfeasible_simulation
            + efficiency_cost
        )
        print(
            f"{demand_cost = }, {efficiency_cost = }, {unfeasible_simulation = }, {reward = }"
        )
        return reward
