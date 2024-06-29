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


class WaterNetworkM3FCEnv(gym.Env[tuple[np.ndarray, np.ndarray], tuple[float, float]]):
    def __init__(
        self,
        env_config: dict[str, Any],
    ):
        # env settings
        wn_env_class: WaterNetworkEnv = env_config["class"]
        network_file: pl.Path = env_config["network_file"]
        pump_curves: list[tuple[float, float]] = env_config["pump_curves"]
        q_bep_global: float = env_config["q_bep_global"]
        n_bep_global: float = env_config["n_bep_global"]
        self.wn_env = wn_env_class.from_file(
            network_file, pump_curves, q_bep_global, n_bep_global
        )

        # agent settings
        self.major_time_step: int = env_config.get("major_time_step", 360)
        self.minor_time_step: int = env_config.get("minor_time_step", 3600)
        self.stop_time: int = env_config.get("stop_time", 24 * 3600)
        self.num_agents = len(self.wn_env.junctions)

        self.desired_demand_bins: int = env_config.get("desired_demand_bins", 11)
        self.max_demand: float = env_config.get("max_demand", 0.01)
        self.aggregate_demand: bool = env_config.get("aggregate_demand", False)
        self.max_total_demand = self.max_demand * self.num_agents

        self.actual_demand_bins = self.desired_demand_bins
        self.bins_demand = np.linspace(0, self.max_demand, self.actual_demand_bins)

        # first element pump curve/status
        # second element is the tank status -> open or closed
        self.major_action_space = Tuple(
            [Discrete(len(pump_curves) + 1, start=0), Discrete(2)]
        )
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
            high=np.array(  # TODO better upper bounds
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
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        # TODO change the option like max demand
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        initial_minor_states = self._get_mean_field()
        initial_major_states = self.wn_env.get_initial_major_states()
        return (initial_minor_states, initial_major_states), {}

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        actions_major = self._extract_actions_major(actions)
        if self.wn_env.get_day_time().minute == 0:
            self.actions_minor = self._sample_minor_action_from_distribution(
                self.wn_env.get_day_time().hour
            )
        actions_minor = self.actions_minor
        self.wn_env.step(actions_minor, actions_major, self.major_time_step)
        obs = self._get_observations()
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

    def _get_observations(self) -> tuple[np.ndarray, np.ndarray]:
        return self._get_mean_field(), self._get_major_observation()

    def _get_major_observation(self) -> np.ndarray:
        flow_rate, head, n, tank_filled_ratio = self.wn_env.get_major_states()
        flow_rate = max(-1, flow_rate)
        head = max(-1, head)
        return np.array([flow_rate, head, n, tank_filled_ratio])

    def _extract_actions_major(self, major_actions: ActType) -> tuple[float, float]:
        return major_actions

    def _sample_minor_action_from_distribution(self, time: int) -> np.ndarray:
        normal_water_demand = np.sin(np.pi / 24 * time) * self.max_demand
        desired_demand = np.zeros((self.num_agents,))
        generator = np.random.default_rng()
        for i in range(self.num_agents):
            desired_demand[i] = max(
                0, generator.normal(normal_water_demand, self.max_demand / 10)
            )
        # desired_demand[np.random.randint(0, self.num_agents)] = self.max_demand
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
        )  # TODO check right = False or True, what makes the most sense??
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
        pump_curve, _ = actions_major_t
        flow_rate, _, n, tank_filled_ratio = major_states_t_1

        max_demand_cost = self.max_demand * self.num_agents
        demand_cost = self._compute_demand_cost(
            minor_states_t_1, actions_minor_t, max_demand_cost
        )
        max_flow_rate = self.wn_env.get_max_flow_rate_of_pump(pump_curve)
        unfeasible_simulation = self._is_simulation_infeasible(flow_rate, max_flow_rate)
        efficiency_cost = self._compute_efficiency_cost(
            unfeasible_simulation, self.wn_env.pump_curves.n_max_global, n, pump_curve
        )
        best_pump_curve = int(self.wn_env.pump_curves.get_best_pump_curve(flow_rate))
        better_efficiency_available_cost = (
            self._compute_better_efficiency_available_cost(pump_curve, best_pump_curve)
        )
        tank_filled_ratio_too_low_cost = min(-1 + 5 * tank_filled_ratio, 0)
        reward = (
            2 * demand_cost
            + 2 * unfeasible_simulation
            + efficiency_cost
            + better_efficiency_available_cost
            + tank_filled_ratio_too_low_cost
        )
        self._print_rewards(
            demand_cost,
            efficiency_cost,
            unfeasible_simulation,
            better_efficiency_available_cost,
            reward,
            self.wn_env.get_formatted_datetime(),
        )
        return reward

    def _print_rewards(
        self,
        demand_cost: float,
        efficiency_cost: float,
        unfeasible_simulation: float,
        better_efficiency_available_cost: float,
        reward: float,
        day_time_formatted: str,
    ) -> None:
        print(
            f"{day_time_formatted}: "
            f"{demand_cost = :.3f}, "
            f"{efficiency_cost = :.3f}, "
            f"{unfeasible_simulation = :.3f}, "
            f"{better_efficiency_available_cost = :.3f}, "
            f"{reward = :.3f}"
        )

    def _is_simulation_infeasible(
        self, flow_rate: float, max_flow_rate: float
    ) -> float:
        return -float(flow_rate > max_flow_rate)

    def _compute_demand_cost(
        self,
        minor_states_t_1: np.ndarray,
        actions_minor_t: np.ndarray,
        max_demand_cost: float,
    ):
        return (
            min(round((minor_states_t_1 - actions_minor_t).sum(), 10), 0)
            / max_demand_cost
        )

    def _compute_efficiency_cost(
        self,
        unfeasible_simulation: float,
        n_max_global: float,
        n: float,
        pump_curve: int,
    ) -> float:
        # if pump is turned off the efficiency cost is 0
        if pump_curve == 0:
            return 0
        if unfeasible_simulation < 0:
            return -1
        return -(n_max_global - n) / n_max_global

    def _compute_better_efficiency_available_cost(
        self, pump_curve: int, best_pump_curve: int
    ) -> float:
        if pump_curve == 0:
            return 0
        return -float(best_pump_curve != pump_curve)
