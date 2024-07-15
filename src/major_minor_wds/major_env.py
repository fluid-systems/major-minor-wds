import pathlib as pl
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.typing import (
    MultiAgentDict,
)

from major_minor_wds.base_env import BaseEnv
from major_minor_wds.wn_env import WaterNetworkEnv


class WaterNetworkM3FCEnv(
    gym.Env[
        tuple[np.ndarray, np.ndarray] | tuple[float, np.ndarray], tuple[float, float]
    ],
    BaseEnv,
):
    def __init__(
        self,
        env_config: dict[str, Any],
    ):
        self.seed = env_config.get("seed")

        # env settings
        wn_env_class: WaterNetworkEnv = env_config["class"]
        network_file: pl.Path = env_config["network_file"]
        pump_curves: list[tuple[float, float]] = env_config["pump_curves"]
        q_bep_global: float = env_config["q_bep_global"]
        n_bep_global: float = env_config["n_bep_global"]
        self.wn_env = wn_env_class.from_file(
            network_file, pump_curves, q_bep_global, n_bep_global
        )

        # reward settings
        self.demand_cost_factor: float = env_config.get("demand_cost_factor", 2.0)
        self.unfeasible_simulation_cost_factor: float = env_config.get(
            "unfeasible_simulation_cost_factor", 2.0
        )
        self.efficiency_cost_factor: float = env_config.get(
            "efficiency_cost_factor", 1.0
        )
        self.better_efficiency_available_cost_factor: float = env_config.get(
            "better_efficiency_available_cost_factor", 0.0
        )
        self.tank_filled_ratio_too_low_cost_factor: float = env_config.get(
            "tank_filled_ratio_too_low_cost_factor", 1.0
        )
        self.power_consumption_cost_factor: float = env_config.get(
            "power_consumption_cost_factor", 0.0
        )
        self.pump_switching_speed_cost_factor: float = env_config.get(
            "pump_switching_speed_cost_factor", 0.0
        )

        # agent settings
        self.major_time_step: int = env_config.get("major_time_step", 360)
        self.minor_time_step: int = env_config.get("minor_time_step", 3600)
        self.stop_time: int = env_config.get("stop_time", 24 * 3600)
        self.num_agents = len(self.wn_env.junctions)

        self.aggregate_demand: bool = env_config.get("aggregate_demand", False)

        self.desired_demand_bins: int = env_config.get("desired_demand_bins", 11)
        self.initial_max_demand: float = env_config.get("max_demand", 0.01)
        self.max_demand: float = self.initial_max_demand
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
        self.demand_mean_field_space = Box(0, 1, shape=(self.actual_demand_bins,))
        self.demand_space = Box(0, (self.max_demand + 1) * self.num_agents, shape=(1,))

        self.major_state_space = Tuple(
            [
                Box(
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
                ),
                Discrete(len(pump_curves) + 1, start=0),
            ]
        )
        if self.aggregate_demand:
            self.observation_space = Tuple([self.demand_space, self.major_state_space])
        else:
            self.observation_space = Tuple(
                [self.demand_mean_field_space, self.major_state_space]
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        if options is None:
            options = {}
        max_demand = options.get("max_demand", None)
        self._update_max_demand(max_demand)
        init_tank_level_ratio = options.get("init_tank_level_ratio", None)
        self._update_init_tank_level(init_tank_level_ratio)
        initial_minor_states = (
            self._get_aggregate_demand_state(init=True)
            if self.aggregate_demand
            else self._get_mean_field(init=True)
        )
        initial_major_states = self._get_major_states(init=True)
        return (initial_minor_states, initial_major_states), {}

    def _update_max_demand(self, max_demand: float | None = None) -> None:
        if max_demand is not None:
            self.max_demand = max_demand
        else:
            self.max_demand = self.initial_max_demand * np.random.uniform(0.8, 1.2)
        self.max_total_demand = self.max_demand * self.num_agents

    def _update_init_tank_level(self, tank_level_ratio: float | None = None) -> None:
        if tank_level_ratio is not None:
            self.wn_env.set_init_tank_level_ratio(tank_level_ratio)
        else:
            self.wn_env.set_init_tank_level_ratio(np.random.uniform(0.2, 1))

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
            minor_states_t=self._get_minor_states(self.wn_env.log_step - 1),
            minor_states_t_1=self._get_minor_states(self.wn_env.log_step),
            major_states_t=self._get_major_states(self.wn_env.log_step - 1),
            major_states_t_1=self._get_major_states(self.wn_env.log_step),
            actions_minor_t=actions_minor,
            actions_major_t=actions_major,
        )
        terminated = truncated = self.wn_env.time >= self.stop_time
        return obs, reward, terminated, truncated, {}

    def _extract_actions_major(self, major_actions: ActType) -> tuple[float, float]:
        return major_actions

    def _sample_minor_action_from_distribution(self, time: int) -> np.ndarray:
        normal_water_demand = np.sin(np.pi / 24 * time) * self.max_demand
        desired_demand = np.zeros((self.num_agents,))
        generator = np.random.default_rng(self.seed)
        for i in range(self.num_agents):
            desired_demand[i] = max(
                0, generator.normal(normal_water_demand, self.max_demand / 10)
            )
        return desired_demand

    def _get_observations(
        self,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[float, np.ndarray]:
        if self.aggregate_demand:
            return self._get_aggregate_demand_state(), self._get_major_states()
        return self._get_mean_field(), self._get_major_states()

    def _get_major_states(
        self, log_step: int | None = None, init: bool = False
    ) -> tuple[np.ndarray, int]:
        tank_filled_ratio = self.wn_env.get_tank_filled_ratio(log_step)
        if init:
            return np.array(
                [0, 0, 1, tank_filled_ratio],
                dtype=np.float32,
            ), 0
        q, h = self.wn_env.get_pump_operating_point(log_step)
        q = max(-1, q)
        h = max(-1, h)
        n = self.wn_env.get_pump_efficiency(log_step)
        pump_curve = int(self.wn_env.get_pump_curve(log_step))
        return np.array([q, h, n, tank_filled_ratio]), pump_curve

    def _get_minor_states(
        self, log_step: int | None = None, init: bool = False
    ) -> np.ndarray:
        if init:
            return np.zeros((self.num_agents,), dtype=np.float32)
        return self.wn_env.get_demand_of_junctions(log_step)

    def _get_mean_field(self, init: bool = False) -> np.ndarray:
        discretized_minor_states = self._get_discretized_minor_states(init)
        mean_field = np.zeros(self.demand_mean_field_space.shape)
        for i in range(self.num_agents):
            mean_field[discretized_minor_states[i] - 1] += 1
        mean_field /= self.num_agents
        return mean_field

    def _get_discretized_minor_states(self, init: bool = False) -> np.ndarray:
        minor_states = self._get_minor_states(init=init)
        discretized_minor_states = np.array(
            np.digitize(minor_states, self.bins_demand, right=False),
        )  # TODO check right = False or True, what makes the most sense??
        return discretized_minor_states

    def _get_aggregate_demand_state(
        self, log_step: int | None = None, init: bool = False
    ) -> np.ndarray:
        if init:
            return np.zeros((1,), dtype=np.float32)
        return np.array([self.wn_env.get_demand_of_junctions(log_step).sum()])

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
        (flow_rate, _, n, tank_filled_ratio), _ = major_states_t_1
        _, pump_curve_last_step = major_states_t

        max_demand_cost = self.max_demand * self.num_agents
        demand_cost = self._compute_demand_cost(
            minor_states_t_1,
            actions_minor_t,
            max_demand_cost,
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
        power_consumption_cost = self._compute_power_consumption_cost(
            self.wn_env.get_pump_power_consumption(),
            self.wn_env.pump_curves.max_power_consumption,
            self.wn_env.pump_curves.min_power_consumption,
        )
        pump_switching_speed_cost = self._compute_pump_switching_speed_cost(
            pump_curve, pump_curve_last_step
        )

        tank_filled_ratio_too_low_cost = min(-1 + 5 * tank_filled_ratio, 0)
        demand_cost = self.demand_cost_factor * demand_cost
        unfeasible_simulation_cost = (
            self.unfeasible_simulation_cost_factor * unfeasible_simulation
        )
        efficiency_cost = self.efficiency_cost_factor * efficiency_cost
        better_efficiency_available_cost = (
            self.better_efficiency_available_cost_factor
            * better_efficiency_available_cost
        )
        # power_consumption_cost = (
        #     self.power_consumption_cost_factor * power_consumption_cost
        # )
        tank_filled_ratio_too_low_cost = (
            self.tank_filled_ratio_too_low_cost_factor * tank_filled_ratio_too_low_cost
        )
        pump_switching_speed_cost = (
            self.pump_switching_speed_cost_factor * pump_switching_speed_cost
        )
        reward = (
            demand_cost
            + unfeasible_simulation_cost
            + efficiency_cost
            + better_efficiency_available_cost
            + tank_filled_ratio_too_low_cost
            # + power_consumption_cost
            + pump_switching_speed_cost
        )
        self._print_rewards(
            {
                "demand_cost": demand_cost,
                "unfeasible_simulation": unfeasible_simulation_cost,
                "efficiency_cost": efficiency_cost,
                "better_efficiency_available_cost": better_efficiency_available_cost,
                "tank_filled_ratio_too_low_cost": tank_filled_ratio_too_low_cost,
                # "power_consumption_cost": power_consumption_cost,
                "pump_switching_speed_cost": pump_switching_speed_cost,
            },
            reward,
            self.wn_env.get_formatted_datetime(),
        )
        return reward
