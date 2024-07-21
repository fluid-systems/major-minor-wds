from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Discrete, Tuple

from major_minor_wds.base_env import BaseEnv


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
        super().__init__(env_config)

        # agent settings
        self.aggregate_demand: bool = env_config.get("aggregate_demand", False)
        self.desired_demand_bins: int = env_config.get("desired_demand_bins", 11)
        self.max_demand: float = self.initial_max_demand
        self.max_total_demand = self.max_demand * self.num_agents

        self.actual_demand_bins = self.desired_demand_bins
        self.bins_demand = np.linspace(0, self.max_demand, self.actual_demand_bins)

        # first element pump curve/status
        # second element is the tank status -> open or closed
        self.major_action_space = Tuple(
            [Discrete(len(self.pump_curves) + 1, start=0), Discrete(2)]
        )
        self.action_space = self.major_action_space

        self.actions_minor: np.ndarray | None = None

        self.q_min = self.wn_env.get_min_pump_flow_rate()
        self.q_max = self.wn_env.get_max_pump_flow_rate(self.initial_max_demand * 1.2)
        self.h_min = self.wn_env.get_min_pump_head()
        self.h_max = self.wn_env.get_max_pump_head()

        self.normalize_observations = env_config.get("normalize_observations", False)
        self.minor_state_space = self._get_minor_state_space()
        self.major_state_space = self._get_major_state_space()

        self.observation_space = Tuple([self.minor_state_space, self.major_state_space])

    def _get_minor_state_space(self) -> Box:
        if not self.aggregate_demand:
            if self.normalize_observations:
                return Box(-1, 1, shape=(self.actual_demand_bins,))
            return Box(0, 1, shape=(self.actual_demand_bins,))
            # TODO check dimensions: Should be self.actual_demand_bins+1
        if self.normalize_observations:
            return Box(-1, 1, shape=(1,))
        return Box(0, (self.max_demand + 1e-6) * self.num_agents, shape=(1,))

    def _get_major_state_space(self) -> Tuple:
        if self.normalize_observations:
            low = np.full((4,), -1)
            high = np.full((4,), 1)
        else:
            low = np.array([self.q_min, self.h_min, 0, 0])
            high = np.array([self.q_max, self.h_max, 1, 1])
        return Tuple(
            [
                Box(low=low, high=high, shape=(4,)),
                Discrete(len(self.pump_curves) + 1),  # pump curve
                Discrete(2),  # tank status
            ]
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
        return self._get_observations(init=True), {}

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
            desired_demand[i] = min(
                max(0, generator.normal(normal_water_demand, self.max_demand / 10)),
                self.max_demand,
            )
        return desired_demand

    def _get_observations(self, init: bool = False) -> ObsType:
        if self.aggregate_demand:
            obs = (
                self._get_aggregate_demand_state(init=init),
                self._get_major_states(init=init),
            )
        else:
            obs = self._get_mean_field(init=init), self._get_major_states(init=init)
        if self.normalize_observations:
            obs = self._normalize_observations(obs)
        return obs

    def _normalize_observations(self, obs: ObsType) -> ObsType:
        minor_obs, major_obs = obs
        minor_obs = self._normalize_minor_observation(minor_obs)
        major_obs = self._normalize_major_observation(major_obs)
        return minor_obs, major_obs

    def _normalize_minor_observation(self, minor_obs: np.ndarray) -> np.ndarray:
        x_min, x_max = 0, 1
        if self.aggregate_demand:
            x_max = (self.max_demand + 1e-6) * self.num_agents
            x_min = 0
        return 2 * (minor_obs - x_min) / (x_max - x_min) - 1

    def _normalize_major_observation(
        self, major_obs: tuple[np.ndarray, int]
    ) -> tuple[np.ndarray, int]:
        x_min = np.array([self.q_min, self.h_min, 0, 0], dtype=np.float32)
        x_max = np.array([self.q_max, self.h_max, 1, 1], dtype=np.float32)
        return (
            2 * (major_obs[0] - x_min) / (x_max - x_min) - 1,
            major_obs[1],
            major_obs[2],
        )

    def _get_major_states(
        self, log_step: int | None = None, init: bool = False
    ) -> tuple[np.ndarray, int]:
        tank_filled_ratio = self.wn_env.get_tank_filled_ratio(log_step)
        if init:
            return (
                np.array(
                    [0, 0, 1, tank_filled_ratio],
                    dtype=np.float32,
                ),
                0,
                int(self.wn_env.get_tank_status()),
            )
        q, h = self.wn_env.get_pump_operating_point(log_step)
        q = max(0, q)
        h = max(0, h)
        n = self.wn_env.get_pump_efficiency(log_step)
        pump_curve = int(self.wn_env.get_pump_curve(log_step))
        return (
            np.array([q, h, n, tank_filled_ratio], dtype=np.float32),
            pump_curve,
            int(self.wn_env.get_tank_status(log_step)),
        )

    def _get_minor_states(
        self, log_step: int | None = None, init: bool = False
    ) -> np.ndarray:
        if init:
            return np.zeros((self.num_agents,), dtype=np.float32)
        return self.wn_env.get_demand_of_junctions(log_step)

    def _get_mean_field(self, init: bool = False) -> np.ndarray:
        discretized_minor_states = self._get_discretized_minor_states(init)
        mean_field = np.zeros(self.minor_state_space.shape, dtype=np.float32)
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
        pump_curve, tank_status = actions_major_t
        flow_rate, _, n, tank_filled_ratio = major_states_t_1[0]
        pump_curve_last_step, tank_status_last_step = major_states_t[1:]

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
        tank_switching_cost = self._compute_tank_switching_cost(
            tank_status, tank_status_last_step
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
        power_consumption_cost = (
            self.power_consumption_cost_factor * power_consumption_cost
        )
        tank_filled_ratio_too_low_cost = (
            self.tank_filled_ratio_too_low_cost_factor * tank_filled_ratio_too_low_cost
        )
        pump_switching_speed_cost = (
            self.pump_switching_speed_cost_factor * pump_switching_speed_cost
        )
        tank_switching_cost = self.tank_switching_cost_factor * tank_switching_cost
        reward = (
            demand_cost
            + unfeasible_simulation_cost
            + efficiency_cost
            + better_efficiency_available_cost
            + tank_filled_ratio_too_low_cost
            + power_consumption_cost
            + pump_switching_speed_cost
            + tank_switching_cost
        )
        self._print_rewards(
            {
                "demand_cost": demand_cost,
                "unfeasible_simulation": unfeasible_simulation_cost,
                "efficiency_cost": efficiency_cost,
                "better_efficiency_available_cost": better_efficiency_available_cost,
                "tank_filled_ratio_too_low_cost": tank_filled_ratio_too_low_cost,
                "power_consumption_cost": power_consumption_cost,
                "pump_switching_speed_cost": pump_switching_speed_cost,
                "tank_switching_cost": tank_switching_cost,
            },
            reward,
            self.wn_env.get_formatted_datetime(),
        )
        return reward
