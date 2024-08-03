from typing import Any, SupportsFloat

import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Dict, Discrete, Tuple

import major_minor_wds.common as co
from major_minor_wds.mutli_agent_base_eny import MultiAgentBaseEnv


class WaterNetworkMultiAgentEgoisticEnv(MultiAgentBaseEnv):
    def __init__(
        self,
        env_config: dict[str, Any],
    ):
        super().__init__(env_config)

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        actions_minor, actions_major = self._extract_actions(actions)
        self.wn_env.step(actions_minor, actions_major, self.major_time_step)
        obs = self._get_observations()
        # TODO check if correct demands are retrieved
        xs_t = self._get_minor_states(self.wn_env.log_step - 1)
        xs_t_1 = self._get_minor_states(self.wn_env.log_step - 1)
        y_t = self._get_major_states(self.wn_env.log_step - 1)
        y_t_1 = self._get_major_states(self.wn_env.log_step)
        us = actions_minor
        u = actions_major
        mean_field = self._get_mean_field()

        reward = {
            f"{co.MAJOR_AGENT_ID_PREFIX}0": self._get_major_reward(
                xs_t, xs_t_1, y_t, y_t_1, us, u
            )
        }
        minor_rewards = {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}": self._get_minor_reward(
                (xs_t[0][i], xs_t[1][i]),
                (xs_t_1[0][i], xs_t_1[1][i]),
                y_t,
                y_t_1,
                us,
                u,
                mean_field,
            )
            for i in range(self.num_agents)
        }
        terminated, truncated = {}, {}
        terminated["__all__"] = truncated["__all__"] = (
            self.wn_env.time >= self.stop_time
        )
        return obs, reward, terminated, truncated, {}

    def _buffer_rewards(
        self, major_reward: dict[str, float], minor_rewards: dict[str, float]
    ) -> dict[str, float]:
        # see https://github.com/ray-project/ray/issues/9029
        if self.wn_env.get_day_time().minute == 0:
            self._reset_minor_rewards()
        for i in range(self.num_agents):
            self.minor_rewards[f"{co.MINOR_AGENT_ID_PREFIX}{i}"] += minor_rewards[
                f"{co.MINOR_AGENT_ID_PREFIX}{i}"
            ]
        if self.wn_env.get_day_time().minute != 0:
            return major_reward
        return major_reward | self.minor_rewards

    def _get_major_reward(
        self,
        minor_states_t: tuple[np.ndarray, np.ndarray],
        minor_states_t_1: tuple[np.ndarray, np.ndarray],
        major_states_t: tuple[np.ndarray, int],
        major_states_t_1: tuple[np.ndarray, int],
        actions_minor_t: np.ndarray,
        actions_major_t: np.ndarray,
    ) -> float:
        pump_curve, tank_status = actions_major_t
        flow_rate, _, n, tank_filled_ratio = major_states_t_1[0]
        pump_curve_last_step, tank_status_last_step = major_states_t[1:]

        max_demand_cost = self.max_demand * self.num_agents
        demand_cost = self._compute_demand_cost(
            minor_states_t_1[0], actions_minor_t, max_demand_cost
        )
        usage_cost = self._compute_usage_cost(
            minor_states_t_1[1],
            self.wn_env.is_last_event_today(self.step_size),
            self.normal_daily_water_usage,
            self.num_agents,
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
        usage_cost = self.usage_cost_factor * usage_cost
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
            # + usage_cost # major does not need usage cost reward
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
                "usage_cost": usage_cost,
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

    def _get_minor_reward(
        self,
        xs_t: tuple[float, float],
        xs_t_1: tuple[float, float],
        y_t: tuple[np.ndarray, int],
        y_t_1: tuple[np.ndarray, int],
        us: np.ndarray,
        u: np.ndarray,
        mean_field: tuple[np.ndarray, np.ndarray],
    ) -> float:
        usage_cost = self._compute_single_agent_usage_cost(
            xs_t_1[1],
            self.wn_env.is_last_event_today(self.step_size),
            self.normal_daily_water_usage,
        )
        usage_cost = self.usage_cost_factor * usage_cost
        reward = usage_cost
        return reward
