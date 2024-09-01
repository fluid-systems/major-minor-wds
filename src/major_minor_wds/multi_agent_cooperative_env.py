from typing import Any, SupportsFloat

import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Dict, Discrete, Tuple
from ray.rllib.env.multi_agent_env import MultiAgentEnv

import major_minor_wds.common as co
from major_minor_wds.base_env import BaseEnv


class WaterNetworkMultiAgentCooperativeEnv(BaseEnv, MultiAgentEnv):
    def __init__(
        self,
        env_config: dict[str, Any],
    ):
        BaseEnv.__init__(self, env_config)
        MultiAgentEnv.__init__(self)

        self.usage_cost_factor: float = env_config.get("usage_cost_factor", 1.0)
        self.aggregate_minor_states = env_config.get("aggregate_minor_states", False)
        self.desired_demand_bins: int = env_config.get("desired_demand_bins", 11)
        self.max_demand: float = self.initial_max_demand
        self.number_of_water_usage_bins: int = env_config.get(
            "number_of_water_usage_bins", 11
        )
        self.max_daily_water_usage: float = env_config.get(
            "max_daily_water_usage", self.max_demand * 24 * 3600
        )
        self.initial_normal_daily_water_usage = env_config.get(
            "initial_normal_daily_water_usage",
            sum([np.sin(np.pi / 24 * i) * self.max_demand * 3600 for i in range(24)]),
        )
        self.normal_daily_water_usage = self.initial_normal_daily_water_usage
        self.normal_daily_water_usage_tolerance = self.normal_daily_water_usage / 10

        self._agent_ids = {f"{co.MAJOR_AGENT_ID_PREFIX}0"} | {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}" for i in range(self.num_agents)
        }

        self.bins_demand_desired = np.linspace(
            0, self.max_demand, self.desired_demand_bins
        )
        self.actual_demand_bins = self.desired_demand_bins
        self.bins_demand = np.linspace(0, self.max_demand, self.actual_demand_bins)
        self.water_usage_bins = np.linspace(
            0, self.max_daily_water_usage, self.number_of_water_usage_bins
        )

        self._action_space_in_preferred_format = True
        self.action_space = self._get_action_space()
        self.actions_minor = np.zeros((self.num_agents,))

        self.q_min = self.wn_env.get_min_pump_flow_rate()
        self.q_max = self.wn_env.get_max_pump_flow_rate(self.max_demand)
        self.h_min = self.wn_env.get_min_pump_head()
        self.h_max = self.wn_env.get_max_pump_head()

        self._obs_space_in_preferred_format = True
        self.observation_space = self._get_observation_space()
        self.minor_rewards = {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}": 0 for i in range(self.num_agents)
        }

    def _get_minor_action_space(self) -> Discrete:
        return Discrete(self.desired_demand_bins)

    def _get_major_action_space(self) -> Tuple:
        return Tuple(
            [
                Discrete(len(self.pump_curves) + 1),
                Discrete(2),
            ]
        )

    def _get_action_space(self) -> Dict:
        return Dict(
            {f"{co.MAJOR_AGENT_ID_PREFIX}0": self._get_major_action_space()}
            | {
                f"{co.MINOR_AGENT_ID_PREFIX}{i}": self._get_minor_action_space()
                for i in range(self.num_agents)
            }
        )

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

    def _get_mean_field_space(self) -> Tuple:
        # TODO check dimensions: Should be self.actual_demand_bins+1
        low, high = 0, 1
        if self.normalize_observations:
            low, high = -1, 1
        return Tuple(
            [
                Box(low=low, high=high, shape=(self.actual_demand_bins,)),
                Box(low=low, high=high, shape=(self.number_of_water_usage_bins,)),
            ]
        )

    def _get_minor_state_space(self) -> Tuple:
        low_demand, high_demand = 0, self.max_demand + 1e-6
        low_usage, high_usage = 0, self.max_daily_water_usage + 1e-6
        if self.normalize_observations:
            low_demand, high_demand = -1, 1
            low_usage, high_usage = -1, 1
        return Tuple(
            [
                Box(low=low_demand, high=high_demand, shape=(1,)),
                Box(
                    low=low_usage,
                    high=high_usage,
                    shape=(1,),
                ),
            ]
        )

    def _get_observation_space(self) -> Dict:
        return Dict(
            {
                f"{co.MAJOR_AGENT_ID_PREFIX}0": Tuple(
                    [self._get_mean_field_space(), self._get_major_state_space()]
                )
            }
            | {
                f"{co.MINOR_AGENT_ID_PREFIX}{i}": Tuple(
                    [
                        self._get_minor_state_space(),
                        self._get_mean_field_space(),
                        self._get_major_state_space(),
                    ]
                )
                for i in range(self.num_agents)
            }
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
        # since the demand is in the actions space we would need to update the actions
        # space if we change the max demand
        self._update_max_demand(self.max_demand)
        self._update_normal_daily_water_usage()
        init_tank_level_ratio = options.get("init_tank_level_ratio", None)
        self._update_init_tank_level(init_tank_level_ratio)
        return self._get_observations(init=True), {}

    def _update_normal_daily_water_usage(self) -> None:
        self.normal_daily_water_usage = sum(
            [np.sin(np.pi / 24 * i) * self.max_demand * 3600 for i in range(24)]
        )
        self.normal_daily_water_usage_tolerance = self.normal_daily_water_usage / 10

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        actions_minor, actions_major = self._extract_actions(actions)
        self.wn_env.step(actions_minor, actions_major, self.major_time_step)
        obs = self._get_observations()
        # TODO check if correct demands are retrieved
        _reward = self._get_reward(
            minor_states_t=self._get_minor_states(self.wn_env.log_step - 1),
            minor_states_t_1=self._get_minor_states(self.wn_env.log_step),
            major_states_t=self._get_major_states(self.wn_env.log_step - 1),
            major_states_t_1=self._get_major_states(self.wn_env.log_step),
            actions_minor_t=actions_minor,
            actions_major_t=actions_major,
        )
        terminated, truncated = {}, {}
        terminated["__all__"] = truncated["__all__"] = (
            self.wn_env.time >= self.stop_time
        )
        reward = self._buffer_reward(_reward)

        return obs, reward, terminated, truncated, {}

    def _get_observations(self, init: bool = False) -> ObsType:
        major_observations = {
            f"{co.MAJOR_AGENT_ID_PREFIX}0": (
                self._get_mean_field(init=init),
                self._get_major_states(init=init),
            )
        }
        # every hour the minor agents should compute new actions. The new actions
        # should be present for the next full hour so we return the minor observations
        # one step size before the full hour
        if not init and self.wn_env.get_day_time().minute != 0:
            return major_observations
        minor_states = self._get_minor_states(init=init)
        minor_observations = {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}": (
                self._get_state_of_agent(i, minor_states),
                self._get_mean_field(init=init),
                self._get_major_states(init=init),
            )
            for i in range(self.num_agents)
        }
        return major_observations | minor_observations

    def _get_major_states(
        self, log_step: int | None = None, init: bool = False
    ) -> tuple[np.ndarray, int, int]:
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
        states = np.array([q, h, n, tank_filled_ratio], dtype=np.float32)
        if self.normalize_observations:
            x_min = np.array([self.q_min, self.h_min, 0, 0], dtype=np.float32)
            x_max = np.array([self.q_max, self.h_max, 1, 1], dtype=np.float32)
            states = self._normalize(states, x_min, x_max)
        return (
            states,
            pump_curve,
            int(self.wn_env.get_tank_status()),
        )

    def _get_minor_states(
        self, log_step: int | None = None, init: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        if init:
            init_demand = np.random.choice(
                self.bins_demand_desired, size=self.num_agents, replace=True
            ).astype(np.float32)
            # init_demand = np.zeros((self.num_agents,), dtype=np.float32)
            return init_demand, np.zeros((self.num_agents,), dtype=np.float32)
        return self.wn_env.get_demand_of_junctions(
            log_step
        ), self.wn_env.get_water_consumption_of_junctions_during_period(log_step)

    def _get_state_of_agent(
        self, agent_id: int, minor_states: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        demand_state = np.array([minor_states[0][agent_id]], dtype=np.float32)
        usage_state = np.array([minor_states[1][agent_id]], dtype=np.float32)
        if self.normalize_observations:
            min_demand, max_demand = 0, self.max_demand + 1e-6
            min_usage, max_usage = 0, self.max_daily_water_usage + 1e-6
            demand_state = self._normalize(demand_state, min_demand, max_demand)
            usage_state = self._normalize(usage_state, min_usage, max_usage)
        return demand_state, usage_state

    def _extract_actions(self, actions: ActType) -> tuple[np.ndarray, np.ndarray]:
        actions_major = actions[f"{co.MAJOR_AGENT_ID_PREFIX}0"]
        if self.wn_env.get_day_time().minute == 0:
            self.actions_minor = np.array(
                [
                    self.bins_demand_desired[actions[f"{co.MINOR_AGENT_ID_PREFIX}{i}"]]
                    for i in range(self.num_agents)
                ]
            )
        return self.actions_minor, actions_major

    def _get_mean_field(self, init: bool = False) -> tuple[np.ndarray, np.ndarray]:
        discretized_minor_states = self._get_discretized_minor_states(init)
        demand_states = discretized_minor_states[0]
        water_usage_states = discretized_minor_states[1]
        demand_mean_field = self._get_mean_field_from_states_dist(
            demand_states, self.desired_demand_bins
        )
        usage_mean_field = self._get_mean_field_from_states_dist(
            water_usage_states, self.number_of_water_usage_bins
        )
        if self.normalize_observations:
            x_min, x_max = 0, 1
            demand_mean_field = self._normalize(demand_mean_field, x_min, x_max)
            usage_mean_field = self._normalize(usage_mean_field, x_min, x_max)
        return demand_mean_field, usage_mean_field

    def _get_mean_field_from_states_dist(
        self, discretized_states: np.ndarray, bins: int
    ) -> np.ndarray:
        mean_field = np.zeros(bins, dtype=np.float32)
        for i in range(self.num_agents):
            mean_field[discretized_states[i] - 1] += 1
        mean_field /= self.num_agents
        return mean_field

    def _get_discretized_minor_states(
        self, init: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        demand_states, usage_states = self._get_minor_states(init=init)
        discretized_demand_states = np.array(
            np.digitize(demand_states, self.bins_demand, right=True),
        )
        discretized_water_usage_states = np.array(
            np.digitize(usage_states, self.water_usage_bins, right=True),
        )
        return np.vstack([discretized_demand_states, discretized_water_usage_states])

    def render(self) -> None:
        pass

    def _buffer_reward(self, reward: float) -> float:
        # see https://github.com/ray-project/ray/issues/9029
        major_reward = {f"{co.MAJOR_AGENT_ID_PREFIX}0": reward}
        if self.wn_env.get_day_time().minute == 0:
            self._reset_minor_rewards()
        for i in range(self.num_agents):
            self.minor_rewards[f"{co.MINOR_AGENT_ID_PREFIX}{i}"] += reward
        if self.wn_env.get_day_time().minute != 0:
            return major_reward
        return major_reward | self.minor_rewards

    def _reset_minor_rewards(self) -> None:
        self.minor_rewards = {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}": 0 for i in range(self.num_agents)
        }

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
            + usage_cost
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
