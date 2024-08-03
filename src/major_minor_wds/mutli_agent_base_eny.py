from typing import Any, SupportsFloat

import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Box, Dict, Discrete, Tuple
from ray.rllib.env.multi_agent_env import MultiAgentEnv

import major_minor_wds.common as co
from major_minor_wds.base_env import BaseEnv


class MultiAgentBaseEnv(BaseEnv, MultiAgentEnv):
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
            init_demand = np.zeros((self.num_agents,), dtype=np.float32)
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

    def _reset_minor_rewards(self) -> None:
        self.minor_rewards = {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}": 0 for i in range(self.num_agents)
        }
