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

        self.minor_state_space = self._get_minor_state_space()
        self.major_state_space = self._get_major_state_space()

        self.observation_space = Tuple([self.minor_state_space, self.major_state_space])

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
        self.seed = seed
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
