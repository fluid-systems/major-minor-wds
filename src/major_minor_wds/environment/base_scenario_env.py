from typing import Any, TypeAlias

import gymnasium as gym
import numpy as np
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Tuple

from major_minor_wds.environment.base_env import (
    BaseEnv,
    MajorActions,
    MajorStates,
    MinorActions,
    MinorStates,
)

_ObsType: TypeAlias = tuple[MinorStates, MajorStates]
_ActType: TypeAlias = MajorActions


class BaseScenarioEnv(gym.Env[_ObsType, _ActType], BaseEnv):
    """In the base scenario, the minor agents have a fixed policy."""

    def __init__(self, env_config: dict[str, Any]) -> None:
        super().__init__(env_config)
        self.action_space = self._get_action_space()
        self.observation_space = self._get_observation_space()
        self._actions_minor: MinorActions | None = None

    def _get_action_space(self) -> Tuple:
        return self.major_agent.action_space

    def _get_observation_space(self) -> Tuple:
        return Tuple([self.minor_agents.state_space, self.major_agent.state_space])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        # TODO do the same for max demand? but spaces need to be adjusted accordingly
        self._update_init_tank_levels(options.get("init_tank_level_ratios", None))
        obs = self.get_observations(init=True)
        return obs, {}

    def get_observations(self, init: bool = False) -> _ObsType:
        minor_obs = self.minor_agents.get_aggregated_states(self.wn_env, init=init)
        major_obs = self.major_agent.get_states(self.wn_env, init=init)
        return minor_obs, major_obs

    def step(self, actions: ActType) -> tuple[_ObsType, float, bool, dict[str, Any]]:
        actions_major = self._extract_major_actions(actions)
        actions_minor = self._sample_minor_actions()
        self.wn_env.step(actions_minor, actions_major, self.config.step_size)
        obs = self.get_observations()
        reward = self._get_reward(actions_minor, actions_major)
        terminated = truncated = self.wn_env.time >= self.config.simulation.stop_time
        return obs, reward, terminated, truncated, {}

    def _extract_major_actions(self, actions_major: ActType) -> MajorActions:
        return actions_major

    def _sample_minor_actions(self) -> MinorActions:
        if self.wn_env.get_day_time().hour != 0:
            return self._actions_minor
        time = self.wn_env.get_day_time().hour
        normal_water_demand = np.sin(np.pi / 24 * time) * self.minor_agents.max_demand
        desired_demand = np.zeros((self.minor_agents.num_agents,))
        generator = np.random.default_rng(self.config.simulation.seed)
        for i in range(self.num_agents):
            desired_demand[i] = min(
                max(0, generator.normal(normal_water_demand, self.max_demand / 10)),
                self.max_demand,
            )
        self._actions_minor = desired_demand
        return desired_demand

    def _get_reward(
        self, actions_minor: MinorActions, actions_major: MajorActions
    ) -> float:
        t = self.wn_env.log_step - 1
        t_1 = self.wn_env.log_step
        self.reward.update_actions(actions_minor, actions_major)
        self.reward.update_states(
            minor_states_t=self.minor_agents.get_states(self.wn_env, log_step=t),
            minor_states_t_1=self.minor_agents.get_states(self.wn_env, log_step=t_1),
            major_states_t=self.major_agent.get_states(self.wn_env, log_step=t),
            major_states_t_1=self.major_agent.get_states(self.wn_env, log_step=t_1),
        )
        return self.reward.compute()
