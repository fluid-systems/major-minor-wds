from typing import Any, TypeAlias

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Tuple
from gymnasium.spaces.utils import flatten

from major_minor_wds.agents.major_agent import MajorActions, MajorStates
from major_minor_wds.agents.minor_agent import MinorActions, MinorStates
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv


class SimpleControlEnv(BaseScenarioEnv):
    name: str = "SimpleControlEnv"

    def __init__(
        self, env_config: dict[str, Any], high_curve: int, low_curve: int
    ) -> None:
        super().__init__(env_config)
        self.high_curve = high_curve
        self.low_curve = low_curve
        self.current_curve = high_curve

    def step(
        self, actions: ActType | None = None
    ) -> tuple[None, float, bool, dict[str, Any]]:
        actions_major = self._compute_major_actions()
        actions_minor = self._sample_minor_actions()
        succeeded = self.wn_env.step(
            actions_minor, actions_major, self.config.step_size
        )
        reward = self._get_reward(
            self.minor_agents.get_states(self.wn_env, self.wn_env.log_step - 1),
            self.minor_agents.get_states(self.wn_env, self.wn_env.log_step),
            self.major_agent.get_states(self.wn_env, self.wn_env.log_step - 1),
            self.major_agent.get_states(self.wn_env, self.wn_env.log_step),
            actions_minor,
            actions_major,
        )
        terminated = truncated = self.wn_env.time >= self.config.simulation.stop_time
        return None, reward, terminated, truncated, {}

    def _compute_major_actions(self) -> MajorActions:
        tank_levels = np.array(
            [self.wn_env.get_tank_filled_ratio(tank) for tank in self.wn_env.tanks],
            dtype=np.float32,
        )
        if (tank_levels < 0.25).any():
            self.current_curve = self.high_curve
        if (tank_levels > 0.85).all():
            self.current_curve = self.low_curve
        return ((self.current_curve,), (1, 1))
