from typing import Any, TypeAlias

import gymnasium as gym
from gymnasium.core import ActType, ObsType
from gymnasium.spaces import Tuple

from major_minor_wds.environment.base_env import (
    BaseEnv,
    MajorAction,
    MajorStates,
    MinorStates,
)

_ObsType: TypeAlias = tuple[MinorStates, MajorStates]
_ActType: TypeAlias = MajorAction


class BaseScenarioEnv(gym.Env[_ObsType, _ActType], BaseEnv):
    """In the base scenario, the minor agents have a fixed policy."""

    def __init__(self, env_config: dict[str, Any]) -> None:
        super().__init__(env_config)
        self.action_space = self.get_action_space()
        self.observation_space = self.get_observation_space()

    def get_action_space(self) -> Tuple:
        return self.major_agent.action_space

    def get_observation_space(self) -> Tuple:
        return Tuple([self.minor_agents.state_space, self.major_agent.state_space])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]: ...
