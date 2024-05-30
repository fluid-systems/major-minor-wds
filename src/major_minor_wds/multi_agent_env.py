from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.utils.typing import (
    MultiAgentDict,
)

from major_minor_wds.wn_env import WaterNetworkEnv


class WaterNetworkM3FC(MultiAgentEnv):
    def __init__(self, wn_env: WaterNetworkEnv):
        self.wn_env = wn_env
        self.max_time = 24

    def reset(
        self, *, seed: int | None = None, options: MultiAgentDict | None = None
    ) -> tuple[MultiAgentDict, MultiAgentDict]:
        super().reset(seed=seed, options=options)
        return self.wn_env.reset()

    def step(
        self, action_dict: MultiAgentDict
    ) -> tuple[
        MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict, MultiAgentDict
    ]:
        actions_minor, actions_major = self._extract_actions(action_dict)
        (minor_states, major_states), rewards = self.wn_env.step(
            actions_minor, actions_major
        )
        obs = self._extract_obs(minor_states, major_states)
        terminated = {}
        terminated["__all__"] = self.wn_env.time >= self.max_time
        return obs, rewards, terminated, {}, {}

    def _extract_actions(self, action_dict: MultiAgentDict) -> tuple:
        pass

    def _extract_obs(self, minor_states, major_states) -> MultiAgentDict:
        pass
