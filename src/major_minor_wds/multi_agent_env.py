import numpy as np
from gym.spaces import Box, Discrete, Tuple
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.utils.typing import (
    MultiAgentDict,
)

from major_minor_wds.wn_env import WaterNetworkEnv


class WaterNetworkM3FCEnv(MultiAgentEnv):
    def __init__(self, wn_env: WaterNetworkEnv):
        self.wn_env = wn_env
        self.max_time = 24

        # here the policy should be the output.
        self.minor_action_space = Box(-1, 1, shape=(np.prod(10, 10, 24, 10)))

        # 10 different pump curves and tank open or closed
        self.major_action_space = Tuple([Discrete(10), Discrete(2)])

        self.action_space = Tuple([self.minor_action_space, self.major_action_space])

        # 10 bins demand, 10 bins water used a day, 24 bins time
        self.mean_field_space = Box(0, 1, shape=(10, 10, 24))

        min_flow_rate_pump = 0
        max_flow_rate_pump = 10
        min_head_pump = 0
        max_head_pump = 10
        min_tank_level = 0
        max_tank_level = 10
        self.major_observation_space = Tuple(
            [
                Box(min_flow_rate_pump, max_flow_rate_pump, shape=(1,)),
                Box(min_head_pump, max_head_pump, shape=(1,)),
                Box(min_tank_level, max_tank_level, shape=(1,)),
            ]
        )
        self.observation_space = Tuple(
            [self.mean_field_space, self.major_observation_space]
        )
        self.action_space = Tuple([self.minor_action_space, self.major_action_space])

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
