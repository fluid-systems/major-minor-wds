from typing import Any, List, Tuple

import gymnasium as gym


class MajorMinorMFCEnv(gym.Env):
    def __init__(self, env_marl):
        self.env_marl = env_marl

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        # the input action is the output from the policy network
        # we have to sample the actual action and pass it to the environment
        action_minor, action_major = self.sample_action(action)
        xs, reward, dones, _ = self.env_marl.step(action_minor, action_major)
        return self.get_observation(), reward, dones["__all__"], {}

    def get_observation(self) -> Any:
        ...

    def sample_action(self, action: Any) -> tuple[Any, Any]:
        return action[0], action[1]

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Any, dict]:
        return super().reset(seed=seed, options=options)

    def render(self) -> None:
        # maybe plot network with some overlay
        pass
