import numpy as np

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.plotter import ResultPlotter

env_config = _config.EnvConfig.from_json_path(
    co.CONFIG_DIR / "coop_scenario_anytown_modified.json"
)
env_config.simulation.stop_time = 24 * 3600 * 7

env = CooperativeScenarioEnv(env_config.model_dump())
obs, _ = env.reset(options={"init_tank_level_ratios": [0] * 2})
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    action = env.action_space.sample()
    minor_action, major_action = action
    major_action = (major_action[0], (1, 1))
    obs, reward, done, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")
# plotter = ResultPlotter(env.wn_env)
# plotter.plot_all(combined=True)
