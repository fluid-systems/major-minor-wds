from ray.rllib.utils.spaces.space_utils import clip_action

import major_minor_wds.utils as utils
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.plotter_v2 import ResultPlotter

restored_policy = utils.restore_policy("PPO_2024-09-06_18-55-25")
config = restored_policy.config["env_config"]
config["simulation"]["stop_time"] = 24 * 3600 * 7
env = CooperativeScenarioEnv(config)
options = {"init_tank_level_ratios": [0.5]}
obs, _ = env.reset(options=options, seed=42)
done = False
cumulative_reward = 0
while not done:
    obs = env.flatten_obs(obs)
    action = restored_policy.compute_single_action(obs, explore=True)
    minor_action, major_action = action[0]
    minor_action = clip_action(minor_action, env.action_space[0])
    action = (minor_action, major_action)
    obs, reward, terminated, truncated, _ = env.step(action)
    cumulative_reward += reward
    done = terminated or truncated
print(f"Cumulative reward: {cumulative_reward}")
plotter = ResultPlotter(env.wn_env)
plotter.plot_daily_water_usage()
plotter.plot_pump_curves_with_op()
plotter.plot_expected_demand()
plotter.plot_efficiency_curves_with_op()
plotter.plot_tank_level()
plotter.plot_pump_status()
plotter.plot_desired_and_actual_pump_curve()
