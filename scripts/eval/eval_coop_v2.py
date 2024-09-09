from ray.rllib.policy.policy import Policy
from ray.rllib.utils.spaces.space_utils import clip_action

import major_minor_wds.common as co
import major_minor_wds.utils as utils
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.plotter_v2 import ResultPlotter

restored_policy = utils.restore_policy("PPO_2024-09-07_18-49-18")
checkpoint_dir = co.RESULT_DIR / "PPO_2024-09-07_13-18-44"
restored_policy = Policy.from_checkpoint(
    checkpoint_dir
    / "PPO_CooperativeScenarioEnv_f6a2f_00000_0_2024-09-07_13-18-52"
    / "checkpoint_000644"
    / "policies"
    / "default_policy"
)
restored_policy = Policy.from_checkpoint(
    checkpoint_dir
    / "PPO_CooperativeScenarioEnv_1225c489_0_2024-09-07_15-09-53"
    / "checkpoint_000877"
    / "policies"
    / "default_policy"
)
config = restored_policy.config["env_config"]
config["simulation"]["stop_time"] = 24 * 3600 * 7
env = CooperativeScenarioEnv(config)
options = {"init_tank_level_ratios": [0.3]}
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
plotter.plot_all(combined=True)
plotter.plot_aggregate_demand()
# plotter.plot_daily_water_usage()
# plotter.plot_pump_curves_with_op()
plotter.plot_expected_demand(["12"])
# plotter.plot_efficiency_curves_with_op()
# plotter.plot_pump_efficiency()
plotter.plot_tank_filled_ratio()
# plotter.plot_pump_status()
# plotter.plot_desired_and_actual_pump_curve()
