import major_minor_wds.utils as utils
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.plotter_v2 import ResultPlotter

restored_policy = utils.restore_policy("PPO_2024-09-05_21-10-29")
config = restored_policy.config["env_config"]
config["simulation"]["stop_time"] = 24 * 3600 * 1
env = CooperativeScenarioEnv(config)
options = {"init_tank_level_ratios": [0.5]}
obs, _ = env.reset(options=options, seed=42)
done = False
while not done:
    obs = env.flatten_obs(obs)
    action = restored_policy.compute_single_action(obs, explore=False)
    obs, reward, terminated, truncated, _ = env.step(action[0])
    done = terminated or truncated
plotter = ResultPlotter(env.wn_env)
plotter.plot_pump_curves_with_op()
plotter.plot_expected_demand()
plotter.plot_efficiency_curves_with_op()
plotter.plot_tank_level()
plotter.plot_desired_and_actual_pump_curve()
