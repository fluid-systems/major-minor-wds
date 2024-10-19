import time

import major_minor_wds.common as co
import major_minor_wds.config as _config
import major_minor_wds.plotter as plotter
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.eval import Evaluator

env_config = _config.EnvConfig.from_json_path(
    co.CONFIG_DIR / "base_scenario_anytown_modified.json"
)
env_config.simulation.stop_time = 24 * 3600 * 7
env = BaseScenarioEnv(env_config.model_dump())
obs, _ = env.reset(options={"init_tank_level_ratios": [0.0] * 2})
print("Active: ", env.wn_env.outage_config.active)
# print("Outage start: ", env.wn_env.outage_config.pump_outages[0].start_time)
env.flatten_obs(obs)
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    # print("Time passed: ", env.wn_env.percentage_passed())
    # start_time = time.time()
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    # print("Action:", action)
    action = ((2,), (1, 1))
    obs, reward, done, _, info = env.step(action)
    # print("Observation:", obs)
    # print("Observation:", obs)
    # print("Reward:", reward)
    cumulative_reward += reward
    # print(f"Step time: {time.time() - start_time}")
print(f"Episode reward: {cumulative_reward}")
plotter_ = plotter.ResultPlotter(env.wn_env)
plotter_.plot_all(combined=True)
Evaluator(env.wn_env).evaluate_all().display()
# plotter_.plot_tank_filled_ratio()
# plotter_.plot_desired_and_actual_pump_curve()
# plotter_.plot_expected_demand()
# for pump in env.wn_env.pumps:
#     plotter_.plot_efficiency_curves_with_op([pump], title=pump)
