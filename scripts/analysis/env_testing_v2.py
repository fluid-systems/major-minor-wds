import major_minor_wds.common as co
import major_minor_wds.config as _config
import major_minor_wds.plotter_v2 as plotter
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv

env_config = _config.EnvConfig.from_json_path(
    co.CONFIG_DIR / "base_scenario_ctown.json"
)


env = BaseScenarioEnv(env_config.model_dump())
obs, _ = env.reset(options={"init_tank_level_ratios": [1.0] * 7})
env.flatten_obs(obs)
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")
env.minor_agents.get_mean_fields(env.wn_env, init=True)
plotter_ = plotter.ResultPlotter(env.wn_env)
plotter_.plot_tank_filled_ratio()
plotter_.plot_desired_and_actual_pump_curve()
plotter_.plot_expected_demand()
for pump in env.wn_env.pumps:
    plotter_.plot_efficiency_curves_with_op([pump], title=pump)
