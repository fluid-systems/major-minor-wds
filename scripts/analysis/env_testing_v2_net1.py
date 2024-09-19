import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.plotter_v2 import ResultPlotter

env_config = _config.EnvConfig.from_json_path(co.CONFIG_DIR / "base_scenario_net1.json")


env = BaseScenarioEnv(env_config.model_dump())
obs, _ = env.reset(options={"init_tank_level_ratios": [0] * 1})
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)
    cumulative_reward += reward
    print(env.minor_agents.get_states(env.wn_env)[1])
    print(env.minor_agents.get_discretized_states(env.wn_env)[1])
    print(env.minor_agents.get_observations(env.wn_env)[1])
print(f"Episode reward: {cumulative_reward}")
plotter = ResultPlotter(env.wn_env)
plotter.plot_tank_status()
plotter.plot_pipe_status(["11", "12", "110"])
plotter.plot_pump_curves_with_op()
plotter.plot_efficiency_curves_with_op()
for pump in env.wn_env.pumps:
    plotter.plot_desired_and_actual_pump_curve([pump], title=pump)
plotter.plot_tank_filled_ratio()
