import major_minor_wds.common as co
import major_minor_wds.config as _config
import major_minor_wds.plotter_v2 as plotter
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv

env_config = _config.EnvConfig.from_json_path(
    co.CONFIG_DIR / "base_scenario_ctown.json"
)


env = BaseScenarioEnv(env_config.model_dump())
obs, _ = env.reset(options={"init_tank_level_ratios": [0] * 7})
env.flatten_obs(obs)
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
env.minor_agents.config.minor_agent.demand_state.bins
while not done:
    assert env.observation_space.contains(obs)
    action = env.action_space.sample()
    action = ((8, 8, 8, 3, 3, 3, 3, 3, 3, 3, 3), (1,) * 7)
    obs, reward, done, _, info = env.step(action)
    cumulative_reward += reward
    print(obs[0][1])
print(f"Episode reward: {cumulative_reward}")
env.minor_agents.get_mean_fields(env.wn_env, init=True)
plotter_ = plotter.ResultPlotter(env.wn_env)
plotter_.plot_expected_demand(["J93"])
for pump in env.wn_env.pumps:
    plotter_.plot_efficiency_curves_with_op([pump], title=pump)
