import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv

env_config = _config.EnvConfig.from_json_path(co.CONFIG_DIR / "base_scenario.json")


env = BaseScenarioEnv(env_config)
obs, _ = env.reset()
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    action = env.action_space.sample()
    obs, reward, done, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")
env.minor_agents.get_mean_fields(env.wn_env, init=True)
