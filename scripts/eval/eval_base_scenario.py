import pathlib as pl

from gymnasium.spaces.utils import flatten
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis

import major_minor_wds.common as co
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.plotter_v2 import ResultPlotter

checkpoint_dir = co.RESULT_DIR / "PPO_2024-09-01_17-47-36"

experiment = ExperimentAnalysis(checkpoint_dir)
best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
best_checkpoint = pl.Path(best_trial.checkpoint.path) / "policies" / "default_policy"
assert best_checkpoint.exists(), "Checkpoint directory does not exist"
restored_policy = Policy.from_checkpoint(best_checkpoint)

config = restored_policy.config["env_config"]
# config["simulation"]["stop_time"] = 24 * 3600 * 2
env = BaseScenarioEnv(config)
options = {"init_tank_level_ratios": [0.5] * 7}
obs, _ = env.reset(options=options, seed=42)
done = False
while not done:
    obs = env.flatten_obs(obs)
    action = restored_policy.compute_single_action(obs, explore=False)
    obs, reward, terminated, truncated, _ = env.step(action[0])
    done = terminated or truncated
plotter = ResultPlotter(env.wn_env)
plotter.plot_pump_curves_with_op()
plotter.plot_efficiency_curves_with_op()
plotter.plot_tank_level()
