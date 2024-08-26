import pathlib as pl

import numpy as np
from ray.rllib.policy.policy import Policy
from ray.rllib.utils.spaces.space_utils import flatten_to_single_ndarray
from ray.tune.analysis import ExperimentAnalysis

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.plotter import ResultPlotter

# checkpoint_dir = co.RESULT_DIR / "PPO_2024-07-21_16-25-57"

# experiment = ExperimentAnalysis(checkpoint_dir)
# best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
# best_checkpoint = pl.Path(best_trial.checkpoint.path) / "policies" / "default_policy"
# assert best_checkpoint.exists(), "Checkpoint directory does not exist"
# restored_policy = Policy.from_checkpoint(best_checkpoint)

# config = restored_policy.config["env_config"]
# config["simulation"]["stop_time"] = 24 * 3600 * 2
config = _config.EnvConfig.from_json_path(co.CONFIG_DIR / "base_scenario_net1.json")
env = BaseScenarioEnv(config)
options = {"init_tank_level_ratios": [0.5], "max_demand": 0.01}
obs, _ = env.reset(options=options, seed=42)
done = False
while not done:
    obs = env.flatten_obs(obs)
    action = restored_policy.compute_single_action(obs, explore=False)
