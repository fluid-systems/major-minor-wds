import pathlib as pl

import numpy as np
import ray
from gymnasium.utils.env_checker import check_env
from ray.rllib.algorithms import ppo
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env
from ray.rllib.utils.spaces.space_utils import flatten_to_single_ndarray
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
from major_minor_wds.plotter import ResultPlotter
from major_minor_wds.cooperative_env import WaterNetworkCooperativeEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"
PLOT_DIR = ROOT_DIR / "plots"


pump_points = [
    (0.05, 21.56),
    (0.07, 42.26),
    (0.08, 55.20),
    (0.09, 69.85),
    (0.095, 77.83),
    (0.1, 86.24),
    (0.105, 95.08),
    (0.11, 104.35),
    (0.115, 114.05),
    (0.12, 124.18),
]
checkpoint_dir = RESULT_DIR / "PPO_2024-07-16_11-25-13"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-16_14-16-40"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-15_09-25-40"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-14_18-55-42"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-21_16-25-57"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-21_12-38-00"

experiment = ExperimentAnalysis(checkpoint_dir)
best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
best_checkpoint = pl.Path(best_trial.checkpoint.path) / "policies" / "default_policy"
assert best_checkpoint.exists(), "Checkpoint directory does not exist"
restored_policy = Policy.from_checkpoint(best_checkpoint)

config = restored_policy.config["env_config"]
config["stop_time"] = 24 * 3600 * 7
env = WaterNetworkM3FCEnv(config)
options = {"init_tank_level_ratio": 0.7, "max_demand": 0.01}
obs, _ = env.reset(options=options, seed=42)
done = False
cumulative_reward = 0
rewards = []
while not done:
    obs = flatten_to_single_ndarray(obs)
    obs_1 = obs[:-2]
    obs_2 = obs[-2]
    obs_2_one_hot = np.zeros((env.major_state_space[-2].n,))
    obs_2_one_hot[int(obs_2)] = 1
    obs_3 = obs[-1]
    obs_3_one_hot = np.zeros((env.major_state_space[-1].n,))
    obs_3_one_hot[int(obs_3)] = 1
    obs = np.concatenate([obs_1, obs_2_one_hot, obs_3_one_hot])
    action = restored_policy.compute_single_action(obs, explore=False)
    action = [(4, 0)]
    obs, reward, done, _, info = env.step(action[0])
    cumulative_reward += reward
    rewards.append(reward)
print(f"Episode reward: {cumulative_reward}")

total_energy_consumption = (
    sum([env.wn_env.get_pump_energy_consumption(i) for i in range(env.wn_env.log_step)])
    / 3600
    / 1000
)
print(f"Total energy consumption: {total_energy_consumption} kWh")
total_water_usage = sum(
    env.wn_env.recorder.get_total_water_consumption_of_junction(
        junction, env.wn_env.log_step
    )
    for junction in env.wn_env.junctions
)
print(f"Total water usage: {total_water_usage} m^3")
plotter = ResultPlotter(env.wn_env, DATA_DIR / "FST.mplstyle")
# plotter._plot_rewards(rewards)
plotter.plot_all(combined=False, save_dir=PLOT_DIR)
