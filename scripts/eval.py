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
checkpoint_dir = RESULT_DIR / "PPO_2024-07-14_18-55-42"
experiment = ExperimentAnalysis(checkpoint_dir)
best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
best_checkpoint = pl.Path(best_trial.checkpoint.path) / "policies" / "default_policy"
assert best_checkpoint.exists(), "Checkpoint directory does not exist"
restored_policy = Policy.from_checkpoint(best_checkpoint)
# restored_policy = Policy.from_checkpoint(
#     checkpoint_dir
#     / "PPO_MajorEnv_fd80e_00000_0_2024-07-09_12-07-03"
#     / "checkpoint_000109"
#     / "policies"
#     / "default_policy"
# )
# stop_time = 24 * 3600 * 2  # one epoch is 24 hours
# major_time_step = int(3600 / 10)  # major agents are updated every 10 minutes
# minor_time_step = 3600  # minor agents are updated every hour
# env_config = {
#     "class": WaterNetworkEnv,
#     "network_file": DATA_DIR / "networks/Net1.inp",
#     "pump_curves": pump_points,
#     "q_bep_global": 0.095,
#     "n_bep_global": 0.9,
#     "major_time_step": major_time_step,
#     "minor_time_step": minor_time_step,
#     "stop_time": stop_time,
#     "max_demand": 0.01,
#     "aggregate_demand": True,
#     "demand_cost_factor": 2.0,
#     "unfeasible_simulation_cost_factor": 2.0,
#     "efficiency_cost_factor": 1.0,
#     "better_efficiency_available_cost_factor": 0.0,
#     "tank_filled_ratio_too_low_cost_factor": 1.0,
#     "power_consumption_cost_factor": 2.0,
#     "pump_switching_speed_cost_factor": 0.5,
# }
config = restored_policy.config["env_config"]
config["stop_time"] = 24 * 3600 * 7
env = WaterNetworkM3FCEnv(config)
options = {"init_tank_level_ratio": 0.6, "max_demand": 0.01}
obs, _ = env.reset(options=options)
done = False
cumulative_reward = 0
rewards = []
while not done:
    obs = flatten_to_single_ndarray(obs)
    obs_1 = obs[:-1]
    obs_2 = obs[-1]
    obs_2_one_hot = np.zeros((env.major_state_space[-1].n,))
    obs_2_one_hot[int(obs_2)] = 1
    obs = np.concatenate([obs_1, obs_2_one_hot])
    action = restored_policy.compute_single_action(obs, explore=False)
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
plotter = ResultPlotter(env.wn_env)
plotter._plot_rewards(rewards)
plotter.plot_all()
