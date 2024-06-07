import pathlib as pl

import numpy as np
import ray
from gymnasium.utils.env_checker import check_env
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.plotter import ResultPlotter
from major_minor_wds.wn_env import WaterNetworkEnv
from ray.rllib.algorithms import ppo
from ray.rllib.policy.policy import Policy
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"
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
checkpoint_dir = (
    RESULT_DIR
    / "PPO_2024-06-07_11-51-43"
    / "PPO_WaterNetworkM3FCEnv_8bfcd_00000_0_2024-06-07_11-51-43"
    / "checkpoint_000099"
    / "policies"
    / "default_policy"
)
assert checkpoint_dir.exists(), "Checkpoint directory does not exist"
my_restored_policy = Policy.from_checkpoint(checkpoint_dir)
stop_time = 24 * 3600  # one epoch is 24 hours
major_time_step = int(3600 / 10)  # major agents are updated every 10 minutes
minor_time_step = 3600  # minor agents are updated every hour
env_config = {
    "class": WaterNetworkEnv,
    "network_file": DATA_DIR / "networks/Net1.inp",
    "pump_curves": pump_points,
    "q_bep_global": 0.095,
    "n_bep_global": 0.9,
    "major_time_step": major_time_step,
    "minor_time_step": minor_time_step,
    "stop_time": stop_time,
    "max_demand": 0.01,
}
env = WaterNetworkM3FCEnv(env_config)

obs, _ = env.reset()
done = False
cumulative_reward = 0
while not done:
    obs = np.hstack([obs[0], obs[1]])
    action = my_restored_policy.compute_single_action(obs)
    obs, reward, done, _, info = env.step(action[0])
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")

plotter = ResultPlotter(env.wn_env)
plotter.plot_tank_level()
plotter.plot_pump_efficiency()
plotter.plot_pump_curves_with_op()
plotter.plot_efficiency_curves_with_op()
