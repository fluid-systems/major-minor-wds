import numpy as np

from ray.rllib.policy.policy import Policy
import ray
from gymnasium.utils.env_checker import check_env
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
from ray.rllib.algorithms import ppo
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env
import pathlib as pl
# from wn_env import plot_results

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "results"

my_restored_policy = Policy.from_checkpoint(
    CHECKPOINT_DIR / "policies" / "default_policy"
)
wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
env = WaterNetworkM3FCEnv({"wn_env": wn_env})

obs, _ = env.reset()
done = False
cumulative_reward = 0
while not done:
    obs = np.hstack([obs[0], obs[1]])
    action = my_restored_policy.compute_single_action(obs)
    print(f"Action: {action}")
    obs, reward, done, _, info = env.step(action[0])
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")
