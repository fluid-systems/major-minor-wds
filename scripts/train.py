import pathlib as pl

import numpy as np
import ray
from gymnasium.utils.env_checker import check_env
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
from ray.rllib.algorithms import ppo
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env
# from wn_env import plot_results

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "results"


def convert_seconds_to_hours_minutes(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours}h {minutes}m"


import logging

# logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
    # env = WaterNetworkM3FCEnv({"wn_env": wn_env})
    # import ray
    # from ray import air, tune
    # from ray.rllib.algorithms.ppo import PPOConfig
    # from ray.tune.registry import register_env
    # import gymnasium as gym
    # import numpy as np

    # # Assuming WaterNetworkM3FCEnv is properly defined as shown in your original code.

    # # Register the custom environment
    # def env_creator(env_config):
    #     return WaterNetworkM3FCEnv(env_config)

    # register_env("WaterNetworkM3FCEnv", env_creator)

    # # Define the environment configuration
    # env_config = {
    #     "wn_env": wn_env,  # Assuming WaterNetworkEnv is properly defined elsewhere
    # }

    # # Define the RLlib configuration using the new API
    # config = (
    #     PPOConfig()
    #     .environment(env="WaterNetworkM3FCEnv", env_config=env_config)
    #     .framework("torch")  # or "tf" if you prefer TensorFlow
    #     .rollouts(
    #         num_rollout_workers=1,  # Adjust as necessary
    #         rollout_fragment_length=200,
    #     )
    #     .training(
    #         train_batch_size=4000,
    #         sgd_minibatch_size=128,
    #         num_sgd_iter=30,
    #         lr=0.0003,
    #         clip_param=0.2,
    #     )
    # )

    # # Initialize Ray
    # ray.init()

    # # Train the agent using PPO with the new API
    # tuner = tune.Tuner(
    #     "PPO",
    #     param_space=config.to_dict(),
    #     run_config=air.RunConfig(
    #         stop={"training_iteration": 10},
    #         checkpoint_config=air.CheckpointConfig(
    #             checkpoint_at_end=True,
    #             checkpoint_frequency=1,
    #         ),
    #         local_dir=ROOT_DIR / ".results",
    #     ),
    # )

    # results = tuner.fit()

    # # Shut down Ray
    # ray.shutdown()

register_env("wn_env_major", lambda config: WaterNetworkM3FCEnv(config))
check_env(WaterNetworkM3FCEnv({"wn_env": wn_env}))
ray.init()
algo = (
    ppo.PPOConfig()
    .training(mini_batch_size_per_learner=2, num_sgd_iter=1)
    .environment("wn_env_major", env_config={"wn_env": wn_env})
    .env_runners(num_env_runners=0)
    .build()
)

for _ in range(10):
    result = algo.train()
    print(pretty_print(result))
    algo.save(CHECKPOINT_DIR)
# while True:
#     obs, r, terminated, truncated, _ = env.step([5, 1])
#     print(
#         f"Time: {convert_seconds_to_hours_minutes(env.wn_env.time)}, Reward: {r}, Terminated: {terminated}"
#     )
#     print(f"Mean Field: {obs[0]}")
#     if truncated:
#         print("Resetting environment")
#         env.reset()
# print("Done!")
