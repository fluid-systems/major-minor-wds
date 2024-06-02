import pathlib as pl

import numpy as np
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
import ray
from gym.utils.env_checker import check_env
from ray.rllib.algorithms import ppo
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env
from wn_env import plot_results

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"


def convert_seconds_to_hours_minutes(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours}h {minutes}m"


if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
    # env = WaterNetworkM3FCEnv(wn_env)

    # register_env("wn_env_major", lambda config: WaterNetworkM3FCEnv(wn_env))
    check_env(WaterNetworkM3FCEnv({"wn_env": wn_env}))
    ray.init()
    algo = ppo.PPO(
        env=WaterNetworkM3FCEnv,
        config={
            "env_config": {"wn_env": wn_env},  # config to pass to env class
        },
    )

    for i in range(10):
        result = algo.train()
        print(pretty_print(result))

        if i % 5 == 0:
            checkpoint_dir = algo.save().checkpoint.path
            print(f"Checkpoint saved in directory {checkpoint_dir}")
    # while True:
    #     obs, r, terminated, _, _ = env.step([5, 1])
    #     print(
    #         f"Time: {convert_seconds_to_hours_minutes(env.wn_env.time)}, Reward: {r}, Terminated: {terminated}"
    #     )
    #     print(f"Mean Field: {obs[0]}")
    #     if terminated["__all__"]:
    #         break
    # print("Done!")

    # plot_results(wn_env)
