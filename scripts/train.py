import logging
import pathlib as pl

import ray
from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_DIR = ROOT_DIR / "results"


logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
    env = WaterNetworkM3FCEnv({"wn_env": wn_env})

    def env_creator(env_config):
        return WaterNetworkM3FCEnv(env_config)

    register_env("WaterNetworkM3FCEnv", env_creator)

    env_config = {
        "wn_env": wn_env,
    }

    config = (
        PPOConfig()
        .environment(env="WaterNetworkM3FCEnv", env_config=env_config)
        .framework("torch")
        .env_runners(num_env_runners=0)
        .training(
            train_batch_size=4000,
            sgd_minibatch_size=128,
            num_sgd_iter=30,
            lr=0.0003,
            clip_param=0.2,
        )
    )

    ray.init()

    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(
            stop={"training_iteration": 10},
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=1,
            ),
            local_dir=ROOT_DIR / ".results",
        ),
    )

    results = tuner.fit()

    ray.shutdown()
