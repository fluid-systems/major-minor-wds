import logging
import pathlib as pl

import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.registry import register_env

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"

logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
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

    def env_creator(env_config):
        return WaterNetworkM3FCEnv(env_config)

    register_env("WaterNetworkM3FCEnv", env_creator)

    stop_time = 24 * 3600 * 2  # one episode is one week
    major_time_step = int(3600 / 10)  # major agents are updated every 10 minutes
    minor_time_step = 3600  # minor agents are updated every hour
    steps_per_episode = int(stop_time / major_time_step)  # 1680 steps per episode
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

    train_batch_size = int(steps_per_episode * 20)
    sgd_minibatch_size = int(train_batch_size / 5)
    num_env_runners = 5
    num_envs_per_env_runner = 1
    config = (
        PPOConfig()
        .environment(env="WaterNetworkM3FCEnv", env_config=env_config)
        .framework("torch")
        .resources()
        .fault_tolerance(ignore_env_runner_failures=True)
        .env_runners(
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=num_envs_per_env_runner,
            rollout_fragment_length=int(
                steps_per_episode
            ),  # see https://github.com/ray-project/ray/issues/10179
            batch_mode="complete_episodes",
            sample_timeout_s=100_000,
        )
        .training(
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            num_sgd_iter=20,
            lr=0.0003,
            clip_param=0.2,
            entropy_coeff_schedule=[
                [0, 0.01],
                [672_000, 0.005],
                [1_008_000, 0.005],
                [1_344_000, 0],
            ],
        )
    )
    # algo = config.build()
    # checkpoint_dir = RESULT_DIR / "PPO_2024-06-07_17-45-54"
    # experiment = ExperimentAnalysis(checkpoint_dir)
    # best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
    # best_checkpoint = pl.Path(best_trial.checkpoint.path)
    # algo.restore(best_trial.checkpoint.path)
    context = ray.init()
    print(context.dashboard_url)
    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(
            stop={"training_iteration": 100},
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=1,
            ),
            storage_path=RESULT_DIR,
        ),
    )

    results = tuner.fit()

    ray.shutdown()
