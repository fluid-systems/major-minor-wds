import logging
import pathlib as pl

import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.registry import register_env

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)

logging.basicConfig(level=logging.DEBUG)

if __name__ == "__main__":
    env_config = _config.EnvConfig.from_json_path(
        co.CONFIG_DIR / "base_scenario_net1.json"
    )

    def env_creator(env_config):
        return CooperativeScenarioEnv(env_config)

    register_env("CooperativeScenarioEnv", env_creator)

    steps_per_episode = env_config.steps_per_episode
    train_batch_size = int(steps_per_episode * 10)
    sgd_minibatch_size = int(train_batch_size / 5)
    num_env_runners = 10
    num_envs_per_env_runner = 1
    config = (
        PPOConfig()
        .environment(env="CooperativeScenarioEnv", env_config=env_config.model_dump())
        .framework("torch")
        .resources()
        .env_runners(
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=num_envs_per_env_runner,
            rollout_fragment_length=int(
                steps_per_episode
            ),  # see https://github.com/ray-project/ray/issues/10179
            batch_mode="complete_episodes",
            sample_timeout_s=600 * 2,
        )
        .training(
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            num_sgd_iter=20,
            lr=0.003,
            lr_schedule=[
                [0, 0.003],
                [1_200_000, 0.003],
                [1_300_000, 0.0003],
            ],
            gamma=0.99,
            clip_param=0.2,
            entropy_coeff=0.01,
            entropy_coeff_schedule=[
                [0, 0.01],
                [1_200_000, 0.01],
                [1_300_000, 0],
            ],
            model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
        )
    )

    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(
            stop={"training_iteration": 500},
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=1,
            ),
            storage_path=co.RESULT_DIR,
        ),
    )

    results = tuner.fit()

    ray.shutdown()
