import pathlib as pl

import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_env import BaseEnv


def _init_ray(log_dir: pl.Path | None = None):
    if not log_dir:
        ray.init()
        return
    log_dir.mkdir(exist_ok=True)
    ray.init(_temp_dir=str(log_dir))


def restore_training(experiment_name: str, log_dir: pl.Path | None = None):
    _init_ray(log_dir)
    tuner = tune.Tuner.restore(
        str(co.RESULT_DIR / experiment_name), trainable="PPO", resume_errored=True
    )
    results = tuner.fit()
    ray.shutdown()
    return results


def train(
    env: BaseEnv,
    env_config_path: pl.Path,
    num_env_runners: int,
    num_envs_per_env_runner: int,
    hiddens: list[int],
    training_iterations: int,
    checkpoint_frequency: int,
    num_gpus: int,
    log_dir: pl.Path | None = None,
):
    _init_ray(log_dir)
    env_config = _config.EnvConfig.from_json_path(env_config_path)

    def env_creator(env_config):
        return env(env_config)

    register_env(env.name, env_creator)

    steps_per_episode = env_config.steps_per_episode
    train_batch_size = steps_per_episode * num_env_runners * num_envs_per_env_runner * 2
    sgd_minibatch_size = int(train_batch_size / 10)

    config = (
        PPOConfig()
        .environment(env=env.name, env_config=env_config.model_dump())
        .framework("torch")
        .resources(num_gpus=num_gpus)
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
            num_sgd_iter=10,
            lr=0.003,
            lr_schedule=[
                [0, 0.003],
                [4_000_000, 0.003],
                [5_000_000, 0.001],
                [10_000_000, 0.0001],
            ],
            gamma=0.99,
            clip_param=0.2,
            grad_clip=4.0,
            use_kl_loss=False,
            entropy_coeff=0.01,
            entropy_coeff_schedule=[
                [0, 0.01],
                [5_000_000, 0.01],
                [10_000_000, 0],
            ],
            model={"fcnet_hiddens": hiddens, "fcnet_activation": "tanh"},
        )
    )

    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(
            stop={"training_iteration": training_iterations},
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=checkpoint_frequency,
            ),
            storage_path=co.RESULT_DIR,
        ),
    )

    results = tuner.fit()
    ray.shutdown()

    return results
