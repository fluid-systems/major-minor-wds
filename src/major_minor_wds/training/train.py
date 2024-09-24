import multiprocessing as mp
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


def restore_training(
    experiment_name: str, env: BaseEnv, log_dir: pl.Path | None = None
):
    def env_creator(env_config):
        return env(env_config)

    register_env(env.name, env_creator)
    _init_ray(log_dir)

    tuner = tune.Tuner.restore(
        str(co.RESULT_DIR / experiment_name),
        trainable="PPO",
        resume_unfinished=True,
        resume_errored=True,
    )
    results = tuner.fit()
    ray.shutdown()
    return results


def train(
    env: BaseEnv,
    env_config: _config.EnvConfig,
    train_config: _config.TrainConfig,
    log_dir: pl.Path | None = None,
):
    _init_ray(log_dir)

    def env_creator(env_config):
        return env(env_config)

    register_env(env.name, env_creator)

    steps_per_episode = env_config.steps_per_episode
    num_env_runners = (
        mp.cpu_count() - 1
        if train_config.num_env_runners == -1
        else train_config.num_env_runners
    )
    train_batch_size = (
        steps_per_episode * num_env_runners * train_config.num_envs_per_env_runner * 2
    )
    sgd_minibatch_size = int(train_batch_size / 10)

    config = (
        PPOConfig()
        .environment(env=env.name, env_config=env_config.model_dump())
        .framework("torch")
        .resources(num_gpus=train_config.num_gpus)
        .env_runners(
            num_env_runners=num_env_runners,
            num_envs_per_env_runner=train_config.num_envs_per_env_runner,
            rollout_fragment_length=int(
                steps_per_episode
            ),  # see https://github.com/ray-project/ray/issues/10179
            batch_mode="complete_episodes",
            sample_timeout_s=600 * 2,
        )
        .training(
            train_batch_size=train_batch_size,
            sgd_minibatch_size=sgd_minibatch_size,
            num_sgd_iter=train_config.num_sgd_iter,
            lr=train_config.lr,
            lr_schedule=train_config.lr_schedule,
            gamma=train_config.gamma,
            clip_param=train_config.clip_param,
            grad_clip=train_config.grad_clip,
            use_kl_loss=train_config.use_kl_loss,
            entropy_coeff=train_config.entropy_coeff,
            entropy_coeff_schedule=train_config.entropy_coeff_schedule,
            model={
                "fcnet_hiddens": train_config.hiddens,
                "fcnet_activation": train_config.activation,
            },
        )
    )

    tuner = tune.Tuner(
        "PPO",
        param_space=config.to_dict(),
        run_config=air.RunConfig(
            stop={"training_iteration": train_config.training_iterations},
            checkpoint_config=air.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=train_config.checkpoint_frequency,
            ),
            storage_path=co.RESULT_DIR,
        ),
    )

    results = tuner.fit()
    ray.shutdown()

    return results
