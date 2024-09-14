import logging
import pathlib as pl

import ray
from ray import air, tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.policy.policy import Policy, PolicySpec
from ray.tune.registry import register_env

import major_minor_wds.common as co
from major_minor_wds.multi_agent_egoistic_env import (
    WaterNetworkMultiAgentEgoisticEnv,
)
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
        return WaterNetworkMultiAgentEgoisticEnv(env_config)

    register_env("MultiAgentEnv", env_creator)

    stop_time = 24 * 3600 * 2  # one episode is one week
    major_time_step = int(3600 / 10)  # major agents are updated every 10 minutes
    minor_time_step = 3600  # minor agents are updated every hour
    steps_per_episode = int(stop_time / major_time_step)  # 1680 steps per episode
    number_agents = 9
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
        "aggregate_demand": False,
        "demand_cost_factor": 2.0,
        "usage_cost_factor": 1 * steps_per_episode,
        "unfeasible_simulation_cost_factor": 2.0,
        "efficiency_cost_factor": 1.0,
        "better_efficiency_available_cost_factor": 0.0,
        "tank_filled_ratio_too_low_cost_factor": 1.0,
        "power_consumption_cost_factor": 1.0,
        "pump_switching_speed_cost_factor": 0.1,
        "tank_switching_cost_factor": 0.2,
        "normalize_observations": True,
        "normalization_lower_bound": -1,
        "normalization_upper_bound": 1,
    }

    train_batch_size = int(steps_per_episode * 20)
    sgd_minibatch_size = int(train_batch_size / 5)
    num_env_runners = 10
    num_envs_per_env_runner = 1

    config = (
        PPOConfig()
        .environment(env="MultiAgentEnv", env_config=env_config)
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
        .multi_agent(
            policies={
                "major": PolicySpec(
                    config={
                        "model": {
                            "fcnet_hiddens": [128, 128],
                            "fcnet_activation": "tanh",
                        },
                        "gamma": 0.99,
                    },
                ),
            }
            | {
                f"{co.MINOR_AGENT_ID_PREFIX}{i}": PolicySpec(
                    config={
                        "model": {
                            "fcnet_hiddens": [128, 128],
                            "fcnet_activation": "tanh",
                        },
                        "gamma": 0.999,
                    }
                )
                for i in range(number_agents)
            },
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: "major"
            if agent_id.startswith("major")
            else agent_id,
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
            storage_path=RESULT_DIR,
        ),
    )

    results = tuner.fit()

    ray.shutdown()
