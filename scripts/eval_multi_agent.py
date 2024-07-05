import pathlib as pl

import numpy as np
import ray
from gymnasium.utils.env_checker import check_env
from ray.rllib.algorithms import ppo
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv
from major_minor_wds.plotter import ResultPlotter
from major_minor_wds.multi_agent_cooperative_env import (
    WaterNetworkMultiAgentCooperativeEnv,
)

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"
PLOT_DIR = ROOT_DIR / "plots"


def _compute_single_actions(
    obs: dict[str, tuple], policy_major: Policy, policy_minor: Policy
) -> dict[str, tuple]:
    actions = {}
    for agent, agent_obs in obs.items():
        policy = policy_major if agent.startswith("major") else policy_minor
        _agent_obs = (
            np.hstack([agent_obs[0][0], agent_obs[0][1], agent_obs[1]])
            if agent.startswith("major")
            else np.hstack(
                [
                    agent_obs[0][0],
                    agent_obs[0][1],
                    agent_obs[1][0],
                    agent_obs[1][1],
                    agent_obs[2],
                ]
            )
        )
        action = policy.compute_single_action(_agent_obs, explore=False)
        actions[agent] = action[0]
    return actions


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
checkpoint_dir = RESULT_DIR / "PPO_2024-07-05_14-35-25"
experiment = ExperimentAnalysis(checkpoint_dir)
best_trial = experiment.get_best_trial(metric="episode_reward_mean", mode="max")
best_checkpoint_major = pl.Path(best_trial.checkpoint.path) / "policies" / "major"
best_checkpoint_minor = pl.Path(best_trial.checkpoint.path) / "policies" / "minor"
assert best_checkpoint_major.exists(), "Checkpoint directory does not exist"
assert best_checkpoint_minor.exists(), "Checkpoint directory does not exist"
restored_policy_major = Policy.from_checkpoint(best_checkpoint_major)
restored_policy_minor = Policy.from_checkpoint(best_checkpoint_minor)
stop_time = 24 * 3600 * 2  # one epoch is 24 hours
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
    "aggregate_demand": True,
}
env = WaterNetworkMultiAgentCooperativeEnv(env_config)

obs, _ = env.reset(options={"init_tank_level_ratio": 0.5, "max_demand": 0.01})
done = {"__all__": False}
cumulative_reward = 0
rewards = []
while not done["__all__"]:
    actions = _compute_single_actions(obs, restored_policy_major, restored_policy_minor)
    obs, reward, done, _, info = env.step(actions)


plotter = ResultPlotter(env.wn_env)
plotter.plot_all()
