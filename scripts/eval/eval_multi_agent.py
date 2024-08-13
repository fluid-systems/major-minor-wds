import pathlib as pl

import numpy as np
from gymnasium.utils.env_checker import check_env
from ray.rllib.algorithms import ppo
from ray.rllib.policy.policy import Policy
from ray.rllib.utils.spaces.space_utils import (
    clip_action,
    flatten_space,
    flatten_to_single_ndarray,
    unsquash_action,
)
from ray.tune.analysis import ExperimentAnalysis
from ray.tune.logger import pretty_print
from ray.tune.registry import register_env

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.multi_agent_cooperative_env import (
    WaterNetworkMultiAgentCooperativeEnv,
)
from major_minor_wds.plotter import ResultPlotter
from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"
PLOT_DIR = ROOT_DIR / "plots"


def _compute_single_actions(
    obs: dict[str, tuple],
    policy_major: Policy,
    policy_minor: Policy,
    env: WaterNetworkMultiAgentCooperativeEnv,
) -> dict[str, tuple]:
    actions = {}
    for agent, agent_obs in obs.items():
        policy = policy_major if agent.startswith("major") else policy_minor
        major_state_space = env._get_major_state_space()
        if agent.startswith("major"):
            (demand_mean_field, usage_mean_field), major_obs = agent_obs
            major_states, pump_curve, tank_status = major_obs
            pump_curve_one_hot = np.zeros((major_state_space[-2].n,))
            pump_curve_one_hot[int(pump_curve)] = 1
            tank_status_one_hot = np.zeros((major_state_space[-1].n,))
            tank_status_one_hot[int(tank_status)] = 1
            agent_obs = np.concatenate(
                (
                    demand_mean_field,
                    usage_mean_field,
                    major_states,
                    pump_curve_one_hot,
                    tank_status_one_hot,
                )
            )
        else:
            minor_states, mean_field, major_obs = agent_obs
            demand_state, usage_state = minor_states
            demand_mean_field, usage_mean_field = mean_field
            major_states, pump_curve, tank_status = major_obs
            pump_curve_one_hot = np.zeros((major_state_space[-2].n,))
            pump_curve_one_hot[int(pump_curve)] = 1
            tank_status_one_hot = np.zeros((major_state_space[-1].n,))
            tank_status_one_hot[int(tank_status)] = 1
            agent_obs = np.concatenate(
                (
                    demand_state,
                    usage_state,
                    demand_mean_field,
                    usage_mean_field,
                    major_states,
                    pump_curve_one_hot,
                    tank_status_one_hot,
                )
            )
        explore = not agent.startswith("major")
        action = policy.compute_single_action(agent_obs, explore=False)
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
checkpoint_dir = RESULT_DIR / "PPO_2024-07-23_10-49-55"
checkpoint_dir = RESULT_DIR / "PPO_2024-07-25_22-20-43"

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
config = best_trial.config["env_config"]
config["stop_time"] = 24 * 3600 * 2
env = WaterNetworkMultiAgentCooperativeEnv(config)

obs, _ = env.reset(options={"init_tank_level_ratio": 0.5, "max_demand": 0.01})
done = {"__all__": False}
cumulative_reward = 0
rewards = []
while not done["__all__"]:
    actions = _compute_single_actions(
        obs, restored_policy_major, restored_policy_minor, env
    )
    obs, reward, done, _, info = env.step(actions)

total_energy_consumption = (
    sum([env.wn_env.get_pump_energy_consumption(i) for i in range(env.wn_env.log_step)])
    / 3600
    / 1000
)
print(f"Total energy consumption: {total_energy_consumption} kWh")
total_water_usage = sum(
    env.wn_env.recorder.get_total_water_consumption_of_junction(
        junction, env.wn_env.log_step
    )
    for junction in env.wn_env.junctions
)
print(f"Total water usage: {total_water_usage} m^3")
plotter = ResultPlotter(env.wn_env, style_sheet_path=DATA_DIR / "FST.mplstyle")
plotter.plot_all(combined=False, save_dir=PLOT_DIR)
