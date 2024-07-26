import logging
import pathlib as pl

import numpy as np

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.cooperative_env import WaterNetworkCooperativeEnv
from major_minor_wds.multi_agent_cooperative_env import (
    WaterNetworkMultiAgentCooperativeEnv,
)
from major_minor_wds.plotter import ResultPlotter
from major_minor_wds.wn_env import WaterNetworkEnv

logging.basicConfig(level=logging.WARNING)

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULT_DIR = ROOT_DIR / ".results"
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

stop_time = 24 * 3600 * 2  # one epoch is 24 hours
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
    "aggregate_demand": True,
    "demand_cost_factor": 2.0,
    "usage_cost_factor": 0.5 * steps_per_episode,
    "unfeasible_simulation_cost_factor": 2.0,
    "efficiency_cost_factor": 1.0,
    "better_efficiency_available_cost_factor": 0.0,
    "tank_filled_ratio_too_low_cost_factor": 1.0,
    "power_consumption_cost_factor": 0,
    "pump_switching_speed_cost_factor": 0.1,
    "normalize_observations": True,
    "normalization_lower_bound": 0,
    "normalization_upper_bound": 1,
}
env = WaterNetworkMultiAgentCooperativeEnv(env_config)

obs, _ = env.reset()
assert env.observation_space.contains(obs)
done = {"__all__": False}
cumulative_reward = 0
while not done["__all__"]:
    action = env.action_space.sample()
    # action = {agent_id: 5 for agent_id in obs if agent_id.startswith("minor")} | {
    #     "major_agent_0": (5, 1)
    # }
    _action = {}
    for agent_id in obs:
        _action[agent_id] = action[agent_id]
    obs, reward, done, _, info = env.step(action)
    if len(obs) > 1:
        assert env.observation_space.contains(obs)
    if "minor_agent_0" in obs:
        print(f"Minor agent 0: {obs['minor_agent_0']}")
    # cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")

plotter = ResultPlotter(env.wn_env)
plotter.plot_all(combined=True)
