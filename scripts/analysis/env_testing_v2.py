import dataclasses
from typing import Any, Self, TypeAlias

import numpy as np
import numpy.typing as npt
import wntr
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.spaces.space_utils import (
    clip_action,
    flatten_space,
    flatten_to_single_ndarray,
    unsquash_action,
)

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds import utils
from major_minor_wds.agents.major_agent import MajorAgent
from major_minor_wds.agents.minor_agent import MinorAgents
from major_minor_wds.environment.base_env import BaseEnv
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.environment.wn_env_v2 import Pump, WaterNetworkEnv
from major_minor_wds.reward import Reward

BASE_PUMP_CURVE = {
    "8": [(0, 70), (60 / 1_000, 50), (100 / 1_000, 30)],
    "9": [(0, 90), (30 / 1_000, 70), (50 / 1_000, 30)],
    "10": [(0, 120), (30 / 1_000, 110), (70 / 1_000, 30)],
    "11": [(0, 90), (30 / 1_000, 50), (40 / 1_000, 10)],
}

PUMP_CURVE_MAPPING = {
    "PU1": BASE_PUMP_CURVE["8"],
    "PU2": BASE_PUMP_CURVE["8"],
    "PU3": BASE_PUMP_CURVE["8"],
    "PU4": BASE_PUMP_CURVE["9"],
    "PU5": BASE_PUMP_CURVE["9"],
    "PU6": BASE_PUMP_CURVE["10"],
    "PU7": BASE_PUMP_CURVE["10"],
    "PU8": BASE_PUMP_CURVE["9"],
    "PU9": BASE_PUMP_CURVE["9"],
    "PU10": BASE_PUMP_CURVE["11"],
    "PU11": BASE_PUMP_CURVE["11"],
}

env_config = {
    "scenario": {
        "minor_policy": _config.MinorPolicy.FIXED,
        "aggregation_method": _config.AggregationMethod.MEAN_FIELD,
    },
    "wn_env": {
        "network_file": co.NETWORK_DIR / "CTOWN.inp",
        "pump_names": list(PUMP_CURVE_MAPPING),
        "pump_base_curve_mapping": PUMP_CURVE_MAPPING,
    },
    "simulation": {
        "stop_time": 24 * 3600,
    },
    "agents": {
        "minor_agent": {
            "states": {
                "demand": {
                    "min": 0.0,
                    "max": 0.01,
                    "n_bins": 11,
                    "method_to_call": "get_demand_of_junctions",
                },
                # "water_usage": {
                #     "min": 0.0,
                #     "max": 0.01,
                #     "n_bins": 11,
                #     "method_to_call": "get_water_consumption_of_junctions_during_period",
                #     "initial_state": _config.InitialState.RANDOM,
                # },
            },
            "num_agents": 388,
            "n_desired_demand_bins": 11,
            "minor_time_step": 3600,
            "initial_max_demand": 0.01,
        },
        "major_agent": {
            "time_step": 360,
            "n_pumps": 11,
            "n_pump_curves": 11,
            "n_tanks": 7,
        },
        "multi_agent": True,
    },
    "reward": _config.RewardConfig(
        demand_cost_factor=2.0,
        unfeasible_simulation_cost_factor=1.0,
        efficiency_cost_factor=1.0,
        tank_filled_ratio_too_low_cost_factor=1.0,
        power_consumption_cost_factor=1.0,
        pump_switching_speed_cost_factor=1.0,
        tank_switching_cost_factor=1.0,
    ),
}


env = BaseScenarioEnv(env_config)
obs, _ = env.reset()
assert env.observation_space.contains(obs)
done = False
cumulative_reward = 0
while not done:
    action = env.action_space.sample()
    action = ((5,) * 11, (1,) * 7)
    obs, reward, done, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    cumulative_reward += reward
print(f"Episode reward: {cumulative_reward}")
env.minor_agents.get_mean_fields(env.wn_env, init=True)
