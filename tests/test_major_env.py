import io
import pathlib as pl
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from ray.rllib.utils.spaces.space_utils import flatten_to_single_ndarray
from syrupy import SnapshotAssertion
from syrupy.extensions.single_file import SingleFileSnapshotExtension
from syrupy.types import (
    PropertyFilter,
    PropertyMatcher,
    SerializableData,
    SerializedData,
)

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"


class CustomSnapshotExtension(SingleFileSnapshotExtension):
    _file_extension = "csv"

    def matches(
        self, *, serialized_data: SerializableData, snapshot_data: SerializedData
    ) -> bool:
        expected_data = pd.read_csv(io.BytesIO(snapshot_data), header=None)
        test_data = pd.read_csv(io.BytesIO(serialized_data), header=None)
        try:
            assert_frame_equal(expected_data, test_data, atol=1e-6, rtol=1e-3)
        except AssertionError:
            return False
        return True

    def serialize(
        self,
        data: SerializableData,
        *,
        exclude: PropertyFilter | None = None,
        include: PropertyFilter | None = None,
        matcher: PropertyMatcher | None = None,
    ) -> SerializedData:
        return data


@pytest.fixture
def env_results_snapshot(snapshot: SnapshotAssertion) -> SnapshotAssertion:
    return snapshot.use_extension(CustomSnapshotExtension)


@pytest.fixture
def _env_config():
    config = {
        "class": WaterNetworkEnv,
        "network_file": DATA_DIR / "networks" / "Net1.inp",
        "pump_curves": [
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
        ],
        "q_bep_global": 0.095,
        "n_bep_global": 0.9,
        "major_time_step": 360,
        "minor_time_step": 3600,
        "stop_time": 24 * 3600,
        "max_demand": 0.01,
        "aggregate_demand": True,
        "seed": 42,
        "demand_cost_factor": 2.0,
        "unfeasible_simulation_cost_factor": 2.0,
        "efficiency_cost_factor": 1.0,
        "better_efficiency_available_cost_factor": 0.0,
        "tank_filled_ratio_too_low_cost_factor": 1.0,
        "power_consumption_cost_factor": 0.0,
        "pump_switching_speed_cost_factor": 0.0,
    }
    return config


@pytest.fixture
def env_config():
    PUMP_CURVE_MAPPING = {
        "9": [((0.095, 77.83))],
    }
    return {
        "scenario": {
            "minor_policy": _config.MinorPolicy.FIXED,
            "aggregation_method": _config.AggregationMethod.MEAN_FIELD,
        },
        "wn_env": {
            "network_file": co.NETWORK_DIR / "Net1.inp",
            "pump_names": list(PUMP_CURVE_MAPPING),
            "pump_base_curve_mapping": PUMP_CURVE_MAPPING,
        },
        "simulation": {
            "stop_time": 24 * 3600,
            "seed": 42,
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
                },
                "num_agents": 9,
                "n_desired_demand_bins": 11,
                "time_step": 3600,
                "initial_max_demand": 0.01,
            },
            "major_agent": {
                "time_step": 360,
                "n_pumps": 1,
                "n_pump_curves": 11,
                "n_tanks": 1,
            },
            "multi_agent": False,
        },
        "reward": _config.RewardConfig(
            demand_cost_factor=2.0,
            unfeasible_simulation_cost_factor=1.0,
            efficiency_cost_factor=1.0,
            tank_filled_ratio_too_low_cost_factor=1.0,
            power_consumption_cost_factor=0.0,
        ),
    }


@pytest.mark.parametrize("aggregate_demand", [True, False])
def test_results_matches_snapshot(
    env_config: dict[str, Any],
    env_results_snapshot: SnapshotAssertion,
    aggregate_demand: bool,
):
    env_config["scenario"]["aggregation_method"] = (
        _config.AggregationMethod.SUM
        if aggregate_demand
        else _config.AggregationMethod.MEAN_FIELD
    )
    env = BaseScenarioEnv(env_config)
    env.reset(
        seed=env.config.simulation.seed,
        options={"max_demand": 0.01, "init_tank_level_ratio": 0.3},
    )
    all_obs = np.zeros(
        (24, flatten_to_single_ndarray(env.observation_space.sample()).shape[0])
    )
    rewards = np.zeros(24)
    for i in range(24):
        actions = ((5,), (1,))
        obs, reward, _, _, _ = env.step(actions)
        all_obs[i, :] = flatten_to_single_ndarray(obs)
        rewards[i] = reward
    buffer_obs = io.BytesIO()
    np.savetxt(buffer_obs, all_obs, delimiter=",")
    assert env_results_snapshot(name="obs") == buffer_obs.getvalue()
    buffer_rewards = io.BytesIO()
    np.savetxt(buffer_rewards, rewards, delimiter=",")
    assert env_results_snapshot(name="reward") == buffer_rewards.getvalue()
