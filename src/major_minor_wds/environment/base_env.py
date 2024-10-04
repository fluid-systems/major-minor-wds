from typing import Any

import numpy as np
import numpy.typing as npt

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.agents.major_agent import MajorAgent, MajorStates
from major_minor_wds.agents.minor_agent import MinorActions, MinorAgents, MinorStates
from major_minor_wds.environment.wn_env import WaterNetworkEnv
from major_minor_wds.reward import Reward


class BaseEnv:
    name: str = "BaseEnv"

    def __init__(self, env_config: dict[str, Any]) -> None:
        self.config = _config.EnvConfig(**env_config)
        self.wn_env: WaterNetworkEnv = WaterNetworkEnv.from_config(self.config)
        self.major_agent = MajorAgent.from_config(self.config, self.wn_env)
        self.minor_agents = MinorAgents.from_config(self.config, self.wn_env)
        self.reward = Reward(self.config.reward)

    @property
    def num_agents(self) -> int:
        return self.config.agents.minor_agent.num_agents

    @property
    def step_size(self) -> int:
        return min(self.major_agent.step_size, self.minor_agents.step_size)

    @property
    def use_time_state(self) -> bool:
        return self.config.agents.time_state

    @property
    def time_period(self) -> co.TimePeriod | None:
        water_usage_sate = self.minor_agents.config.states.water_usage
        if water_usage_sate is None:
            return None
        return water_usage_sate.time_period

    def _get_time_state(self) -> npt.NDArray[np.float32] | None:
        if not self.use_time_state:
            return None
        percentage_passed = self.wn_env.percentage_passed(time_period=self.time_period)
        return np.array([percentage_passed], dtype=np.float32)

    def _update_init_tank_levels(
        self, init_tank_levels: npt.NDArray[np.float32] | None
    ) -> None:
        if init_tank_levels is None:
            init_tank_levels = np.random.uniform(0.2, 1.0, len(self.wn_env.tanks))
        self.wn_env.set_init_level_ratio_for_tanks(init_tank_levels)

    def _extract_flow_rate(self, major_states: MajorStates) -> npt.NDArray[np.float32]:
        pump_states = major_states[0]
        return np.array(
            [pump_state[0][0] for pump_state in pump_states], dtype=np.float32
        )

    def _extract_head(self, major_states: MajorStates) -> npt.NDArray[np.float32]:
        pump_states = major_states[0]
        return np.array(
            [pump_state[0][1] for pump_state in pump_states], dtype=np.float32
        )

    def _extract_efficiency(self, major_states: MajorStates) -> npt.NDArray[np.float32]:
        pump_states = major_states[0]
        return np.array(
            [pump_state[0][2] for pump_state in pump_states], dtype=np.float32
        )

    def _extract_pump_curve(self, major_states: MajorStates) -> npt.NDArray[np.int32]:
        pump_states = major_states[0]
        return np.array([pump_state[1] for pump_state in pump_states], dtype=np.int32)

    def _extract_actual_demand(
        self, minor_states: MinorStates
    ) -> npt.NDArray[np.float32]:
        return minor_states[0]

    def _extract_desired_demand(
        self, minor_actions: MinorActions
    ) -> npt.NDArray[np.float32]:
        return minor_actions

    def _extract_water_usage(
        self, minor_states: MinorStates
    ) -> npt.NDArray[np.float32] | None:
        if len(minor_states) == 1:
            return None
        return minor_states[1]

    def _extract_tank_levels(
        self, major_states: MajorStates
    ) -> npt.NDArray[np.float32]:
        tank_states = major_states[1]
        return np.array(
            [tank_state[0][0] for tank_state in tank_states], dtype=np.float32
        )

    def _extract_tank_status(self, major_states: MajorStates) -> npt.NDArray[np.int32]:
        tank_states = major_states[1]
        return np.array([tank_state[1] for tank_state in tank_states], dtype=np.int32)


if __name__ == "__main__":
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
                    "water_usage": {
                        "min": 0.0,
                        "max": 0.01,
                        "n_bins": 11,
                        "method_to_call": "get_water_consumption_of_junctions_during_period",
                        "initial_state": _config.InitialState.RANDOM,
                    },
                },
                "num_agents": 200,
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
        "reward": _config.RewardConfig(),
    }

    env_config = _config.EnvConfig.from_json_path(co.CONFIG_DIR / "base_scenario.json")
    env = BaseEnv(env_config)
    env.minor_agents.get_mean_fields(env.wn_env, init=True)
