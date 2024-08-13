import enum
import pathlib as pl
from typing import Any

import pydantic


class Scenario(enum.Enum):
    FIXED = "fixed"
    COOPERATIVE = "cooperative"
    EGOISTIC = "egoistic"


class AggregationMethod(enum.Enum):
    MEAN_FIELD = "mean_field"
    SUM = "sum"
    LOCAL_MEAN_FIELD = "local_mean_field"
    LOCAL_SUM = "local_sum"


class MinorStateSelection(enum.Enum):
    ONLY_DEMAND = "only_demand"
    WITH_WATER_USAGE = "with_water_usage"


class WaterNetworkEnvConfig(pydantic.BaseModel):
    network_file: pl.Path
    pump_names: list[str]
    pump_base_curve_mapping: dict[str, list[tuple[float, float]]]
    n_max_global: float = 0.9

    @pydantic.field_validator("pump_base_curve_mapping")
    @classmethod
    def check_pump_name_in_mapping(
        cls, field_value: dict[str, list[tuple[float, float]]], values: dict[str, Any]
    ) -> dict[str, list[tuple[float, float]]]:
        pump_names = values["pump_names"]
        assert set(pump_names) == set(field_value)
        return field_value


class RewardConfig(pydantic.BaseModel):
    demand_cost_factor: float = 0.0
    unfeasible_simulation_cost_factor: float = 0.0
    efficiency_cost_factor: float = 0.0
    better_efficiency_available_cost_factor: float = 0.0
    tank_filled_ratio_too_low_cost_factor: float = 0.0
    power_consumption_cost_factor: float = 0.0
    pump_switching_speed_cost_factor: float = 0.0
    tank_switching_cost_factor: float = 0.0
    usage_cost_factor: float = 0.0


class MinorAgentConfig(pydantic.BaseModel):
    state_selection: MinorStateSelection
    aggregation_method: AggregationMethod
    n_actual_demand_bins: int
    n_water_usage_bins: int
    num_agents: int
    n_desired_demand_bins: int
    minor_time_step: int = 3600
    initial_max_demand: float = 0.01
    max_demand: float = 0.01
    max_daily_water_usage: float = 0.01


class MajorAgentConfig(pydantic.BaseModel):
    time_step: int = 360
    n_pumps: int
    n_pump_curves: int
    n_tanks: int


class AgentConfig(pydantic.BaseModel):
    minor_agent: MinorAgentConfig
    major_agent: MajorAgentConfig
    normalize_observations: bool = False
    normalization_lower_bound: float = -1.0
    normalization_upper_bound: float = 1.0


class SimulationConfig(pydantic.BaseModel):
    stop_time: int = 24 * 3600
    seed: int | None = None


class EnvConfig(pydantic.BaseModel):
    scenario: Scenario
    seed: int | None = None
    wn_env: WaterNetworkEnvConfig
    agents: AgentConfig
    reward: RewardConfig
