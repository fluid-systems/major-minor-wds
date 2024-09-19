import enum
import functools
import json
import pathlib as pl
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pydantic

import major_minor_wds.common as co


class MinorPolicy(enum.StrEnum):
    FIXED = "fixed"
    COOPERATIVE = "cooperative"


class AggregationMethod(enum.StrEnum):
    MEAN_FIELD = "mean_field"
    SUM = "sum"
    GROUP_MEAN_FIELD = "group_mean_field"
    GROUP_SUM = "group_sum"


class InitialState(enum.StrEnum):
    ZERO = "zero"
    RANDOM = "random"


class OutageEventType(enum.StrEnum):
    DAILY = "daily"
    ONCE = "once"


class BaseConfig(pydantic.BaseModel):
    class Config:
        extra = "forbid"

    @classmethod
    def from_json_path(cls, path: pl.Path) -> Self:
        with path.open() as f:
            return cls(**json.load(f))


class DemandSource(enum.StrEnum):
    CUSTOM = "custom"
    WNTR = "wntr"
    DEFAULT = "default"


class LogDirType(enum.StrEnum):
    LOCAL = "local"
    HPC = "hpc"


class Outage(BaseConfig):
    event_type: OutageEventType
    start_time: int  # in seconds

    def is_active(self, daily_hours: int, total_hours: int) -> bool:
        start_time_in_hours = int(self.start_time / 3600)
        if self.event_type == OutageEventType.ONCE:
            return start_time_in_hours <= total_hours
        return start_time_in_hours <= daily_hours


class PumpOutageConfig(Outage):
    pump_name: str
    max_curve: int

    @property
    def max_curve_name(self) -> str:
        return f"{self.pump_name}_{self.max_curve}"


class PipeOutageConfig(Outage):
    pipe_name: str


class OutageConfig(BaseConfig):
    active: bool = False
    pump_outages: list[PumpOutageConfig] = []
    pipe_outages: list[PipeOutageConfig] = []


class Scenario(BaseConfig):
    minor_policy: MinorPolicy
    outage: OutageConfig = OutageConfig()


class PumpConfig(BaseConfig):
    name: str
    base_curve_points: list[tuple[float, float]]
    q_bep: float
    n_bep: float
    n_0: float
    n_lower_curves: int
    n_higher_curves: int
    increment: float

    @property
    def num_curves(self) -> int:
        return self.n_lower_curves + self.n_higher_curves + 1


class WaterNetworkEnvConfig(BaseConfig):
    network_file: pl.Path
    pump_configs: dict[str, PumpConfig]
    pump_config_mapping: dict[str, str]
    n_tanks: int

    @pydantic.field_validator("network_file", mode="before")
    @classmethod
    def get_path(cls, file_name: Any) -> pl.Path:
        return co.NETWORK_DIR / file_name

    @pydantic.field_serializer("network_file")
    def serialize_path(self, path: pl.Path) -> str:
        return path.name

    @property
    def pump_names(self) -> list[str]:
        return list(self.pump_config_mapping)


class RewardConfig(BaseConfig):
    simulation_did_not_converge_cost_factor: float = 1_000.0
    demand_cost_factor: float = 0.0
    usage_cost_factor: float = 0.0
    unfair_usage_cost_factor: float = 0.0
    unfeasible_simulation_cost_factor: float = 0.0
    negative_pump_flow_rate_cost_factor: float = 0.0
    efficiency_cost_factor: float = 0.0
    better_efficiency_available_cost_factor: float = 0.0
    tank_filled_ratio_too_low_cost_factor: float = 0.0
    power_consumption_cost_factor: float = 0.0
    pump_switching_speed_cost_factor: float = 0.0
    tank_switching_cost_factor: float = 0.0
    print_reward: bool = True


class AgentGroupConfig(BaseConfig):
    name: str
    junctions: list[str]

    @property
    def size(self) -> int:
        return len(self.junctions)


class MinorStateBaseConfig(BaseConfig):
    min: float = 0.0
    max: float
    n_bins: int
    overflow_bin: bool = False
    aggregation_method: AggregationMethod = AggregationMethod.MEAN_FIELD
    initial_state: InitialState = InitialState.ZERO
    max_bin: float | None = None
    _lower_bound: npt.NDArray[np.float32] | None = None
    _upper_bound: npt.NDArray[np.float32] | None = None

    @functools.cached_property
    def bins(self) -> npt.NDArray[np.float32]:
        return np.linspace(self.min, self.get_max_bin(), self.n_bins, dtype=np.float32)

    @property
    def n_states(self) -> int:
        return self.n_bins + int(self.overflow_bin)

    @property
    def lower_bound(self) -> npt.NDArray[np.float32]:
        """Lower bound for aggregated states."""
        assert self._lower_bound is not None
        return self._lower_bound

    @property
    def upper_bound(self) -> npt.NDArray[np.float32]:
        """Upper bound for aggregated states."""
        assert self._upper_bound is not None
        return self._upper_bound

    def get_max_bin(self) -> float:
        return self.max_bin or self.max

    def get_initial_state(self, num_agents: int) -> npt.NDArray[np.float32]:
        match self.initial_state:
            case InitialState.ZERO:
                return self.get_initial_zero_state(num_agents)
            case InitialState.RANDOM:
                return self.get_initial_random_state(num_agents)

    def get_initial_zero_state(self, num_agents: int) -> npt.NDArray[np.float32]:
        return np.zeros((num_agents,), dtype=np.float32)

    def get_initial_random_state(self, num_agents: int) -> npt.NDArray[np.float32]:
        return np.random.choice(
            self.bins,
            size=num_agents,
            replace=True,
        ).astype(np.float32)

    def get_lower_bound(
        self, num_agents: int, groups: list[AgentGroupConfig] | None = None
    ) -> npt.NDArray[np.float32] | float:
        match self.aggregation_method:
            case AggregationMethod.SUM:
                self._lower_bound = self.min * num_agents
            case AggregationMethod.GROUP_SUM:
                assert groups is not None
                low = [self.min * group.size for group in groups]
                self._lower_bound = np.array(low, dtype=np.float32)
            case AggregationMethod.MEAN_FIELD:
                self._lower_bound = 0.0
            case AggregationMethod.GROUP_MEAN_FIELD:
                assert groups is not None
                self._lower_bound = 0.0
        return self._lower_bound

    def get_upper_bound(
        self, num_agents: int, groups: list[AgentGroupConfig] | None = None
    ) -> npt.NDArray[np.float32]:
        match self.aggregation_method:
            case AggregationMethod.SUM:
                self._upper_bound = self.max * num_agents
            case AggregationMethod.GROUP_SUM:
                assert groups is not None
                high = [self.max * group.size for group in groups]
                self._upper_bound = np.array(high, dtype=np.float32)
            case AggregationMethod.MEAN_FIELD:
                self._upper_bound = 1.0
            case AggregationMethod.GROUP_MEAN_FIELD:
                assert groups is not None
                self._upper_bound = 1.0
        return self._upper_bound


class WaterUsageStateConfig(MinorStateBaseConfig):
    usage: dict[str, float] | float | None = None
    time_period: co.TimePeriod = co.TimePeriod.DAILY


class MinorStateConfig(BaseConfig):
    demand: MinorStateBaseConfig
    water_usage: WaterUsageStateConfig | None = None
    location_state: bool = False
    groups: list[AgentGroupConfig] | None = None

    @property
    def n_groups(self) -> int:
        return len(self.groups) if self.groups else 1

    @property
    def shape(self) -> tuple[int, ...]:
        match (self.water_usage is not None, self.location_state):
            case False, False:
                return (self.demand.n_states,)
            case True, False:
                return (self.demand.n_states, self.water_usage.n_states)
            case False, True:
                return (self.demand.n_states, self.n_groups)
            case True, True:
                return (self.demand.n_states, self.water_usage.n_states, self.n_groups)


class MinorActionBaseScenarioConfig(BaseConfig):
    demand_source: DemandSource = DemandSource.WNTR
    max_demand: float
    demand_pattern: dict[str, list[float]] | list[float] | float | None = None
    demand_pattern_length: int | None = None
    deterministic: bool = True


class MinorActionCooperativeScenarioConfig(BaseConfig):
    n_desired_demand_bins: int
    max_demand: float


class MinorAgentConfig(BaseConfig):
    num_agents: int
    states: MinorStateConfig
    actions: MinorActionBaseScenarioConfig | MinorActionCooperativeScenarioConfig
    junctions_to_exclude: set[str] | None = None
    time_step: int = 3600


class MajorAgentConfig(BaseConfig):
    time_step: int = 360


class AgentConfig(BaseConfig):
    minor_agent: MinorAgentConfig
    major_agent: MajorAgentConfig
    multi_agent: bool
    normalize_observations: bool = False
    normalization_lower_bound: float = -1.0
    normalization_upper_bound: float = 1.0


class SimulationConfig(BaseConfig):
    stop_time: int = 24 * 3600
    seed: int | None = None


class EnvConfig(BaseConfig):
    scenario: Scenario
    simulation: SimulationConfig
    wn_env: WaterNetworkEnvConfig
    agents: AgentConfig
    reward: RewardConfig

    @property
    def step_size(self) -> int:
        return min(self.agents.minor_agent.time_step, self.agents.major_agent.time_step)

    @property
    def steps_per_episode(self) -> int:
        return int(self.simulation.stop_time / self.step_size)


class TrainConfig(BaseConfig):
    seed: int | None = None
    num_env_runners: int
    num_envs_per_env_runner: int
    num_gpus: int
    num_sgd_iter: int
    lr: float
    lr_schedule: list[tuple[int, float]]
    gamma: float
    clip_param: float
    grad_clip: float
    use_kl_loss: bool
    entropy_coeff: float
    entropy_coeff_schedule: list[tuple[int, float]]
    hiddens: list[int]
    activation: str
    checkpoint_frequency: int
    training_iterations: int
    log_dir_type: LogDirType = LogDirType.LOCAL

    @property
    def log_dir(self) -> pl.Path | None:
        match self.log_dir_type:
            case LogDirType.LOCAL:
                return None
            case LogDirType.HPC:
                return co.HPC_RAY_TEMP_DIR
