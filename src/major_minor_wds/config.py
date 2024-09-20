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
    """Base class for pump and pipe outages."""

    """Type of the outage. If daily the outage will happen every day at the start time."""
    event_type: OutageEventType

    """Time in seconds a outages should happen.
    If the event time is daily a time under 24*60*60 seconds must be specified."""
    start_time: int  # in seconds

    def is_active(self, daily_hours: int, total_hours: int) -> bool:
        start_time_in_hours = int(self.start_time / 3600)
        if self.event_type == OutageEventType.ONCE:
            return start_time_in_hours <= total_hours
        return start_time_in_hours <= daily_hours


class PumpOutageConfig(Outage):
    """Configuration for a pump outage. A pump outage is a limitation of the pump speed."""

    """Name of the pump that should be limited."""
    pump_name: str

    """Maximum curve that should be used during the outage. If zero the pump will be turned off."""
    max_curve: int

    @property
    def max_curve_name(self) -> str:
        return f"{self.pump_name}_{self.max_curve}"


class PipeOutageConfig(Outage):
    """Configuration for a pipe outage. A pipe outage is a closed pipe."""

    """Name of the pipe that should be closed."""
    pipe_name: str


class OutageConfig(BaseConfig):
    """Configuration for the outages in the water network."""

    """Whether outages are active. If false the outages will not be activated even if defined."""
    active: bool = False

    """List of pump outages and pipe outages. A outage can be a one time event or happen daily."""
    pump_outages: list[PumpOutageConfig] = []
    pipe_outages: list[PipeOutageConfig] = []


class Scenario(BaseConfig):
    """Configuration for the scenario to be simulated."""

    """minor_policy is fixed or cooperative. This will define which scenario wll be run."""
    minor_policy: MinorPolicy

    """outage configuration for the scenario."""
    outage: OutageConfig = OutageConfig()


class PumpConfig(BaseConfig):
    """Configuration for a pump in the water network.

    This will define the flow rate-head and efficiency curves of the pump."""

    """Name of the configuration. This will be used to map the config to a pump."""
    name: str

    """Flow rate-head curve points of the base pump curve. The other curves will
    deviate from this curve."""
    base_curve_points: list[tuple[float, float]]

    """The flow rate of the best efficiency point of the base pump curve."""
    q_bep: float

    """The efficiency of the best efficiency point of the base pump curve."""
    n_bep: float

    """The efficiency at almost zero flow rate of the base pump curve"""
    n_0: float

    """Defined how many curves should be generated below and above the base curve."""
    n_lower_curves: int
    n_higher_curves: int

    """The speed increment between the curves. A value of 0.1 means that the first higher
    curve is 10% faster than the base curve."""
    increment: float

    @property
    def num_curves(self) -> int:
        return self.n_lower_curves + self.n_higher_curves + 1


class WaterNetworkEnvConfig(BaseConfig):
    """Configuration for the water network environment."""

    """Path to the water network file."""
    network_file: pl.Path

    """Pump configurations where the key is the name of the configuration."""
    pump_configs: dict[str, PumpConfig]

    """Mapping of pump configurations to pumps in the water network.
    The key is the name of the pump in the wntr water network.
    The value is the name of the pump configuration."""
    pump_config_mapping: dict[str, str]

    """Number of tanks in the water network."""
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
    """Configuration for the reward function of the water network environment.

    Each reward is always clipped between -1 and 0. To weight the rewards the factors
    can be adjusted. The cum reward is calculated as the sum of the weighted rewards.
    """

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
    """Configuration for the water network environment and agents."""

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
    """Configuration for training a PPO agent.

    These parameters will be passed to the rllib PPO trainer and ray tuner. See the
    documentation ray for more information.
    """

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
