import dataclasses
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Dict, Discrete, Tuple

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv


@dataclasses.dataclass
class PumpStateBounds:
    q_min: float
    q_max: float
    h_min: float
    h_max: float
    n_min: float
    n_max: float

    @property
    def lower_bound(self) -> npt.NDArray[np.float32]:
        return np.array([self.q_min, self.h_min, self.n_min], dtype=np.float32)

    @property
    def upper_bound(self) -> npt.NDArray[np.float32]:
        return np.array([self.q_max, self.h_max, self.n_max], dtype=np.float32)


@dataclasses.dataclass
class MajorAgent:
    config: _config.MajorAgentConfig
    action_space: Tuple
    state_space: Tuple
    pump_state_bounds: dict[str, PumpStateBounds]

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        action_space = cls._get_action_space(config.agents.major_agent)
        pump_state_bounds = cls._get_pump_state_bounds(config, wn_env)
        state_space = cls._get_state_space(config, pump_state_bounds)
        return cls(
            config.agents.major_agent, action_space, state_space, pump_state_bounds
        )

    @classmethod
    def _get_action_space(cls, config: _config.MajorAgentConfig) -> Tuple:
        pump_action_space = cls._get_pumps_action_space(config)
        tank_action_space = cls._get_tanks_action_space(config)
        return Tuple([pump_action_space, tank_action_space])

    @classmethod
    def _get_pumps_action_space(cls, config: _config.MajorAgentConfig) -> Tuple:
        return Tuple(
            [Discrete(config.n_pump_curves + 1) for _ in range(config.n_pumps)]
        )

    @classmethod
    def _get_tanks_action_space(cls, config: _config.MajorAgentConfig) -> Tuple:
        return Tuple([Discrete(2) for _ in range(config.n_tanks)])

    @classmethod
    def _get_state_space(
        cls, config: _config.EnvConfig, pump_state_bounds: dict[str, PumpStateBounds]
    ) -> Tuple:
        pump_state_spaces = cls._get_pump_state_spaces(config, pump_state_bounds)
        tank_state_spaces = cls._get_tank_state_spaces(config)
        return Tuple([pump_state_spaces, tank_state_spaces])

    @classmethod
    def _get_pump_state_spaces(
        cls, config: _config.EnvConfig, pump_state_bounds: dict[str, PumpStateBounds]
    ) -> Tuple:
        return Tuple(
            [
                cls._get_pump_state_space(pump_id, config, pump_state_bounds)
                for pump_id in config.wn_env.pump_names
            ]
        )

    @classmethod
    def _get_pump_state_space(
        cls,
        pump_id: str,
        config: _config.EnvConfig,
        pump_state_bounds: dict[str, PumpStateBounds],
    ) -> Tuple:
        if config.agents.normalize_observations:
            low = np.full((3,), config.agents.normalization_lower_bound)
            high = np.full((3,), config.agents.normalization_upper_bound)
        else:
            low = pump_state_bounds[pump_id].lower_bound
            high = pump_state_bounds[pump_id].upper_bound
        return Tuple(
            [
                Box(low=low, high=high, shape=(3,)),
                Discrete(config.agents.major_agent.n_pump_curves + 1),
            ],
        )

    @classmethod
    def _get_pump_state_bounds(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> dict[str, PumpStateBounds]:
        return {
            pump_id: cls._get_pump_state_bound(
                wn_env,
                pump_id,
                config.agents.minor_agent.max_demand,
            )
            for pump_id in config.wn_env.pump_names
        }

    @classmethod
    def _get_pump_state_bound(
        cls,
        wn_env: WaterNetworkEnv,
        pump_id: str,
        max_demand_per_junction: float,
    ) -> PumpStateBounds:
        q_max = wn_env.get_max_pump_flow_rate(pump_id, max_demand_per_junction)
        q_min = wn_env.get_min_pump_flow_rate(pump_id)
        h_max = wn_env.get_max_pump_head(pump_id)
        h_min = wn_env.get_min_pump_head(pump_id)
        n_max = 1
        n_min = 0
        return PumpStateBounds(q_min, q_max, h_min, h_max, n_min, n_max)

    @classmethod
    def _get_tank_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        return Tuple(
            [
                cls._get_tank_state_space(config)
                for _ in range(config.agents.major_agent.n_tanks)
            ]
        )

    @classmethod
    def _get_tank_state_space(cls, config: _config.EnvConfig) -> Tuple:
        if config.agents.normalize_observations:
            low = np.full((1,), config.agents.normalization_lower_bound)
            high = np.full((1,), config.agents.normalization_upper_bound)
        else:
            low = np.array([0])
            high = np.array([1])
        return Tuple([Box(low=low, high=high, shape=(1,)), Discrete(2)])


@dataclasses.dataclass
class MinorAgents:
    config: _config.MinorAgentConfig
    action_space: Discrete
    minor_state_space: Tuple
    mean_field_state_space: Tuple

    @classmethod
    def from_config(cls, config: _config.EnvConfig) -> Self:
        actions_space = cls._get_minor_action_space(config)
        minor_state_space = cls._get_minor_state_space(config)
        mean_field_state_space = cls._get_mean_field_state_space(config)
        return cls(
            config.agents.minor_agent,
            actions_space,
            minor_state_space,
            mean_field_state_space,
        )

    @classmethod
    def _get_minor_action_space(cls, config: _config.EnvConfig) -> Discrete:
        return Discrete(config.agents.minor_agent.n_desired_demand_bins)

    @classmethod
    def _get_minor_state_space(cls, config: _config.EnvConfig) -> Tuple:
        minor_config = config.agents.minor_agent
        if config.agents.normalize_observations:
            low_demand, high_demand = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
            low_usage, high_usage = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
        else:
            low_demand, high_demand = 0, minor_config.max_demand + 1e-6
            low_usage, high_usage = 0, minor_config.max_daily_water_usage + 1e-6
        if minor_config.state_selection is _config.MinorStateSelection.ONLY_DEMAND:
            return Tuple(
                [
                    Box(low=low_demand, high=high_demand, shape=(1,)),
                ]
            )
        return Tuple(
            [
                Box(low=low_demand, high=high_demand, shape=(1,)),
                Box(low=low_usage, high=high_usage, shape=(1,)),
            ]
        )

    @classmethod
    def _get_mean_field_state_space(cls, config: _config.EnvConfig) -> Tuple:
        minor_config = config.agents.minor_agent
        state_selection = minor_config.state_selection
        low, high = (
            config.agents.normalization_lower_bound,
            config.agents.normalization_upper_bound,
        )
        low_demand = low_usage = low
        high_demand = high_usage = high
        match minor_config.aggregation_method:
            case _config.AggregationMethod.MEAN_FIELD:
                if not config.agents.normalize_observations:
                    low_demand = low_usage = 0
                    high_demand = high_usage = 1
                if state_selection is _config.MinorStateSelection.ONLY_DEMAND:
                    return Tuple(
                        [
                            Box(
                                low=low_demand,
                                high=high_demand,
                                shape=(minor_config.n_actual_demand_bins,),
                            ),
                        ]
                    )
                return Tuple(
                    [
                        Box(
                            low=low_demand,
                            high=high_demand,
                            shape=(minor_config.n_actual_demand_bins,),
                        ),
                        Box(
                            low=low_usage,
                            high=high_usage,
                            shape=(minor_config.n_water_usage_bins,),
                        ),
                    ]
                )
            case _config.AggregationMethod.SUM:
                if not config.agents.normalize_observations:
                    low_demand = 0
                    high_demand = (
                        minor_config.max_demand * minor_config.num_agents + 1e-2
                    )
                    low_usage = 0
                    high_usage = (
                        minor_config.max_daily_water_usage * minor_config.num_agents
                        + 1e-2
                    )
                if state_selection is _config.MinorStateSelection.ONLY_DEMAND:
                    return Tuple(
                        [
                            Box(low=low_demand, high=high_demand, shape=(1,)),
                        ]
                    )
                return Tuple(
                    [
                        Box(low=low_demand, high=high_demand, shape=(1,)),
                        Box(low=low_usage, high=high_usage, shape=(1,)),
                    ]
                )
            case _config.AggregationMethod.LOCAL_MEAN_FIELD:
                # TODO custom aggregation for location dependent mean field
                # TODO or location dependent aggregation
                raise NotImplementedError


class BaseEnv:
    def __init__(self, env_config: dict[str, Any]) -> None:
        self.config = _config.EnvConfig(**env_config)
        self.wn_env: WaterNetworkEnv = WaterNetworkEnv.from_env_config(
            self.config.wn_env
        )
        self.major_agent = MajorAgent.from_config(self.config, self.wn_env)
        self.minor_agents = MinorAgents.from_config(self.config)
