import dataclasses
from typing import Self, TypeAlias

import numpy as np
import numpy.typing as npt
import wntr
from gymnasium.spaces import Box, Discrete, Tuple

import major_minor_wds.config as _config
import major_minor_wds.pump as _pump
from major_minor_wds import utils
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv

PumpState: TypeAlias = tuple[npt.NDArray[np.float32], int]
TankState: TypeAlias = tuple[npt.NDArray[np.float32], int]
MajorStates: TypeAlias = tuple[list[PumpState], list[TankState]]
MinorStates: TypeAlias = tuple[npt.NDArray[np.float32], ...]
MajorActions: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]
MinorActions: TypeAlias = npt.NDArray[np.int32]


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
    config: _config.AgentConfig
    action_space: Tuple
    state_space: Tuple
    pump_state_bounds: dict[str, PumpStateBounds]

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        action_space = cls._get_action_space(config)
        pump_state_bounds = cls._get_pump_state_bounds(config, wn_env)
        state_space = cls._get_state_space(config, pump_state_bounds)
        return cls(config.agents, action_space, state_space, pump_state_bounds)

    @classmethod
    def _get_action_space(cls, config: _config.EnvConfig) -> Tuple:
        pump_action_space = cls._get_pumps_action_space(config)
        tank_action_space = cls._get_tanks_action_space(config)
        return Tuple([pump_action_space, tank_action_space])

    @classmethod
    def _get_pumps_action_space(cls, config: _config.EnvConfig) -> Tuple:
        wn_env_config = config.wn_env
        return Tuple(
            [
                Discrete(wn_env_config.pump_configs[config_name].num_curves + 1)
                for config_name in wn_env_config.pump_config_mapping.values()
            ]
        )

    @classmethod
    def _get_tanks_action_space(cls, config: _config.EnvConfig) -> Tuple:
        return Tuple([Discrete(2) for _ in range(config.wn_env.n_tanks)])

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

        pump_config_name = config.wn_env.pump_config_mapping[pump_id]
        n_states = config.wn_env.pump_configs[pump_config_name].num_curves + 1
        return Tuple(
            [
                Box(low=low, high=high, shape=(3,)),
                Discrete(n_states),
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
                config.agents.minor_agent.demand_state.max,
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
            [cls._get_tank_state_space(config) for _ in range(config.wn_env.n_tanks)]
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

    def get_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MajorStates:
        pump_states = tuple(
            self.get_pump_state(wn_env, pump, init, log_step)
            for pump in wn_env.pumps.values()
        )
        tank_states = tuple(
            self.get_tank_state(wn_env, tank, log_step) for tank in wn_env.tanks
        )
        return pump_states, tank_states

    def get_pump_state(
        self,
        wn_env: WaterNetworkEnv,
        pump: _pump.Pump,
        init: bool = False,
        log_step: int | None = None,
    ) -> PumpState:
        if init:
            return np.array([0, 0, 1], dtype=np.float32), 0
        q, h = wn_env.get_pump_operating_point(pump, log_step)
        q = max(0, q)
        h = max(0, h)
        n = wn_env.get_pump_efficiency(pump, log_step)
        pump_state = np.array([q, h, n], dtype=np.float32)
        if self.config.normalize_observations:
            pump_state = utils.normalize(
                pump_state,
                self.pump_state_bounds[pump.name].lower_bound,
                self.pump_state_bounds[pump.name].upper_bound,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        pump_curve = int(wn_env.get_pump_curve(pump, log_step))
        return np.array([q, h, n], dtype=np.float32), pump_curve

    def get_tank_state(
        self,
        wn_env: WaterNetworkEnv,
        tank: list[wntr.network.elements.Tank],
        log_step: int | None = None,
    ) -> TankState:
        tank_filled_ratio = wn_env.get_tank_filled_ratio(tank, log_step)
        if self.config.normalize_observations:
            tank_filled_ratio = utils.normalize(
                tank_filled_ratio,
                0,
                1,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        tank_status = wn_env.get_tank_status(tank, log_step)
        return np.array([tank_filled_ratio], dtype=np.float32), tank_status
