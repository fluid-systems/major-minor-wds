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
MajorStates: TypeAlias = tuple[tuple[PumpState, ...], tuple[TankState, ...]]
MajorActions: TypeAlias = tuple[tuple[int, ...], tuple[int, ...]]


@dataclasses.dataclass
class MajorAgent:
    config: _config.AgentConfig
    action_space: Tuple
    state_space: Tuple
    pumps: list[_pump.Pump]  # TODO remove ?

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        action_space = cls._get_action_space(config)
        pumps = list(wn_env.pumps.values())
        state_space = cls._get_state_space(config, pumps)
        return cls(config.agents, action_space, state_space, pumps)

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
        cls, config: _config.EnvConfig, pumps: list[_pump.Pump]
    ) -> Tuple:
        pump_state_spaces = cls._get_pump_state_spaces(config, pumps)
        tank_state_spaces = cls._get_tank_state_spaces(config)
        return Tuple([pump_state_spaces, tank_state_spaces])

    @classmethod
    def _get_pump_state_spaces(
        cls, config: _config.EnvConfig, pumps: list[_pump.Pump]
    ) -> Tuple:
        return Tuple([cls._get_pump_state_space(config, pump) for pump in pumps])

    @classmethod
    def _get_pump_state_space(
        cls,
        config: _config.EnvConfig,
        pump: _pump.Pump,
    ) -> Tuple:
        if config.agents.normalize_observations:
            low = np.full((3,), config.agents.normalization_lower_bound)
            high = np.full((3,), config.agents.normalization_upper_bound)
        else:
            low = pump.lower_bound
            high = pump.upper_bound

        n_states = len(pump.pump_curves) + 1
        return Tuple(
            [
                Box(low=low, high=high, shape=(3,)),
                Discrete(n_states),
            ],
        )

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

    @property
    def step_size(self) -> int:
        return self.config.major_agent.time_step

    def get_observations(
        self,
        wn_env: WaterNetworkEnv,
        log_step: int | None = None,
        init: bool = False,
    ) -> MajorStates:
        return self.get_states(wn_env, log_step, init, as_obs=True)

    def get_states(
        self,
        wn_env: WaterNetworkEnv,
        log_step: int | None = None,
        init: bool = False,
        as_obs: bool = False,
    ) -> MajorStates:
        pump_states = tuple(
            self.get_pump_state(wn_env, pump, init, log_step, as_obs)
            for pump in wn_env.pumps.values()
        )
        tank_states = tuple(
            self.get_tank_state(wn_env, tank, log_step, as_obs) for tank in wn_env.tanks
        )
        return pump_states, tank_states

    def get_pump_state(
        self,
        wn_env: WaterNetworkEnv,
        pump: _pump.Pump,
        init: bool = False,
        log_step: int | None = None,
        as_obs: bool = False,
    ) -> PumpState:
        if init:
            return np.array([0, 0, 1], dtype=np.float32), 0
        q, h = wn_env.get_pump_operating_point(pump, log_step)
        q = min(max(pump.min_flow_rate, q), pump.max_flow_rate)
        h = min(max(pump.min_head, h), pump.max_head)
        n = wn_env.get_pump_efficiency(pump, log_step)
        n = min(max(pump.min_efficiency, n), pump.max_efficiency)
        pump_state = np.array([q, h, n], dtype=np.float32)
        if self.config.normalize_observations and as_obs:
            pump_state = utils.normalize(
                pump_state,
                pump.lower_bound,
                pump.upper_bound,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        pump_curve = int(wn_env.get_pump_curve(pump, log_step))
        return pump_state, pump_curve

    def get_tank_state(
        self,
        wn_env: WaterNetworkEnv,
        tank: list[wntr.network.elements.Tank],
        log_step: int | None = None,
        as_obs: bool = False,
    ) -> TankState:
        tank_filled_ratio = wn_env.get_tank_filled_ratio(tank, log_step)
        if self.config.normalize_observations and as_obs:
            tank_filled_ratio = utils.normalize(
                tank_filled_ratio,
                0,
                1,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        tank_status = wn_env.get_tank_status(tank, log_step)
        return np.array([tank_filled_ratio], dtype=np.float32), tank_status

    # TODO remove the following methods. flatten can be done with gymnasiums flatten
    def flatten_obs(self, obs: MajorStates) -> npt.NDArray[np.float32]:
        pump_states, tank_states = obs
        pump_state_space, tank_state_space = self.state_space
        pump_states_flattened = self._flatten_pump_states(pump_states, pump_state_space)
        tank_states_flattened = self._flatten_tank_states(tank_states, tank_state_space)
        return np.concatenate([pump_states_flattened, tank_states_flattened])

    def _flatten_pump_states(
        self, pump_states: tuple[PumpState, ...], pump_state_spaces: Tuple
    ) -> npt.NDArray[np.float32]:
        pump_states_flattened: list[npt.NDArray[np.float32]] = []
        for pump_state, pump_state_space in zip(
            pump_states, pump_state_spaces, strict=True
        ):
            pump_state = self._flatten_pump_state(pump_state, pump_state_space)
            pump_states_flattened.append(pump_state)
        return np.concatenate(pump_states_flattened)

    def _flatten_pump_state(
        self, pump_state: PumpState, pump_state_space: Tuple
    ) -> npt.NDArray[np.float32]:
        pump_state_values, pump_curve = pump_state
        _, pump_curve_space = pump_state_space
        pump_curve_one_hot = np.zeros((pump_curve_space.n,), dtype=np.float32)
        pump_curve_one_hot[pump_curve] = 1
        return np.concatenate([pump_state_values, pump_curve_one_hot])

    def _flatten_tank_states(
        self, tank_states: tuple[TankState, ...], tank_state_spaces: Tuple
    ) -> npt.NDArray[np.float32]:
        tank_states_flattened: list[npt.NDArray[np.float32]] = []
        for tank_state, tank_state_space in zip(
            tank_states, tank_state_spaces, strict=True
        ):
            tank_state = self._flatten_tank_state(tank_state, tank_state_space)
            tank_states_flattened.append(tank_state)
        return np.concatenate(tank_states_flattened)

    def _flatten_tank_state(
        self, tank_state: TankState, tank_state_space: Tuple
    ) -> npt.NDArray[np.float32]:
        tank_filled_ratio, tank_status = tank_state
        _, tank_status_space = tank_state_space
        tank_status_one_hot = np.zeros((tank_status_space.n,), dtype=np.float32)
        tank_status_one_hot[tank_status] = 1
        return np.concatenate(
            [tank_filled_ratio, tank_status_one_hot], dtype=np.float32
        )
