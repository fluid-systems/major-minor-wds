import dataclasses
from typing import Any, Self, TypeAlias

import numpy as np
import numpy.typing as npt
import wntr
from gymnasium.spaces import Box, Discrete, Tuple

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds import utils
from major_minor_wds.environment.wn_env_v2 import Pump, WaterNetworkEnv
from major_minor_wds.reward import Reward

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
        action_space = cls._get_action_space(config.agents.major_agent)
        pump_state_bounds = cls._get_pump_state_bounds(config, wn_env)
        state_space = cls._get_state_space(config, pump_state_bounds)
        return cls(config.agents, action_space, state_space, pump_state_bounds)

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
        pump: Pump,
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


@dataclasses.dataclass
class MinorAgents:
    config: _config.AgentConfig
    action_space: Discrete
    single_agent_state_space: Tuple
    state_space: Tuple
    aggregation_method: _config.AggregationMethod
    minor_policy: _config.MinorPolicy

    @property
    def num_agents(self) -> int:
        return self.config.minor_agent.num_agents

    @property
    def max_demand(self) -> float:
        return self.config.minor_agent.demand_state.max

    @classmethod
    def from_config(cls, config: _config.EnvConfig) -> Self:
        actions_space = cls._get_minor_action_space(config)
        single_agent_state_space = cls._get_minor_state_spaces(config)
        state_space = cls._get_mean_field_state_spaces(config)
        return cls(
            config.agents,
            actions_space,
            single_agent_state_space,
            state_space,
            config.scenario.aggregation_method,
            config.scenario.minor_policy,
        )

    @classmethod
    def _get_minor_action_space(cls, config: _config.EnvConfig) -> Discrete:
        return Discrete(config.agents.minor_agent.n_desired_demand_bins)

    @classmethod
    def _get_minor_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        return Tuple(
            [
                cls._get_minor_state_space(config, state_config)
                for state_config in config.agents.minor_agent.states.values()
            ]
        )

    @classmethod
    def _get_minor_state_space(
        cls, config: _config.EnvConfig, state_config: _config.MinorStateConfig
    ) -> Box:
        if config.agents.normalize_observations:
            low, high = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
        else:
            low, high = state_config.min, state_config.max

        return Box(low=low, high=high, shape=(1,))

    @classmethod
    def _get_mean_field_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        return Tuple(
            [
                cls._get_mean_field_state_space(config, state_config)
                for state_config in config.agents.minor_agent.states.values()
            ]
        )

    @classmethod
    def _get_mean_field_state_space(
        cls, config: _config.EnvConfig, state_config: _config.MinorStateConfig
    ) -> Box:
        low, high = (
            config.agents.normalization_lower_bound,
            config.agents.normalization_upper_bound,
        )
        match config.scenario.aggregation_method:
            case _config.AggregationMethod.SUM:
                if not config.agents.normalize_observations:
                    low, high = (
                        state_config.min,
                        state_config.max * config.agents.minor_agent.num_agents,
                    )
                return Box(low=low, high=high, shape=(1,))
            case _config.AggregationMethod.MEAN_FIELD:
                if not config.agents.normalize_observations:
                    low, high = 0, 1
                return Box(low=low, high=high, shape=(state_config.n_bins + 1,))
            case _config.AggregationMethod.LOCAL_MEAN_FIELD:
                raise NotImplementedError
            case _:
                raise ValueError("Invalid aggregation method")

    def get_aggregated_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> tuple[npt.NDArray[np.float32], ...]:
        states = self.get_states(wn_env, log_step, init)
        return tuple(
            self._get_aggregated_state(state, state_config)
            for state, state_config in zip(
                states, self.config.minor_agent.states.values(), strict=True
            )
        )

    def _get_aggregated_state(
        self, state: npt.NDArray[np.float32], state_config: _config.MinorStateConfig
    ) -> npt.NDArray[np.float32]:
        match self.aggregation_method:
            case _config.AggregationMethod.SUM:
                return np.array([state.sum()])
            case _config.AggregationMethod.MEAN_FIELD:
                return self._get_mean_field(state, state_config)
            case _config.AggregationMethod.LOCAL_MEAN_FIELD:
                raise NotImplementedError
            case _:
                raise ValueError("Invalid aggregation method")

    def get_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> tuple[npt.NDArray[np.float32], ...]:
        return tuple(
            self._get_state(wn_env, state_config, log_step, init)
            for state_config in self.config.minor_agent.states.values()
        )

    def _get_state(
        self,
        wn_env: WaterNetworkEnv,
        state_config: _config.MinorStateConfig,
        log_step: int | None = None,
        init: bool = False,
    ) -> npt.NDArray[np.float32]:
        if init:
            return state_config.get_initial_state(self.num_agents)
        state: npt.NDArray[np.float32] = getattr(wn_env, state_config.method_to_call)(
            log_step
        )
        assert isinstance(state, np.ndarray)
        return state

    def get_states_of_agent(
        self, agent_id: int, states: tuple[npt.NDArray[np.float32], ...]
    ) -> tuple[npt.NDArray[np.float32], ...]:
        return tuple(
            self._get_state_of_agent(agent_id, state, state_config)
            for state, state_config in zip(
                states, self.config.minor_agent.states.values(), strict=True
            )
        )

    def _get_state_of_agent(
        self,
        agent_id: int,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateConfig,
    ) -> npt.NDArray[np.float32]:
        state = np.array([state[agent_id]], dtype=np.float32)
        if self.config.normalize_observations:
            state = utils.normalize(
                state,
                state_config.min,
                state_config.max,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        return state

    def get_mean_fields(
        self, wn_env: WaterNetworkEnv, init: bool = False
    ) -> tuple[npt.NDArray[np.float32], ...]:
        states = self.get_states(wn_env, init=init)
        return tuple(
            self._get_mean_field(state, state_config)
            for state, state_config in zip(
                states, self.config.minor_agent.states.values(), strict=True
            )
        )

    def _get_mean_field(
        self, state: npt.NDArray[np.float32], state_config: _config.MinorStateConfig
    ) -> npt.NDArray[np.float32]:
        discretized_state = self._discretize_states(state, state_config.bins)
        mean_field = np.zeros(state_config.n_bins + 1, dtype=np.float32)
        for i in range(self.num_agents):
            mean_field[discretized_state[i]] += 1
        mean_field /= self.num_agents
        return mean_field

    def _discretize_states(
        self, states: npt.NDArray[np.float32], bins: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.int32]:
        return np.digitize(states, bins, right=True)


class BaseEnv:
    def __init__(self, env_config: dict[str, Any]) -> None:
        self.config = _config.EnvConfig(**env_config)
        self.wn_env: WaterNetworkEnv = WaterNetworkEnv.from_env_config(
            self.config.wn_env
        )
        self.major_agent = MajorAgent.from_config(self.config, self.wn_env)
        self.minor_agents = MinorAgents.from_config(self.config)
        self.reward = Reward(self.config.reward)

    def _update_init_tank_levels(
        self, init_tank_levels: npt.NDArray[np.float32] | None
    ) -> None:
        if init_tank_levels is None:
            init_tank_levels = np.random.uniform(0.2, 1.0, len(self.wn_env.tanks))
        self.wn_env.set_init_level_ratio_for_tanks(init_tank_levels)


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

    env = BaseEnv(env_config)
    env.minor_agents.get_mean_fields(env.wn_env, init=True)
