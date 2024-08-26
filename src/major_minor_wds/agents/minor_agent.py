import dataclasses
from typing import Self, TypeAlias

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.spaces.space_utils import flatten_to_single_ndarray

import major_minor_wds.config as _config
from major_minor_wds import utils
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv

MinorStates: TypeAlias = tuple[npt.NDArray[np.float32], ...]
MinorActions: TypeAlias = npt.NDArray[np.int32]


@dataclasses.dataclass
class MinorAgents:
    config: _config.AgentConfig
    action_space: Discrete
    single_agent_state_space: Tuple
    state_space: Tuple
    aggregation_method: _config.AggregationMethod
    minor_policy: _config.MinorPolicy
    demand_pattern: npt.NDArray[np.float32] | None = None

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
        demand_pattern = cls._get_demand_pattern(config)
        return cls(
            config.agents,
            actions_space,
            single_agent_state_space,
            state_space,
            config.scenario.aggregation_method,
            config.scenario.minor_policy,
            demand_pattern,
        )

    @classmethod
    def _get_demand_pattern(
        cls, config: _config.EnvConfig
    ) -> npt.NDArray[np.float32] | None:
        if config.scenario.minor_policy != _config.MinorPolicy.FIXED:
            return None
        if config.agents.minor_agent.demand_pattern is not None:
            return np.array(config.agents.minor_agent.demand_pattern, dtype=np.float32)
        total_hours = int(config.simulation.stop_time / 3600)
        time = np.arange(0, total_hours, dtype=np.float32)
        return np.abs(np.sin(np.pi / 24 * time))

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
            case _config.AggregationMethod.LOCAL_SUM:
                raise NotImplementedError
            case _:
                raise ValueError("Invalid aggregation method")

    def get_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorStates:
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

    def sample_from_demand_pattern(
        self, hour: int, seed: int | None = None, std: float | None = None
    ) -> npt.NDArray[np.float32]:
        base = self.demand_pattern[hour] * self.max_demand
        if std is None:
            std = base / 10
        demand = np.zeros((self.num_agents,), dtype=np.float32)
        generator = np.random.default_rng(seed)
        for i in range(self.num_agents):
            demand[i] = min(
                max(0, generator.normal(base, std)),
                self.max_demand,
            )
        return demand

    def flatten_obs(self, obs: MinorStates) -> npt.NDArray[np.float32]:
        return flatten_to_single_ndarray(obs)
