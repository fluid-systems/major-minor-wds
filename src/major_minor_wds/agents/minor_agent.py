import dataclasses
from typing import Self, TypeAlias

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Discrete, Tuple

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds import utils
from major_minor_wds.demand import DemandPattern
from major_minor_wds.environment.wn_env import WaterNetworkEnv

MinorStates: TypeAlias = tuple[npt.NDArray[np.float32 | np.int32], ...]
MinorObs: TypeAlias = tuple[npt.NDArray[np.float32], ...]
MinorDiscretizedStates: TypeAlias = tuple[npt.NDArray[np.int32], ...]
MinorActions: TypeAlias = npt.NDArray[np.float32]


@dataclasses.dataclass
class States:
    config: _config.MinorStateConfig
    num_agents: int
    space: Tuple
    single_agent_space: Tuple
    normal_usage: npt.NDArray[np.float32] | float | None = None
    location_mean_field: npt.NDArray[np.float32] | None = None
    location_states: npt.NDArray[np.int32] | None = None
    group_index_mapping: dict[str, npt.NDArray[np.int32]] | None = None
    normalize_observations: bool = False
    normalization_upper_bound: float = 1.0
    normalization_lower_bound: float = -1.0

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        single_agent_state_space = cls._get_single_minor_state_spaces(config)
        state_space = cls._get_aggregated_state_spaces(config)
        normal_usage = cls._get_normal_usage(config, wn_env)
        location_states = cls._get_location_states(config, wn_env.junction_names)
        location_mean_field = cls._get_location_mean_field(config, location_states)
        group_index_mapping = cls._get_group_index_mapping(config, wn_env)
        return cls(
            config=config.agents.minor_agent.states,
            num_agents=config.agents.minor_agent.num_agents,
            space=state_space,
            single_agent_space=single_agent_state_space,
            normal_usage=normal_usage,
            location_mean_field=location_mean_field,
            location_states=location_states,
            group_index_mapping=group_index_mapping,
            normalize_observations=config.agents.normalize_observations,
            normalization_upper_bound=config.agents.normalization_upper_bound,
            normalization_lower_bound=config.agents.normalization_lower_bound,
        )

    @classmethod
    def _get_group_index_mapping(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> dict[str, npt.NDArray[np.int32]] | None:
        groups = config.agents.minor_agent.states.groups
        if groups is None:
            return None
        index_mapping: dict[str, int] = {}
        for i, junction in enumerate(wn_env.junctions):
            index_mapping[junction.name] = i
        group_index_mapping: dict[str, npt.NDArray[np.int32]] = {}
        for group in groups:
            group_name = group.name
            group_index_mapping[group_name] = np.array(
                [index_mapping[junction_name] for junction_name in group.junctions],
                dtype=np.int32,
            )
        return group_index_mapping

    @classmethod
    def _get_single_minor_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        state_config = config.agents.minor_agent.states
        demand_state_space = cls._get_minor_state_space(config, state_config.demand)
        match state_config.water_usage is not None, state_config.location_state:
            case False, False:
                return Tuple([demand_state_space])
            case True, False:
                water_usage_state_space = cls._get_minor_state_space(
                    config, state_config.water_usage
                )
                return Tuple([demand_state_space, water_usage_state_space])
            case False, True:
                location_state_space = cls._get_minor_location_state_space(
                    state_config.n_groups
                )
                return Tuple([demand_state_space, location_state_space])
            case True, True:
                water_usage_state_space = cls._get_minor_state_space(
                    config, state_config.water_usage
                )
                location_state_space = cls._get_minor_location_state_space(
                    state_config.n_groups
                )
                return Tuple(
                    [demand_state_space, water_usage_state_space, location_state_space]
                )
            case _:
                raise ValueError("Invalid state configuration")

    @classmethod
    def _get_minor_state_space(
        cls, config: _config.EnvConfig, state_config: _config.MinorStateBaseConfig
    ) -> Box:
        if config.agents.normalize_observations:
            low, high = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
        else:
            low, high = state_config.min, state_config.max

        return Box(low=low, high=high, shape=(1,), dtype=np.float32)

    @classmethod
    def _get_minor_location_state_space(cls, n_locations: int) -> Discrete:
        return Discrete(n_locations)

    @classmethod
    def _get_aggregated_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        state_config = config.agents.minor_agent.states
        demand_state_space = cls._get_aggregated_state_space(
            config, state_config.demand
        )
        match state_config.water_usage is not None, state_config.location_state:
            case False, False:
                return Tuple([demand_state_space])
            case True, False:
                water_usage_state_space = cls._get_aggregated_state_space(
                    config, state_config.water_usage
                )
                return Tuple([demand_state_space, water_usage_state_space])
            case False, True:
                location_state_space = cls._get_aggregated_location_state_space(
                    config, config.agents.minor_agent.states.n_groups
                )
                return Tuple([demand_state_space, location_state_space])
            case True, True:
                water_usage_state_space = cls._get_aggregated_state_space(
                    config, state_config.water_usage
                )
                location_state_space = cls._get_aggregated_location_state_space(
                    config, config.agents.minor_agent.states.n_groups
                )
                return Tuple(
                    [demand_state_space, water_usage_state_space, location_state_space]
                )
            case _:
                raise ValueError("Invalid state configuration")

    @classmethod
    def _get_aggregated_state_space(
        cls, config: _config.EnvConfig, state_config: _config.MinorStateBaseConfig
    ) -> Box:
        groups = config.agents.minor_agent.states.groups
        n_agents = config.agents.minor_agent.num_agents
        # get_lower_bound and get_upper_bound must be called because they
        # get stored in the state_config object and are needed when normalizing
        low, high = (
            state_config.get_lower_bound(n_agents, groups),
            state_config.get_upper_bound(n_agents, groups),
        )
        if config.agents.normalize_observations:
            low, high = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
        number_groups = len(groups) if groups is not None else 1
        match state_config.aggregation_method:
            case _config.AggregationMethod.SUM:
                return Box(low=low, high=high, shape=(1,), dtype=np.float32)
            case _config.AggregationMethod.GROUP_SUM:
                return Box(
                    low=low,
                    high=high,
                    shape=(number_groups,),
                    dtype=np.float32,
                )
            case _config.AggregationMethod.MEAN_FIELD:
                return Box(
                    low=low,
                    high=high,
                    shape=(state_config.n_states,),
                    dtype=np.float32,
                )
            case _config.AggregationMethod.GROUP_MEAN_FIELD:
                number_states = (state_config.n_states) * number_groups
                return Box(low=low, high=high, shape=(number_states,), dtype=np.float32)
            case _:
                raise ValueError("Invalid aggregation method")

    @classmethod
    def _get_aggregated_location_state_space(
        cls, config: _config.EnvConfig, n_locations: int
    ) -> Box:
        low, high = 0, 1
        if config.agents.normalize_observations:
            low, high = (
                config.agents.normalization_lower_bound,
                config.agents.normalization_upper_bound,
            )
        return Box(low=low, high=high, shape=(n_locations,))

    @classmethod
    def _get_normal_usage(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> npt.NDArray[np.float32] | float | None:
        usage_config = config.agents.minor_agent.states.water_usage
        if usage_config is None:
            return None
        usage = usage_config.usage
        match usage:
            case float():
                return usage
            case dict():
                normal_usage = np.array(
                    [usage[name] for name in wn_env.junction_names], dtype=np.float32
                )
            case None:
                demand_pattern = _extract_demand_pattern_from_wntr(
                    config.agents.minor_agent, wn_env
                )
                normal_usage: list[float] = []
                for pattern in demand_pattern:
                    assert pattern.multiplier is not None
                    number_of_hours = len(pattern.multiplier)
                    total_usage = (
                        pattern.multiplier.mean()
                        * pattern.base
                        * 3600
                        * number_of_hours
                    )
                    match usage_config.time_period:
                        case co.TimePeriod.DAILY:
                            days = int(number_of_hours / 7)
                            normal_usage.append(total_usage / days)
                        case co.TimePeriod.WEEKLY:
                            normal_usage.append(total_usage)
                normal_usage = np.array(normal_usage, dtype=np.float32)
        assert not (normal_usage == 0).any()
        return normal_usage

    @classmethod
    def _get_location_states(
        cls, config: _config.EnvConfig, junctions: list[str]
    ) -> npt.NDArray[np.int32] | None:
        groups = config.agents.minor_agent.states.groups
        if groups is None or not config.agents.minor_agent.states.location_state:
            return None
        group_name_index_mapping = {group.name: i for i, group in enumerate(groups)}
        junction_location_mapping: dict[str, int] = {}
        for group in groups:
            junction_location_mapping.update(
                {
                    junction: group_name_index_mapping[group.name]
                    for junction in group.junctions
                }
            )

        return np.array(
            [junction_location_mapping[junction] for junction in junctions],
            dtype=np.int32,
        )

    @classmethod
    def _get_location_mean_field(
        cls, config: _config.EnvConfig, location_sates: npt.NDArray[np.int32] | None
    ) -> npt.NDArray[np.float32] | None:
        if location_sates is None:
            return None
        n_locations = config.agents.minor_agent.states.n_groups
        mean_field = np.zeros((n_locations,), dtype=np.float32)
        n_agents = len(location_sates)
        for i in range(n_locations):
            mean_field[i] = (location_sates == i).sum()
        mean_field /= n_agents
        if config.agents.normalize_observations:
            utils.normalize(
                mean_field,
                0,
                1,
                config.agents.normalization_upper_bound,
                config.agents.normalization_lower_bound,
            )
        return mean_field

    def get_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorStates:
        init = init or log_step == 0
        demand_state = self._get_demand_state(
            wn_env, self.config.demand, log_step, init
        )
        match self.config.water_usage is not None, self.config.location_state:
            case False, False:
                return (demand_state,)
            case True, False:
                water_usage_state = self._get_water_usage_state(
                    wn_env, self.config.water_usage, log_step, init
                )
                return (demand_state, water_usage_state)
            case False, True:
                return (demand_state, self.location_states)
            case True, True:
                water_usage_state = self._get_water_usage_state(
                    wn_env, self.config.water_usage, log_step, init
                )
                return (demand_state, water_usage_state, self.location_states)

    def _get_demand_state(
        self,
        wn_env: WaterNetworkEnv,
        state_config: _config.MinorStateBaseConfig,
        log_step: int | None = None,
        init: bool = False,
    ) -> npt.NDArray[np.float32]:
        if init:
            return state_config.get_initial_state(self.num_agents)
        state: npt.NDArray[np.float32] = wn_env.get_demand_of_agents(log_step)
        return np.clip(state, state_config.min, state_config.max)

    def _get_water_usage_state(
        self,
        wn_env: WaterNetworkEnv,
        state_config: _config.WaterUsageStateConfig,
        log_step: int | None = None,
        init: bool = False,
    ) -> npt.NDArray[np.float32]:
        assert self.normal_usage is not None
        if init:
            return state_config.get_initial_state(self.num_agents)
        state: npt.NDArray[np.float32] = wn_env.get_agents_water_consumption(
            log_step, self.config.water_usage.time_period
        )
        state /= self.normal_usage
        return state

    def get_aggregated_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorObs:
        states = self.get_states(wn_env, log_step, init)
        aggregated_demand_state = self._get_aggregated_state(
            states[0], self.config.demand
        )
        match self.config.water_usage is not None, self.config.location_state:
            case False, False:
                return (aggregated_demand_state,)
            case True, False:
                aggregated_water_usage_state = self._get_aggregated_state(
                    states[1], self.config.water_usage
                )
                return (aggregated_demand_state, aggregated_water_usage_state)
            case False, True:
                return (aggregated_demand_state, self.location_mean_field)
            case True, True:
                aggregated_water_usage_state = self._get_aggregated_state(
                    states[1], self.config.water_usage
                )
                return (
                    aggregated_demand_state,
                    aggregated_water_usage_state,
                    self.location_mean_field,
                )

    def _get_aggregated_state(
        self,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateBaseConfig,
    ) -> npt.NDArray[np.float32]:
        match state_config.aggregation_method:
            case _config.AggregationMethod.SUM:
                return self._get_aggregated_sum_state(
                    state, state_config, grouped=False
                )
            case _config.AggregationMethod.GROUP_SUM:
                return self._get_aggregated_sum_state(state, state_config, grouped=True)
            case _config.AggregationMethod.MEAN_FIELD:
                return self._get_aggregated_mean_field_state(
                    state, state_config, grouped=False
                )
            case _config.AggregationMethod.GROUP_MEAN_FIELD:
                return self._get_aggregated_mean_field_state(
                    state, state_config, grouped=True
                )
            case _:
                raise ValueError("Invalid aggregation method")

    def _get_aggregated_sum_state(
        self,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateBaseConfig,
        grouped: bool,
    ) -> npt.NDArray[np.float32]:
        groups = self.config.groups
        if not grouped:
            aggregated_state = np.array([state.sum()], dtype=np.float32)
            if not self.normalize_observations:
                return aggregated_state
            return utils.normalize(
                aggregated_state,
                state_config.lower_bound,
                state_config.upper_bound,
                self.normalization_upper_bound,
                self.normalization_lower_bound,
            )
        aggregated_state = []
        for group in groups:
            group_name = group.name
            group_states = state[self.group_index_mapping[group_name]]
            aggregated_state.append(group_states.sum())
        aggregated_state = np.array(aggregated_state, dtype=np.float32)
        if not self.normalize_observations:
            return aggregated_state
        return utils.normalize(
            aggregated_state,
            state_config.lower_bound,
            state_config.upper_bound,
            self.normalization_upper_bound,
            self.normalization_lower_bound,
        )

    def _get_aggregated_mean_field_state(
        self,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateBaseConfig,
        grouped: bool,
    ) -> npt.NDArray[np.float32]:
        groups = self.config.groups
        if not grouped:
            aggregated_state = self._get_mean_field(state, state_config)
            if not self.normalize_observations:
                return aggregated_state
            return utils.normalize(
                aggregated_state,
                state_config.lower_bound,
                state_config.upper_bound,
                self.normalization_upper_bound,
                self.normalization_lower_bound,
            )
        aggregated_state = []
        for group in groups:
            group_name = group.name
            group_states = state[self.group_index_mapping[group_name]]
            aggregated_state.append(self._get_mean_field(group_states, state_config))
        aggregated_state = np.concatenate(aggregated_state)
        if not self.normalize_observations:
            return aggregated_state
        return utils.normalize(
            aggregated_state,
            state_config.lower_bound,
            state_config.upper_bound,
            self.normalization_upper_bound,
            self.normalization_lower_bound,
        )

    def _get_mean_field(
        self, state: npt.NDArray[np.float32], state_config: _config.MinorStateBaseConfig
    ) -> npt.NDArray[np.float32]:
        discretized_states = self._discretize_states(
            state, state_config.bins, overflow_bin=state_config.overflow_bin
        )
        mean_field = np.zeros(state_config.n_states, dtype=np.float32)
        for discretized_state in discretized_states:
            mean_field[discretized_state] += 1
        mean_field /= len(state)
        return mean_field

    def _discretize_states(
        self,
        states: npt.NDArray[np.float32],
        bins: npt.NDArray[np.float32],
        overflow_bin: bool = False,
    ) -> npt.NDArray[np.int32]:
        if overflow_bin:
            return np.digitize(states, bins, right=True)
        bin_min = min(bins)
        bin_max = max(bins)
        return np.digitize(np.clip(states, bin_min, bin_max), bins, right=True)

    def get_discretized_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorDiscretizedStates:
        states = self.get_states(wn_env, log_step, init)
        discretized_demand_state = self._discretize_states(
            states[0],
            self.config.demand.bins,
            overflow_bin=self.config.demand.overflow_bin,
        )
        match self.config.water_usage is not None, self.config.location_state:
            case False, False:
                return (discretized_demand_state,)
            case True, False:
                discretized_water_usage_state = self._discretize_states(
                    states[1],
                    self.config.water_usage.bins,
                    overflow_bin=self.config.water_usage.overflow_bin,
                )
                return (discretized_demand_state, discretized_water_usage_state)
            case False, True:
                return (discretized_demand_state, self.location_states)
            case True, True:
                discretized_water_usage_state = self._discretize_states(
                    states[1],
                    self.config.water_usage.bins,
                    overflow_bin=self.config.water_usage.overflow_bin,
                )
                return (
                    discretized_demand_state,
                    discretized_water_usage_state,
                    self.location_states,
                )
            case _:
                raise ValueError("Invalid state configuration")


@dataclasses.dataclass
class ActionsBaseScenario:
    config: _config.MinorActionBaseScenarioConfig
    num_agents: int
    demand_pattern: list[DemandPattern] | DemandPattern

    @classmethod
    def from_config(
        cls, config: _config.MinorAgentConfig, wn_env: WaterNetworkEnv
    ) -> Self:
        assert isinstance(config.actions, _config.MinorActionBaseScenarioConfig)
        demand_pattern = cls._get_demand_pattern(config, wn_env)
        return cls(
            config=config.actions,
            demand_pattern=demand_pattern,
            num_agents=config.num_agents,
        )

    @classmethod
    def _get_demand_pattern(
        cls, config: _config.MinorAgentConfig, wn_env: WaterNetworkEnv
    ) -> list[DemandPattern] | DemandPattern:
        assert isinstance(config.actions, _config.MinorActionBaseScenarioConfig)
        match config.actions.demand_source:
            case _config.DemandSource.WNTR:
                return cls._extract_demand_pattern_from_wntr(config, wn_env)
            case _config.DemandSource.DEFAULT:
                return cls._get_default_demand_pattern(config)
            case _config.DemandSource.CUSTOM:
                return cls._extract_custom_demand_pattern(config, wn_env)
            case _:
                raise ValueError("Invalid demand pattern source")

    @classmethod
    def _extract_demand_pattern_from_wntr(
        cls, config: _config.MinorAgentConfig, wn_env: WaterNetworkEnv
    ) -> list[DemandPattern]:
        return _extract_demand_pattern_from_wntr(config, wn_env)

    @classmethod
    def _get_default_demand_pattern(
        cls, config: _config.MinorAgentConfig
    ) -> DemandPattern:
        assert isinstance(config.actions, _config.MinorActionBaseScenarioConfig)
        time = np.arange(0, config.actions.demand_pattern_length, dtype=np.float32)
        multiplier = np.abs(np.sin(np.pi / 24 * time))
        max_demand = config.actions.max_demand
        return DemandPattern(
            base=max_demand,
            multiplier=multiplier,
            max_demand=max_demand,
        )

    @classmethod
    def _extract_custom_demand_pattern(
        cls, config: _config.MinorAgentConfig, wn_env: WaterNetworkEnv
    ) -> list[DemandPattern] | DemandPattern:
        assert isinstance(config.actions, _config.MinorActionBaseScenarioConfig)
        match config.actions.demand_pattern:
            case float():
                return DemandPattern(
                    base=config.actions.demand_pattern,
                    max_demand=config.actions.max_demand,
                )
            case list():
                return DemandPattern(
                    base=1,
                    max_demand=config.actions.max_demand,
                    multiplier=np.array(
                        config.actions.demand_pattern, dtype=np.float32
                    ),
                )
            case dict():
                return [
                    DemandPattern(
                        base=1,
                        max_demand=config.actions.max_demand,
                        multiplier=np.array(
                            config.actions.demand_pattern[junction_name],
                            dtype=np.float32,
                        ),
                    )
                    for junction_name in wn_env.junction_names
                ]
            case _:
                raise ValueError("Invalid demand pattern")

    def sample_from_demand_pattern(
        self, hour: int, seed: int | None = None, std: float | None = None
    ) -> npt.NDArray[np.float32]:
        deterministic = self.config.deterministic
        demand = np.zeros((self.num_agents,), dtype=np.float32)
        if isinstance(self.demand_pattern, DemandPattern):
            demand += self.demand_pattern.get_demand(hour)
            if deterministic:
                return demand
            if std is None:
                std = self.demand_pattern.get_demand(hour) * 0.1
            demand += np.random.normal(0, std, size=self.num_agents)
            demand = demand.clip(0, self.demand_pattern.max_demand)
            return demand
        for i, demand_pattern in enumerate(self.demand_pattern):
            demand[i] = (
                demand_pattern.get_demand(hour)
                if deterministic
                else demand_pattern.sample(hour, std=std, seed=seed)
            )
        return demand

    def compute_junction_demand(
        self, minor_agent_demand: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        junction_demand: npt.NDArray[np.float32] = np.zeros((self.num_junctions,))
        for i, index in enumerate(self.junction_index_mapping.values()):
            junction_demand[i] = minor_agent_demand[index].sum()

        return junction_demand


@dataclasses.dataclass
class ActionsCoopScenario:
    config: _config.MinorActionCooperativeScenarioConfig
    num_agents: int
    policy_space: Box
    policy_shape: tuple[int, ...]
    discretized_actions: npt.NDArray[np.float32]

    @property
    def n_actions(self) -> int:
        return self.config.n_desired_demand_bins

    @classmethod
    def from_config(cls, config: _config.MinorAgentConfig) -> Self:
        assert isinstance(config.actions, _config.MinorActionCooperativeScenarioConfig)
        policy_shape = cls._get_policy_shape(config)
        policy_space = cls._get_policy_space(policy_shape)
        discretized_actions = cls._get_discretized_actions(config.actions)
        return cls(
            config=config.actions,
            policy_space=policy_space,
            policy_shape=policy_shape,
            discretized_actions=discretized_actions,
            num_agents=config.num_agents,
        )

    @classmethod
    def _get_policy_space(cls, policy_shape: tuple[int, ...]) -> Box:
        return Box(
            low=-1,
            high=1,
            shape=(np.prod(policy_shape).item(),),
            dtype=np.float32,
        )

    @classmethod
    def _get_policy_shape(
        cls,
        config: _config.MinorAgentConfig,
    ) -> tuple[int, ...]:
        assert isinstance(config.actions, _config.MinorActionCooperativeScenarioConfig)
        return (*config.states.shape, config.actions.n_desired_demand_bins)

    @classmethod
    def _get_discretized_actions(
        cls,
        config: _config.MinorActionCooperativeScenarioConfig,
    ) -> npt.NDArray[np.float32]:
        return config.actions

    def sample_from_policy(
        self,
        minor_policy: npt.NDArray[np.float32],
        discretized_states: MinorDiscretizedStates,
    ) -> MinorActions:
        minor_policy = np.reshape(minor_policy, self.policy_shape) + 1 + 1e-10
        # normalize the policy to get a probability distribution
        h = minor_policy / np.sum(minor_policy, axis=-1, keepdims=True)

        """ Compute MFC action probs """
        # divide range [0, 1] into bins -> from 0 to e.g 0.1 bin 1, from 0.1 to 0.4 bin 2, etc.
        cum_h = np.cumsum(h, axis=-1)
        # add zeros to get the bins correct
        # get the intervals for each agent depending on its discretized state
        cum_ps = np.concatenate(
            [
                np.zeros((self.num_agents, 1)),
                cum_h[discretized_states],
            ],
            axis=-1,
        )

        """ Compute actions based on MFC """
        idxs = np.tile(
            np.array(list(range(self.n_actions)), dtype=int),
            (self.num_agents, 1),
        )
        uniform_samples = np.random.uniform(0, 1, size=self.num_agents)
        actions_one_hot = np.zeros((self.num_agents, self.n_actions), dtype=int)
        for idx in range(self.n_actions):
            actions_one_hot[:, idx] = np.logical_and(
                uniform_samples >= cum_ps[:, idx], uniform_samples < cum_ps[:, idx + 1]
            )
        actions_idxs = np.sum(actions_one_hot * idxs, axis=1)
        actions_minor = self.discretized_actions[actions_idxs]
        return actions_minor


@dataclasses.dataclass
class MinorAgents:
    config: _config.MinorAgentConfig
    states: States
    actions: ActionsBaseScenario | ActionsCoopScenario

    @property
    def state_space(self) -> Tuple:
        return self.states.space

    @property
    def action_space(self) -> Box:
        assert isinstance(self.actions, ActionsCoopScenario)
        return self.actions.policy_space

    @property
    def step_size(self) -> int:
        return self.config.time_step

    @property
    def max_demand(self) -> float:
        return self.config.actions.max_demand

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        minor_agent_config = config.agents.minor_agent
        minor_policy = config.scenario.minor_policy
        actions = (
            ActionsCoopScenario.from_config(minor_agent_config)
            if minor_policy == _config.MinorPolicy.COOPERATIVE
            else ActionsBaseScenario.from_config(minor_agent_config, wn_env)
        )
        states = States.from_config(config, wn_env)
        return cls(
            config=minor_agent_config,
            states=states,
            actions=actions,
        )

    def get_observations(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorObs:
        return self.states.get_aggregated_states(wn_env, log_step, init)

    def get_states(
        self,
        wn_env: WaterNetworkEnv,
        log_step: int | None = None,
        init: bool = False,
    ) -> MinorStates:
        return self.states.get_states(wn_env, log_step, init)

    def get_discretized_states(
        self,
        wn_env: WaterNetworkEnv,
        log_step: int | None = None,
        init: bool = False,
    ) -> MinorDiscretizedStates:
        return self.states.get_discretized_states(wn_env, log_step, init)

    def sample_from_policy(
        self,
        minor_policy: npt.NDArray[np.float32],
        discretized_states: MinorDiscretizedStates,
    ) -> MinorActions:
        assert isinstance(self.actions, ActionsCoopScenario)
        return self.actions.sample_from_policy(minor_policy, discretized_states)

    def sample_from_demand_pattern(
        self, hour: int, seed: int | None = None, std: float | None = None
    ) -> npt.NDArray[np.float32]:
        assert isinstance(self.actions, ActionsBaseScenario)
        return self.actions.sample_from_demand_pattern(hour, seed, std)


def _extract_demand_pattern_from_wntr(
    config: _config.MinorAgentConfig, wn_env: WaterNetworkEnv
) -> list[DemandPattern]:
    patterns: dict[str, npt.NDArray[np.float32]] = {}
    for pattern_name, pattern in wn_env.wn.patterns():
        patterns[pattern_name] = pattern.multipliers.astype(np.float32)

    demands: list[DemandPattern] = []
    for junction in wn_env.junctions:
        base_value = junction.demand_timeseries_list[0].base_value
        pattern_name = junction.demand_timeseries_list[0].pattern_name
        pattern = patterns[pattern_name] if pattern_name else None
        demands.append(
            DemandPattern(
                base=base_value,
                multiplier=pattern,
                max_demand=config.states.demand.max,
            )
        )
    return demands
