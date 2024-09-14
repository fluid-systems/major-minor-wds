import dataclasses
from functools import cached_property
from typing import Self, TypeAlias

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Discrete, Tuple
from ray.rllib.utils.spaces.space_utils import flatten_to_single_ndarray

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds import utils
from major_minor_wds.demand import DemandPattern, NormalUsage
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv

MinorStates: TypeAlias = tuple[npt.NDArray[np.float32], ...]
MinorActions: TypeAlias = npt.NDArray[np.float32]


@dataclasses.dataclass
class MinorAgents:
    config: _config.AgentConfig
    action_space: Discrete | None
    single_agent_state_space: Tuple
    state_space: Tuple
    minor_policy: _config.MinorPolicy
    policy_space: Box | None = None
    policy_shape: tuple[int, ...] | None = None
    demand_pattern: list[DemandPattern] | DemandPattern | None = None
    normal_usage: list[NormalUsage] | NormalUsage | None = None
    group_index_mapping: dict[str, npt.NDArray[np.int32]] | None = None
    location_mean_field: npt.NDArray[np.float32] | None = None
    location_states: npt.NDArray[np.int32] | None = None

    @property
    def num_agents(self) -> int:
        return self.config.minor_agent.num_agents

    @property
    def max_demand(self) -> float:
        return self.config.minor_agent.demand_state.max

    @property
    def n_actions(self) -> int:
        assert self.config.minor_agent.n_desired_demand_bins is not None
        return self.config.minor_agent.n_desired_demand_bins

    @property
    def n_continuous_states(self) -> int:
        return len(self.config.minor_agent.states)

    @cached_property
    def discretized_actions(self) -> npt.NDArray[np.float32]:
        return np.linspace(0, self.max_demand, self.n_actions)

    @property
    def step_size(self) -> int:
        return self.config.minor_agent.time_step

    @classmethod
    def from_config(cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv) -> Self:
        action_space = cls._get_action_space(config)
        single_agent_state_space = cls._get_single_minor_state_spaces(config)
        state_space = cls._get_aggregated_state_spaces(config)
        demand_pattern = cls._get_demand_pattern(config, wn_env)
        group_index_mapping = cls._get_group_index_mapping(config, wn_env)
        location_states = cls._get_location_states(config, wn_env.junction_names)
        location_mean_field = cls._get_location_mean_field(config, location_states)
        policy_shape = cls._get_policy_shape(config)
        policy_space = cls._get_policy_space(policy_shape)
        normal_usage = cls._get_normal_usage(config, demand_pattern)
        return cls(
            config=config.agents,
            action_space=action_space,
            single_agent_state_space=single_agent_state_space,
            state_space=state_space,
            minor_policy=config.scenario.minor_policy,
            demand_pattern=demand_pattern,
            group_index_mapping=group_index_mapping,
            policy_shape=policy_shape,
            policy_space=policy_space,
            normal_usage=normal_usage,
            location_states=location_states,
            location_mean_field=location_mean_field,
        )

    @classmethod
    def _get_demand_pattern(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> list[DemandPattern] | DemandPattern | None:
        if (
            config.scenario.minor_policy != _config.MinorPolicy.FIXED
            and config.agents.minor_agent.normal_daily_water_usage is not None
        ):  # if normal daily water usage is None we need to compute
            # the water usage from the demand pattern so we extract it here even though
            # we dont need it for the cooperative case
            return None
        match config.agents.minor_agent.demand.demand_pattern_source:
            case _config.DemandPatternSource.WNTR:
                return cls._extract_demand_pattern_from_wntr(config, wn_env)
            case _config.DemandPatternSource.DEFAULT:
                return cls._get_default_demand_pattern(config)
            case _config.DemandPatternSource.CUSTOM:
                return cls._extract_custom_demand_pattern(config, wn_env)
            case _:
                raise ValueError("Invalid demand pattern source")

    @classmethod
    def _extract_demand_pattern_from_wntr(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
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
                    max_demand=config.agents.minor_agent.demand_state.max,
                )
            )
        return demands

    @classmethod
    def _get_default_demand_pattern(cls, config: _config.EnvConfig) -> DemandPattern:
        total_hours = int(config.simulation.stop_time / 3600)
        time = np.arange(0, total_hours, dtype=np.float32)
        multiplier = np.abs(np.sin(np.pi / 24 * time))
        max_demand = config.agents.minor_agent.demand_state.max
        return DemandPattern(
            base=max_demand,
            multiplier=multiplier,
            max_demand=max_demand,
        )

    @classmethod
    def _extract_custom_demand_pattern(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> list[DemandPattern] | DemandPattern:
        assert config.agents.minor_agent.demand is not None
        general_demand_pattern = config.agents.minor_agent.demand.general_demand_pattern
        individual_demand_pattern = (
            config.agents.minor_agent.demand.individual_demand_pattern
        )
        if (
            isinstance(general_demand_pattern, float)
            and individual_demand_pattern is None
        ):
            return DemandPattern(
                base=general_demand_pattern,
                max_demand=config.agents.minor_agent.demand_state.max,
            )
        demand_config = config.agents.minor_agent.demand
        junctions = wn_env.junctions
        junctions_with_individual_demand = (
            set(demand_config.individual_demand_pattern)
            if demand_config.individual_demand_pattern is not None
            else set()
        )
        if not junctions_with_individual_demand:
            return DemandPattern(
                base=1,
                max_demand=config.agents.minor_agent.demand_state.max,
                multiplier=np.array(
                    demand_config.general_demand_pattern, dtype=np.float32
                ),
            )
        demand_patterns: list[DemandPattern] = []
        junctions_with_general_demand = (
            set(junctions) - junctions_with_individual_demand
        )

    @classmethod
    def _get_normal_usage(
        cls,
        config: _config.EnvConfig,
        demand_pattern: list[DemandPattern] | DemandPattern | None,
    ) -> list[NormalUsage] | NormalUsage | None:
        if config.scenario.minor_policy == _config.MinorPolicy.FIXED:
            return None
        if config.agents.minor_agent.normal_daily_water_usage is not None:
            return NormalUsage(
                usage=config.agents.minor_agent.normal_daily_water_usage,
            )
        usage_time_period = config.agents.minor_agent.usage_time_period
        if isinstance(demand_pattern, DemandPattern):
            return NormalUsage.from_demand_pattern(demand_pattern, usage_time_period)
        return [
            NormalUsage.from_demand_pattern(pattern, usage_time_period)
            for pattern in demand_pattern
        ]

    @classmethod
    def _get_action_space(cls, config: _config.EnvConfig) -> Discrete | None:
        n_desired_demand_bins = config.agents.minor_agent.n_desired_demand_bins
        if n_desired_demand_bins is None:
            return None
        return Discrete(n_desired_demand_bins)

    @classmethod
    def _get_policy_space(
        cls, policy_shape: tuple[int, ...] | None = None
    ) -> Box | None:
        if policy_shape is None:
            return
        return Box(
            low=-1,
            high=1,
            shape=(np.prod(policy_shape).item(),),
            dtype=np.float32,
        )

    @classmethod
    def _get_policy_shape(cls, config: _config.EnvConfig) -> tuple[int, ...] | None:
        if config.scenario.minor_policy is not _config.MinorPolicy.COOPERATIVE:
            return None
        shape: tuple[int, ...] = ()
        for state in config.agents.minor_agent.states.values():
            shape += (state.n_bins,)
        if config.agents.minor_agent.use_location_state:
            shape += (config.agents.minor_agent.n_groups,)
        shape += (config.agents.minor_agent.n_desired_demand_bins,)
        return shape

    @classmethod
    def _get_single_minor_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        continuous_spaces = [
            cls._get_minor_state_space(config, state_config)
            for state_config in config.agents.minor_agent.states.values()
        ]
        if not config.agents.minor_agent.use_location_state:
            return Tuple(continuous_spaces)
        groups = config.agents.minor_agent.groups
        assert groups is not None
        location_space = cls._get_minor_location_state_space(len(groups))
        return Tuple([*continuous_spaces, location_space])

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

        return Box(low=low, high=high, shape=(1,), dtype=np.float32)

    @classmethod
    def _get_minor_location_state_space(cls, n_locations: int) -> Discrete:
        return Discrete(n_locations)

    @classmethod
    def _get_aggregated_state_spaces(cls, config: _config.EnvConfig) -> Tuple:
        continuous_aggregated_states = [
            cls._get_aggregated_state_space(config, state_config)
            for state_config in config.agents.minor_agent.states.values()
        ]
        if not config.agents.minor_agent.use_location_state:
            return Tuple(continuous_aggregated_states)
        groups = config.agents.minor_agent.groups
        assert groups is not None
        location_mean_field_space = cls._get_aggregated_location_state_space(
            config, len(groups)
        )
        return Tuple([*continuous_aggregated_states, location_mean_field_space])

    @classmethod
    def _get_aggregated_state_space(
        cls, config: _config.EnvConfig, state_config: _config.MinorStateConfig
    ) -> Box:
        groups = config.agents.minor_agent.groups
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
                    shape=(state_config.n_bins,),
                    dtype=np.float32,
                )
            case _config.AggregationMethod.GROUP_MEAN_FIELD:
                number_states = (state_config.n_bins) * number_groups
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
    def _get_group_index_mapping(
        cls, config: _config.EnvConfig, wn_env: WaterNetworkEnv
    ) -> dict[str, npt.NDArray[np.int32]] | None:
        groups = config.agents.minor_agent.groups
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
    def _get_location_states(
        cls, config: _config.EnvConfig, junctions: list[str]
    ) -> npt.NDArray[np.int32] | None:
        groups = config.agents.minor_agent.groups
        if groups is None:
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
        n_locations = config.agents.minor_agent.n_groups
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

    def get_aggregated_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> tuple[npt.NDArray[np.float32], ...]:
        states = self.get_states(wn_env, log_step, init)
        continues_aggregated_states = tuple(
            self._get_aggregated_state(state, state_config)
            for state, state_config in zip(
                states[: self.n_continuous_states],
                self.config.minor_agent.states.values(),
                strict=True,
            )
        )
        if not self.config.minor_agent.use_location_state:
            return continues_aggregated_states
        return (*continues_aggregated_states, self.location_mean_field)

    def _get_aggregated_state(
        self,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateConfig,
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
        state_config: _config.MinorStateConfig,
        grouped: bool,
    ) -> npt.NDArray[np.float32]:
        groups = self.config.minor_agent.groups
        if not grouped:
            aggregated_state = np.array([state.sum()], dtype=np.float32)
            if not self.config.normalize_observations:
                return aggregated_state
            return utils.normalize(
                aggregated_state,
                state_config.lower_bound,
                state_config.upper_bound,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        aggregated_state = []
        for group in groups:
            group_name = group.name
            group_states = state[self.group_index_mapping[group_name]]
            aggregated_state.append(group_states.sum())
        aggregated_state = np.array(aggregated_state, dtype=np.float32)
        if not self.config.normalize_observations:
            return aggregated_state
        return utils.normalize(
            aggregated_state,
            state_config.lower_bound,
            state_config.upper_bound,
            self.config.normalization_upper_bound,
            self.config.normalization_lower_bound,
        )

    def _get_aggregated_mean_field_state(
        self,
        state: npt.NDArray[np.float32],
        state_config: _config.MinorStateConfig,
        grouped: bool,
    ) -> npt.NDArray[np.float32]:
        groups = self.config.minor_agent.groups
        if not grouped:
            aggregated_state = self._get_mean_field(state, state_config)
            if not self.config.normalize_observations:
                return aggregated_state
            return utils.normalize(
                aggregated_state,
                state_config.lower_bound,
                state_config.upper_bound,
                self.config.normalization_upper_bound,
                self.config.normalization_lower_bound,
            )
        aggregated_state = []
        for group in groups:
            group_name = group.name
            group_states = state[self.group_index_mapping[group_name]]
            aggregated_state.append(self._get_mean_field(group_states, state_config))
        aggregated_state = np.concatenate(aggregated_state)
        if not self.config.normalize_observations:
            return aggregated_state
        return utils.normalize(
            aggregated_state,
            state_config.lower_bound,
            state_config.upper_bound,
            self.config.normalization_upper_bound,
            self.config.normalization_lower_bound,
        )

    def get_states(
        self, wn_env: WaterNetworkEnv, log_step: int | None = None, init: bool = False
    ) -> MinorStates:
        init = init or log_step == 0
        continuous_states = tuple(
            self._get_state(wn_env, state_config, log_step, init)
            for state_config in self.config.minor_agent.states.values()
        )
        if not self.config.minor_agent.use_location_state:
            return continuous_states
        return (*continuous_states, self.location_states)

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

    def get_discretized_states(
        self, states: tuple[npt.NDArray[np.float32], ...]
    ) -> tuple[npt.NDArray[np.int32], ...]:
        continuous_states = states[: self.n_continuous_states]
        discretized_continuous_states = tuple(
            self._discretize_states(state, state_config.bins)
            for state, state_config in zip(
                continuous_states, self.config.minor_agent.states.values(), strict=True
            )
        )
        if not self.config.minor_agent.use_location_state:
            return discretized_continuous_states
        return (*discretized_continuous_states, self.location_states)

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
        continuous_states_mean_field = tuple(
            self._get_mean_field(state, state_config)
            for state, state_config in zip(
                states[: self.n_continuous_states],
                self.config.minor_agent.states.values(),
                strict=True,
            )
        )
        if not self.config.minor_agent.use_location_state:
            return continuous_states_mean_field
        return (*continuous_states_mean_field, self.location_mean_field)

    def _get_mean_field(
        self, state: npt.NDArray[np.float32], state_config: _config.MinorStateConfig
    ) -> npt.NDArray[np.float32]:
        discretized_states = self._discretize_states(state, state_config.bins)
        mean_field = np.zeros(state_config.n_bins, dtype=np.float32)
        for discretized_state in discretized_states:
            mean_field[discretized_state] += 1
        mean_field /= len(state)
        return mean_field

    def _discretize_states(
        self, states: npt.NDArray[np.float32], bins: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.int32]:
        bin_min = min(bins)
        bin_max = max(bins)
        return np.digitize(np.clip(states, bin_min, bin_max), bins, right=True)

    def get_normal_daily_water_usage(self) -> npt.NDArray[np.float32] | float | None:
        if self.normal_usage is None:
            return None
        if isinstance(self.normal_usage, NormalUsage):
            return self.normal_usage.usage
        return [normal_usage.usage for normal_usage in self.normal_usage]

    def sample_from_demand_pattern(
        self, hour: int, seed: int | None = None, std: float | None = None
    ) -> npt.NDArray[np.float32]:
        assert self.demand_pattern is not None
        deterministic = self.config.minor_agent.demand.deterministic
        demand = np.zeros((self.num_agents,), dtype=np.float32)
        if isinstance(self.demand_pattern, DemandPattern):
            for i in range(self.num_agents):
                demand[i] = (
                    self.demand_pattern.get_demand(hour)
                    if deterministic
                    else self.demand_pattern.sample(hour, std=std, seed=seed)
                )
            return demand
        for i, demand_pattern in enumerate(self.demand_pattern):
            demand[i] = (
                demand_pattern.get_demand(hour)
                if deterministic
                else demand_pattern.sample(hour, std=std, seed=seed)
            )
        return demand

    def flatten_obs(self, obs: MinorStates) -> npt.NDArray[np.float32]:
        return flatten_to_single_ndarray(obs)

    def sample_from_policy(
        self, minor_policy: npt.NDArray[np.float32], states: MinorStates
    ) -> MinorActions:
        minor_policy = np.reshape(minor_policy, self.policy_shape) + 1 + 1e-10
        # normalize the policy to get a probability distribution
        h = minor_policy / np.sum(minor_policy, axis=-1, keepdims=True)

        """ Compute MFC action probs """
        # divide range [0, 1] into bins -> from 0 to e.g 0.1 bin 1, from 0.1 to 0.4 bin 2, etc.
        cum_h = np.cumsum(h, axis=-1)
        # add zeros to get the bins correct
        # get the intervals for each agent depending on its discretized state
        discretized_states = self.get_discretized_states(states)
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
