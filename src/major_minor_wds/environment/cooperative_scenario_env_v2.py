from typing import Any, TypeAlias

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Tuple
from gymnasium.spaces.utils import flatten

from major_minor_wds.agents.major_agent import MajorActions, MajorStates
from major_minor_wds.agents.minor_agent import MinorActions, MinorStates
from major_minor_wds.environment.base_env import BaseEnv

ObsType: TypeAlias = dict[str, Any]
ActType: TypeAlias = dict[str, MajorActions | MinorActions]


class CooperativeScenarioEnv(gym.Env, BaseEnv):
    """In the base scenario, the minor agents have a fixed policy."""

    name: str = "CooperativeScenarioEnv"

    def __init__(self, env_config: dict[str, Any]) -> None:
        super().__init__(env_config)
        self._action_space_in_preferred_format = True
        self.action_space = self._get_action_space()
        self._obs_space_in_preferred_format = True
        self.observation_space = self._get_observation_space()
        self._actions_minor: MinorActions = np.zeros((self.num_agents,))

    def _get_action_space(self) -> Tuple:
        return Tuple([self.minor_agents.action_space, self.major_agent.action_space])

    def _get_observation_space(self) -> Tuple:
        if not self.use_time_state:
            return Tuple([self.minor_agents.state_space, self.major_agent.state_space])
        time_space = gym.spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)
        return Tuple(
            [self.minor_agents.state_space, self.major_agent.state_space, time_space]
        )

    def flatten_obs(self, obs: ObsType) -> npt.NDArray[np.float32]:
        return flatten(self.observation_space, obs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        if options is None:
            options = {}
        super().reset(seed=seed, options=options)
        self.wn_env.reset()
        # TODO do the same for max demand? but spaces need to be adjusted accordingly
        self._update_init_tank_levels(options.get("init_tank_level_ratios", None))
        obs = self.get_observations(init=True)
        return obs, {}

    def get_observations(
        self, log_step: int | None = None, init: bool = False
    ) -> ObsType:
        minor_obs = self.minor_agents.get_observations(
            self.wn_env, log_step=log_step, init=init
        )
        major_obs = self.major_agent.get_observations(
            self.wn_env, log_step=log_step, init=init
        )
        if not self.use_time_state:
            return minor_obs, major_obs
        return minor_obs, major_obs, self._get_time_state()

    def step(self, actions: ActType) -> tuple[ObsType, float, bool, dict[str, Any]]:
        actions_major = self._extract_major_actions(actions)
        actions_minor = self._compute_minor_action(actions)
        succeeded = self.wn_env.step(
            actions_minor, actions_major, self.config.step_size
        )
        if not succeeded:
            # See https://discuss.ray.io/t/multi-agent-truncateds-vs-terminateds/12088
            terminated = True
            truncated = False
            reward = (
                self.reward.compute_simulation_did_not_converge_cost()
                .display(self.wn_env.get_formatted_datetime())
                .collect()
            )
            return self.observation_space.sample(), reward, terminated, truncated, {}
        obs = self.get_observations()
        reward = self._get_reward(
            self.minor_agents.get_states(self.wn_env, self.wn_env.log_step - 1),
            self.minor_agents.get_states(self.wn_env, self.wn_env.log_step),
            self.major_agent.get_states(self.wn_env, self.wn_env.log_step - 1),
            self.major_agent.get_states(self.wn_env, self.wn_env.log_step),
            actions_minor,
            actions_major,
            self._get_time_state(),
        )
        terminated = truncated = self.wn_env.time >= self.config.simulation.stop_time
        return obs, reward, terminated, truncated, {}

    def _extract_major_actions(self, actions: ActType) -> MajorActions:
        return actions[1]

    def _compute_minor_action(self, actions: ActType) -> MinorActions:
        minor_policy, _ = actions
        self._actions_minor = self.minor_agents.sample_from_policy(
            minor_policy,
            self.minor_agents.get_discretized_states(self.wn_env, self.wn_env.log_step),
        )
        return self._actions_minor

    def _get_reward(
        self,
        minor_states_t: MinorStates,
        minor_states_t_1: MinorStates,
        major_states_t: MajorStates,
        major_states_t_1: MajorStates,
        actions_minor: MinorActions,
        actions_major: MajorActions,
        time_state: npt.NDArray[np.float32] | None = None,
    ) -> float:
        # extract major agent states and actions
        # pump states
        pump_curve_t_1 = self._extract_pump_curve(major_states_t_1)
        pump_curve_t = self._extract_pump_curve(major_states_t)
        flow_rates = self._extract_flow_rate(major_states_t_1)
        max_flow_rates = self.wn_env.get_pump_max_flow_rates(pump_curve_t_1)
        efficiencies = self._extract_efficiency(major_states_t_1)
        best_efficiencies = self.wn_env.get_pump_best_efficiencies()
        power_consumption = self.wn_env.get_pump_power_consumptions()
        max_power_consumption = self.wn_env.get_pump_max_power_consumptions()
        min_power_consumption = self.wn_env.get_pump_min_power_consumptions()
        # tank states
        tank_levels = self._extract_tank_levels(major_states_t_1)
        tank_status_t = self._extract_tank_status(major_states_t)
        tank_status_t_1 = self._extract_tank_status(major_states_t_1)

        # extract minor agent states and actions
        actual_demand = self._extract_actual_demand(minor_states_t_1)
        desired_demand = self._extract_desired_demand(actions_minor)
        water_usage = self._extract_water_usage(minor_states_t_1)

        # check if new time period
        new_time_period = (
            time_state[0] == 0
            if time_state is not None
            else self.wn_env.is_new_time_period(self.time_period)
        )

        # compute reward components
        self.reward.compute_efficiency_cost(efficiencies, best_efficiencies)
        self.reward.compute_power_consumption_cost(
            power_consumption, max_power_consumption, min_power_consumption
        )
        self.reward.compute_aggregated_demand_cost(actual_demand, desired_demand)
        self.reward.compute_usage_cost(water_usage, new_time_period)
        self.reward.compute_unfair_usage_cost(water_usage, new_time_period)
        self.reward.compute_infeasible_simulation_cost(flow_rates, max_flow_rates)
        self.reward.compute_pump_switching_cost(pump_curve_t_1, pump_curve_t)
        self.reward.compute_tank_switching_cost(tank_status_t_1, tank_status_t)
        self.reward.compute_tank_level_too_low(tank_levels)

        self.reward.display(self.wn_env.get_formatted_datetime())

        return self.reward.collect()
