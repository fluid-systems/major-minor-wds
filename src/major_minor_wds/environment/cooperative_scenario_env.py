from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Dict, Tuple
from ray.rllib.env.multi_agent_env import MultiAgentEnv

import major_minor_wds.common as co
from major_minor_wds.agents.major_agent import MajorActions, MajorStates
from major_minor_wds.agents.minor_agent import MinorActions, MinorStates
from major_minor_wds.environment.base_env import BaseEnv

ObsType: TypeAlias = dict[str, Any]
ActType: TypeAlias = dict[str, MajorActions | MinorActions]


class CooperativeScenarioEnv(MultiAgentEnv, BaseEnv):
    """In the base scenario, the minor agents have a fixed policy."""

    def __init__(self, env_config: dict[str, Any]) -> None:
        super().__init__(env_config)
        self._agent_ids = self._get_agent_ids()
        self._action_space_in_preferred_format = True
        self.action_space = self._get_action_space()
        self._obs_space_in_preferred_format = True
        self.observation_space = self._get_observation_space()
        self._actions_minor: MinorActions | None = np.zeros((self.num_agents,))

    def _get_agent_ids(self) -> set[str]:
        return {f"{co.MAJOR_AGENT_ID_PREFIX}0"} | {
            f"{co.MINOR_AGENT_ID_PREFIX}{i}" for i in range(self.num_agents)
        }

    def _get_action_space(self) -> Dict:
        return Dict(
            {f"{co.MAJOR_AGENT_ID_PREFIX}0": self.major_agent.action_space}
            | {
                f"{co.MINOR_AGENT_ID_PREFIX}{i}": self.minor_agents.action_space
                for i in range(self.num_agents)
            }
        )

    def _get_observation_space(self) -> Dict:
        return Dict(
            {
                f"{co.MAJOR_AGENT_ID_PREFIX}0": Tuple(
                    [self.minor_agents.state_space, self.major_agent.state_space]
                )
            }
            | {
                f"{co.MINOR_AGENT_ID_PREFIX}{i}": Tuple(
                    [
                        self.minor_agents.single_agent_state_space,
                        self.minor_agents.state_space,
                        self.major_agent.state_space,
                    ]
                )
                for i in range(self.num_agents)
            }
        )

    def flatten_obs(self, obs: ObsType) -> npt.NDArray[np.float32]:
        obs_of_major = obs[f"{co.MAJOR_AGENT_ID_PREFIX}0"]
        flattened_obs_of_major = self._flatten_obs_of_major_agent(obs_of_major)
        flattened_obs = {f"{co.MAJOR_AGENT_ID_PREFIX}0": flattened_obs_of_major}
        for i in range(self.num_agents):
            obs_of_minor = obs[f"{co.MINOR_AGENT_ID_PREFIX}{i}"]
            flattened_obs_of_minor = self._flatten_obs_of_minor_agent(obs_of_minor)
            flattened_obs[f"{co.MINOR_AGENT_ID_PREFIX}{i}"] = flattened_obs_of_minor
        return flattened_obs

    def _flatten_obs_of_major_agent(self, obs: Any) -> npt.NDArray[np.float32]:
        minor_obs, major_obs = obs
        flattened_minor_obs = self.minor_agents.flatten_obs(minor_obs)
        flattened_major_obs = self.major_agent.flatten_obs(major_obs)
        return np.concatenate([flattened_minor_obs, flattened_major_obs])

    def _flatten_obs_of_minor_agent(self, obs: Any) -> npt.NDArray[np.float32]:
        single_agent_obs, minor_obs, major_obs = obs
        flattened_single_agent_obs = self.minor_agents.flatten_obs(single_agent_obs)
        flattened_minor_obs = self.minor_agents.flatten_obs(minor_obs)
        flattened_major_obs = self.major_agent.flatten_obs(major_obs)
        return np.concatenate(
            [flattened_single_agent_obs, flattened_minor_obs, flattened_major_obs]
        )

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
        minor_obs = self.minor_agents.get_aggregated_states(
            self.wn_env, log_step=log_step, init=init
        )
        major_obs = self.major_agent.get_states(
            self.wn_env, log_step=log_step, init=init
        )
        return minor_obs, major_obs

    def step(self, actions: ActType) -> tuple[ObsType, float, bool, dict[str, Any]]:
        actions_major = self._extract_major_actions(actions)
        actions_minor = self._sample_minor_actions()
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
        )
        terminated = truncated = self.wn_env.time >= self.config.simulation.stop_time
        return obs, reward, terminated, truncated, {}

    def _extract_major_actions(self, actions_major: ActType) -> MajorActions:
        return actions_major

    def _sample_minor_actions(self) -> MinorActions:
        if self.wn_env.get_day_time().minute != 0:
            return self._actions_minor
        self._actions_minor = self.minor_agents.sample_from_demand_pattern(
            self.wn_env.get_total_hours()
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

        # compute reward components
        self.reward.compute_efficiency_cost(efficiencies, best_efficiencies)
        self.reward.compute_power_consumption_cost(
            power_consumption, max_power_consumption, min_power_consumption
        )
        self.reward.compute_demand_cost(
            actual_demand,
            desired_demand,
            self.minor_agents.max_demand,
            self.minor_agents.num_agents,
        )
        self.reward.compute_infeasible_simulation_cost(flow_rates, max_flow_rates)
        self.reward.compute_pump_switching_cost(pump_curve_t_1, pump_curve_t)
        self.reward.compute_tank_switching_cost(tank_status_t_1, tank_status_t)
        self.reward.compute_tank_level_too_low(tank_levels)

        self.reward.display(self.wn_env.get_formatted_datetime())

        return self.reward.collect()
