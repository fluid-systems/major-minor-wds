import dataclasses
from typing import Self

import numpy as np
import numpy.typing as npt

import major_minor_wds.config as _config


@dataclasses.dataclass
class Reward:
    config: _config.RewardConfig
    _log: list[str] = dataclasses.field(default_factory=list)
    _cumulative_reward: float = 0.0

    def compute_simulation_did_not_converge_cost(self) -> Self:
        cost = -1
        self._log.append(f"Simulation did not converge cost: {cost:.3f}")
        self._add_cost(cost, self.config.simulation_did_not_converge_cost_factor)
        return self

    def compute_infeasible_simulation_cost(
        self,
        pump_flow_rates: npt.NDArray[np.float32],
        max_flow_rates: npt.NDArray[np.float32],
    ) -> Self:
        cost = -np.mean(pump_flow_rates > max_flow_rates)
        self._log.append(f"Infeasible cost: {cost:.3f}")
        self._add_cost(cost, self.config.unfeasible_simulation_cost_factor)
        return self

    def compute_demand_cost(
        self,
        actual_demand: npt.NDArray[np.float32],
        desired_demand: npt.NDArray[np.float32],
        max_demand: float,
    ) -> Self:
        cost = round((actual_demand - desired_demand).mean(), 5) / max_demand
        self._log.append(f"Demand cost: {cost:.3f}")
        self._add_cost(cost, self.config.demand_cost_factor)
        return self

    def compute_aggregated_demand_cost(
        self,
        actual_demand: npt.NDArray[np.float32],
        desired_demand: npt.NDArray[np.float32],
    ) -> Self:
        if desired_demand.sum() <= 1e-10:
            cost = 0
        else:
            cost = -(desired_demand.sum() - actual_demand.sum()) / desired_demand.sum()
        self._log.append(f"Aggregated demand cost: {cost:.3f}")
        self._add_cost(cost, self.config.demand_cost_factor)
        return self

    def compute_efficiency_cost(
        self,
        efficiency: npt.NDArray[np.float32],
        best_efficiency: npt.NDArray[np.float32],
    ) -> Self:
        cost = np.mean(-(best_efficiency - efficiency) / best_efficiency)
        self._log.append(f"Efficiency cost: {cost:.3f}")
        self._add_cost(cost, self.config.efficiency_cost_factor)
        return self

    def compute_pump_switching_cost(
        self,
        current_pump_curves: npt.NDArray[np.int32],
        last_pump_curves: npt.NDArray[np.int32],
    ) -> Self:
        cost = -np.mean(current_pump_curves != last_pump_curves)
        self._log.append(f"Pump switching cost: {cost:.3f}")
        self._add_cost(cost, self.config.pump_switching_speed_cost_factor)
        return self

    def compute_tank_switching_cost(
        self,
        current_tank_statuses: npt.NDArray[np.int32],
        last_tank_statuses: npt.NDArray[np.int32],
    ) -> Self:
        cost = -np.mean(current_tank_statuses != last_tank_statuses)
        self._log.append(f"Tank switching cost: {cost:.3f}")
        self._add_cost(cost, self.config.tank_switching_cost_factor)
        return self

    def compute_power_consumption_cost(
        self,
        power_consumption: npt.NDArray[np.float32],
        max_power_consumption: npt.NDArray[np.float32],
        min_power_consumption: npt.NDArray[np.float32],
    ) -> Self:
        max_power_consumption_sum = max_power_consumption.sum()
        min_power_consumption_sum = min_power_consumption.sum()
        power_consumption_sum = power_consumption.sum()
        cost = -(min_power_consumption_sum - power_consumption_sum) / (
            min_power_consumption_sum - max_power_consumption_sum
        )
        self._log.append(f"Power consumption cost: {cost:.3f}")
        self._add_cost(cost, self.config.power_consumption_cost_factor)
        return self

    def compute_tank_level_too_low(self, tank_levels: npt.NDArray[np.float32]) -> Self:
        cost = -np.mean(tank_levels < 0.2)
        self._log.append(f"Tank level too low cost: {cost:.3f}")
        self._add_cost(cost, self.config.tank_filled_ratio_too_low_cost_factor)
        return self

    def compute_negative_pump_flow_rate_cost(
        self, pump_flow_rates: npt.NDArray[np.float32]
    ) -> Self:
        cost = -np.mean(pump_flow_rates < 0)
        self._log.append(f"Negative pump flow rate cost: {cost:.3f}")
        self._add_cost(cost, self.config.negative_pump_flow_rate_cost_factor)
        return self

    def compute_usage_cost(
        self,
        water_usage: npt.NDArray[np.float32] | None,
        new_time_period: bool,
    ) -> Self:
        if not new_time_period:
            return self
        if water_usage is None:
            return self
        cost = -(np.abs(water_usage - 1)).mean()
        self._log.append(f"Usage cost: {cost:.3f}")
        self._add_cost(cost, self.config.usage_cost_factor)
        return self

    def compute_unfair_usage_cost(
        self,
        water_usage: npt.NDArray[np.float32],
        new_time_period: bool,
    ) -> Self:
        if not new_time_period:
            return self
        max_usage = water_usage.max()
        min_usage = water_usage.min()
        cost = -(max_usage - min_usage)
        self._log.append(f"Unfair usage cost: {cost:.3f}")
        self._add_cost(cost, self.config.unfair_usage_cost_factor)
        return self

    def display(self, formatted_time: str) -> Self:
        if self.config.print_reward:
            print(f"{formatted_time} - Reward: ", ", ".join(self._log))
            print(f"Cumulative reward: {self._cumulative_reward:.3f}")
            self._log.clear()
        return self

    def _add_cost(self, cost: float, factor: float) -> Self:
        if np.isnan(cost):
            cost = -1
        cost = max(-1, min(0, cost))
        self._cumulative_reward += factor * cost
        return self

    def collect(self) -> float:
        reward = self._cumulative_reward
        self._cumulative_reward = 0.0
        return reward
