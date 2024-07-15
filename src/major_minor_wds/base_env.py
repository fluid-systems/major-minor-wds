import numpy as np


class BaseEnv:
    def _print_rewards(
        self,
        rewards: dict[str, float],
        reward: float,
        day_time_formatted: str,
    ) -> None:
        msg = f"{day_time_formatted}: "
        for key, value in rewards.items():
            msg += f"{key} = {value:.3f}, "
        msg += f"{reward = :.3f}"
        print(msg)

    def _is_simulation_infeasible(
        self, flow_rate: float, max_flow_rate: float
    ) -> float:
        return -float(flow_rate > max_flow_rate)

    def _compute_demand_cost(
        self,
        actual_demand: np.ndarray,
        desired_demand: np.ndarray,
        max_demand_cost: float,
    ):
        return (
            min(round((actual_demand - desired_demand).sum(), 10), 0) / max_demand_cost
        )

    def _compute_efficiency_cost(
        self,
        unfeasible_simulation: float,
        n_max_global: float,
        n: float,
        pump_curve: int,
    ) -> float:
        # if pump is turned off the efficiency cost is 0
        if pump_curve == 0:
            return 0
        if unfeasible_simulation < 0:
            return -1
        return -(n_max_global - n) / n_max_global

    def _compute_better_efficiency_available_cost(
        self, pump_curve: int, best_pump_curve: int
    ) -> float:
        if pump_curve == 0:
            return 0
        return -float(best_pump_curve != pump_curve)

    def _compute_usage_cost(
        self,
        water_usage: np.ndarray,
        last_event_today: bool,
        normal_daily_water_usage: float,
        num_agents: int,
    ) -> float:
        if not last_event_today:
            return 0.0
        return (
            -np.abs(water_usage - normal_daily_water_usage) / normal_daily_water_usage
        ).sum() / num_agents

    def _compute_pump_switching_speed_cost(
        self, current_pump_curve: int, last_pump_curve: int
    ) -> float:
        return -float(current_pump_curve != last_pump_curve)

    def _compute_power_consumption_cost(
        self, power: float, max_power: float, min_power: float
    ) -> float:
        if np.isclose(power, 0, 1e-6):
            return 0.0
        return max(min(-(min_power - power) / (min_power - max_power), 0), -1)
