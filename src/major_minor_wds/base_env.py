import numpy as np


class BaseEnv:
    def _print_rewards(
        self,
        demand_cost: float,
        efficiency_cost: float,
        unfeasible_simulation: float,
        better_efficiency_available_cost: float,
        reward: float,
        day_time_formatted: str,
    ) -> None:
        print(
            f"{day_time_formatted}: "
            f"{demand_cost = :.3f}, "
            f"{efficiency_cost = :.3f}, "
            f"{unfeasible_simulation = :.3f}, "
            f"{better_efficiency_available_cost = :.3f}, "
            f"{reward = :.3f}"
        )

    def _is_simulation_infeasible(
        self, flow_rate: float, max_flow_rate: float
    ) -> float:
        return -float(flow_rate > max_flow_rate)

    def _compute_demand_cost(
        self,
        minor_states_t_1: np.ndarray,
        actions_minor_t: np.ndarray,
        max_demand_cost: float,
    ):
        return (
            min(round((minor_states_t_1 - actions_minor_t).sum(), 10), 0)
            / max_demand_cost
        )

    def _compute_efficiency_cost(
        self, unfeasible_simulation: float, n_max_global: float, n: float
    ) -> float:
        # if pump is turned off the efficiency cost is 0
        # if pump_curve == 0:
        #     return 0
        if unfeasible_simulation < 0:
            return -1
        return -(n_max_global - n) / n_max_global

    def _compute_better_efficiency_available_cost(
        self, pump_curve: int, best_pump_curve: int
    ) -> float:
        # if pump_curve == 0:
        #     return 0
        return -float(best_pump_curve != pump_curve)
