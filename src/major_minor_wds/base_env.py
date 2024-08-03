from typing import Any
import pathlib as pl

import numpy as np

from major_minor_wds.wn_env import WaterNetworkEnv


class BaseEnv:
    def __init__(self, env_config: dict[str, Any]) -> None:
        self.seed = env_config.get("seed")

        # env settings
        wn_env_class: WaterNetworkEnv = env_config["class"]
        network_file: pl.Path = env_config["network_file"]
        self.pump_curves: list[tuple[float, float]] = env_config["pump_curves"]
        q_bep_global: float = env_config["q_bep_global"]
        n_bep_global: float = env_config["n_bep_global"]
        self.wn_env = wn_env_class.from_file(
            network_file, self.pump_curves, q_bep_global, n_bep_global
        )

        # reward settings
        self.demand_cost_factor: float = env_config.get("demand_cost_factor", 2.0)
        self.unfeasible_simulation_cost_factor: float = env_config.get(
            "unfeasible_simulation_cost_factor", 2.0
        )
        self.efficiency_cost_factor: float = env_config.get(
            "efficiency_cost_factor", 1.0
        )
        self.better_efficiency_available_cost_factor: float = env_config.get(
            "better_efficiency_available_cost_factor", 0.0
        )
        self.tank_filled_ratio_too_low_cost_factor: float = env_config.get(
            "tank_filled_ratio_too_low_cost_factor", 1.0
        )
        self.power_consumption_cost_factor: float = env_config.get(
            "power_consumption_cost_factor", 0.0
        )
        self.pump_switching_speed_cost_factor: float = env_config.get(
            "pump_switching_speed_cost_factor", 0.0
        )
        self.tank_switching_cost_factor: float = env_config.get(
            "tank_switching_cost_factor", 0.0
        )

        # agent settings
        self.normalize_observations: bool = env_config.get(
            "normalize_observations", False
        )
        self.normalization_lower_bound: float = env_config.get(
            "normalization_lower_bound", -1.0
        )
        self.normalization_upper_bound: float = env_config.get(
            "normalization_upper_bound", 1.0
        )

        self.major_time_step: int = env_config.get("major_time_step", 360)
        self.minor_time_step: int = env_config.get("minor_time_step", 3600)
        self.step_size = min(self.major_time_step, self.minor_time_step)
        self.stop_time: int = env_config.get("stop_time", 24 * 3600)
        self.num_agents = len(self.wn_env.junctions)
        self.initial_max_demand: float = env_config.get("max_demand", 0.01)

    def _update_max_demand(self, max_demand: float | None = None) -> None:
        if max_demand is not None:
            self.max_demand = max_demand
        else:
            self.max_demand = self.initial_max_demand * np.random.uniform(0.8, 1.2)
        self.max_total_demand = self.max_demand * self.num_agents

    def _update_init_tank_level(self, tank_level_ratio: float | None = None) -> None:
        if tank_level_ratio is not None:
            self.wn_env.set_init_tank_level_ratio(tank_level_ratio)
        else:
            self.wn_env.set_init_tank_level_ratio(np.random.uniform(0.2, 1))

    def _normalize(
        self,
        x: np.ndarray | float,
        x_min: np.ndarray | float,
        x_max: np.ndarray | float,
    ) -> np.ndarray:
        return (self.normalization_upper_bound - self.normalization_lower_bound) * (
            x - x_min
        ) / (x_max - x_min) + self.normalization_lower_bound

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

    def _compute_single_agent_usage_cost(
        self,
        water_usage: float,
        last_event_today: bool,
        normal_daily_water_usage: float,
    ) -> float:
        if not last_event_today:
            return 0.0
        return (
            -np.abs(water_usage - normal_daily_water_usage) / normal_daily_water_usage
        )

    def _compute_pump_switching_speed_cost(
        self, current_pump_curve: int, last_pump_curve: int
    ) -> float:
        return -float(current_pump_curve != last_pump_curve)

    def _compute_tank_switching_cost(
        self, current_tank_status: int, last_tank_status: int
    ):
        return -float(current_tank_status != last_tank_status)

    def _compute_power_consumption_cost(
        self, power: float, max_power: float, min_power: float
    ) -> float:
        return max(min(-(min_power - power) / (min_power - max_power), 0), -1)

    def _tank_full_and_pump_on_cost(
        self, tank_filled_ratio: float, pump_curve: int
    ) -> float:
        if pump_curve == 0:
            return 0
        return -tank_filled_ratio if tank_filled_ratio > 0.9 else 0
