import dataclasses
import enum
from typing import Callable, ClassVar, Self

import numpy as np

import major_minor_wds.actions as actions
import major_minor_wds.states as states


class CostFactorNames(enum.StrEnum):
    DEMAND_COST_FACTOR = "demand_cost_factor"
    UNFEASIBLE_SIMULATION_COST_FACTOR = "unfeasible_simulation_cost_factor"
    EFFICIENCY_COST_FACTOR = "efficiency_cost_factor"
    BETTER_EFFICIENCY_AVAILABLE_COST_FACTOR = "better_efficiency_available_cost_factor"
    TANK_FILLED_RATIO_TOO_LOW_COST_FACTOR = "tank_filled_ratio_too_low_cost_factor"
    POWER_CONSUMPTION_COST_FACTOR = "power_consumption_cost_factor"
    PUMP_SWITCHING_SPEED_COST_FACTOR = "pump_switching_speed_cost_factor"
    TANK_SWITCHING_COST_FACTOR = "tank_switching_cost_factor"


@dataclasses.dataclass
class RewardConfig:
    demand_cost_factor: float = 0.0
    unfeasible_simulation_cost_factor: float = 0.0
    efficiency_cost_factor: float = 0.0
    better_efficiency_available_cost_factor: float = 0.0
    tank_filled_ratio_too_low_cost_factor: float = 0.0
    power_consumption_cost_factor: float = 0.0
    pump_switching_speed_cost_factor: float = 0.0
    tank_switching_cost_factor: float = 0.0

    @classmethod
    def from_env_config(cls, env_config: dict[str, float]) -> Self:
        demand_cost_factor: float = env_config.get("demand_cost_factor", 2.0)
        unfeasible_simulation_cost_factor: float = env_config.get(
            "unfeasible_simulation_cost_factor", 2.0
        )
        efficiency_cost_factor: float = env_config.get("efficiency_cost_factor", 1.0)
        better_efficiency_available_cost_factor: float = env_config.get(
            "better_efficiency_available_cost_factor", 0.0
        )
        tank_filled_ratio_too_low_cost_factor: float = env_config.get(
            "tank_filled_ratio_too_low_cost_factor", 1.0
        )
        power_consumption_cost_factor: float = env_config.get(
            "power_consumption_cost_factor", 0.0
        )
        pump_switching_speed_cost_factor: float = env_config.get(
            "pump_switching_speed_cost_factor", 0.0
        )
        tank_switching_cost_factor: float = env_config.get(
            "tank_switching_cost_factor", 0.0
        )
        return cls(
            demand_cost_factor=demand_cost_factor,
            unfeasible_simulation_cost_factor=unfeasible_simulation_cost_factor,
            efficiency_cost_factor=efficiency_cost_factor,
            better_efficiency_available_cost_factor=better_efficiency_available_cost_factor,
            tank_filled_ratio_too_low_cost_factor=tank_filled_ratio_too_low_cost_factor,
            power_consumption_cost_factor=power_consumption_cost_factor,
            pump_switching_speed_cost_factor=pump_switching_speed_cost_factor,
            tank_switching_cost_factor=tank_switching_cost_factor,
        )

    def to_dict(self) -> dict[str, float]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Reward:
    config: RewardConfig
    minor_states_t: states.MinorStates
    minor_states_t_1: states.MinorStates
    major_states_t: states.MajorStates
    major_states_t_1: states.MajorStates
    actions_minor_t: actions.MinorActions
    actions_major_t: actions.MajorActions

    @property
    def pump_curves(self) -> list[int]:
        return self.actions_major_t.pump_curves

    @property
    def tank_status(self) -> list[int]:
        return self.actions_major_t.tank_status

    @property
    def pump_curves_last_step(self) -> list[int]:
        return self.major_states_t.pump_curves

    @property
    def tank_status_last_step(self) -> list[int]:
        return self.major_states_t.tank_statuses

    def update_states(
        self,
        minor_states_t: states.MinorStates,
        minor_states_t_1: states.MinorStates,
        major_states_t: states.MajorStates,
        major_states_t_1: states.MajorStates,
    ) -> None:
        self.minor_states_t = minor_states_t
        self.minor_states_t_1 = minor_states_t_1
        self.major_states_t = major_states_t
        self.major_states_t_1 = major_states_t_1

    def update_actions(
        self,
        actions_minor_t: actions.MinorActions,
        actions_major_t: actions.MajorActions,
    ) -> None:
        self.actions_minor_t = actions_minor_t
        self.actions_major_t = actions_major_t

    def compute(self) -> float:
        methods: list[Callable[[Reward], float]] = [
            getattr(self, method)
            for method in dir(self)
            if method.startswith("compute_")
        ]

        return sum([method(self) for method in methods])
