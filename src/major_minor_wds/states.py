import dataclasses

import numpy as np


@dataclasses.dataclass
class MajorStates:
    pump_flow_rates: np.ndarray
    pump_heads: np.ndarray
    pump_efficiencies: np.ndarray
    tank_filled_ratios: np.ndarray
    pump_curves: list[int]
    tank_statuses: list[int]


@dataclasses.dataclass
class MinorStates:
    demand: np.ndarray
    water_usages: np.ndarray
