import dataclasses

import numpy as np


@dataclasses.dataclass
class MajorActions:
    pump_curves: list[int]
    tank_status: list[int]


@dataclasses.dataclass
class MinorActions:
    demands: np.ndarray
