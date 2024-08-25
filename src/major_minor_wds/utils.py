from typing import TypeVar
import numpy as np
import scipy.optimize
import wntr


def remove_initial_settings(wn: wntr.network.WaterNetworkModel) -> None:
    for name in wn.control_name_list:
        wn.remove_control(name)
    for name in wn.pump_name_list:
        wn.remove_curve(name)
    for _, tank in wn.tanks():
        tank.min_level = 0.0
    for _, valve in wn.valves():
        valve.initial_status = 1
        valve._internal_status, valve._user_status = 1, 1


T = TypeVar("T", np.ndarray, float)


def normalize(
    x: T,
    x_min: np.ndarray | float,
    x_max: np.ndarray | float,
    upper_bound: float,
    lower_bound: float,
) -> T:
    return (upper_bound - lower_bound) * (x - x_min) / (x_max - x_min) + lower_bound
