from typing import TypeVar
import numpy as np
import scipy.optimize
import wntr


def get_pump_coefficients(
    points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    if len(points) == 1:
        q, h = points[0]
        a = 4 / 3 * h
        b = 1 / 3 * h / q**2
        c = 2
        return a, b, c

    q = np.array([point[0] for point in points])
    h = np.array([point[1] for point in points])

    def flow_vs_head_func(q, a, b, c):
        return a - b * q**c

    a0 = h[0]
    c0 = np.log((h[0] - h[1]) / (h[0] - h[-1])) / np.log(q[1] / q[-1])
    b0 = (h[0] - h[1]) / (q[1] ** c0)
    coeff, _ = scipy.optimize.curve_fit(flow_vs_head_func, q, h, [a0, b0, c0])

    a = coeff[0]
    b = coeff[1]
    c = coeff[2]

    return a, b, c


def generate_curve_points_from_base_curve(
    points: list[tuple[float, float]],
    n_lower_curves: int,
    n_higher_curves: int,
    increment: float,
) -> list[list[tuple[float, float]]]:
    curves = []

    for i in range(-n_lower_curves, n_higher_curves + 1):
        curve = []
        factor = 1 + i * increment
        for q, h in points:
            q_new = q * factor
            h_new = h * factor**2
            curve.append((q_new, h_new))
        curves.append(curve)
    return curves


def remove_initial_settings(wn: wntr.network.WaterNetworkModel) -> None:
    for name in wn.control_name_list:
        wn.remove_control(name)

    for name in wn.pump_name_list:
        wn.remove_curve(name)
    for _, valve in wn.valves():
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
