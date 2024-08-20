import dataclasses
import enum
from collections.abc import Callable
from typing import Self

from matplotlib import pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.optimize

from major_minor_wds import utils


def efficiency_curve_definition(a: float, b: float, c: float, q: float) -> float:
    return a * q**2 + b * q + c


def head_flow_rate_curve_definition(a: float, b: float, c: float, q: float) -> float:
    return a - b * q**c


def get_pump_coefficients(
    points: list[tuple[float, float]],
    function_definition: Callable[[float, float, float, float], float],
) -> tuple[float, float, float]:
    if len(points) == 1:
        q, h = points[0]
        a = 4 / 3 * h
        b = 1 / 3 * h / q**2
        c = 2
        return a, b, c

    q = np.array([point[0] for point in points])
    h = np.array([point[1] for point in points])

    a0 = h[0]
    c0 = np.log((h[0] - h[1]) / (h[0] - h[-1])) / np.log(q[1] / q[-1])
    b0 = (h[0] - h[1]) / (q[1] ** c0)
    coeff, _ = scipy.optimize.curve_fit(function_definition, q, h, [a0, b0, c0])

    a = coeff[0]
    b = coeff[1]
    c = coeff[2]

    return a, b, c


def get_efficiency_coefficients(
    q_bep: float,
    n_bep: float,
    n_0: float,
) -> tuple[float, float, float]:
    a = (n_bep - n_0) / (q_bep * (q_bep - 2))
    b = -2 * a * q_bep
    c = n_0
    return a, b, c


def generate_curve_points_from_base_curve(
    points: list[tuple[float, float]],
    n_lower_curves: int,
    n_higher_curves: int,
    increment: float,
) -> list[list[tuple[float, float]]]:
    curves = []

    # for i in range(-n_low er_curves, n_higher_curves + 1):
    #     curve = []
    #     factor = 1 + i * increment
    #     for q, h in points:
    #         q_new = q * factor
    #         h_new = h * factor**2
    #         curve.append((q_new, h_new))
    #     curves.append(curve)
    # return curves


@dataclasses.dataclass
class OperatingPoint:
    flow_rate: float
    head: float
    efficiency: float

    def compute_power_consumption(self) -> float:
        return 1000.0 * 9.81 * self.head * self.flow_rate / self.efficiency


@dataclasses.dataclass
class Curve:
    a: float
    b: float
    c: float
    definition: Callable[[float, float, float, float], float]

    def __call__(self, x: float) -> float:
        return self.definition(self.a, self.b, self.c, x)

    def get_points(self) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        x_max = scipy.optimize.root_scalar(lambda x: self(x), bracket=[1e-4, 10]).root
        x = np.linspace(0, x_max, 50)
        y = self(x)
        return x, y

    def plot(self, ax: plt.Axes | None = None) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        x, y = self.get_points()
        ax.plot(x, y)


@dataclasses.dataclass
class PumpCurve:
    name: str
    efficiency_curve: Curve
    head_flow_rate_curve: Curve
    best_op: OperatingPoint

    @classmethod
    def from_points(
        cls,
        name: str,
        head_flow_points: list[tuple[float, float]],
        best_op: OperatingPoint,
    ) -> Self:
        head_flow_curve = Curve(
            *get_pump_coefficients(head_flow_points, head_flow_rate_curve_definition),
            head_flow_rate_curve_definition,
        )
        efficiency_curve = Curve(
            *get_efficiency_coefficients(best_op.flow_rate, best_op.efficiency, 0.1),
            efficiency_curve_definition,
        )

    @property
    def zero_head_flow_rate(self) -> float:
        return (self.a / self.b) ** (1 / self.c)

    @property
    def zero_flow_head(self) -> float:
        return (4.0 / 3.0) * self.h_bep

    def get_h(self, q: float) -> float:
        return self.a - self.b * q**self.c

    def get_efficiency(self, q: float) -> float:
        return max(self.n_max / self.q_bep * (2 - q / self.q_bep) * q, 0.05)

    def get_flow_rate_at_efficiency(self, n: float) -> tuple[float, float]:
        root = self.q_bep * np.sqrt(1 - n / self.n_max)
        return self.q_bep - root, self.q_bep + root

    def get_max_power_consumption(self) -> float:
        # we only allow a efficiency of minimum 0.05. Therefore to compute the max
        # power consumption we use this efficiency and compute the flow rate and
        # head at this point.
        q = max(self.get_flow_rate_at_efficiency(0.05))
        h = self.get_h(q)
        return 1000.0 * 9.81 * h * q / 0.05

    def get_min_power_consumption(self) -> float:
        q = min(self.get_flow_rate_at_efficiency(0.05))
        h = self.get_h(q)
        return 1000.0 * 9.81 * h * q / 0.05

    def get_power_consumption(self, q: float) -> float:
        if q < 0 + 1e-6:
            return self.get_min_power_consumption()
        if q > self.zero_head_flow_rate - 1e-6:
            return self.get_max_power_consumption()
        return 1000.0 * 9.81 * self.get_h(q) * q / self.get_efficiency(q)
