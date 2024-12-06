import dataclasses
from functools import cached_property
from typing import Any, Generic, Protocol, Self, TypeVar

import numpy as np
import numpy.typing as npt
import scipy.optimize
import wntr
from matplotlib import pyplot as plt

import major_minor_wds.config as _config

ArrayOrFloat = TypeVar("ArrayOrFloat", float, npt.NDArray[np.float32])


@dataclasses.dataclass
class OperatingPoint(Generic[ArrayOrFloat]):
    flow_rate: ArrayOrFloat
    head: ArrayOrFloat
    efficiency: ArrayOrFloat

    def compute_power_consumption(self) -> ArrayOrFloat:
        p = 1000.0 * 9.81 * self.head * self.flow_rate / self.efficiency
        if not isinstance(p, np.ndarray):
            return p
        if not np.isnan(p).any():
            return p
        p[0] = p[1]
        return p


class CurveFunction(Protocol):
    def __call__(
        self, q: ArrayOrFloat, a: float, b: float, c: float
    ) -> ArrayOrFloat: ...


def efficiency_curve_definition(
    q: ArrayOrFloat, a: float, b: float, c: float
) -> ArrayOrFloat:
    return a * q**2 + b * q + c


def head_flow_rate_curve_definition(
    q: ArrayOrFloat, a: float, b: float, c: float
) -> ArrayOrFloat:
    return a - b * q**c


def get_pump_coefficients(
    points: list[tuple[float, float]],
    function_definition: CurveFunction,
) -> tuple[float, float, float]:
    if len(points) == 1:
        q, h = points[0]
        a = 4 / 3 * h
        b = 1 / 3 * h / q**2
        c = 2
        return a, b, c

    q = np.array([point[0] for point in points], dtype=np.float32)
    h = np.array([point[1] for point in points], dtype=np.float32)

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
    a = (n_0 - n_bep) / q_bep**2
    b = -2 * a * q_bep
    c = n_0
    return a, b, c


def generate_curve_points_from_base_curve(
    points: list[OperatingPoint[float]],
    n_lower_curves: int,
    n_higher_curves: int,
    increment: float,
) -> list[list[OperatingPoint[float]]]:
    curves = []
    for i in range(-n_lower_curves, n_higher_curves + 1):
        curve = []
        speed_2_to_speed_1 = 1 + i * increment
        for op_1 in points:
            op_2 = get_operating_point_at_different_speed(op_1, speed_2_to_speed_1)
            curve.append(op_2)
        curves.append(curve)
    return curves


def get_ops_from_base_op(
    base_op: OperatingPoint[float],
    n_lower_curves: int,
    n_higher_curves: int,
    increment: float,
) -> list[OperatingPoint[float]]:
    ops: list[OperatingPoint[float]] = []
    for i in range(-n_lower_curves, n_higher_curves + 1):
        speed_2_to_speed_1 = 1 + i * increment
        op_2 = get_operating_point_at_different_speed(base_op, speed_2_to_speed_1)
        ops.append(op_2)
    return ops


def get_efficiency_at_different_speed(
    n_1: float,
    speed_2_to_speed_1: float,
    v: float = 0.5,
    a: float = 0.1,
) -> float:
    if n_1 == 0.0:
        return 0.0
    n_2 = float(1 - (1 - n_1) * v * (1 + (1 / speed_2_to_speed_1) ** a))
    return min(max(n_2, 0), 1)


def get_flow_rate_at_different_speed(q: float, speed_2_to_speed_1: float) -> float:
    return q * speed_2_to_speed_1


def get_head_at_different_speed(h: float, speed_2_to_speed_1: float) -> float:
    return h * speed_2_to_speed_1**2


def get_operating_point_at_different_speed(
    op_1: OperatingPoint[float], speed_2_to_speed_1: float
) -> OperatingPoint[float]:
    q_2 = get_flow_rate_at_different_speed(op_1.flow_rate, speed_2_to_speed_1)
    h_2 = get_head_at_different_speed(op_1.head, speed_2_to_speed_1)
    n_2 = get_efficiency_at_different_speed(op_1.efficiency, speed_2_to_speed_1)
    return OperatingPoint(q_2, h_2, n_2)


@dataclasses.dataclass
class Curve:
    a: float
    b: float
    c: float
    definition: CurveFunction
    x_max: float = 1
    x_min: float = 0

    def __call__(self, x: ArrayOrFloat) -> ArrayOrFloat:
        if isinstance(x, np.ndarray):
            x = np.clip(x, a_min=self.x_min, a_max=self.x_max)
        else:
            x = max(self.x_min, min(self.x_max, x))
        return self.definition(x, self.a, self.b, self.c)

    def get_points(self) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        x = self.get_x_points()
        y = self(x)
        return x, y

    def get_x_points(self) -> npt.NDArray[np.float32]:
        return np.linspace(0, self.x_max, 50)

    def plot(self, ax: plt.Axes | None = None, **kwargs) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        x, y = self.get_points()
        ax.plot(x, y, **kwargs)


@dataclasses.dataclass
class PumpCurve:
    name: str
    head_flow_rate_curve: Curve
    efficiency_curve: Curve
    best_op: OperatingPoint[float]
    q_h_points: list[tuple[float, float]]

    @classmethod
    def from_points(
        cls,
        name: str,
        curve: list[OperatingPoint[float]],
        best_op: OperatingPoint[float],
        zero_op: OperatingPoint[float],
    ) -> Self:
        q_h_points = [(op.flow_rate, op.head) for op in curve]
        a, b, c = get_pump_coefficients(q_h_points, head_flow_rate_curve_definition)
        q_max = (a / b) ** (1 / c)
        head_flow_curve = Curve(a, b, c, head_flow_rate_curve_definition, x_max=q_max)
        efficiency_curve = Curve(
            *get_efficiency_coefficients(
                best_op.flow_rate, best_op.efficiency, zero_op.efficiency
            ),
            efficiency_curve_definition,
            x_max=q_max,
        )
        return cls(
            name=name,
            head_flow_rate_curve=head_flow_curve,
            efficiency_curve=efficiency_curve,
            best_op=best_op,
            q_h_points=q_h_points,
        )

    @property
    def zero_head_flow_rate(self) -> float:
        return float(
            (self.head_flow_rate_curve.a / self.head_flow_rate_curve.b)
            ** (1 / self.head_flow_rate_curve.c)
        )

    @property
    def zero_flow_head(self) -> float:
        return self.head_flow_rate_curve.a

    @cached_property
    def max_power_consumption(self) -> float:
        return self.get_max_power_consumption()

    @cached_property
    def min_power_consumption(self) -> float:
        return self.get_min_power_consumption()

    @property
    def q_bep(self) -> float:
        return self.best_op.flow_rate

    @property
    def h_bep(self) -> float:
        return self.best_op.head

    @property
    def n_bep(self) -> float:
        return self.best_op.efficiency

    def get_max_power_consumption(self) -> float:
        q = np.linspace(0, self.head_flow_rate_curve.x_max, 100)
        p = self.get_power_consumption(q)
        return float(max(p))

    def get_min_power_consumption(self) -> float:
        return 0.0

    def get_efficiency(self, q: ArrayOrFloat) -> ArrayOrFloat:
        return self.efficiency_curve(q)

    def get_power_consumption(self, q: ArrayOrFloat) -> ArrayOrFloat:
        if not isinstance(q, np.ndarray) and q < 0:
            return self.get_max_power_consumption() * 0.1
        n = self.get_efficiency(q)
        if isinstance(n, float) and n == 0.0:
            n = 0.01
        return OperatingPoint(
            q, self.head_flow_rate_curve(q), n
        ).compute_power_consumption()

    def plot_head_flow_rate_curve(
        self, ax: plt.Axes | None = None, with_bep: bool = True, **kwargs
    ) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        self.head_flow_rate_curve.plot(ax, **kwargs)
        if with_bep:
            ax.scatter(self.q_bep, self.h_bep, color="black", marker="x")

    def plot_efficiency_curve(self, ax: plt.Axes | None = None, **kwargs) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        self.efficiency_curve.plot(ax, **kwargs)

    def plot_power_consumption(self, ax: plt.Axes | None = None) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        x = self.head_flow_rate_curve.get_x_points()
        y = self.get_power_consumption(x)
        ax.plot(x, y)

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, PumpCurve):
            return ValueError
        return self.best_op.flow_rate < other.best_op.flow_rate

    def __le__(self, other: Any) -> bool:
        if not isinstance(other, PumpCurve):
            return ValueError
        return self.best_op.flow_rate <= other.best_op.flow_rate


@dataclasses.dataclass
class Pump:
    pump: wntr.network.elements.HeadPump
    pump_curves: dict[str, PumpCurve]

    @classmethod
    def from_pump_config(
        cls,
        pump: wntr.network.elements.HeadPump,
        pump_config: _config.PumpConfig,
    ) -> Self:
        head_flow_rate_curve = Curve(
            *get_pump_coefficients(
                pump_config.base_curve_points, head_flow_rate_curve_definition
            ),
            head_flow_rate_curve_definition,
        )
        efficiency_curve = Curve(
            *get_efficiency_coefficients(
                pump_config.q_bep, pump_config.n_bep, pump_config.n_0
            ),
            efficiency_curve_definition,
        )
        base_curve_ops = [
            OperatingPoint(q, h, efficiency_curve(q))
            for q, h in pump_config.base_curve_points
        ]
        best_op = OperatingPoint(
            pump_config.q_bep,
            head_flow_rate_curve(pump_config.q_bep),
            pump_config.n_bep,
        )
        pump_curve_points = generate_curve_points_from_base_curve(
            base_curve_ops,
            pump_config.n_lower_curves,
            pump_config.n_higher_curves,
            pump_config.increment,
        )
        best_ops = get_ops_from_base_op(
            best_op,
            pump_config.n_lower_curves,
            pump_config.n_higher_curves,
            pump_config.increment,
        )
        zero_ops = get_ops_from_base_op(
            OperatingPoint(0, head_flow_rate_curve(0), efficiency_curve(0)),
            pump_config.n_lower_curves,
            pump_config.n_higher_curves,
            pump_config.increment,
        )
        pump_curves = {
            str(i): PumpCurve.from_points(str(i), curve_points, best_op, zero_op)
            for i, (curve_points, best_op, zero_op) in enumerate(
                zip(pump_curve_points, best_ops, zero_ops, strict=True), start=1
            )
        }
        return cls(pump, pump_curves)

    @property
    def name(self) -> str:
        # TODO why is this necessary?
        assert isinstance(self.pump, wntr.network.elements.HeadPump)
        return self.pump.name

    @property
    def min_speed_curve(self) -> PumpCurve:
        return min(
            self.pump_curves.values(),
            key=lambda pump_curve: pump_curve.best_op.flow_rate,
        )

    @property
    def max_speed_curve(self) -> PumpCurve:
        return max(
            self.pump_curves.values(),
            key=lambda pump_curve: pump_curve.best_op.flow_rate,
        )

    @property
    def max_power_consumption(self) -> float:
        return max(
            pump_curve.max_power_consumption for pump_curve in self.pump_curves.values()
        )

    @property
    def min_power_consumption(self) -> float:
        return min(
            pump_curve.min_power_consumption for pump_curve in self.pump_curves.values()
        )

    @property
    def min_flow_rate(self) -> float:
        return -1.0

    @property
    def max_flow_rate(self) -> float:
        return self.max_speed_curve.head_flow_rate_curve.x_max

    @property
    def min_head(self) -> float:
        return 0.0

    @property
    def max_head(self) -> float:
        return self.max_speed_curve.zero_flow_head

    @property
    def min_efficiency(self) -> float:
        return 0.0

    @property
    def max_efficiency(self) -> float:
        # upper bound foe efficiency not the best efficiency for the pump
        return 1.0

    @property
    def lower_bound(self) -> npt.NDArray[np.float32]:
        return np.array(
            [self.min_flow_rate, self.min_head, self.min_efficiency], dtype=np.float32
        )

    @property
    def upper_bound(self) -> npt.NDArray[np.float32]:
        return np.array(
            [self.max_flow_rate, self.max_head, self.max_efficiency], dtype=np.float32
        )

    def get_best_global_efficiency(self) -> float:
        return max(
            pump_curve.best_op.efficiency for pump_curve in self.pump_curves.values()
        )

    def get_efficiency(self, pump_curve: str, q: float) -> float:
        return self.pump_curves[pump_curve].get_efficiency(q)

    def get_best_pump_curve(self, q: float) -> str:
        return max(
            self.pump_curves.values(),
            key=lambda pump_curve: pump_curve.get_efficiency(q),
        ).name

    def get_power_consumption(self, pump_curve: str, q: float) -> float:
        return self.pump_curves[pump_curve].get_power_consumption(q)


if __name__ == "__main__":
    base_pump_curves = [(0, 120), (30 / 1_000, 110), (70 / 1_000, 30)]
    base_pump_curves = [(0, 70), (0.06, 50), (0.1, 30)]
    base_pump_curves = [(0, 90), (30 / 1_000, 70), (50 / 1_000, 30)]
    base_pump_curves = [(0, 90), (30 / 1_000, 50), (40 / 1_000, 10)]
    base_pump_curves = [(0.095, 77.83)]
    base_pump_curves = [[0, 135.636], [0.0498, 111.252], [0.0921, 36.576]]
    base_pump_curves = [
        [0, 91.44],
        [0.1262, 89],
        [0.252, 82.296],
        [0.3786, 70.104],
        [0.5048, 55.167],
    ]
    base_pump_curves = [[0.6, 300]]

    pump_config = _config.PumpConfig(
        name="1",
        base_curve_points=base_pump_curves,
        q_bep=0.65,
        n_bep=0.8,
        n_0=0.0,
        n_lower_curves=4,
        n_higher_curves=4,
        increment=0.1,
    )
    pump = Pump.from_pump_config(None, pump_config)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for curve in pump.pump_curves.values():
        curve.plot_head_flow_rate_curve(ax)
    plt.show()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for curve in pump.pump_curves.values():
        curve.plot_power_consumption(ax)
    plt.show()
    fig = plt.figure()
    ax = fig.add_subplot(111)
    for curve in pump.pump_curves.values():
        curve.plot_efficiency_curve(ax)
    plt.show()
