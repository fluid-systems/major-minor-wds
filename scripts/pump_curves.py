import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize
import wntr

import major_minor_wds.common as co

pump_points = [
    (0.05, 21.56),
    (0.07, 42.26),
    (0.08, 55.20),
    (0.09, 69.85),
    (0.095, 77.83),
    (0.1, 86.24),
    (0.105, 95.08),
    (0.11, 104.35),
    (0.115, 114.05),
    (0.12, 124.18),
]


def get_pump_coefficients(q: float, h: float) -> tuple[float, float, float]:
    A = 4 / 3 * h
    B = 1 / 3 * h / q**2
    C = 2
    return A, B, C


def compute_q_max(q: float, h: float) -> float:
    A, B, C = get_pump_coefficients(q, h)
    return (A / B) ** (1 / C)


def compute_curve(q: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    A, B, C = get_pump_coefficients(q, h)
    q_max = compute_q_max(q, h)
    q = np.linspace(0, q_max, 50)
    h = A - B * q**C
    return q, h


def compute_efficiency_curve(q_bep: float, n_max: float, q_max: float) -> float:
    q = np.linspace(0, q_max, 50)
    n = n_max / q_bep * (2 - q / q_bep) * q
    return q, n


def get_n_max(q_bep: float, q_bep_global: float, n_max_global: float) -> float:
    return n_max_global / q_bep_global * (2 - q_bep / q_bep_global) * q_bep


def plot_curves(
    pump_points: list[tuple[float, float]], q_bep_global: float, n_max_global: float
) -> None:
    fig, ax = plt.subplots()
    colors = [
        "red",
        "blue",
        "green",
        "orange",
        "purple",
        "brown",
        "pink",
        "gray",
        "cyan",
        "magenta",
    ]
    for i, (q, h) in enumerate(pump_points):
        color = colors[i % len(colors)]
        ax.plot(*compute_curve(q, h), label=f"({q}, {h})", color=color)
        ax.plot(q, h, "o", color=color)
        ax2 = ax.twinx()
        ax2.set_ylim(0, 1)
        n_max = round(get_n_max(q, q_bep_global, n_max_global), 3)
        ax2.plot(
            *compute_efficiency_curve(q, n_max, compute_q_max(q, h)),
            "--",
            color=color,
        )

    ax.legend()
    ax.grid(True, which="both", linestyle=":", linewidth=0.5)
    plt.show()


def plot_power_usage(
    pump_points: list[tuple[float, float]], q_bep_global: float, n_max_global: float
) -> None:
    fig, ax = plt.subplots()

    for q_bep, h_bep in pump_points:
        q, h = compute_curve(q_bep, h_bep)
        n_max = round(get_n_max(q_bep, q_bep_global, n_max_global), 3)
        _, n = compute_efficiency_curve(q_bep, n_max, compute_q_max(q_bep, h_bep))
        power = 1000 * 9.81 * h * q / n / 1000
        ax.plot(q, power, label=f"({q_bep}, {h_bep})")

    ax.legend()
    plt.xlabel("Flow rate [m³/s]")
    plt.ylabel("Power usage [kW]")
    plt.show()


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


def get_coeff_from_multiple_points_curve(
    points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    q = np.array([point[0] for point in points])
    h = np.array([point[1] for point in points])

    def flow_vs_head_func(Q, a, b, c):
        return a - b * Q**c

    a0 = h[0]
    c0 = np.log((h[0] - h[1]) / (h[0] - h[-1])) / np.log(q[1] / q[-1])
    b0 = (h[0] - h[1]) / (q[1] ** c0)
    coeff, _ = scipy.optimize.curve_fit(flow_vs_head_func, q, h, [a0, b0, c0])

    a = coeff[0]
    b = coeff[1]
    c = coeff[2]

    return a, b, c


def compute_curve_from_multiple_points(
    points: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = get_coeff_from_multiple_points_curve(points)
    q_max = (a / b) ** (1 / c)
    q = np.linspace(0, q_max, 50)
    h = a - b * q**c
    return q, h


if __name__ == "__main__":
    base_pump_curves = [
        [(0, 70), (60 / 1_000, 50), (100 / 1_000, 30)],
        [(0, 90), (30 / 1_000, 70), (50 / 1_000, 30)],
        [(0, 120), (30 / 1_000, 110), (70 / 1_000, 30)],
        [(0, 90), (30 / 1_000, 50), (40 / 1_000, 10)],
    ]
    fig, ax = plt.subplots()
    for base_pump_curve in base_pump_curves[0:1]:
        curves = generate_curve_points_from_base_curve(base_pump_curve, 5, 5, 0.075)
        for curve in curves:
            q, h = compute_curve_from_multiple_points(curve)
            ax.plot(q, h)
    wn = wntr.network.WaterNetworkModel(co.NETWORK_DIR / "CTOWN.inp")
    pump_names = wn.pump_name_list
    print(pump_names)
    for pump_name in pump_names:
        wntr.graphics.plot_pump_curve(wn.get_link(pump_name), ax=ax)
    ax.set_ylim(0, 200)
    plt.show()


# plot_curves(pump_points, q_bep_global=0.095, n_max_global=0.9)
# plot_power_usage(pump_points, q_bep_global=0.095, n_max_global=0.9)
