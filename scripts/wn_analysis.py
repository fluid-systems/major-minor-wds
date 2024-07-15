import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

PLOT_DIR = ROOT_DIR / "plots"

NETWORK_PATH = NETWORK_DIR / "Net1.inp"

THRESHOLD_MIN = 33.528
THRESHOLD_MAX = 42.672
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


if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH, pump_points)
    demands = np.arange(0, 0.011, 0.001)
    demands = [0.008]
    curves = range(1, 0, -1)
    tank_filled_ratio = np.arange(0, 1.1, 0.1)
    tank_filled_ratio = [0.4, 0.5, 0.6]
    tank_status = [1]
    parameters = itertools.product(curves, demands, tank_status, tank_filled_ratio)
    i = 1
    for curve, demand, t_status, t_filled_ratio in parameters:
        print(
            f"curve: {curve}, demand: {demand}, tank_status: {t_status}, tank_filled_ratio: {t_filled_ratio}"
        )
        wn_env.set_init_tank_level_ratio(t_filled_ratio)
        wn_env.step(np.full((9,), demand), [curve, t_status], 3600)
        print(wn_env.get_pump_power_consumption(i))
        wn_env.reset(reset_recorder=False)
        i += 1

    plotter = major_minor_wds.plotter.ResultPlotter(wn_env)
    plotter.plot_power_consumption()
    plotter.plot_efficiency_curves_with_op()
    plotter.plot_pump_curves_with_op()
    plotter.plot_tank_level()
