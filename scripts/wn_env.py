import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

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
    total_power = []
    stop_time = 24 * 3600 * 7
    water_used = []
    while stop_time >= wn_env.time:
        wn_env.step(np.full((9,), 0.01), [1, 1], 3600)
        water_used.append(wn_env.get_water_used_state())

    print("Plotting")
    plotter = major_minor_wds.plotter.ResultPlotter(wn_env)
    plotter.plot_daily_water_usage()
    plotter.plot_water_usage()
    plotter.plot_expected_demand("10")
    plotter.plot_tank_level()
    plotter.plot_efficiency_curves_with_op()
    plotter.plot_pump_curves_with_op()
