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

# if __name__ == "__main__":
#     wn_env = WaterNetworkEnv.from_file(NETWORK_PATH, pump_points)
#     total_power = []
#     stop_time = 24 * 3600 * 7
#     curves = [0, 1, 2, 3]
#     while stop_time >= wn_env.time:
#         curve = curves[wn_env.time // 3600 % 4]
#         wn_env.step(np.full((9,), 0.01), [curve, 1], 3600)
#         flow_rate = wn_env.recorder.get_flow_rate("9", wn_env.log_step)

if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH, pump_points)
    total_power = []
    stop_time = 24 * 3600 * 2
    water_used = []
    demands = np.arange(0, 0.011, 0.001)
    demands = [0.02]
    curves = range(10, -1, -1)
    curves = range(0, 11)
    tank_status = [1, 0]
    parameters = itertools.product(tank_status, curves, demands)
    parameters = [
        (1, 5, 0.01),
        (1, 5, 0.02),
        (0, 5, 0.02),
        (0, 5, 0.02),
        (0, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.02),
        (1, 5, 0.00),
        (1, 5, 0.00),
    ]
    for t_status, curve, demand in parameters:
        print(demand, curve, t_status)
        wn_env.step(np.full((9,), demand), [curve, t_status], 3600)

    plotter = major_minor_wds.plotter.ResultPlotter(wn_env)
    plotter.plot_all(ROOT_DIR / "plots")
