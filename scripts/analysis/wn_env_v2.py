import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter_v2
from major_minor_wds.environment.wn_env_v2 import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

PLOT_DIR = ROOT_DIR / "plots"

NETWORK_PATH = NETWORK_DIR / "Net1.inp"
NETWORK_PATH = NETWORK_DIR / "CTOWN.inp"

BASE_PUMP_CURVE = {
    "8": [(0, 70), (60 / 1_000, 50), (100 / 1_000, 30)],
    "9": [(0, 90), (30 / 1_000, 70), (50 / 1_000, 30)],
    "10": [(0, 120), (30 / 1_000, 110), (70 / 1_000, 30)],
    "11": [(0, 90), (30 / 1_000, 50), (40 / 1_000, 10)],
}

PUMP_CURVE_MAPPING = {
    "PU1": BASE_PUMP_CURVE["8"],
    "PU2": BASE_PUMP_CURVE["8"],
    "PU3": BASE_PUMP_CURVE["8"],
    "PU4": BASE_PUMP_CURVE["9"],
    "PU5": BASE_PUMP_CURVE["9"],
    "PU6": BASE_PUMP_CURVE["10"],
    "PU7": BASE_PUMP_CURVE["10"],
    "PU8": BASE_PUMP_CURVE["9"],
    "PU9": BASE_PUMP_CURVE["9"],
    "PU10": BASE_PUMP_CURVE["11"],
    "PU11": BASE_PUMP_CURVE["11"],
}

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
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH, PUMP_CURVE_MAPPING)
    total_power = []
    stop_time = 24 * 3600 * 1
    demand = 0.0005
    curve = [5] * 11
    tank_status = [1] * 7
    wn_env.set_init_level_ratio_for_tanks([1] * 7)
    while stop_time >= wn_env.time:
        print(wn_env.time)
        wn_env.step(np.full((388,), demand), (curve, tank_status), 3600)

    plotter = major_minor_wds.plotter_v2.ResultPlotter(wn_env)
    plotter.plot_tank_filled_ratio()
    plotter.plot_tank_level()
