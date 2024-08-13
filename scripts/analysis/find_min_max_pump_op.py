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

    # for finding min flow rate, the demand should be 0.0 the tank filled to the max
    # and the pump curve should be the lowest
    demand, curve, tank_status, tank_filled_ratio = 0.0, 1, 1, 1
    wn_env.set_init_tank_level_ratio(tank_filled_ratio)
    wn_env.step(np.full((9,), demand), [curve, tank_status], 3600)
    min_flow_rate = min(
        wn_env.recorder.get_flow_rate(wn_env.pump.name, i)
        for i in range(wn_env.log_step)
    )
    wn_env.reset()
    print(f"Min flow rate: {min_flow_rate}")
    # for finding max flow rate, the demand should be the max, the tank should be open
    # and empty
    demand, curve, tank_status, tank_filled_ratio = 0.012, 10, 1, 0
    wn_env.set_init_tank_level_ratio(tank_filled_ratio)
    wn_env.step(np.full((9,), demand), [curve, tank_status], 3600)
    max_flow_rate = max(
        wn_env.recorder.get_flow_rate(wn_env.pump.name, i)
        for i in range(wn_env.log_step)
    )
    wn_env.reset()
    print(f"Max flow rate: {max_flow_rate}")

    demand, curve, tank_status, tank_filled_ratio = 0.0, 10, 0, 0
    curve = int(wn_env.pump_curves.max_speed_curve.name)
    wn_env.set_init_tank_level_ratio(tank_filled_ratio)
    wn_env.step(np.full((9,), demand), [curve, tank_status], 3600)
    max_head = max(
        wn_env.recorder.get_operation_point_of_pump(wn_env.pump, i)[1]
        for i in range(wn_env.log_step)
    )
    wn_env.reset()
    print(f"Max head: {max_head}")

    demand, curve, tank_status, tank_filled_ratio = 0.0, 0, 0, 0
    curve = int(wn_env.pump_curves.max_speed_curve.name)
    wn_env.set_init_tank_level_ratio(tank_filled_ratio)
    wn_env.step(np.full((9,), demand), [curve, tank_status], 3600)
    min_head = min(
        wn_env.recorder.get_operation_point_of_pump(wn_env.pump, i)[1]
        for i in range(wn_env.log_step)
    )
    wn_env.reset()
    print(f"Min head: {min_head}")
