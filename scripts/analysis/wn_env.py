import itertools
import pathlib as pl
import time

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.common as co
import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv

NETWORK_PATH = co.NETWORK_DIR / "water_sensor_network_1.inp"
NETWORK_PATH = co.NETWORK_DIR / "ctown.inp"
NETWORK_PATH = co.NETWORK_DIR / "anytown.inp"


if __name__ == "__main__":
    wn = wntr.network.WaterNetworkModel(NETWORK_PATH)
    sim = wntr.sim.WNTRSimulator(wn)
    wn.options.hydraulic.demand_model = "PDD"
    time_step = 3600
    for log_step in range(10):
        start_time = time.time()
        print("Log step:", log_step)
        wn.options.time.duration = log_step * time_step
        wn.options.time.hydraulic_timestep = time_step
        wn.options.time.report_timestep = time_step
        sim.run_sim()
        print("Time:", time.time() - start_time)
