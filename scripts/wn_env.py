import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr
import wntr.metrics.economic
from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

NETWORK_PATH = NETWORK_DIR / "Net1.inp"

THRESHOLD_MIN = 33.528
THRESHOLD_MAX = 42.672


def plot_results(wn_env: WaterNetworkEnv):
    # # Plot tank level and pressure
    fig, axs = plt.subplots(2, 1)

    axs[0].plot(
        [
            x.node["pressure"][wn_env.tank.name].index[-1] / 3600
            for x in wn_env.recorder.network_results
        ],
        [
            x.node["pressure"][wn_env.tank.name].iloc[-1]
            for x in wn_env.recorder.network_results
        ],
    )
    axs[0].set_ylabel("TANK LEVEL in $m$")
    axs[0].set_xlabel("TIME in $h$")
    axs[0].set_xlim(0, wn_env.time + 1)

    # axs[1].plot(
    #     [
    #         x.node["demand"]["10"].index[-1] / 3600
    #         for x in wn_env.recorder.network_results
    #     ],
    #     total_power,
    # )
    # axs[1].set_xlabel("Time (h)")
    # axs[1].set_ylabel("Total Power Consumption (W)")
    # axs[1].set_xlim(0, wn_env.time + 1)
    plt.show()

    # Plot desired demand and actual demand
    fig = plt.figure()
    for junction in wn_env.junctions:
        plt.plot(
            [
                x.node["demand"][junction.name].index[-1] / 3600
                for x in wn_env.recorder.network_results
            ],
            [
                x.node["demand"][junction.name].to_numpy()[0]
                for x in wn_env.recorder.network_results
            ],
            label=junction.name,
        )
    plt.plot(
        [
            x.node["demand"]["10"].index[-1] / 3600
            for x in wn_env.recorder.network_results
        ],
        [demand["10"].to_numpy()[0] for demand in wn_env.recorder.expected_demand],
        label="Desired Demand",
    )
    plt.xlabel("Time (h)")
    plt.ylabel("Demand (m^3/s)")
    plt.legend()
    plt.show()

    # plot pump operation point
    fig, ax = plt.subplots()
    plt.scatter(
        [
            wn_env.recorder.get_operation_point_of_pump(wn_env.pump, i)[0]
            for i in range(wn_env.log_step)
        ],
        [
            wn_env.recorder.get_operation_point_of_pump(wn_env.pump, i)[1]
            for i in range(wn_env.log_step)
        ],
    )
    for i in range(1, 10):
        wn_env.pump.pump_curve_name = str(i)
        wntr.graphics.plot_pump_curve(wn_env.pump, ax=ax)
    plt.show()


if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH)
    # wn_env.plot_network()
    # wn_env.plot_pump_curve()
    total_power = []

    for _ in range(24):
        obs, r = wn_env.step(np.full((9,), 0.02), [1, 1])
        print(f"Reward: {r} ")
        total_power.append(wn_env.compute_total_power_consumption())
        print(wn_env.compute_total_power_consumption())
        print(wn_env.sum_of_differences_between_demand_and_expected_demand())
    plot_results(wn_env)

    wn_env.reset()
    total_power = []
    for _ in range(24):
        obs, r = wn_env.step(np.full((9,), 0.02), [1, 1])
        print(f"Reward: {r} ")
        total_power.append(wn_env.compute_total_power_consumption())
        print(wn_env.compute_total_power_consumption())
        print(wn_env.sum_of_differences_between_demand_and_expected_demand())
    plot_results(wn_env)
