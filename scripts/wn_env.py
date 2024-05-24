import dataclasses
import pathlib as pl
from typing import Any, Self, Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wntr
import wntr.metrics.economic
import wntr.network.controls as controls


from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

NETWORK_PATH = NETWORK_DIR / "Net1.inp"

THRESHOLD_MIN = 33.528
THRESHOLD_MAX = 42.672

if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH)
    # wn_env.plot_network()
    # wn_env.plot_pump_curve()
    total_power = []
    for _ in range(48):
        obs, r = wn_env.step(np.full((9,), 0.02), [1, 1])
        print(f"Reward: {r} ")
        total_power.append(wn_env.compute_total_power_consumption())
        print(wn_env.compute_total_power_consumption())
        print(wn_env.sum_of_differences_between_demand_and_expected_demand())

# # Plot pump head and flow
# fig, axs = plt.subplots(1, 2)

# axs[0].scatter(
#     [
#         x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     [
#         x.link["flowrate"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.recorder.network_results
#     ],
# )
# axs[0].set_ylabel("VOLUMENSTROM $Q$ in $m^3/s$")
# axs[0].set_xlabel("ZEIT in $h$")
# axs[0].set_xlim(0, wn_env.time + 1)

# axs[1].scatter(
#     [
#         x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     np.subtract(
#         [
#             x.node["head"][wn_env.wn.get_link(wn_env.pump.name).end_node_name].iloc[-1]
#             for x in wn_env.recorder.network_results
#         ],
#         [
#             x.node["head"][wn_env.wn.get_link(wn_env.pump.name).start_node_name].iloc[
#                 -1
#             ]
#             for x in wn_env.recorder.network_results
#         ],
#     ),
# )
# axs[1].set_ylabel("DRUCKERHÖHUNG $h$ in $m$")
# axs[1].set_xlabel("ZEIT in $h$")
# axs[1].set_xlim(0, wn_env.time + 1)
# plt.tight_layout()
# # plt.savefig(PLOTS_DIR / "pump_data")
# plt.show()

# # Plot pump status and speed
# fig, axs = plt.subplots(1, 2)

# axs[0].plot(
#     [
#         x.link["status"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     [
#         x.link["status"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.recorder.network_results
#     ],
# )
# axs[0].set_ylabel("PUMP STATUS on/off")
# axs[0].set_xlabel("TIME in $h$")
# axs[0].set_ylim(0, 1.1)
# axs[0].set_xlim(0, wn_env.time + 1)

# try:
#     axs[1].scatter(
#         [
#             x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#             for x in wn_env.recorder.network_results
#         ],
#         [1 - (x - 1) / 10 for x in list(map(int, []))],
#     )
# except ValueError:
#     axs[1].scatter(
#         [
#             x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#             for x in wn_env.recorder.network_results
#         ],
#         ["1"]
#         * len(
#             [
#                 x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#                 for x in wn_env.recorder.network_results
#             ]
#         ),
#     )
# axs[1].set_ylabel("PUMP SPEED in $\%$")
# axs[1].set_xlabel("TIME in $h$")
# axs[1].set_ylim(0, 1.1)
# axs[1].set_xlim(0, wn_env.time + 1)
# plt.tight_layout()
# # plt.savefig(PLOTS_DIR / "pump_status")
# plt.show()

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
# axs[0].set_ylim(0, 1.1)
axs[0].set_xlim(0, wn_env.time + 1)

axs[1].plot(
    [x.node["demand"]["10"].index[-1] / 3600 for x in wn_env.recorder.network_results],
    total_power,
)
axs[1].set_xlabel("Time (h)")
axs[1].set_ylabel("Total Power Consumption (W)")
axs[1].set_xlim(0, wn_env.time + 1)
plt.show()

# axs[1].scatter(
#     [
#         x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     [
#         min(x.node["pressure"].loc[:, x.node["pressure"].columns != "9"].iloc[-1])
#         for x in wn_env.recorder.network_results
#     ],
# )
# axs[1].plot(
#     [
#         x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     [wn_env.wn.options.hydraulic.required_pressure]
#     * len(
#         [
#             x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#             for x in wn_env.recorder.network_results
#         ]
#     ),
# )
# axs[1].set_ylabel("MINIMUM NODE PRESSURE in $m$")
# axs[1].set_xlabel("TIME in $h$")
# # axs[1].set_ylim(0, 1.1)
# axs[1].set_xlim(0, wn_env.time + 1)
# plt.tight_layout()
# # plt.savefig(PLOTS_DIR / "network_pressure")
# plt.show()

# # Plot demand
# fig = plt.figure()
# plt.scatter(
#     [
#         x.node["demand"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.recorder.network_results
#     ],
#     [
#         x.node["demand"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.recorder.network_results
#     ],
#     facecolors="white",
# )
# plt.plot(
#     [
#         x / 3600
#         for x in list(
#             wntr.metrics.hydraulic.expected_demand(wn_env.wn).sum(axis=1).index
#         )
#     ],
#     wntr.metrics.hydraulic.expected_demand(wn_env.wn).sum(axis=1),
# )
# plt.tight_layout()
# # plt.savefig(PLOTS_DIR / "water_supply")
# plt.show()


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
    [x.node["demand"]["10"].index[-1] / 3600 for x in wn_env.recorder.network_results],
    [demand["10"].to_numpy()[0] for demand in wn_env.recorder.expected_demand],
    label="Desired Demand",
)
plt.xlabel("Time (h)")
plt.ylabel("Demand (m^3/s)")
plt.legend()
plt.show()

# plot pump operation point
fig, ax = plt.subplots()
dh = wn_env.wn.get_node("9").head - wn_env.wn.get_node("10").elevation
plt.scatter(
    [x.link["flowrate"]["9"].iloc[0] for x in wn_env.recorder.network_results],
    [
        (x.node["pressure"]["10"].to_numpy() - x.node["pressure"]["9"].to_numpy())[0]
        - dh
        for x in wn_env.recorder.network_results
    ],
)
for i in range(1, 10):
    wn_env.pump.pump_curve_name = str(i)
    wntr.graphics.plot_pump_curve(wn_env.pump, ax=ax)
plt.show()
