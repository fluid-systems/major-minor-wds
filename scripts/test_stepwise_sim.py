import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr
import wntr.network.controls as controls

# plt.style.use("./FST.mplstyle")

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"
PLOTS_DIR = DATA_DIR / "plots"


def run_epa_sim(wn: wntr.network, t: int):
    wn.options.hydraulic.required_pressure = 0.1  # 0.1 m
    wn.options.hydraulic.minimum_pressure = 0  # 0 m
    wn.options.hydraulic.pressure_exponent = 0.5

    wn.options.time.duration = t * 3600  #
    wn.options.time.hydraulic_timestep = 3600  # 1s
    wn.options.time.report_timestep = 3600  # 1s

    wn.options.hydraulic.demand_model = "PDD"
    network_setup = wntr.sim.EpanetSimulator(wn)
    network_results = network_setup.run_sim()

    return network_results


def run_wntr_sim(wn: wntr.network.WaterNetworkModel, t: int):
    wn.options.hydraulic.required_pressure = 3  # 0.1 m
    wn.options.hydraulic.minimum_pressure = 0  # 0 m
    wn.options.hydraulic.pressure_exponent = 0.5

    wn.options.time.duration = t * 3600  #
    wn.options.time.hydraulic_timestep = 3600  # 1s
    wn.options.time.report_timestep = 3600  # 1s

    wn.options.hydraulic.demand_model = "PDD"
    network_setup = wntr.sim.WNTRSimulator(wn)
    network_results = network_setup.run_sim()

    return network_results


file = NETWORK_DIR / "Net1.inp"
wn = wntr.network.WaterNetworkModel(file)

pump_name = wn.pump_name_list[0]
tank_name = wn.tank_name_list[0]
for name in wn.control_name_list:
    wn.remove_control(name)

pump = wn.get_link(pump_name)
curve1 = pump.get_pump_curve()
curve1_points = curve1.points[0]
for i in range(1, 9):
    wn.add_curve(
        name=str(i + 1),
        curve_type="HEAD",
        xy_tuples_list=[
            (curve1_points[0] * (1 - i / 10), curve1_points[1] * (1 - i / 10) ** 2)
        ],
    )
    print(wn.get_curve(str(i + 1)))

open_pump = controls.ControlAction(wn.get_link(pump_name), "status", 1)
close_pump = controls.ControlAction(wn.get_link(pump_name), "status", 0)

open_tank = controls.ControlAction(wn.get_link("110"), "status", 1)
close_tank = controls.ControlAction(wn.get_link("110"), "status", 0)

threshold_min = 33.528
threshold_max = 42.672

results = []
used_pump_curves = []
t = 1


while t < 49:
    network_results = run_wntr_sim(wn, t)
    results.append(network_results)
    tank_level = network_results.node["pressure"][tank_name].iloc[-1]
    if tank_level > threshold_max:
        close_pump.run_control_action()
    elif tank_level < threshold_min:
        open_pump.run_control_action()

    min_current_pressure = min(
        network_results.node["pressure"]
        .loc[:, network_results.node["pressure"].columns != "9"]
        .iloc[-1]
    )
    # if min_current_pressure <= wn.options.hydraulic.required_pressure * 1.2:
    #     if wn.get_link(pump_name).pump_curve_name == "1":
    #         pass
    #     else:
    #         increase_pump_speed = controls.ControlAction(
    #             wn.get_link(pump_name),
    #             "pump_curve_name",
    #             str(int(wn.get_link(pump_name).pump_curve_name) - 1),
    #         )
    #         increase_pump_speed.run_control_action()
    # elif min_current_pressure >= wn.options.hydraulic.required_pressure * 1.5:
    #     if wn.get_link(pump_name).pump_curve_name == "9":
    #         pass
    #     else:
    #         decrease_pump_speed = controls.ControlAction(
    #             wn.get_link(pump_name),
    #             "pump_curve_name",
    #             str(int(wn.get_link(pump_name).pump_curve_name) + 1),
    #         )
    #         decrease_pump_speed.run_control_action()
    # used_pump_curves.append(wn.get_link(pump_name).pump_curve_name)
    t += 1


# Plot pump head and flow
fig, axs = plt.subplots(1, 2)

axs[0].scatter(
    [x.link["flowrate"][pump_name].index[-1] / 3600 for x in results],
    [x.link["flowrate"][pump_name].iloc[-1] for x in results],
)
axs[0].set_ylabel("VOLUMENSTROM $Q$ in $m^3/s$")
axs[0].set_xlabel("ZEIT in $h$")
axs[0].set_xlim(0, t + 1)

axs[1].scatter(
    [x.link["flowrate"][pump_name].index[-1] / 3600 for x in results],
    np.subtract(
        [
            x.node["head"][wn.get_link(pump_name).end_node_name].iloc[-1]
            for x in results
        ],
        [
            x.node["head"][wn.get_link(pump_name).start_node_name].iloc[-1]
            for x in results
        ],
    ),
)
axs[1].set_ylabel("DRUCKERHÖHUNG $h$ in $m$")
axs[1].set_xlabel("ZEIT in $h$")
axs[1].set_xlim(0, t + 1)
plt.tight_layout()
# plt.savefig(PLOTS_DIR / "pump_data")
plt.show()

# Plot pump status and speed
fig, axs = plt.subplots(1, 2)

axs[0].plot(
    [x.link["status"][pump_name].index[-1] / 3600 for x in results],
    [x.link["status"][pump_name].iloc[-1] for x in results],
)
axs[0].set_ylabel("PUMP STATUS on/off")
axs[0].set_xlabel("TIME in $h$")
axs[0].set_ylim(0, 1.1)
axs[0].set_xlim(0, t + 1)

try:
    axs[1].scatter(
        [x.link["flowrate"][pump_name].index[-1] / 3600 for x in results],
        [1 - (x - 1) / 10 for x in list(map(int, used_pump_curves))],
    )
except ValueError:
    axs[1].scatter(
        [x.link["flowrate"][pump_name].index[-1] / 3600 for x in results],
        ["1"] * len([x.link["flowrate"][pump_name].index[-1] / 3600 for x in results]),
    )
axs[1].set_ylabel("PUMP SPEED in $\%$")
axs[1].set_xlabel("TIME in $h$")
axs[1].set_ylim(0, 1.1)
axs[1].set_xlim(0, t + 1)
plt.tight_layout()
# plt.savefig(PLOTS_DIR / "pump_status")
plt.show()

# Plot tank level and pressure
fig, axs = plt.subplots(1, 2)

axs[0].plot(
    [x.node["pressure"][tank_name].index[-1] / 3600 for x in results],
    [x.node["pressure"][tank_name].iloc[-1] for x in results],
)
axs[0].set_ylabel("TANK LEVEL in $m$")
axs[0].set_xlabel("TIME in $h$")
# axs[0].set_ylim(0, 1.1)
axs[0].set_xlim(0, t + 1)


axs[1].scatter(
    [x.node["pressure"][pump_name].index[-1] / 3600 for x in results],
    [
        min(x.node["pressure"].loc[:, x.node["pressure"].columns != "9"].iloc[-1])
        for x in results
    ],
)
axs[1].plot(
    [x.node["pressure"][pump_name].index[-1] / 3600 for x in results],
    [wn.options.hydraulic.required_pressure]
    * len([x.node["pressure"][pump_name].index[-1] / 3600 for x in results]),
)
axs[1].set_ylabel("MINIMUM NODE PRESSURE in $m$")
axs[1].set_xlabel("TIME in $h$")
# axs[1].set_ylim(0, 1.1)
axs[1].set_xlim(0, t + 1)
plt.tight_layout()
# plt.savefig(PLOTS_DIR / "network_pressure")
plt.show()

# Plot demand
fig = plt.figure()
plt.scatter(
    [x.node["demand"][pump_name].index[-1] / 3600 for x in results],
    [x.node["demand"][pump_name].iloc[-1] for x in results],
    facecolors="white",
)
plt.plot(
    [
        x / 3600
        for x in list(wntr.metrics.hydraulic.expected_demand(wn).sum(axis=1).index)
    ],
    wntr.metrics.hydraulic.expected_demand(wn).sum(axis=1),
)
plt.tight_layout()
# plt.savefig(PLOTS_DIR / "water_supply")
plt.show()
