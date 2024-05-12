import dataclasses
import pathlib as pl
from typing import Any, Self, Literal

import numpy as np
import matplotlib.pyplot as plt
import wntr
import wntr.network.controls as controls

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

NETWORK_PATH = NETWORK_DIR / "Net1.inp"

THRESHOLD_MIN = 33.528
THRESHOLD_MAX = 42.672


@dataclasses.dataclass
class Results:
    network_results: list[wntr.sim.SimulationResults] = dataclasses.field(
        default_factory=list
    )
    demand: list[float] = dataclasses.field(default_factory=list)

    def add(self, network_result) -> None:
        self.network_results.append(network_result)

    def get_current_tank_level(self, tank_name: str) -> float:
        return self.network_results[-1].node["pressure"][tank_name].iloc[-1]


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel
    results: Results
    time: int = 0

    @property
    def pump(self) -> wntr.network.elements.HeadPump:
        return self.wn.get_link(self.wn.pump_name_list[0])

    @property
    def tank(self) -> wntr.network.elements.Tank:
        return self.wn.get_node(self.wn.tank_name_list[0])

    @classmethod
    def from_file(cls, wn_path: pl.Path) -> Self:
        wn = wntr.network.WaterNetworkModel(wn_path)
        for name in wn.control_name_list:
            wn.remove_control(name)
        pump: wntr.network.elements.HeadPump = wn.get_link(wn.pump_name_list[0])
        curve1 = pump.get_pump_curve()
        curve1_points = curve1.points[0]
        for i in range(1, 9):
            wn.add_curve(
                name=str(i + 1),
                curve_type="HEAD",
                xy_tuples_list=[
                    (
                        curve1_points[0] * (1 - i / 10),
                        curve1_points[1] * (1 - i / 10) ** 2,
                    )
                ],
            )
        return cls(wn, Results())

    def get_obervation(self) -> Any: ...

    def plot_network(self) -> None:
        wntr.graphics.plot_network(
            self.wn, title="Network", node_labels=True, link_labels=True
        )
        plt.show()

    def plot_pump_curve(self) -> None:
        fig, ax = plt.subplots()
        for i in range(1, 10):
            self.pump.pump_curve_name = str(i)
            wntr.graphics.plot_pump_curve(self.pump, ax=ax)
        plt.show()

    def set_desired_demand(self, junction: wntr.network.Junction, value: float) -> None:
        junction.demand_timeseries_list.clear()
        junction.demand_timeseries_list.append(
            wntr.network.elements.TimeSeries(
                base=value, model=wntr.network.elements.Registry(self.wn)
            )
        )

    def set_pump_speed(
        self, pump: wntr.network.elements.HeadPump, pump_curve: int
    ) -> None:
        pump.pump_curve_name = str(pump_curve)
        # pump.initial_status = 1

    def set_tank_state(
        self, tank: wntr.network.elements.Tank, state: Literal[0, 1]
    ) -> None: ...

    def get_tank_state(self, tank: wntr.network.elements.Tank) -> float:
        return self.results.network_results[-1].node["tank_level"][tank.name].iloc[-1]

    def get_pump_state(self, pump: wntr.network.elements.HeadPump) -> float: ...

    def do_step(self) -> None:
        self.wn.options.hydraulic.required_pressure = 3  # 0.1 m
        self.wn.options.hydraulic.minimum_pressure = 0  # 0 m
        self.wn.options.hydraulic.pressure_exponent = 0.5

        self.wn.options.time.duration = self.time * 3600  #
        self.wn.options.time.hydraulic_timestep = 3600  # 1 h
        self.wn.options.time.report_timestep = 3600  # 1 h

        self.wn.options.hydraulic.demand_model = "PDD"
        network_setup = wntr.sim.WNTRSimulator(self.wn)
        network_results = network_setup.run_sim()
        self.time += 1
        self.results.add(network_results)

    def compute_power_consumption(self) -> float: ...

    def apply_actions(self, major_actions, minor_actions) -> None:
        curve_name = self.time % 9 + 1
        self.set_pump_speed(self.pump, curve_name)
        junction = self.wn.get_node("10")

        demand = (self.time % 10 + 1) / 100
        self.results.demand.append(demand)
        self.set_desired_demand(junction, demand)

    def set_control(self, link_name: str, status: int) -> None: ...

    def get_state(self, name: str) -> Any: ...


if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(NETWORK_PATH)
    # wn_env.plot_network()
    wn_env.plot_pump_curve()
    for _ in range(48):
        wn_env.apply_actions(None, None)
        wn_env.do_step()

# # Plot pump head and flow
# fig, axs = plt.subplots(1, 2)

# axs[0].scatter(
#     [
#         x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.results.network_results
#     ],
#     [
#         x.link["flowrate"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.results.network_results
#     ],
# )
# axs[0].set_ylabel("VOLUMENSTROM $Q$ in $m^3/s$")
# axs[0].set_xlabel("ZEIT in $h$")
# axs[0].set_xlim(0, wn_env.time + 1)

# axs[1].scatter(
#     [
#         x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.results.network_results
#     ],
#     np.subtract(
#         [
#             x.node["head"][wn_env.wn.get_link(wn_env.pump.name).end_node_name].iloc[-1]
#             for x in wn_env.results.network_results
#         ],
#         [
#             x.node["head"][wn_env.wn.get_link(wn_env.pump.name).start_node_name].iloc[
#                 -1
#             ]
#             for x in wn_env.results.network_results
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
#         for x in wn_env.results.network_results
#     ],
#     [
#         x.link["status"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.results.network_results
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
#             for x in wn_env.results.network_results
#         ],
#         [1 - (x - 1) / 10 for x in list(map(int, []))],
#     )
# except ValueError:
#     axs[1].scatter(
#         [
#             x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#             for x in wn_env.results.network_results
#         ],
#         ["1"]
#         * len(
#             [
#                 x.link["flowrate"][wn_env.pump.name].index[-1] / 3600
#                 for x in wn_env.results.network_results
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
# fig, axs = plt.subplots(1, 2)

# axs[0].plot(
#     [
#         x.node["pressure"][wn_env.tank.name].index[-1] / 3600
#         for x in wn_env.results.network_results
#     ],
#     [
#         x.node["pressure"][wn_env.tank.name].iloc[-1]
#         for x in wn_env.results.network_results
#     ],
# )
# axs[0].set_ylabel("TANK LEVEL in $m$")
# axs[0].set_xlabel("TIME in $h$")
# # axs[0].set_ylim(0, 1.1)
# axs[0].set_xlim(0, wn_env.time + 1)


# axs[1].scatter(
#     [
#         x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.results.network_results
#     ],
#     [
#         min(x.node["pressure"].loc[:, x.node["pressure"].columns != "9"].iloc[-1])
#         for x in wn_env.results.network_results
#     ],
# )
# axs[1].plot(
#     [
#         x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#         for x in wn_env.results.network_results
#     ],
#     [wn_env.wn.options.hydraulic.required_pressure]
#     * len(
#         [
#             x.node["pressure"][wn_env.pump.name].index[-1] / 3600
#             for x in wn_env.results.network_results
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
#         for x in wn_env.results.network_results
#     ],
#     [
#         x.node["demand"][wn_env.pump.name].iloc[-1]
#         for x in wn_env.results.network_results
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
plt.plot(
    [x.node["demand"]["10"].index[-1] / 3600 for x in wn_env.results.network_results],
    [x.node["demand"]["10"].to_numpy()[0] for x in wn_env.results.network_results],
    label="Actual Demand",
)
plt.plot(
    [x.node["demand"]["10"].index[-1] / 3600 for x in wn_env.results.network_results],
    wn_env.results.demand,
    label="Desired Demand",
)
plt.xlabel("Time (h)")
plt.ylabel("Demand (m^3/s)")
plt.legend()
plt.tight_layout()
plt.show()
