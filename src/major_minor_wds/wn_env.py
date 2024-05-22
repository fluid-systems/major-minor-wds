import dataclasses
import pathlib as pl
from typing import Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr
import wntr.metrics.economic


@dataclasses.dataclass
class Results:
    network_results: list[wntr.sim.SimulationResults] = dataclasses.field(
        default_factory=list
    )
    expected_demand: list[pd.DataFrame] = dataclasses.field(default_factory=list)

    @property
    def current_results(self) -> wntr.sim.SimulationResults:
        return self.network_results[-1]

    @property
    def current_flow_rate(self) -> pd.DataFrame:
        return self.current_results.link["flowrate"]

    @property
    def current_pressure(self) -> pd.DataFrame:
        return self.current_results.node["pressure"]

    @property
    def current_demand(self) -> pd.DataFrame:
        return self.current_results.node["demand"]

    @property
    def current_expected_demand(self) -> pd.DataFrame:
        return self.expected_demand[-1]

    def add(self, network_result: wntr.sim.SimulationResults) -> None:
        self.network_results.append(network_result)

    def get_current_tank_level(self, tank_name: str) -> float:
        return self.network_results[-1].node["pressure"][tank_name].iloc[-1]


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel
    results: Results
    time: int = 0

    @property
    def junctions(self) -> list[wntr.network.Junction]:
        return [junction[1] for junction in self.wn.junctions()]

    @property
    def pumps(self) -> list[wntr.network.elements.HeadPump]:
        return [pump[1] for pump in self.wn.pumps()]

    @property
    def tanks(self) -> list[wntr.network.Tank]:
        return [tank[1] for tank in self.wn.tanks()]

    @property
    def pump(self) -> wntr.network.elements.HeadPump:
        return self.wn.get_link(self.wn.pump_name_list[0])

    @property
    def tank(self) -> wntr.network.elements.Tank:
        return self.wn.get_node(self.wn.tank_name_list[0])

    @property
    def tank_pipe(self) -> wntr.network.elements.Pipe:
        return self.wn.get_link("110")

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

    def set_expected_demand(
        self, junction: wntr.network.Junction, expected_demand: float
    ) -> None:
        junction.demand_timeseries_list.clear()
        junction.demand_timeseries_list.append(
            wntr.network.elements.TimeSeries(
                base=expected_demand, model=wntr.network.elements.Registry(self.wn)
            )
        )

    def set_expected_demands(
        self, junctions: list[wntr.network.Junction], expected_demands: list[float]
    ) -> None:
        expected_demand_df = pd.DataFrame(
            data=np.zeros((1, len(junctions))),
            columns=[junction.name for junction in junctions],
            index=pd.Index([self.time * 3600]),
        )
        for junction, expected_demand in zip(junctions, expected_demands, strict=False):
            self.set_expected_demand(junction, expected_demand)
            expected_demand_df[junction.name] = expected_demand
        self.results.expected_demand.append(expected_demand_df)

    def set_pump_speed(
        self, pump: wntr.network.elements.HeadPump, pump_curve: int
    ) -> None:
        pump.pump_curve_name = str(pump_curve)

    def set_pump_status(
        self, pump: wntr.network.elements.HeadPump, status: Literal[0, 1]
    ) -> None:
        open_pump = wntr.network.controls.ControlAction(pump, "status", 1)
        close_pump = wntr.network.controls.ControlAction(pump, "status", 0)
        if status == 0:
            close_pump.run_control_action()
            return
        open_pump.run_control_action()

    def set_tank_status(
        self, tank_pipe: wntr.network.Pipe, status: Literal[0, 1]
    ) -> None:
        open_tank = wntr.network.controls.ControlAction(tank_pipe, "status", 1)
        close_tank = wntr.network.controls.ControlAction(tank_pipe, "status", 0)
        if status == 0:
            close_tank.run_control_action()
            return
        open_tank.run_control_action()

    def do_step(self) -> None:
        self.wn.options.hydraulic.required_pressure = 30  # 5 m
        self.wn.options.hydraulic.minimum_pressure = 5  # 0 m
        self.wn.options.hydraulic.pressure_exponent = 0.5

        self.wn.options.time.duration = self.time * 3600  #
        self.wn.options.time.hydraulic_timestep = 3600  # 1 h
        self.wn.options.time.report_timestep = 3600  # 1 h

        self.wn.options.hydraulic.demand_model = "PDD"
        network_setup = wntr.sim.WNTRSimulator(self.wn)
        network_results = network_setup.run_sim()
        self.time += 1
        self.results.add(network_results)

    def compute_total_power_consumption(self) -> float:
        return (
            wntr.metrics.economic.pump_power(
                self.results.current_flow_rate, self.results.current_pressure, self.wn
            )
            .sum()
            .sum()
        )

    def apply_actions(self, major_actions, minor_actions) -> None:
        curve_name = self.time % 9 + 1
        self.set_pump_status(self.pump, 1)
        self.tank.init_level = 0
        self.set_pump_speed(self.pump, curve_name)
        demand = 0.00006  #
        self.set_expected_demands(self.junctions, [demand] * len(self.junctions))
        tank_pipe_status = 0
        if self.time % 4 == 0:
            tank_pipe_status = 0 if self.tank_pipe.status == 1 else 1
        self.set_tank_status(self.tank_pipe, tank_pipe_status)

    def compute_difference_between_demand_and_expected_demand(self) -> pd.DataFrame:
        return (
            self.results.current_demand[self.wn.junction_name_list]
            - self.results.current_expected_demand
        )

    def sum_of_differences_between_demand_and_expected_demand(self) -> float:
        return self.compute_difference_between_demand_and_expected_demand().sum().sum()
