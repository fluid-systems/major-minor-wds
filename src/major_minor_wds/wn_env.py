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
    water_consumption_of_junctions: list[dict[str, float]] = dataclasses.field(
        default_factory=list
    )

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


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel
    results: Results
    time: int = 0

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
        water_consumption_of_junctions = [
            {junction[0]: 0 for junction in wn.junctions()}
        ]
        return cls(
            wn, Results(water_consumption_of_junctions=water_consumption_of_junctions)
        )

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

    @property
    def last_minor_states(self) -> np.ndarray:
        ...

    @property
    def last_major_states(self) -> np.ndarray:
        ...

    @property
    def current_minor_states(self) -> np.ndarray:
        return np.array(
            [
                [
                    self.get_current_demand_of_junction(junction),
                    self.get_current_total_water_consumption_of_junction(junction),
                    self.time % 24,
                ]
                for junction in self.junctions
            ]
        )

    @property
    def current_major_states(self) -> np.ndarray:
        return np.array(
            [
                *self.get_current_operation_point_of_pump(self.pump),
                self.tank.level,
            ]
        )

    def get_current_demand_of_junction(self, junction: wntr.network.Junction) -> float:
        return self.results.current_demand[junction.name].iloc[-1]

    def get_current_total_water_consumption_of_junction(
        self, junction: wntr.network.Junction
    ) -> float:
        return self.results.water_consumption_of_junctions[-1][junction.name]

    def get_current_operation_point_of_pump(
        self, pump: wntr.network.elements.HeadPump
    ) -> tuple[float, float]:
        flow_rate = self.results.current_flow_rate[pump.name].iloc[-1]
        pump_start_node: wntr.network.Node = pump.start_node
        pump_end_node: wntr.network.Node = pump.end_node
        delta_head = pump_end_node.head - pump_start_node.head
        return flow_rate, delta_head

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

    def reset(self) -> None:
        self.time = 0
        # TODO reset to initial setting

    def step(self, actions_minor, actions_major) -> None:
        self.apply_actions(actions_minor, actions_major)
        self.perform_simulation_step()
        reward = self.get_reward(
            self.last_minor_states, self.last_major_states, actions_minor, actions_major
        )
        return self.get_observation()
        return (
            self.get_observation(),
            reward,
            {"__all__": self.t >= self.time_steps},
            {},
        )

    def record_total_water_consumption(self) -> None:
        self.results.water_consumption_of_junctions.append(
            {
                junction.name: self.results.water_consumption_of_junctions[
                    self.time - 1
                ][junction.name]
                + self.compute_water_consumption_of_junction(junction)
                for junction in self.junctions
            }
        )

    def compute_water_consumption_of_junction(
        self, junction: wntr.network.Junction
    ) -> float:
        return (
            self.results.get_current_demand_of_junction(junction)
            * self.wn.options.time.hydraulic_timestep
        )

    def get_reward(
        self, last_minor_states, last_major_states, actions_minor, actions_major
    ) -> float:
        return 0

    def perform_simulation_step(self) -> None:
        self.wn.options.hydraulic.required_pressure = 30
        self.wn.options.hydraulic.minimum_pressure = 5
        self.wn.options.hydraulic.pressure_exponent = 0.5

        self.wn.options.time.duration = self.time * 3600
        self.wn.options.time.hydraulic_timestep = 3600  # 1 h
        self.wn.options.time.report_timestep = 3600  # 1 h

        self.wn.options.hydraulic.demand_model = "PDD"
        network_setup = wntr.sim.WNTRSimulator(self.wn)
        network_results = network_setup.run_sim()
        self.record_results(network_results)
        self.time += 1

    def record_results(self, network_results) -> None:
        self.results.add(network_results)
        self.record_total_water_consumption()

    def get_observation(self):
        return self.current_minor_states, self.current_major_states

    def compute_total_power_consumption(self) -> float:
        return (
            wntr.metrics.economic.pump_power(
                self.results.current_flow_rate, self.results.current_pressure, self.wn
            )
            .sum()
            .sum()
        )

    def apply_actions(self, minor_actions, major_actions) -> None:
        pump_curve, tank_status = major_actions
        self.set_pump_speed(self.pump, pump_curve)
        self.set_tank_status(self.tank_pipe, tank_status)
        self.set_expected_demands(self.junctions, minor_actions)

    def compute_difference_between_demand_and_expected_demand(self) -> pd.DataFrame:
        return (
            self.results.current_demand[self.wn.junction_name_list]
            - self.results.current_expected_demand
        )

    def sum_of_differences_between_demand_and_expected_demand(self) -> float:
        return self.compute_difference_between_demand_and_expected_demand().sum().sum()
