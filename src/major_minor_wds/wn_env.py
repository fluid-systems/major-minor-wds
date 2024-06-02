import dataclasses
import pathlib as pl
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wntr
import wntr.metrics.economic


@dataclasses.dataclass
class Recorder:
    network_results: list[wntr.sim.SimulationResults] = dataclasses.field(
        default_factory=list
    )
    expected_demand: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    water_consumption_of_junctions: list[dict[str, float]] = dataclasses.field(
        default_factory=list
    )

    def get_demands(self, log_step: int) -> pd.DataFrame:
        assert log_step >= 0
        return self.network_results[log_step].node["demand"]

    def get_demand(self, node_name: str, log_step: int) -> pd.DataFrame:
        return self.get_demands(log_step)[node_name].iloc[-1]

    def get_expected_demands(self, log_step: int) -> pd.DataFrame:
        return self.expected_demand[log_step]

    def get_expected_demand(self, node_name: str, log_step: int) -> float:
        return self.get_expected_demands(log_step)[node_name].iloc[-1]

    def get_flow_rates(self, log_step: int) -> pd.DataFrame:
        return self.network_results[log_step].link["flowrate"]

    def get_flow_rate(self, link_name: str, log_step: int) -> float:
        return self.get_flow_rates(log_step)[link_name].iloc[-1]

    def get_heads(self, log_step: int) -> pd.DataFrame:
        return self.network_results[log_step].node["head"]

    def get_head(self, node_name: str, log_step: int) -> float:
        return self.get_heads(log_step)[node_name].iloc[-1]

    def add(self, network_result: wntr.sim.SimulationResults) -> None:
        self.network_results.append(network_result)

    def get_total_water_consumption_of_junction(
        self, junction: wntr.network.Junction, log_step: int
    ) -> float:
        return self.water_consumption_of_junctions[log_step][junction.name]

    def get_tank_level(self, tank: wntr.network.Tank, log_step: int) -> float:
        return self.get_head(tank.name, log_step) - tank.elevation

    def get_operation_point_of_pump(
        self, pump: wntr.network.elements.HeadPump, log_step: int
    ) -> tuple[float, float]:
        flow_rate = self.get_flow_rate(pump.name, log_step)
        head_start_node = self.get_head(pump.start_node_name, log_step)
        head_end_node = self.get_head(pump.end_node_name, log_step)
        delta_head = head_end_node - head_start_node
        return flow_rate, delta_head


@dataclasses.dataclass
class PumpCurve:
    q: float
    h: float

    @property
    def zero_head_flow_rate(self) -> float:
        a = (4.0 / 3.0) * self.h
        b = (1.0 / 3.0) * (self.h / (self.q**2))
        c = 2
        return (a / b) ** (1 / c)

    @property
    def zero_flow_head(self) -> float:
        return (4.0 / 3.0) * self.h


@dataclasses.dataclass
class PumpCurves:
    pump_curves: list[PumpCurve]


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel
    recorder: Recorder
    time: int = 0
    log_step: int = -1

    @classmethod
    def from_file(cls, wn_path: pl.Path):
        wn = wntr.network.WaterNetworkModel(wn_path)
        for name in wn.control_name_list:
            wn.remove_control(name)
        pump: wntr.network.elements.HeadPump = wn.get_link(wn.pump_name_list[0])
        base_curve = pump.get_pump_curve()
        base_curve = base_curve.points[0]
        for name, i in enumerate(range(-4, 5), start=1):
            wn.add_curve(
                name=str(name),
                curve_type="HEAD",
                xy_tuples_list=[
                    (
                        base_curve[0] * (1 + i / 10),
                        base_curve[1] * (1 + i / 10),
                    )
                ],
            )
        water_consumption_of_junctions = [
            {junction[0]: 0 for junction in wn.junctions()}
        ]
        return cls(
            wn, Recorder(water_consumption_of_junctions=water_consumption_of_junctions)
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

    def get_max_pump_curve(self) -> wntr.network.elements.Curve:
        return list(self.wn.curves.pump_curves())[-1][-1]

    def get_min_pump_curve(self) -> wntr.network.elements.Curve:
        return list(self.wn.curves.pump_curves())[0][-1]

    def get_min_flow_rate(self) -> float:
        min_pump_curve = self.get_min_pump_curve()
        q_min = self._compute_zero_head_flow_rate(*min_pump_curve.points[0])
        return q_min

    def get_max_flow_rate(self) -> float:
        max_pump_curve = self.get_max_pump_curve()
        q_max = self._compute_zero_head_flow_rate(*max_pump_curve.points[0])
        return q_max

    def get_min_head(self) -> float:
        min_pump_curve = self.get_min_pump_curve()
        h_min = self._compute_zero_flow_head(min_pump_curve.points[0][1])
        return h_min

    def get_max_head(self) -> float:
        max_pump_curve = self.get_max_pump_curve()
        h_max = self._compute_zero_flow_head(max_pump_curve.points[0][1])
        return h_max

    def get_min_tank_level(self) -> float:
        return self.tank.min_level

    def get_max_tank_level(self) -> float:
        return self.tank.max_level

    def _compute_zero_head_flow_rate(self, Q: float, H: float) -> float:
        A = (4.0 / 3.0) * H
        B = (1.0 / 3.0) * (H / (Q**2))
        C = 2
        return (A / B) ** (1 / C)

    def get_max_power_consumption(self) -> float:
        # upper bound of the power consumption
        q_max = self.get_max_flow_rate()
        h_max = self.get_max_head()
        return (
            1000.0
            * 9.81
            * h_max
            * q_max
            / (self.wn.options.energy.global_efficiency / 100)
        )

    def _compute_zero_flow_head(self, H: float) -> float:
        return (4.0 / 3.0) * H

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.log_step = -1
        self.time = 0
        water_consumption_of_junctions = [
            {junction[0]: 0 for junction in self.wn.junctions()}
        ]
        self.recorder = Recorder(
            water_consumption_of_junctions=water_consumption_of_junctions
        )
        self.wn.reset_initial_values()
        return self.get_initial_minor_states(), self.get_initial_major_states()

    def get_initial_minor_states(self) -> np.ndarray:
        return np.zeros((len(self.junctions), 3))

    def get_initial_major_states(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.tank.level])

    def get_minor_states(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                [
                    self.recorder.get_demand(junction.name, log_step),
                    self.recorder.get_total_water_consumption_of_junction(
                        junction, log_step
                    ),
                    log_step % 24,
                ]
                for junction in self.junctions
            ]
        )

    def get_demand_state(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        if log_step < 0:
            return self.get_initial_demand_state()
        return np.array(
            [
                self.recorder.get_demand(junction.name, log_step)
                for junction in self.junctions
            ]
        )

    def get_initial_demand_state(self) -> np.ndarray:
        return np.full((len(self.junctions), 1), 0)

    def get_major_states(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        if log_step < 0:
            return self.get_initial_major_states()
        return np.array(
            [
                *self.recorder.get_operation_point_of_pump(self.pump, log_step),
                self.recorder.get_tank_level(self.tank, log_step),
            ]
        )

    def plot_network(self) -> None:
        wntr.graphics.plot_network(
            self.wn, title="Network", node_labels=True, link_labels=True
        )
        plt.show()

    def plot_pump_curve(self) -> None:
        fig, ax = plt.subplots()
        for i in list(range(len(list(self.wn.curves.pump_curves())), 0, -1)):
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
        for junction, expected_demand in zip(junctions, expected_demands, strict=True):
            self.set_expected_demand(junction, expected_demand)
            expected_demand_df[junction.name] = expected_demand
        self.recorder.expected_demand.append(expected_demand_df)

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

    def step(
        self,
        actions_minor: np.ndarray,
        actions_major: np.ndarray,
        time_step: int | None = None,
    ) -> None:
        """Performs a step in the water network environment.

        Args:
            actions_minor (np.ndarray): Holds the values for the desired/expected
                demands of the minor agents/junctions.
            actions_major (np.ndarray): Hold the value for the pump curve and the status
                of the tank.

        Returns:
            _type_: _description_
        """
        if time_step is None:
            time_step = 3600
        self.log_step += 1
        self.apply_actions(actions_minor, actions_major)
        self.perform_simulation_step(time_step)
        self.time += time_step

    def record_total_water_consumption(self) -> None:
        self.recorder.water_consumption_of_junctions.append(
            {
                junction.name: self.recorder.water_consumption_of_junctions[
                    self.log_step
                ][junction.name]
                + self.compute_water_consumption_of_junction(junction)
                for junction in self.junctions
            }
        )

    def compute_water_consumption_of_junction(
        self, junction: wntr.network.Junction
    ) -> float:
        return (
            self.recorder.get_demand(junction.name, self.log_step)
            * self.wn.options.time.hydraulic_timestep
        )

    def get_reward(
        self,
        minor_states_t: np.ndarray,
        minor_states_t_1: np.ndarray,
        major_states_t: np.ndarray,
        major_states_t_1: np.ndarray,
        actions_minor_t: np.ndarray,
        actions_major_t: np.ndarray,
    ) -> float:
        demand_cost = self.compute_demand_cost(actions_minor_t, minor_states_t_1)

        return demand_cost

    def compute_demand_cost(
        self, actions_minor_t: np.ndarray, minor_states_t_1: np.ndarray
    ) -> float:
        return min(round((minor_states_t_1[:, 0] - actions_minor_t).sum(), 10), 0)

    def perform_simulation_step(self, time_step: int) -> None:
        self.wn.options.hydraulic.required_pressure = 30
        self.wn.options.hydraulic.minimum_pressure = 5
        self.wn.options.hydraulic.pressure_exponent = 0.5

        self.wn.options.time.duration = self.log_step * time_step
        self.wn.options.time.hydraulic_timestep = time_step
        self.wn.options.time.report_timestep = time_step

        self.wn.options.hydraulic.demand_model = "PDD"
        network_setup = wntr.sim.WNTRSimulator(self.wn)
        network_results = network_setup.run_sim()
        self.record_results(network_results)

    def record_results(self, network_results) -> None:
        self.recorder.add(network_results)
        self.record_total_water_consumption()

    def get_observation(
        self, log_step: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if log_step is None:
            log_step = self.log_step
        return self.get_major_states(log_step), self.get_minor_states(log_step)

    def compute_total_power_consumption(self, log_step: int | None = None) -> float:
        if log_step is None:
            log_step = self.log_step
        return (
            wntr.metrics.economic.pump_power(
                self.recorder.get_flow_rates(log_step),
                self.recorder.get_heads(log_step),
                self.wn,
            )
            .sum()
            .sum()
        )

    def apply_actions(self, minor_actions, major_actions) -> None:
        pump_curve, tank_status = major_actions
        self.set_pump_speed(self.pump, pump_curve)
        self.set_tank_status(self.tank_pipe, tank_status)
        self.set_expected_demands(self.junctions, minor_actions)

    def compute_difference_between_demand_and_expected_demand(
        self, log_step: int | None = None
    ) -> pd.DataFrame:
        if log_step is None:
            log_step = self.log_step
        return (
            self.recorder.get_demands(log_step)[self.wn.junction_name_list]
            - self.recorder.get_expected_demands(log_step)[self.wn.junction_name_list]
        )

    def sum_of_differences_between_demand_and_expected_demand(self) -> float:
        return self.compute_difference_between_demand_and_expected_demand().sum().sum()
