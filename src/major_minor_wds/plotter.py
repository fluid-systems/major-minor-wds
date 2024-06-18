import dataclasses
from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.wn_env as wn_env


@dataclasses.dataclass
class ResultPlotter:
    wn_env: wn_env.WaterNetworkEnv

    def plot_tank_level(self) -> None:
        fig = plt.figure()
        timestamps = np.array(self.wn_env.recorder.timestamps) / 3600
        tank_level = [
            self.wn_env.recorder.get_tank_level(self.wn_env.tank, i)
            for i in range(len(timestamps))
        ]
        plt.plot(timestamps, tank_level)
        plt.ylabel("TANK LEVEL in $m$")
        plt.xlabel("TIME in $h$")
        plt.xlim(0, self.wn_env.time / 3600 + 1)
        plt.show()

    def plot_pump_efficiency(self) -> None:
        fig = plt.figure()
        timestamps = np.array(self.wn_env.recorder.timestamps) / 3600
        flow_rates = [
            self.wn_env.recorder.get_flow_rate(self.wn_env.pump.name, i)
            for i in range(len(timestamps))
        ]
        pump_curves = self.wn_env.recorder.pump_curve
        pump_efficiency = [
            self.wn_env.get_pump_efficiency(pump_curve_name, q)
            for pump_curve_name, q in zip(pump_curves, flow_rates, strict=True)
        ]
        plt.plot(timestamps, pump_efficiency)
        plt.xlabel("TIME in $h$")
        plt.ylabel("PUMP EFFICIENCY")
        plt.show()

    def plot_pump_curves_with_op(self) -> None:
        fig, ax = plt.subplots()
        plt.scatter(
            [
                self.wn_env.recorder.get_operation_point_of_pump(self.wn_env.pump, i)[0]
                for i in range(self.wn_env.log_step)
            ],
            [
                self.wn_env.recorder.get_operation_point_of_pump(self.wn_env.pump, i)[1]
                for i in range(self.wn_env.log_step)
            ],
        )
        for pump_curve_name in self.wn_env.pump_curves.pump_curves:
            self.wn_env.pump.pump_curve_name = str(pump_curve_name)
            wntr.graphics.plot_pump_curve(self.wn_env.pump, ax=ax)
        plt.xlabel("FLOW RATE in $m^3/s$")
        plt.ylabel("HEAD in $m$")
        plt.show()

    def plot_efficiency_curves_with_op(self) -> None:
        fig = plt.figure()
        timestamps = np.array(self.wn_env.recorder.timestamps) / 3600
        flow_rates = [
            self.wn_env.recorder.get_flow_rate(self.wn_env.pump.name, i)
            for i in range(len(timestamps))
        ]
        pump_curves = self.wn_env.recorder.pump_curve
        pump_efficiency = [
            self.wn_env.get_pump_efficiency(pump_curve_name, q)
            for pump_curve_name, q in zip(pump_curves, flow_rates, strict=True)
        ]
        plt.scatter(flow_rates, pump_efficiency)
        for pump_curve in self.wn_env.pump_curves.pump_curves.values():
            q, n = self._compute_efficiency_curve(
                pump_curve.q_bep, pump_curve.n_max, pump_curve.zero_head_flow_rate
            )
            plt.plot(q, n)
        plt.xlabel("FLOW RATE in $m^3/s$")
        plt.ylabel("PUMP EFFICIENCY")
        plt.show()

    def plot_expected_demand(self, junctions: list[str] | str | None = None) -> None:
        fig = plt.figure()

        junctions = [junctions] if isinstance(junctions, str) else junctions
        junctions = self.wn_env.junction_names if junctions is None else junctions

        colors = self._get_colors(len(junctions))
        for junction in junctions:
            color = next(colors)
            timestamps = (np.array(self.wn_env.recorder.timestamps) / 3600)[1:]
            expected_demand = [
                self.wn_env.recorder.get_expected_demand(junction, i)
                for i in range(self.wn_env.log_step)
            ]
            actual_demand = [
                self.wn_env.recorder.get_demand(junction, i)
                for i in range(self.wn_env.log_step)
            ]
            plt.plot(timestamps, expected_demand, label=junction, c=color)
            plt.plot(
                timestamps,
                actual_demand,
                label=f"{junction} actual",
                linestyle="--",
                c=color,
            )

        plt.xlabel("TIME in $h$")
        plt.ylabel("DEMAND in $m^3/s$")
        plt.legend()
        plt.show()

    def _get_colors(self, num_colors: int) -> Iterator[tuple[float, float, float]]:
        cmap = plt.get_cmap("tab10", num_colors)  # You can use 'tab20', 'viridis', etc.
        yield from [cmap(i) for i in range(num_colors)]

    def _compute_efficiency_curve(
        self, q_bep: float, n_max: float, q_max: float
    ) -> tuple:
        q = np.linspace(0, q_max, 50)
        n = n_max / q_bep * (2 - q / q_bep) * q
        return q, n
