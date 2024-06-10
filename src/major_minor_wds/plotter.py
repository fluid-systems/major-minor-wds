import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import wn_env
import wntr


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

    def _compute_efficiency_curve(
        self, q_bep: float, n_max: float, q_max: float
    ) -> tuple:
        q = np.linspace(0, q_max, 50)
        n = n_max / q_bep * (2 - q / q_bep) * q
        return q, n
