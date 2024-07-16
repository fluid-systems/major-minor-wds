import dataclasses
import pathlib as pl
from collections.abc import Iterator
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.wn_env as wn_env


@dataclasses.dataclass
class ResultPlotter:
    wn_env: wn_env.WaterNetworkEnv

    @property
    def len_results(self) -> int:
        return len(self.wn_env.recorder.head)

    def plot_all(self, save_dir: pl.Path | None = None) -> Self:
        methods = [
            method
            for method in dir(self)
            if method.startswith("plot_") and method != "plot_all"
        ]
        for method_name in methods:
            method = getattr(self, method_name)
            method(save_dir=save_dir)
        return self

    def plot_tank_level(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        tank_level = [
            self.wn_env.recorder.get_tank_level(self.wn_env.tank, i)
            for i in range(self.len_results)
        ][1:]
        plt.plot(self.wn_env.recorder.hours_timestamps[:-1], tank_level)
        plt.ylabel("TANK LEVEL in $m$")
        plt.xlabel("TIME in $h$")
        plt.xlim(0, self.wn_env.time / 3600 + 1)
        if save_dir is not None:
            plt.savefig(save_dir / "tank_level.png")
            return self
        plt.show()
        return self

    def plot_tank_filled_ratio(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        tank_filled_ratio = [
            self.wn_env.get_tank_filled_ratio(i) for i in range(self.len_results)
        ][1:]
        plt.plot(self.wn_env.recorder.hours_timestamps[:-1], tank_filled_ratio)
        plt.ylabel("TANK FILLED RATIO")
        plt.xlabel("TIME in $h$")
        if save_dir is not None:
            plt.savefig(save_dir / "tank_filled_ratio.png")
            return self
        plt.show()
        return self

    def plot_pump_efficiency(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        pump_efficiency = [
            self.wn_env.get_pump_efficiency(i) for i in range(self.len_results)
        ]
        plt.plot(
            self.wn_env.recorder.hours_timestamps,
            pump_efficiency,
            drawstyle="steps-pre",
        )
        plt.xlabel("TIME in $h$")
        plt.ylabel("PUMP EFFICIENCY")
        if save_dir is not None:
            plt.savefig(save_dir / "pump_efficiency.png")
            return self
        plt.show()
        return self

    def plot_pump_curves_with_op(self, save_dir: pl.Path | None = None) -> Self:
        fig, ax = plt.subplots()
        plt.scatter(
            [
                self.wn_env.recorder.get_operation_point_of_pump(self.wn_env.pump, i)[0]
                for i in range(self.len_results)
            ],
            [
                self.wn_env.recorder.get_operation_point_of_pump(self.wn_env.pump, i)[1]
                for i in range(self.len_results)
            ],
        )
        for pump_curve_name in self.wn_env.pump_curves.pump_curves:
            self.wn_env.pump.pump_curve_name = str(pump_curve_name)
            wntr.graphics.plot_pump_curve(self.wn_env.pump, ax=ax)
        plt.xlabel("FLOW RATE in $m^3/s$")
        plt.ylabel("HEAD in $m$")
        if save_dir is not None:
            plt.savefig(save_dir / "pump_curves_with_op.png")
            return self
        plt.show()
        return self

    def plot_pump_flow_rate(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        flow_rate = [
            self.wn_env.recorder.get_flow_rate(self.wn_env.pump.name, i)
            for i in range(self.len_results)
        ]
        plt.plot(
            self.wn_env.recorder.hours_timestamps, flow_rate, drawstyle="steps-pre"
        )
        plt.ylabel("FLOW RATE in $m^3/s$")
        plt.xlabel("TIME in $h$")
        if save_dir is not None:
            plt.savefig(save_dir / "pump_flow_rate.png")
            return self
        plt.show()
        return self

    def plot_pump_head(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        head = [
            self.wn_env.recorder.get_operation_point_of_pump(self.wn_env.pump, i)[1]
            for i in range(self.len_results)
        ]
        plt.plot(self.wn_env.recorder.hours_timestamps, head, drawstyle="steps-pre")
        plt.ylabel("HEAD in $m$")
        plt.xlabel("TIME in $h$")
        if save_dir is not None:
            plt.savefig(save_dir / "pump_head.png")
            return self
        plt.show()
        return self

    def plot_efficiency_curves_with_op(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()

        flow_rates = [
            self.wn_env.recorder.get_flow_rate(self.wn_env.pump.name, i)
            for i in range(self.len_results)
        ]
        pump_efficiency = [
            self.wn_env.get_pump_efficiency(i) for i in range(self.len_results)
        ]
        plt.scatter(flow_rates, pump_efficiency)
        for pump_curve in self.wn_env.pump_curves.pump_curves.values():
            q, n = self._compute_efficiency_curve(
                pump_curve.q_bep, pump_curve.n_max, pump_curve.zero_head_flow_rate
            )
            plt.plot(q, n, label=pump_curve.name)
        plt.xlabel("FLOW RATE in $m^3/s$")
        plt.ylabel("PUMP EFFICIENCY")
        plt.legend()
        if save_dir is not None:
            plt.savefig(save_dir / "efficiency_curves_with_op.png")
            return self
        plt.show()
        return self

    def plot_power_consumption(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        power_consumption = [
            self.wn_env.get_pump_power_consumption(i) / 1000
            for i in range(self.len_results)
        ]
        plt.plot(
            power_consumption,
            drawstyle="steps-pre",
        )
        plt.ylabel("POWER CONSUMPTION in $kW$")
        plt.xlabel("TIME in $h$")
        if save_dir is not None:
            plt.savefig(save_dir / "power_consumption.png")
            return self
        plt.show()
        return self

    def plot_tank_and_pump_status(self, save_dir: pl.Path | None = None) -> Self:
        fig = plt.figure()
        plt.plot(
            self.wn_env.recorder.hours_timestamps,
            self.wn_env.recorder.tank_status,
            drawstyle="steps-pre",
            label="Tank",
        )
        plt.plot(
            self.wn_env.recorder.hours_timestamps,
            self.wn_env.recorder.pump_status,
            drawstyle="steps-pre",
            label="Pump",
        )
        plt.ylabel("STATUS")
        plt.xlabel("TIME in $h$")
        plt.legend()
        if save_dir is not None:
            plt.savefig(save_dir / "tank_and_pump_status.png")
            return self
        plt.show()
        return self

    def plot_expected_demand(
        self, junctions: list[str] | str | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        fig = plt.figure()

        junctions = [junctions] if isinstance(junctions, str) else junctions
        junctions = self.wn_env.junction_names if junctions is None else junctions

        colors = self._get_colors(len(junctions))
        for junction in junctions:
            color = next(colors)
            expected_demand = [
                self.wn_env.recorder.get_expected_demand(junction, i)
                for i in range(self.len_results)
            ]
            actual_demand = [
                self.wn_env.recorder.get_demand(junction, i)
                for i in range(self.len_results)
            ]
            plt.plot(
                self.wn_env.recorder.hours_timestamps,
                expected_demand,
                label=junction,
                c=color,
                drawstyle="steps-pre",
            )
            plt.plot(
                self.wn_env.recorder.hours_timestamps,
                actual_demand,
                label=f"{junction} actual",
                linestyle="--",
                c=color,
                drawstyle="steps-pre",
            )

        plt.xlabel("TIME in $h$")
        plt.ylabel("DEMAND in $m^3/s$")
        plt.legend()
        if save_dir is not None:
            plt.savefig(save_dir / "expected_demand.png")
            return self
        plt.show()
        return self

    def plot_water_usage(
        self, junctions: list[str] | str | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        fig = plt.figure()

        junctions = [junctions] if isinstance(junctions, str) else junctions
        junctions = self.wn_env.junction_names if junctions is None else junctions

        colors = self._get_colors(len(junctions))
        for junction in junctions:
            color = next(colors)
            plt.plot(
                self.wn_env.recorder.hours_timestamps,
                self.wn_env.recorder.water_consumption_of_junctions[junction],
                label=junction,
                c=color,
            )

        plt.xlabel("TIME in $h$")
        plt.ylabel("WATER USAGE in $m^3$")
        plt.legend()
        if save_dir is not None:
            plt.savefig(save_dir / "water_usage.png")
            return self
        plt.show()
        return self

    def plot_weekly_water_usage(
        self, junctions: list[str] | str | None = None, save_dir: pl.Path | None = None
    ) -> Self: ...

    def plot_daily_water_usage(
        self, junctions: list[str] | str | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        fig = plt.figure()

        junctions = [junctions] if isinstance(junctions, str) else junctions
        junctions = self.wn_env.junction_names if junctions is None else junctions

        colors = self._get_colors(len(junctions))
        for junction in junctions:
            junction = self.wn_env.get_junction_from_name(junction)
            daily_water_usage = [
                self.wn_env.get_water_consumption_of_junction_during_period(
                    junction, log_step
                )
                for log_step in range(self.len_results)
            ]
            color = next(colors)
            plt.plot(
                self.wn_env.recorder.hours_timestamps,
                daily_water_usage,
                label=junction,
                c=color,
                drawstyle="steps-pre",
            )

        plt.xlabel("TIME in $h$")
        plt.ylabel("WATER USAGE in $m^3$")
        plt.legend()
        if save_dir is not None:
            plt.savefig(save_dir / "daily_water_usage.png")
            return self
        plt.show()
        return self

    def _get_colors(self, num_colors: int) -> Iterator[tuple[float, float, float]]:
        cmap = plt.get_cmap("tab10", num_colors)  # You can use 'tab20', 'viridis', etc.
        yield from [cmap(i) for i in range(num_colors)]

    def _compute_efficiency_curve(
        self, q_bep: float, n_max: float, q_max: float
    ) -> tuple:
        q = np.linspace(0, q_max, 50)
        n = n_max / q_bep * (2 - q / q_bep) * q
        return q, n

    # def plot_network(self, save_d) -> Self:
    #     wntr.graphics.plot_network(self.wn_env.wn)
    #     return self

    def _plot_rewards(self, reward: list[float]) -> Self:
        fig = plt.figure()
        plt.plot(self.wn_env.recorder.hours_timestamps[:-1], reward)
        plt.xlabel("TIME in $h$")
        plt.ylabel("REWARD")
        plt.show()
        return self
