import dataclasses
import math
import pathlib as pl
from collections.abc import Iterator
from typing import Self

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.env.wn_env_v2 as wn_env


@dataclasses.dataclass
class PlotConfig:
    style_sheet_path: pl.Path | None = None
    xticks_step_size: int = 24


@dataclasses.dataclass
class ResultPlotter:
    wn_env: wn_env.WaterNetworkEnv
    style_sheet_path: pl.Path | None = None
    config: PlotConfig = dataclasses.field(default_factory=PlotConfig)

    @property
    def len_results(self) -> int:
        return len(self.wn_env.recorder.head)

    def plot_all(self, combined: bool = False, save_dir: pl.Path | None = None) -> Self:
        if self.style_sheet_path is not None:
            plt.style.use(self.style_sheet_path)
        methods = [
            method
            for method in dir(self)
            if method.startswith("plot_") and method != "plot_all"
        ]
        ax = None
        if combined:
            n_methods = len(methods)
            n_cols = math.ceil(math.sqrt(n_methods))
            n_rows = math.ceil(n_methods / n_cols)
            fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
            axs = axs.flatten()

        for i, method_name in enumerate(methods):
            if combined:
                ax = axs[i] if i < len(axs) else None
            method = getattr(self, method_name)
            method(ax=ax, save_dir=save_dir)
        if save_dir is None and combined:
            plt.show()
        if save_dir is not None and combined:
            fig.savefig(save_dir / "all_results.png")
        return self

    def plot_tank_level(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.tanks))
        for tank in self.wn_env.tanks:
            color = next(colors)
            tank_level = [
                self.wn_env.recorder.get_tank_level(tank, i)
                for i in range(self.len_results)
            ][1:]
            ax.plot(
                self.wn_env.recorder.hours_timestamps[:-1],
                tank_level,
                c=color,
                label=tank.name,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_ylabel("TANK LEVEL in $m$")
        ax.set_xlabel("TIME in $h$")
        ax.set_xlim(0, self.wn_env.time / 3600 + 1)
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_level.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_tank_filled_ratio(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.tanks))
        for tank in self.wn_env.tanks:
            color = next(colors)
            tank_filled_ratio = [
                self.wn_env.get_tank_filled_ratio(tank, i)
                for i in range(self.len_results)
            ][1:]
            ax.plot(
                self.wn_env.recorder.hours_timestamps[:-1], tank_filled_ratio, c=color
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylim(0, 1)
        ax.set_ylabel("TANK FILLED RATIO")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_filled_ratio.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_efficiency(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.pumps))
        for pump in self.wn_env.pumps:
            color = next(colors)
            pump_efficiency = [
                self.wn_env.get_pump_efficiency(pump, i)
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                pump_efficiency,
                drawstyle="steps-pre",
                c=color,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylim(0, 1)
        ax.set_ylabel("PUMP EFFICIENCY")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_efficiency.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_curves_with_op(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        return self
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        ax.scatter(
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
        ax.set_xlabel("FLOW RATE in $m^3/s$")
        ax.set_ylabel("HEAD in $m$")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_curves_with_op.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_flow_rate(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.pumps))
        for pump in self.wn_env.pumps:
            color = next(colors)
            flow_rate = [
                self.wn_env.recorder.get_flow_rate(pump.name, i)
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                flow_rate,
                drawstyle="steps-pre",
                c=color,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("FLOW RATE in $m^3/s$")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_flow_rate.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_head(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.pumps))
        for pump in self.wn_env.pumps:
            color = next(colors)
            head = [
                self.wn_env.recorder.get_operation_point_of_pump(pump, i)[1]
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                head,
                drawstyle="steps-pre",
                c=color,
            )
            ax.set_xticks(
                range(
                    0,
                    int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                    self.config.xticks_step_size,
                )
            )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("HEAD in $m$")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_head.png")
            return self
        if not _combined:
            plt.show()
        return self

    # def plot_efficiency_curves_with_op(
    #     self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    # ) -> Self:
    #     _combined = ax is not None
    #     if ax is None:
    #         fig, ax = plt.subplots()
    #     else:
    #         fig = ax.figure

    #     flow_rates = [
    #         self.wn_env.recorder.get_flow_rate(self.wn_env.pump.name, i)
    #         for i in range(self.len_results)
    #     ]
    #     pump_efficiency = [
    #         self.wn_env.get_pump_efficiency(i) for i in range(self.len_results)
    #     ]
    #     ax.scatter(flow_rates, pump_efficiency)
    #     for pump_curve in self.wn_env.pump_curves.pump_curves.values():
    #         q, n = self._compute_efficiency_curve(
    #             pump_curve.q_bep, pump_curve.n_max, pump_curve.zero_head_flow_rate
    #         )
    #         ax.plot(q, n, label=pump_curve.name)
    #     ax.set_xlabel("FLOW RATE in $m^3/s$")
    #     ax.set_ylabel("PUMP EFFICIENCY")
    #     ax.legend()
    #     if save_dir is not None and not _combined:
    #         fig.savefig(save_dir / "efficiency_curves_with_op.png")
    #         return self
    #     if not _combined:
    #         plt.show()
    #     return self

    def plot_power_consumption(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.pumps))
        for pump in self.wn_env.pumps:
            color = next(colors)
            power_consumption = [
                self.wn_env.get_pump_power_consumption(pump, i) / 1000
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                power_consumption,
                drawstyle="steps-pre",
                c=color,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("POWER CONSUMPTION in $kW$")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "power_consumption.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_tank_and_pump_status(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        return self
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        ax.plot(
            self.wn_env.recorder.hours_timestamps,
            self.wn_env.recorder.tank_status,
            drawstyle="steps-pre",
            label="Tank",
        )
        ax.plot(
            self.wn_env.recorder.hours_timestamps,
            self.wn_env.recorder.pump_status,
            drawstyle="steps-pre",
            label="Pump",
        )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("STATUS")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_and_pump_status.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_expected_demand(
        self,
        junctions: list[str] | str | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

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
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                expected_demand,
                label=junction,
                c=color,
                drawstyle="steps-pre",
            )
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                actual_demand,
                label=f"{junction} actual",
                linestyle="--",
                c=color,
                drawstyle="steps-pre",
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("DEMAND in $m^3/s$")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "expected_demand.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_aggregate_demand(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        aggregate_demands_expected = [
            self.wn_env.recorder.get_expected_demands(i).sum(axis=1).iloc[0]
            for i in range(self.len_results)
        ]
        aggregate_demands_actual = [
            self.wn_env.recorder.get_demands(i)[self.wn_env.junction_names]
            .sum(axis=1)
            .iloc[0]
            for i in range(self.len_results)
        ]
        ax.plot(
            self.wn_env.recorder.hours_timestamps,
            aggregate_demands_expected,
        )
        ax.plot(self.wn_env.recorder.hours_timestamps, aggregate_demands_actual)
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("AGGREGATE DEMAND in $m^3/s$")
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "aggregate_demand.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_water_usage(
        self,
        junctions: list[str] | str | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        junctions = [junctions] if isinstance(junctions, str) else junctions
        junctions = self.wn_env.junction_names if junctions is None else junctions

        colors = self._get_colors(len(junctions))
        for junction in junctions:
            color = next(colors)
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                self.wn_env.recorder.water_consumption_of_junctions[junction],
                label=junction,
                c=color,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("WATER USAGE in $m^3$")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "water_usage.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_daily_water_usage(
        self,
        junctions: list[str] | str | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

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
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                daily_water_usage,
                label=junction,
                c=color,
                drawstyle="steps-pre",
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel("TIME in $h$")
        ax.set_ylabel("WATER USAGE in $m^3$")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "daily_water_usage.png")
            return self
        if not _combined:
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
