from __future__ import annotations

import dataclasses
import datetime
import math
import pathlib as pl
from collections.abc import Iterator
from enum import Enum
from typing import Literal, Self

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import wntr

import major_minor_wds.common as co
import major_minor_wds.environment.wn_env as wn_env
import major_minor_wds.pump as _pump


@dataclasses.dataclass
class PlotConfig:
    style_sheet_path: pl.Path | None = None
    xticks_step_size: int = 24


@dataclasses.dataclass
class Label:
    name: str
    unit: str | None = None
    german: str | None = None

    def __call__(
        self,
        language: co.PlotLanguage = co.PlotLanguage.ENGLISH,
        case: co.PlotCase = co.PlotCase.LOW,
    ) -> str:
        label = self.name
        if language is co.PlotLanguage.GERMAN:
            label = self.german
        if case is co.PlotCase.UP:
            label = label.upper()
        if not self.unit:
            return label
        return rf"{label} in {self.unit}"


class Labels:
    FLOW_RATE: Label = Label(
        "Flow Rate", r"$\si{\cubic\meter\per\second}$", "Volumenstrom"
    )
    DEMAND: Label = Label("Demand", r"$\si{\cubic\meter\per\second}$", "Bedarf")
    WATER_USAGE: Label = Label("Water Usage", r"$\si{\cubic\meter}$", "Wasserverbrauch")
    HEAD: Label = Label("Head", r"$\si{\meter}$", "Förderhöhe")
    TANK_LEVEL: Label = Label("Tank Level", r"$\si{\meter}$", "Füllstand")
    TANK_FILLED_RATIO: Label = Label("Tank Filled Ratio", None, "Relativer Füllstand")
    POWER: Label = Label("Power", r"$\si{\kilo\watt}$", "Leistung")
    TIME: Label = Label("Time", r"$\si{\hour}$", "Zeit")
    EFFICIENCY: Label = Label("Efficiency", None, "Effizienz")
    PUMP_CURVE: Label = Label("Pump Curve", None, "Pumpen Kurve")
    AGENTS: Label = Label("Agents", None, "Agenten")
    DESIRED: Label = Label("desired", None, "gefordert")
    ACTUAL: Label = Label("actual", None, "tatächlich")
    CONSUMERS: Label = Label("Consumers", r"\num{e3}", "Verbraucher")
    BASE_SCENARIO: Label = Label("Base Scenario", None, "Basis-Szenario")
    COOPERATIVE_SCENARIO: Label = Label(
        "Cooperative Scenario", None, "kooperatives Szenario"
    )
    SIMPLE_CONTROL_STRATEGY: Label = Label(
        "Simple Control Strategy", None, "einfache Regelung"
    )


@dataclasses.dataclass
class PlotLabel:
    name: str
    unit: str | None = None


@dataclasses.dataclass
class ResultPlotter:
    wn_env: wn_env.WaterNetworkEnv
    style_sheet_path: pl.Path | None = None
    config: PlotConfig = dataclasses.field(default_factory=PlotConfig)
    rewards: list[float] | None = None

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
        self,
        tank_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        colors = self._get_colors(len(self.wn_env.tanks))
        tanks = self._get_tanks(tank_names)
        for tank in tanks:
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
        ax.set_ylabel(Labels.TANK_LEVEL(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_xlim(0, self.wn_env.time / 3600 + 1)
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_level.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_tank_filled_ratio(
        self,
        tank_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        tanks = self._get_tanks(tank_names)
        colors = self._get_colors(len(self.wn_env.tanks))
        for tank in tanks:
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylim(0, 1)
        ax.set_ylabel(Labels.TANK_FILLED_RATIO(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_filled_ratio.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_efficiency(
        self,
        pump_name: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_name)
        colors = self._get_colors(len(pumps))
        for pump in pumps:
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylim(0, 1)
        ax.set_ylabel(Labels.EFFICIENCY(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_efficiency.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_curves_with_op(
        self,
        pump_name: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        title: str | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        pumps = self._get_pumps(pump_name)
        for pump in pumps:
            op_points = [
                self.wn_env.recorder.get_operation_point_of_pump(pump.pump, i)
                for i in range(self.len_results)
            ]
            flow_rate = [op_point[0] for op_point in op_points]
            head = [op_point[1] for op_point in op_points]
            ax.scatter(flow_rate, head)
            for i, pump_curve in enumerate(pump.pump_curves.values()):
                pump_curve.plot_head_flow_rate_curve(ax)
                ax.scatter(
                    [pump_curve.q_bep],
                    [pump_curve.h_bep],
                    label=pump_curve.name,
                    marker="x",
                    color="black",
                    zorder=11,
                )
            bep_label = mlines.Line2D(
                [],
                [],
                color="black",
                marker="x",
                linestyle="None",
                markersize=10,
                label="BEP",
            )
            op_label = mlines.Line2D(
                [],
                [],
                color="black",
                marker="o",
                linestyle="None",
                fillstyle="none",
                markersize=10,
                label="Betriebspunkt",
            )
            plt.legend(handles=[bep_label, op_label])
        ax.set_xlabel(Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.HEAD(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_title(title)
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_curves_with_op.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_desired_and_actual_pump_curve(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        title: str | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        colors = self._get_colors(len(pumps))
        for pump in pumps:
            color = next(colors)
            actual_pump_curve = [
                int(self.wn_env.get_pump_curve(pump, i))
                for i in range(self.len_results)
            ]
            desired_pump_curve = [
                int(self.wn_env.get_desired_pump_curve(pump, i))
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                actual_pump_curve,
                label="Actual",
                c=color,
            )
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                desired_pump_curve,
                label="Desired",
                linestyle="--",
                c=color,
            )
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.PUMP_CURVE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_title(title)
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_curves_actual_desired.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_flow_rate(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        colors = self._get_colors(len(pumps))
        for pump in pumps:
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_flow_rate.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_head(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        colors = self._get_colors(len(pumps))
        for pump in pumps:
            color = next(colors)
            head = [
                self.wn_env.recorder.get_operation_point_of_pump(pump.pump, i)[1]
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.HEAD(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_head.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_efficiency_curves_with_op(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        title: str | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        for pump in pumps:
            flow_rates = [
                self.wn_env.recorder.get_flow_rate(pump.name, i)
                for i in range(self.len_results)
            ]
            pump_efficiency = [
                self.wn_env.get_pump_efficiency(pump, i)
                for i in range(self.len_results)
            ]
            ax.scatter(flow_rates, pump_efficiency)
            for pump_curve in pump.pump_curves.values():
                pump_curve.plot_efficiency_curve(ax)
        ax.set_xlabel(Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.EFFICIENCY(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if title is not None:
            ax.set_title(title)
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "efficiency_curves_with_op.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_power_consumption(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        # colors = self._get_colors(len(pumps))
        for pump in pumps:
            # color = next(colors)
            power_consumption = [
                self.wn_env.get_pump_power_consumption(pump, i) / 1000
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                power_consumption,
                drawstyle="steps-pre",
                **kwargs,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_ylim(0, max(power_consumption) * 1.1)
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.POWER(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "power_consumption.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pump_status(
        self,
        pump_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pumps = self._get_pumps(pump_names)
        for pump in pumps:
            idx_ = self.wn_env.pump_index_mapping[pump.name]
            status = [status[idx_] for status in self.wn_env.recorder.pump_status]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                status,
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel("STATUS")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pump_status.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_tank_status(
        self,
        tank_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        tanks = self._get_tanks(tank_names)
        for tank in tanks:
            idx_ = self.wn_env.tank_index_mapping[tank.name]
            status = [status[idx_] for status in self.wn_env.recorder.tank_status]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                status,
                drawstyle="steps-pre",
                label="Tank",
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel("STATUS")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "tank_status.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_expected_demand(
        self,
        junction_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        junctions = self._get_junctions(junction_names)
        colors = self._get_colors(len(junctions))
        for junction in junctions:
            color = next(colors)
            expected_demand = [
                self.wn_env.recorder.get_expected_demand(junction.name, i)
                for i in range(self.len_results)
            ]
            actual_demand = [
                self.wn_env.recorder.get_demand(junction.name, i)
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.DEMAND(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "expected_demand.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_aggregate_demand(
        self,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
        **kwargs,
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.DEMAND(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylim(0)
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "aggregate_demand.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_minor_agent_demand(
        self,
        agents: list[int] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        if agents is None:
            agents = self.wn_env.track_agent
        if agents is None:
            return self

        colors = self._get_colors(len(agents))
        for agent in agents:
            color = next(colors)
            expected_demand = self.wn_env.recorder.expected_demand_minor_agent[agent]
            actual_demand = self.wn_env.recorder.demand_minor_agent[agent]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                expected_demand,
                label=agent,
                c=color,
                drawstyle="steps-pre",
            )
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                actual_demand,
                label=f"{agent} actual",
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.DEMAND(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "expected_demand_agents.png")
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "water_usage.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_minor_agent_water_usage(
        self,
        agents: list[int] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        if agents is None:
            agents = self.wn_env.track_agent
        if agents is None:
            return self

        colors = self._get_colors(len(agents))
        for agent in agents:
            color = next(colors)
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                self.wn_env.recorder.water_consumption_of_minor_agents[agent],
                label=agent,
                c=color,
            )
        ax.set_xticks(
            range(
                0,
                int(self.wn_env.recorder.hours_timestamps[-1]) + 1,
                self.config.xticks_step_size,
            )
        )
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "water_usage_agents.png")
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "daily_water_usage.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_daily_minor_agent_water_usage(
        self,
        agents: list[int] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        if agents is None:
            agents = self.wn_env.track_agent
        if agents is None:
            return self

        colors = self._get_colors(len(agents))
        new_indices = _get_new_day_indices(self.wn_env.recorder.timestamps)
        for agent in agents:
            daily_water_usage = self.wn_env.recorder.water_consumption_of_minor_agents[
                agent
            ]
            daily_water_usage = np.array(daily_water_usage, dtype=np.float32)
            usages_at_start_of_day = daily_water_usage[new_indices].copy()
            for i in range(len(new_indices) - 1):
                start_idx = new_indices[i]
                end_idx = new_indices[i + 1]
                daily_water_usage[start_idx:end_idx] -= usages_at_start_of_day[i]
            daily_water_usage[new_indices[-1] :] -= usages_at_start_of_day[-1]
            color = next(colors)
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                daily_water_usage,
                label=agent,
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
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "daily_water_usage_agents.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_total_water_usage_of_agents(
        self,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        total_water_usage = (
            self.wn_env.recorder.current_water_consumption_of_minor_agents
        )
        plt.hist(total_water_usage, bins=15, color="green", edgecolor="black")
        ax.set_xlim(0, 3.5)
        ax.set_xlabel(Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel(Labels.AGENTS(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "total_water_usage_agents.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_pipe_status(
        self,
        pipe_names: list[str] | None = None,
        ax: plt.Axes | None = None,
        save_dir: pl.Path | None = None,
    ) -> Self:
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        pipes = self._get_pipes(pipe_names)
        colors = self._get_colors(len(pipes))
        for pipe in pipes:
            pipe_name = pipe.name
            pipe_staus = [
                self.wn_env.recorder.get_link_status(pipe_name, i)
                for i in range(self.len_results)
            ]
            ax.plot(
                self.wn_env.recorder.hours_timestamps,
                pipe_staus,
                drawstyle="steps-pre",
                label=pipe_name,
                c=next(colors),
            )
        ax.set_xlabel(Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE))
        ax.set_ylabel("STATUS")
        ax.legend()
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "pipe_status.png")
            return self
        if not _combined:
            plt.show()
        return self

    def plot_rewards(
        self, ax: plt.Axes | None = None, save_dir: pl.Path | None = None, **kwargs
    ) -> Self:
        if self.rewards is None:
            return self
        _combined = ax is not None
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        ax.plot(self.rewards, **kwargs)
        if save_dir is not None and not _combined:
            fig.savefig(save_dir / "rewards.png")
            return self
        if not _combined:
            plt.show()
        return self

    def _get_colors(self, num_colors: int) -> Iterator[tuple[float, float, float]]:
        cmap = plt.get_cmap("tab10", num_colors)  # You can use 'tab20', 'viridis', etc.
        yield from [cmap(i) for i in range(num_colors)]

    def _get_pumps(self, pump_name: list[str] | None = None) -> list[_pump.Pump]:
        return (
            list(self.wn_env.pumps.values())
            if pump_name is None
            else [pump for name, pump in self.wn_env.pumps.items() if name in pump_name]
        )

    def _get_tanks(
        self, tank_names: list[str] | None = None
    ) -> list[wntr.network.elements.Tank]:
        return (
            self.wn_env.tanks
            if tank_names is None
            else [tank for tank in self.wn_env.tanks if tank.name in tank_names]
        )

    def _get_junctions(
        self, junction_names: list[str] | None = None
    ) -> list[wntr.network.elements.Junction]:
        return (
            self.wn_env.junctions
            if junction_names is None
            else [
                junction
                for junction in self.wn_env.junctions
                if junction.name in junction_names
            ]
        )

    def _get_pipes(
        self, pipe_names: list[str] | None = None
    ) -> list[wntr.network.elements.Pipe]:
        pipes: list[wntr.network.elements.Pipe] = [
            pipe for _, pipe in self.wn_env.wn.pipes()
        ]
        return (
            pipes
            if pipe_names is None
            else [pipe for pipe in pipes if pipe.name in pipe_names]
        )


def _get_new_day_indices(timestamps: list[int]) -> npt.NDArray[np.int32]:
    new_day_indices = []
    full_day = 24 * 3600
    for i, timestamp in enumerate(timestamps):
        if timestamp % full_day == 0:
            new_day_indices.append(i)
    return np.array(new_day_indices, dtype=np.int32)
