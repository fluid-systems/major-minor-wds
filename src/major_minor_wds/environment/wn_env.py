import dataclasses
import datetime
import pathlib as pl
from functools import cached_property
from typing import Literal, Self, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd
import wntr
import wntr.metrics.economic
import wntr.sim.results

import major_minor_wds.common as co
import major_minor_wds.config as _config
import major_minor_wds.pump as _pump
import major_minor_wds.utils as utils

PumpOrPipeOutage = TypeVar(
    "PumpOrPipeOutage", _config.PumpOutageConfig, _config.PipeOutageConfig
)


@dataclasses.dataclass
class Recorder:
    flowrate: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    status: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    velocity: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    setting: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    head: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    demand: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    demand_minor_agent: dict[int, list[float]] = dataclasses.field(default_factory=dict)
    pressure: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    leak_demand: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    expected_demand: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    expected_demand_minor_agent: dict[int, list[float]] = dataclasses.field(
        default_factory=dict
    )
    current_demand_minor_agent: npt.NDArray[np.float32] | None = None
    last_step_demand_minor_agent: npt.NDArray[np.float32] | None = None
    water_consumption_of_junctions: dict[str, list[float]] = dataclasses.field(
        default_factory=dict
    )
    water_consumption_of_minor_agents: dict[int, list[float]] = dataclasses.field(
        default_factory=dict
    )
    last_step_water_consumption_of_minor_agents: npt.NDArray[np.float32] | None = None
    current_water_consumption_of_minor_agents: npt.NDArray[np.float32] | None = None
    water_consumption_until_last_starting_day_curr: npt.NDArray[np.float32] | None = (
        None
    )
    water_consumption_until_last_starting_day_last: npt.NDArray[np.float32] | None = (
        None
    )
    pump_curve: list[list[str]] = dataclasses.field(default_factory=list)
    pump_curve_desired: list[list[str]] = dataclasses.field(default_factory=list)
    tank_status: list[list[int]] = dataclasses.field(default_factory=list)
    tank_status_desired: list[list[int]] = dataclasses.field(default_factory=list)
    timestamps: list[int] = dataclasses.field(default_factory=list)
    time_step: list[int] = dataclasses.field(default_factory=list)

    @property
    def hours_timestamps(self) -> list[float]:
        return [timestamp / 3600 for timestamp in self.timestamps]

    @property
    def pump_status(self) -> list[list[int]]:
        return [
            [int(pump_curve != "0") for pump_curve in pump_curves]
            for pump_curves in self.pump_curve
        ]

    def get_demands(self, log_step: int) -> pd.DataFrame:
        assert log_step >= 0
        return self.demand[log_step]

    def get_demand(self, node_name: str, log_step: int) -> float:
        return self.get_demands(log_step)[node_name].iloc[-1]

    def get_expected_demands(self, log_step: int) -> pd.DataFrame:
        return self.expected_demand[log_step]

    def get_expected_demand(self, node_name: str, log_step: int) -> float:
        return self.get_expected_demands(log_step)[node_name].iloc[-1]

    def get_flow_rates(self, log_step: int) -> pd.DataFrame:
        return self.flowrate[log_step]

    def get_flow_rate(self, link_name: str, log_step: int) -> float:
        return self.get_flow_rates(log_step)[link_name].iloc[-1]

    def get_heads(self, log_step: int) -> pd.DataFrame:
        return self.head[log_step]

    def get_head(self, node_name: str, log_step: int) -> float:
        return self.get_heads(log_step)[node_name].iloc[-1]

    def add(self, network_result: wntr.sim.SimulationResults) -> None:
        for name, result in (network_result.node | network_result.link).items():
            getattr(self, name).extend([result.iloc[[i]] for i in range(len(result))])

    def get_total_water_consumption_of_junction(
        self, junction: wntr.network.Junction, log_step: int
    ) -> float:
        return self.water_consumption_of_junctions[junction.name][log_step]

    def get_tank_level(self, tank: wntr.network.Tank, log_step: int) -> float:
        if log_step == 0:
            return tank.init_level
        return self.get_head(tank.name, log_step) - tank.elevation

    def get_operation_point_of_pump(
        self, pump: wntr.network.elements.HeadPump, log_step: int
    ) -> tuple[float, float]:
        flow_rate = self.get_flow_rate(pump.name, log_step)
        head_start_node = self.get_head(pump.start_node_name, log_step)
        head_end_node = self.get_head(pump.end_node_name, log_step)
        delta_head = head_end_node - head_start_node
        return flow_rate, delta_head

    def get_link_status(self, link_name: str, log_step: int) -> int:
        return self.status[log_step][link_name].iloc[-1]


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel = dataclasses.field(repr=False)
    simulator: wntr.sim.WNTRSimulator = dataclasses.field(repr=False)
    pumps: dict[str, _pump.Pump] = dataclasses.field(repr=False)
    tank_pipes: list[wntr.network.elements.Pipe] = dataclasses.field(repr=False)
    tanks: list[wntr.network.elements.Tank] = dataclasses.field(repr=False)
    junctions: list[wntr.network.Junction] = dataclasses.field(repr=False)
    junction_agent_slice_mapping: dict[str, tuple[int, int]] = dataclasses.field(
        repr=False
    )
    recorder: Recorder = dataclasses.field(repr=False)
    time: int = 0
    log_step: int = 0
    outage_config: _config.OutageConfig | None = dataclasses.field(
        repr=False, default=None
    )
    track_agent: list[int] | None = dataclasses.field(repr=False, default=None)

    @classmethod
    def from_file(
        cls,
        wn_path: pl.Path,
        pump_configs: dict[str, _config.PumpConfig],
        pump_config_mappings: dict[str, str],
        junction_agent_mapping: dict[str, int],
        outage_config: _config.OutageConfig,
        junctions_to_exclude: set[str] | None = None,
        track_agent: list[int] | None = None,
    ) -> Self:
        wn = wntr.network.WaterNetworkModel(wn_path)

        utils.remove_initial_settings(wn)

        wntr_pumps: list[wntr.network.elements.HeadPump] = [
            pump[1] for pump in wn.pumps()
        ]
        pumps: dict[str, _pump.Pump] = {}
        for wntr_pump, (_pump_name, config_name) in zip(
            wntr_pumps, pump_config_mappings.items(), strict=True
        ):
            pump_name = wntr_pump.name
            assert pump_name == _pump_name
            pump_config = pump_configs[config_name]
            pump = _pump.Pump.from_pump_config(wntr_pump, pump_config)
            for name, pump_curve in pump.pump_curves.items():
                wn.add_curve(
                    name=f"{pump_name}_{name}",
                    curve_type="HEAD",
                    xy_tuples_list=pump_curve.q_h_points,
                )
            pumps[pump_name] = pump

        pipes: list[wntr.network.elements.Pipe] = [p[1] for p in wn.pipes()]
        tank_pipes: list[wntr.network.elements.Pipe] = [
            p
            for p in pipes
            if p.start_node_name in set(wn.tank_name_list)
            or p.end_node_name in set(wn.tank_name_list)
        ]
        # get the same order as the tank_pipes
        tanks: list[wntr.network.elements.Tank] = [
            wn.get_node(tank_pipe.start_node_name)
            if isinstance(
                wn.get_node(tank_pipe.start_node_name), wntr.network.elements.Tank
            )
            else wn.get_node(tank_pipe.end_node_name)
            for tank_pipe in tank_pipes
        ]
        assert len(tank_pipes) == len(tanks)

        junctions_to_exclude = junctions_to_exclude or set()
        junctions = [
            junction
            for junction_name, junction in wn.junctions()
            if junction_name not in junctions_to_exclude
        ]

        junction_agent_slice_mapping = _get_junction_agent_slice_mapping(
            junction_agent_mapping
        )

        simulator = wntr.sim.WNTRSimulator(wn)
        return cls(
            wn=wn,
            simulator=simulator,
            pumps=pumps,
            recorder=Recorder(),
            tank_pipes=tank_pipes,
            tanks=tanks,
            junctions=junctions,
            outage_config=outage_config,
            junction_agent_slice_mapping=junction_agent_slice_mapping,
            track_agent=track_agent,
        )

    @classmethod
    def from_config(cls, env_config: _config.EnvConfig) -> Self:
        return cls.from_file(
            wn_path=env_config.wn_env.network_file,
            pump_configs=env_config.wn_env.pump_configs,
            pump_config_mappings=env_config.wn_env.pump_config_mapping,
            junction_agent_mapping=env_config.agents.minor_agent.junction_agent_mapping,
            outage_config=env_config.scenario.outage,
            junctions_to_exclude=env_config.agents.minor_agent.junctions_to_exclude,
            track_agent=env_config.agents.minor_agent.track,
        )

    @cached_property
    def junction_names(self) -> list[str]:
        return [junction.name for junction in self.junctions]

    @cached_property
    def pump_index_mapping(self) -> dict[str, int]:
        return {pump_name: i for i, pump_name in enumerate(self.pumps)}

    @cached_property
    def tank_index_mapping(self) -> dict[str, int]:
        return {tank.name: i for i, tank in enumerate(self.tanks)}

    @cached_property
    def tank_pipes_index_mapping(self) -> dict[str, int]:
        return {tank_pipe.name: i for i, tank_pipe in enumerate(self.tank_pipes)}

    ### simulation specific methods ###
    def reset(self, reset_recorder: bool = True) -> None:
        self.wn.reset_initial_values()
        self.log_step = 0
        if not reset_recorder:
            return
        self.time = 0
        self.recorder = Recorder()
        self.simulator = wntr.sim.WNTRSimulator(self.wn)
        self.outage_config.reset()

    def step(
        self,
        actions_minor: npt.NDArray[np.float32],
        actions_major: tuple[tuple[int, ...], tuple[int, ...]],
        time_step: int | None = None,
    ) -> bool:
        """Performs a step in the water network environment."""
        desired_pump_curves, desired_tank_status = actions_major
        if self.log_step == 0:
            self._record_initial_values(
                desired_pump_curves, desired_tank_status, actions_minor
            )
        if time_step is None:
            time_step = 3600
        self.log_step += 1
        self.apply_actions(actions_minor, actions_major, time_step)
        if self.outage_config.active:
            actual_pump_curves, actual_tank_status = self._apply_outages(
                desired_pump_curves, desired_tank_status
            )
        else:
            actual_pump_curves, actual_tank_status = (
                desired_pump_curves,
                desired_tank_status,
            )
        network_results = self._perform_simulation_step(time_step)
        if network_results.error_code == wntr.sim.results.ResultsStatus.error:
            return False
        self.time += time_step
        self._record_results(
            network_results,
            desired_pump_curves,
            actual_pump_curves,
            desired_tank_status,
            actual_tank_status,
            time_step,
        )
        actual_demand_minor_agents = self._distribute_demand_to_minor_agents(
            actions_minor, self.get_demand_of_junctions()
        )
        water_consumption_minor_agents = self._compute_minor_agent_water_consumption(
            actual_demand_minor_agents, time_step
        )
        self._record_minor_agent_demand(actual_demand_minor_agents)
        self._record_minor_agent_water_consumption(
            water_consumption_minor_agents, time_step
        )
        self._record_single_agents(
            actions_minor, actual_demand_minor_agents, water_consumption_minor_agents
        )
        return True

    def _perform_simulation_step(self, time_step: int) -> wntr.sim.SimulationResults:
        self.wn.options.hydraulic.required_pressure = 30
        self.wn.options.hydraulic.minimum_pressure = 5
        self.wn.options.hydraulic.pressure_exponent = 0.5
        self.wn.options.time.duration = self.log_step * time_step
        self.wn.options.time.hydraulic_timestep = time_step
        self.wn.options.time.report_timestep = time_step

        self.wn.options.hydraulic.demand_model = "PDD"
        return self.simulator.run_sim()

    def _distribute_demand_to_minor_agents(
        self,
        actions_minor: npt.NDArray[np.float32],
        demand_of_junctions: npt.NDArray[np.float32],
    ) -> None:
        actual_demand_minor_agents = np.zeros_like(actions_minor)
        for i, junction in enumerate(self.junctions):
            start_idx, end_idx = self.junction_agent_slice_mapping[junction.name]
            junction_demand = demand_of_junctions[i]
            desired_demand = actions_minor[start_idx:end_idx]
            total_desired_demand = desired_demand.sum()
            if np.isclose(total_desired_demand, 0, rtol=1e-10, atol=1e-10):
                actual_demand_minor_agents[start_idx:end_idx] = 0
                continue
            proportions = desired_demand / total_desired_demand
            actual_demand_minor_agents[start_idx:end_idx] = (
                junction_demand * proportions
            )
        return actual_demand_minor_agents

    def _compute_minor_agent_water_consumption(
        self, actual_demand_minor_agents: npt.NDArray[np.float32], time_step: int
    ) -> npt.NDArray[np.float32]:
        # lets first assume daily water consumption as state
        # TODO do daily water consumption right
        last_step_water_consumption = (
            self.recorder.current_water_consumption_of_minor_agents
        )
        return last_step_water_consumption + actual_demand_minor_agents * time_step

    def apply_actions(
        self,
        minor_actions: npt.NDArray[np.float32],
        major_actions: tuple[np.ndarray, np.ndarray],
        time_step: int,
    ) -> None:
        pump_curves, tank_status = major_actions
        self.set_pump_speeds(pump_curves)
        self.set_status_for_tanks(tank_status)
        self.set_expected_demands(self.junctions, minor_actions, time_step)

    def _apply_outages(
        self, desired_pump_curves: tuple[int, ...], desired_tank_status: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        active_pump_outages = self._get_active_outages(self.outage_config.pump_outages)
        actual_pump_curves = self._apply_outages_to_pumps(
            active_pump_outages, desired_pump_curves
        )
        active_pipe_outages = self._get_active_outages(self.outage_config.pipe_outages)
        actual_tank_status = self._apply_outages_to_pipes(
            active_pipe_outages, desired_tank_status
        )
        return actual_pump_curves, actual_tank_status

    def _get_active_outages(
        self, outages: list[PumpOrPipeOutage]
    ) -> list[PumpOrPipeOutage]:
        daily_hours = self.get_day_time().hour
        total_hours = self.get_total_hours()
        return [
            outage for outage in outages if outage.is_active(daily_hours, total_hours)
        ]

    def _apply_outages_to_pumps(
        self,
        pump_outages: list[_config.PumpOutageConfig],
        desired_pump_curves: tuple[int, ...],
    ) -> tuple[int, ...]:
        actual_pump_curves = list(desired_pump_curves)
        for pump_outage in pump_outages:
            idx_ = self.pump_index_mapping[pump_outage.pump_name]
            desired_pump_curve = desired_pump_curves[idx_]
            actual_pump_curve = self._apply_outage_to_pump(
                pump_outage, desired_pump_curve
            )
            actual_pump_curves[idx_] = actual_pump_curve
        return tuple(actual_pump_curves)

    def _apply_outage_to_pump(
        self, pump_outage: _config.PumpOutageConfig, desired_pump_curve: int
    ) -> int:
        pump_name = pump_outage.pump_name
        max_speed = pump_outage.max_curve
        wntr_pump: wntr.network.elements.HeadPump = self.pumps[pump_name].pump
        if max_speed == 0 or desired_pump_curve == 0:
            self.set_pump_speed(wntr_pump, 0)
            return 0
        current_curve_name = str(desired_pump_curve)
        current_curve = self.pumps[pump_name].pump_curves[current_curve_name]
        max_curve = self.pumps[pump_name].pump_curves[str(max_speed)]
        if current_curve > max_curve:
            self.set_pump_speed(wntr_pump, max_speed)
            return max_speed
        return desired_pump_curve

    def _apply_outages_to_pipes(
        self,
        pipe_outages: list[_config.PipeOutageConfig],
        desired_tank_status: tuple[int, ...],
    ) -> None:
        actual_tank_status = list(desired_tank_status)
        for pipe_outage in pipe_outages:
            idx_ = self.tank_pipes_index_mapping.get(pipe_outage.pipe_name)
            if idx_ is not None:
                actual_tank_status[idx_] = 0
            self._apply_outage_to_pipe(pipe_outage)
        return tuple(actual_tank_status)

    def _apply_outage_to_pipe(self, pipe_outage: _config.PipeOutageConfig) -> None:
        pipe: wntr.network.elements.Pipe = self.wn.get_link(pipe_outage.pipe_name)
        control = wntr.network.controls.ControlAction(pipe, "status", 0)
        control.run_control_action()

    def _record_results(
        self,
        network_results: wntr.sim.SimulationResults,
        desired_pump_curves: tuple[int, ...],
        actual_pump_curves: tuple[int, ...],
        desired_tank_status: tuple[int, ...],
        actual_tank_status: tuple[int, ...],
        time_step: int,
    ) -> None:
        self.recorder.add(network_results)
        self.recorder.pump_curve.append([str(p_c) for p_c in actual_pump_curves])
        self.recorder.pump_curve_desired.append(
            [str(p_c) for p_c in desired_pump_curves]
        )
        self.recorder.tank_status.append(list(actual_tank_status))
        self.recorder.tank_status_desired.append(list(desired_tank_status))
        self.recorder.timestamps.append(self.time)
        self.recorder.time_step.append(time_step)
        self._record_total_water_consumption()

    def _record_initial_values(
        self,
        pump_curves: np.ndarray,
        tank_status: np.ndarray,
        actions_minor: np.ndarray,
    ) -> None:
        self.recorder.timestamps.append(0)
        self.recorder.tank_status.append(list(tank_status))
        self.recorder.tank_status_desired.append(list(tank_status))
        self.recorder.pump_curve.append([str(p_c) for p_c in pump_curves])
        self.recorder.pump_curve_desired.append([str(p_c) for p_c in pump_curves])
        self.recorder.water_consumption_of_junctions = {
            junction[0]: [0] for junction in self.wn.junctions()
        }
        self.recorder.time_step.append(0)
        self.recorder.last_step_demand_minor_agent = np.zeros_like(actions_minor)
        self.recorder.last_step_water_consumption_of_minor_agents = np.zeros_like(
            actions_minor
        )
        self.recorder.current_water_consumption_of_minor_agents = np.zeros_like(
            actions_minor
        )
        self.recorder.water_consumption_until_last_starting_day_curr = np.zeros_like(
            actions_minor
        )
        self.recorder.water_consumption_until_last_starting_day_last = np.zeros_like(
            actions_minor
        )
        if self.track_agent is None:
            return
        for agent_idx in self.track_agent:
            self.recorder.demand_minor_agent[agent_idx] = [0.0]
            self.recorder.expected_demand_minor_agent[agent_idx] = [0.0]
            self.recorder.water_consumption_of_minor_agents[agent_idx] = [0.0]

    def _record_total_water_consumption(self) -> None:
        for junction in self.junctions:
            self.recorder.water_consumption_of_junctions[junction.name].append(
                self.recorder.water_consumption_of_junctions[junction.name][-1]
                + self.get_water_consumption_of_junction(junction)
            )

    def _record_minor_agent_demand(
        self,
        actual_demand_minor_agents: npt.NDArray[np.float32],
    ) -> None:
        self.recorder.last_step_demand_minor_agent = (
            self.recorder.current_demand_minor_agent
        )
        self.recorder.current_demand_minor_agent = actual_demand_minor_agents

    def _record_minor_agent_water_consumption(
        self, water_consumption_minor_agents: npt.NDArray[np.float32], time_step: int
    ) -> None:
        self.recorder.last_step_water_consumption_of_minor_agents = (
            self.recorder.current_water_consumption_of_minor_agents
        )
        self.recorder.current_water_consumption_of_minor_agents = (
            water_consumption_minor_agents
        )
        if self.is_new_day():
            self.recorder.water_consumption_until_last_starting_day_last = (
                self.recorder.water_consumption_until_last_starting_day_curr
            )
            self.recorder.water_consumption_until_last_starting_day_curr = (
                self.recorder.current_water_consumption_of_minor_agents.copy()
            )

    def _record_single_agents(
        self,
        actions_minor: npt.NDArray[np.float32],
        actual_demand_minor_agents: npt.NDArray[np.float32],
        water_consumption_minor_agents: npt.NDArray[np.float32],
    ) -> None:
        if self.track_agent is None:
            return
        for agent_idx in self.track_agent:
            self.recorder.demand_minor_agent[agent_idx].append(
                actual_demand_minor_agents[agent_idx]
            )
            self.recorder.expected_demand_minor_agent[agent_idx].append(
                actions_minor[agent_idx]
            )
            self.recorder.water_consumption_of_minor_agents[agent_idx].append(
                water_consumption_minor_agents[agent_idx]
            )

    ### Time information ###
    def is_last_event_today(self, step_size: int) -> bool:
        return (self.time + step_size) % (3600 * 24) == 0

    def get_datetime(self, time: int | None = None) -> datetime.datetime:
        if time is None:
            time = self.time
        hours, minutes = divmod(time / 60, 60)
        day, hours = divmod(hours, 24)
        return datetime.datetime(2024, 1, int(day) + 1, int(hours), int(minutes))

    def get_formatted_datetime(self, time: int | None = None) -> str:
        if time is None:
            time = self.time
        return f"{self.get_datetime(): Day %d, Time: %H:%M}"

    def get_day_time(self, time: int | None = None) -> datetime.time:
        if time is None:
            time = self.time
        _datetime = self.get_datetime(time)
        return _datetime.time()

    def get_total_hours(self, time: int | None = None) -> int:
        if time is None:
            time = self.time
        return int(time // 3600)

    def is_new_day(self, ignore_first_day: bool = True) -> bool:
        time_ = self.get_day_time()
        if ignore_first_day and self.time == 0:
            return False
        return time_.hour == 0 and time_.minute == 0

    def is_new_week(self) -> bool:
        _datetime = self.get_datetime()
        return _datetime.day == 7 and _datetime.hour == 0 and _datetime.minute == 0

    def is_new_time_period(
        self, time_period: co.TimePeriod, ignore_first_day: bool = True
    ) -> bool:
        if time_period == co.TimePeriod.DAILY:
            return self.is_new_day(ignore_first_day)
        return self.is_new_week(ignore_first_day)

    def percentage_passed(
        self, time: int | None = None, time_period: co.TimePeriod = co.TimePeriod.DAILY
    ) -> float:
        if time is None:
            time = self.time
        if time_period == co.TimePeriod.DAILY:
            return self.percentage_of_day_passed(time)
        total_hours = 24 * 7
        return self.get_total_hours(time) / total_hours

    def percentage_of_day_passed(self, time: int | None = None) -> float:
        if time is None:
            time = self.time
        return self.get_day_time(time).hour / 24

    ### methods for junctions ###
    def set_expected_demand(
        self, junction: wntr.network.Junction, expected_demand: np.float32
    ) -> None:
        junction.demand_timeseries_list.clear()
        junction.demand_timeseries_list.append(
            wntr.network.elements.TimeSeries(
                base=expected_demand.item(),
                model=wntr.network.elements.Registry(self.wn),
            )
        )
        junction._demand = expected_demand

    def set_expected_demands(
        self,
        junctions: list[wntr.network.Junction],
        expected_demands: npt.NDArray[np.float32],
        time_step: int,
    ) -> None:
        rows = 2 if self.time == 0 else 1
        index = (
            pd.Index([self.time * time_step, (self.time + 1) * time_step])
            if self.time == 0
            else pd.Index([self.time * time_step])
        )
        expected_demand_df = pd.DataFrame(
            data=np.zeros((rows, len(junctions))),
            columns=[junction.name for junction in junctions],
            index=index,
        )
        for junction in junctions:
            start_idx, end_idx = self.junction_agent_slice_mapping[junction.name]
            expected_demand = expected_demands[start_idx:end_idx].sum()
            self.set_expected_demand(junction, expected_demand)
            expected_demand_df[junction.name] = expected_demand
        self.recorder.expected_demand.extend(
            [expected_demand_df.iloc[[i]] for i in range(len(expected_demand_df))]
        )

    def get_demand_of_junctions(
        self, log_step: int | None = None
    ) -> npt.NDArray[np.float32]:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                self.recorder.get_demand(junction.name, log_step)
                for junction in self.junctions
            ],
            dtype=np.float32,
        )

    def get_demand_of_agents(
        self, log_step: int | None = None
    ) -> npt.NDArray[np.float32]:
        if log_step is None:
            log_step = self.log_step
        if log_step == self.log_step - 1:
            return self.recorder.last_step_demand_minor_agent
        return self.recorder.current_demand_minor_agent

    def get_junction_from_name(self, name: str) -> wntr.network.Junction:
        return self.wn.get_node(name)

    def get_water_consumption_of_junction(
        self, junction: wntr.network.Junction, log_step: int | None = None
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        return (
            self.recorder.get_demand(junction.name, log_step)
            * self.recorder.time_step[log_step]
        )

    def get_total_water_consumption_of_junction(
        self, junction: wntr.network.Junction, log_step: int | None = None
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        return self.recorder.get_total_water_consumption_of_junction(junction, log_step)

    def get_total_water_consumption_of_junctions(
        self, log_step: int | None = None
    ) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                self.get_total_water_consumption_of_junction(junction, log_step)
                for junction in self.junctions
            ],
            dtype=np.float32,
        )

    def get_water_consumption_of_junction_during_period(
        self,
        junction: wntr.network.elements.Junction,
        log_step: int | None = None,
        time_period: co.TimePeriod = co.TimePeriod.DAILY,
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        total_water_used = self.recorder.get_total_water_consumption_of_junction(
            junction, log_step
        )
        match time_period:
            case co.TimePeriod.DAILY:
                log_step_of_last_starting_day = self._get_log_step_of_last_starting_day(
                    log_step
                )
                return (
                    total_water_used
                    - self.recorder.get_total_water_consumption_of_junction(
                        junction, log_step_of_last_starting_day
                    )
                )
            case co.TimePeriod.WEEKLY:
                # for now, we assure that the simulation is run for max a week
                return total_water_used

    def get_agents_water_consumption(
        self,
        log_step: int | None = None,
        time_period: co.TimePeriod = co.TimePeriod.DAILY,
    ) -> npt.NDArray[np.float32]:
        if log_step is None:
            log_step = self.log_step
        match time_period:
            case co.TimePeriod.DAILY:
                # TODO this cant be right for at least one step
                if log_step == self.log_step - 1:
                    return (
                        self.recorder.last_step_water_consumption_of_minor_agents
                        - self.recorder.water_consumption_until_last_starting_day_last
                    )
                return (
                    self.recorder.current_water_consumption_of_minor_agents
                    - self.recorder.water_consumption_until_last_starting_day_last
                )
            case co.TimePeriod.WEEKLY:
                if log_step == self.log_step - 1:
                    return self.recorder.last_step_water_consumption_of_minor_agents
                return self.recorder.current_water_consumption_of_minor_agents

    def get_water_consumption_of_junctions_during_period(
        self,
        log_step: int | None = None,
        time_period: co.TimePeriod = co.TimePeriod.DAILY,
    ) -> npt.NDArray[np.float32]:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                self.get_water_consumption_of_junction_during_period(
                    junction, log_step, time_period
                )
                for junction in self.junctions
            ],
            dtype=np.float32,
        )

    ### methods for tanks ###
    def set_status_for_tanks(self, tank_status: np.ndarray) -> None:
        for tank_pipe, status in zip(self.tank_pipes, tank_status, strict=True):
            self.set_tank_status(tank_pipe, status)

    def set_init_level_ratio_for_tanks(self, tank_level_ratio: list[float]) -> None:
        for tank, level_ratio in zip(self.tanks, tank_level_ratio, strict=True):
            self.set_init_tank_level_ratio(tank, level_ratio)

    def set_init_tank_level_ratio(
        self, tank: wntr.network.elements.Tank, tank_level_ratio: float
    ) -> None:
        tank.init_level = tank.min_level + tank_level_ratio * (
            tank.max_level - tank.min_level
        )

    def set_tank_status(
        self, tank_pipe: wntr.network.Pipe, status: Literal[0, 1]
    ) -> None:
        control = wntr.network.controls.ControlAction(tank_pipe, "status", status)
        control.run_control_action()

    def get_status_of_tanks(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        if log_step == 0:
            return np.array([p.initial_status for p in self.tank_pipes], dtype=np.int32)
        return np.array(self.recorder.tank_status[log_step], dtype=np.int32)

    def get_tank_status(
        self, tank: wntr.network.elements.Tank, log_step: int | None = None
    ) -> int:
        if log_step is None:
            log_step = self.log_step
        index = self.tank_index_mapping[tank.name]
        return self.get_status_of_tanks(log_step=log_step)[index]

    def get_filled_ratios_of_tanks(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                self.get_tank_filled_ratio(tank, log_step=log_step)
                for tank in self.tanks
            ],
            dtype=np.float32,
        )

    def get_tank_filled_ratio(
        self, tank: wntr.network.elements.Tank, log_step: int | None = None
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        tank_level = self.recorder.get_tank_level(tank, log_step)
        filled_ratio = (tank_level - tank.min_level) / (tank.max_level - tank.min_level)
        return max(0, min(1, filled_ratio))

    ### methods for pumps ###

    def set_pump_speeds(self, pump_curves: np.ndarray) -> None:
        for pump, curve in zip(self.pumps.values(), pump_curves, strict=True):
            self.set_pump_speed(pump.pump, curve)

    def set_pump_speed(
        self, pump: wntr.network.elements.HeadPump, pump_curve: int
    ) -> None:
        if pump_curve == 0:
            pump._user_status = pump._internal_status = (
                wntr.network.base.LinkStatus.Closed
            )
            return
        pump._user_status = wntr.network.base.LinkStatus.Open
        pump._internal_status = wntr.network.base.LinkStatus.Active
        pump.pump_curve_name = f"{pump.name}_{pump_curve}"

    def get_pump_curve(self, pump: _pump.Pump, log_step: int | None = None) -> str:
        if log_step is None:
            log_step = self.log_step
        index = self.pump_index_mapping[pump.name]
        return self.recorder.pump_curve[log_step][index]

    def get_desired_pump_curve(
        self, pump: _pump.Pump, log_step: int | None = None
    ) -> str:
        if log_step is None:
            log_step = self.log_step
        index = self.pump_index_mapping[pump.name]
        return self.recorder.pump_curve_desired[log_step][index]

    def get_pump_efficiencies(self, log_step: int | None = None) -> np.ndarray:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [self.get_pump_efficiency(pump, log_step) for pump in self.pumps.values()],
            dtype=np.float32,
        )

    def get_pump_efficiency(
        self, pump: _pump.Pump, log_step: int | None = None
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        q, _ = self.get_pump_operating_point(pump, log_step)
        index = self.pump_index_mapping[pump.name]
        pump_curve = self.recorder.pump_curve[log_step][index]
        if pump_curve == "0":
            return 1.0
        return pump.get_efficiency(pump_curve, q)

    def get_pump_best_efficiencies(self) -> npt.NDArray[np.float32]:
        return np.array(
            [pump.max_efficiency for pump in self.pumps.values()],
            dtype=np.float32,
        )

    def get_pump_operating_point(
        self, pump: _pump.Pump, log_step: int | None = None
    ) -> tuple[float, float]:
        if log_step is None:
            log_step = self.log_step
        return self.recorder.get_operation_point_of_pump(pump.pump, log_step)

    def get_pump_max_flow_rates(
        self, pump_curves: npt.NDArray[np.int32]
    ) -> npt.NDArray[np.float32]:
        return np.array(
            [
                self.get_pump_max_flow_rate(pump, curve)
                for pump, curve in zip(self.pumps.values(), pump_curves, strict=True)
            ],
            dtype=np.float32,
        )

    def get_pump_max_flow_rate(self, pump: _pump.Pump, curve: int | str) -> float:
        pump_curve = str(curve)
        if pump_curve == "0":
            return 0.0
        return pump.pump_curves[pump_curve].zero_head_flow_rate

    def get_pump_power_consumptions(
        self, log_step: int | None = None
    ) -> npt.NDArray[np.float32]:
        if log_step is None:
            log_step = self.log_step
        return np.array(
            [
                self.get_pump_power_consumption(pump, log_step)
                for pump in self.pumps.values()
            ],
            dtype=np.float32,
        )

    def get_pump_power_consumption(
        self, pump: _pump.Pump, log_step: int | None = None
    ) -> float:
        if log_step is None:
            log_step = self.log_step
        q, _ = self.get_pump_operating_point(pump, log_step)
        index = self.pump_index_mapping[pump.name]
        pump_curve = self.recorder.pump_curve[log_step][index]
        if pump_curve == "0":
            return 0.0
        return pump.get_power_consumption(pump_curve, q)  # in W

    def get_pump_max_power_consumptions(self) -> npt.NDArray[np.float32]:
        return np.array(
            [pump.max_power_consumption for pump in self.pumps.values()],
            dtype=np.float32,
        )

    def get_pump_min_power_consumptions(self) -> npt.NDArray[np.float32]:
        return np.array(
            [pump.min_power_consumption for pump in self.pumps.values()],
            dtype=np.float32,
        )

    def get_pump_energy_consumption(self, log_step: int | None = None) -> float:
        if log_step is None:
            log_step = self.log_step
        return (
            self.get_pump_power_consumption(log_step)
            * self.recorder.time_step[log_step]
        )  # in Ws

    def _get_log_step_of_last_starting_day(self, log_step: int) -> int:
        if log_step == 0:
            return 0
        timestamps = self.recorder.timestamps[:log_step]
        for i, timestamp in enumerate(timestamps[::-1]):
            if timestamp % 86400 == 0:
                return log_step - i


def _get_junction_agent_slice_mapping(
    junction_agent_mapping: dict[str, int],
) -> dict[str, tuple[int, int]]:
    junction_agent_slice_mapping = {}
    start = 0
    for junction_name, agent_index in junction_agent_mapping.items():
        junction_agent_slice_mapping[junction_name] = (start, start + agent_index)
        start += agent_index
    return junction_agent_slice_mapping
