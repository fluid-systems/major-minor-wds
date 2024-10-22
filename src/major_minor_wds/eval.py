import dataclasses
import pathlib as pl
import pickle
from enum import StrEnum
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
from ray.rllib.utils.spaces.space_utils import clip_action

import major_minor_wds.common as co
import major_minor_wds.config as _config
import major_minor_wds.utils as utils
from major_minor_wds.environment.base_env import BaseEnv
from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.environment.simple_control_env import SimpleControlEnv
from major_minor_wds.environment.wn_env import WaterNetworkEnv
from major_minor_wds.plotter import ResultPlotter


class MetricName(StrEnum):
    TOTAL_ENERGY_CONSUMPTION = "total_energy_consumption"
    TOTAL_WATER_CONSUMPTION = "total_water_consumption"
    DAILY_WATER_CONSUMPTION = "daily_water_consumption"
    MEAN_EFFICIENCY = "mean_efficiency"
    MEAN_POWER_CONSUMPTION = "mean_power_consumption"
    # PUMP_SWITCHES = "pump_switches"
    # TANK_SWITCHES = "tank_switches"
    # DEMAND_MET = "demand_met"
    # FAIRNESS = "fairness"
    CUMULATIVE_REWARD = "cumulative_reward"


@dataclasses.dataclass(frozen=True, slots=True)
class Metric:
    name: MetricName
    value: float | bool
    unit: str | None = None

    def display(self) -> Self:
        print(f"{self.name}: {self.value} {self.unit if self.unit else ''}")
        return self


@dataclasses.dataclass(frozen=True, slots=True)
class Evaluator:
    wn_env: WaterNetworkEnv
    config: _config.EvalConfig
    cumulative_reward: float
    _metrics: dict[MetricName, Metric] = dataclasses.field(default_factory=dict)

    @property
    def range(self) -> range:
        return range(len(self.wn_env.recorder.timestamps))

    @property
    def time_steps(self) -> npt.NDArray[np.int32]:
        return np.array(self.wn_env.recorder.time_step, dtype=np.int32)

    def get_metric(self, metric_name: MetricName) -> float:
        return self._metrics[metric_name].value

    def evaluate_all(self) -> Self:
        self._metrics.clear()
        methods = [
            method
            for method in dir(self)
            if method.startswith("evaluate_") and method != "evaluate_all"
        ]
        for method in methods:
            getattr(self, method)()

        return self

    def display(self) -> Self:
        for metric in self._metrics.values():
            metric.display()
        return self

    def evaluate_cumulative_reward(self) -> Self:
        self._metrics[MetricName.CUMULATIVE_REWARD] = Metric(
            MetricName.CUMULATIVE_REWARD, self.cumulative_reward, None
        )
        return self

    def evaluate_total_energy_consumption(self) -> Self:
        self._metrics[MetricName.TOTAL_ENERGY_CONSUMPTION] = Metric(
            MetricName.TOTAL_ENERGY_CONSUMPTION,
            self._compute_total_energy_consumption(),
            self.config.energy_unit,
        )

        return self

    def evaluate_total_water_consumption(self) -> Self:
        self._metrics[MetricName.TOTAL_WATER_CONSUMPTION] = Metric(
            MetricName.TOTAL_WATER_CONSUMPTION,
            self._compute_total_water_consumption(),
            self.config.water_unit,
        )
        return self

    def evaluate_daily_mean_water_consumption(self) -> Self:
        self._metrics[MetricName.DAILY_WATER_CONSUMPTION] = Metric(
            MetricName.DAILY_WATER_CONSUMPTION,
            self._compute_daily_mean_water_consumption(),
            self.config.water_unit,
        )
        return self

    def evaluate_mean_efficiency(self) -> Self:
        self._metrics[MetricName.MEAN_EFFICIENCY] = Metric(
            MetricName.MEAN_EFFICIENCY,
            self._compute_mean_efficiency(),
            None,
        )
        return self

    def evaluate_mean_power_consumption(self) -> Self:
        self._metrics[MetricName.MEAN_POWER_CONSUMPTION] = Metric(
            MetricName.MEAN_POWER_CONSUMPTION,
            self._compute_mean_power_consumption(),
            self.config.power_unit,
        )
        return self

    def _compute_mean_power_consumption(self) -> np.float32:
        # first element is only the initial value, therefore we skip it
        power_consumptions = np.array(
            [self.wn_env.get_pump_power_consumptions(i) for i in self.range][1:]
        )
        return (
            power_consumptions.mean() * co.POWER_UNIT_TO_FACTOR[self.config.power_unit]
        )

    def _compute_total_energy_consumption(self) -> np.float32:
        power_consumptions = np.array(
            [self.wn_env.get_pump_power_consumptions(i) for i in self.range]
        )
        total_power_consumption: npt.NDArray[np.float32] = power_consumptions.sum(
            axis=1
        )
        total_energy_consumption = (total_power_consumption * self.time_steps).sum()
        return (
            total_energy_consumption * co.ENERGY_UNIT_TO_FACTOR[self.config.energy_unit]
        )

    def _compute_total_water_consumption(self) -> np.float32:
        total_consumption = np.array(
            [
                consumption[-1]
                for consumption in self.wn_env.recorder.water_consumption_of_junctions.values()
            ],
            dtype=np.float32,
        ).sum()
        return total_consumption * co.WATER_UNIT_TO_FACTOR[self.config.water_unit]

    def _compute_daily_mean_water_consumption(self) -> np.float32:
        days = self.wn_env.get_total_hours() // 24
        return self._compute_total_water_consumption() / days

    def _compute_mean_efficiency(self) -> np.float32:
        efficiencies = np.array(
            [self.wn_env.get_pump_efficiencies(i) for i in self.range][1:]
        )
        return efficiencies.mean()


def eval_scenario(
    scenario: Literal["coop", "base", "simple"],
    run_name: str | None = None,
    init_tank_levels: list[float] | None = None,
    store: bool = False,
    model_name: str | None = None,
    display: bool = True,
    print_reward: bool = True,
    plot: bool = True,
    store_wn_env_file_name: str | None = None,
    deterministic_demand: bool = True,
    outage: bool = False,
    start_time: int | None = None,
    seed: int | None = None,
    exclude_water_deviation_cost: bool = False,
) -> tuple[BaseEnv, Evaluator]:
    match scenario:
        case "coop" | "base":
            restored_policy = utils.restore_policy(run_name)
            env_config = restored_policy.config["env_config"]
            env = (
                CooperativeScenarioEnv(env_config)
                if scenario == "coop"
                else BaseScenarioEnv(env_config)
            )
        case "simple":
            model_name = "anytown_modified"
            env_config = _config.EnvConfig.from_json_path(
                co.CONFIG_DIR / f"base_scenario_{model_name}.json"
            ).model_dump()
            env = SimpleControlEnv(env_config, high_curve=3, low_curve=1)
    if isinstance(env, BaseScenarioEnv):
        env.config.agents.minor_agent.actions.deterministic = deterministic_demand
    env.config.reward.print_reward = print_reward
    if outage:
        outage_config = _config.OutageConfig(
            active=True,
            pump_outages=[
                _config.PumpOutageConfig(
                    event_type=_config.OutageEventType.ONCE,
                    start_time=start_time,
                    pump_name="82",
                    max_curve=1,
                )
            ],
        )
        env.wn_env.outage_config = outage_config
    if exclude_water_deviation_cost:
        env.config.reward.usage_cost_factor = 0
    options = {"init_tank_level_ratios": init_tank_levels or None}
    obs, _ = env.reset(options=options, seed=None)
    done = False
    cumulative_reward = 0
    while not done:
        action = None
        if scenario in ("coop", "base"):
            obs = env.flatten_obs(obs)
            action = restored_policy.compute_single_action(obs, explore=False)[0]
        if scenario == "coop":
            minor_action, major_action = action
            minor_action = clip_action(minor_action, env.action_space[0])
            action = (minor_action, major_action)
        obs, reward, terminated, truncated, _ = env.step(action)
        cumulative_reward += reward
        done = terminated or truncated
    print(f"Cumulative reward: {cumulative_reward}")
    if plot or store:
        plotter = ResultPlotter(env.wn_env)
        plotter.plot_all(combined=False, save_dir=co.PLOT_DIR if store else None)
    evaluator = Evaluator(
        env.wn_env, _config.EvalConfig(), cumulative_reward=cumulative_reward
    ).evaluate_all()
    if display:
        evaluator.display()
    if store_wn_env_file_name is not None:
        store_wn_env_path = co.RESULT_EVAL_DIR / store_wn_env_file_name
        with store_wn_env_path.open("wb") as f:
            # the simulator object cannot be pickled so we set it to None
            env.wn_env.simulator = None
            pickle.dump(env.wn_env, f)
    return env, evaluator


if __name__ == "__main__":
    eval_scenario(
        scenario="simple",
        init_tank_levels=[1.0, 1.0],
        store_wn_env_file_name="simple.pkl",
        plot=True,
    )
