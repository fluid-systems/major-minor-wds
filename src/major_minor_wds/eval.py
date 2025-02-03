import dataclasses
import pathlib as pl
import pickle
from enum import StrEnum
from typing import Literal, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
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
    PUMP_SWITCHES = "pump_switches"
    TANK_SWITCHES = "tank_switches"
    CUMULATIVE_REWARD = "cumulative_reward"
    DISCOUNTED_REWARD = "discounted_reward"
    VARIANCE_TOTAL_WATER_CONSUMPTION = "variance_total_water_consumption"
    GINI_COEFFICIENT = "gini_coefficient"
    DEMAND_MET = "demand_met"
    PERCENTAGE_DEMAND_NOT_MET = "percentage_demand_not_met"


@dataclasses.dataclass(frozen=True, slots=True)
class Metric:
    name: MetricName
    value: float | bool | int
    unit: str | None = None

    def display(self) -> Self:
        value = f"{self.value:.3f}" if isinstance(self.value, float) else self.value
        print(f"{self.name}: {value} {self.unit if self.unit else ''}")
        return self


@dataclasses.dataclass(frozen=True, slots=True)
class Evaluator:
    wn_env: WaterNetworkEnv
    config: _config.EvalConfig
    reward: list[float]
    gamma: float
    _metrics: dict[MetricName, Metric] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_pickle_file(cls, path: pl.Path) -> Self:
        with path.open("rb") as f:
            return pickle.load(f)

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
        print("Evaluation Results:")
        for metric in self._metrics.values():
            metric.display()
        print("-" * 20)
        return self

    def evaluate_cumulative_reward(self) -> Self:
        self._metrics[MetricName.CUMULATIVE_REWARD] = Metric(
            MetricName.CUMULATIVE_REWARD, self._compute_cumulative_reward(), None
        )
        return self

    def evaluate_cost(self) -> Self:
        self._metrics[MetricName.DISCOUNTED_REWARD] = Metric(
            MetricName.DISCOUNTED_REWARD, self._compute_discounted_reward(), None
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
            "%",
        )
        return self

    def evaluate_mean_power_consumption(self) -> Self:
        self._metrics[MetricName.MEAN_POWER_CONSUMPTION] = Metric(
            MetricName.MEAN_POWER_CONSUMPTION,
            self._compute_mean_power_consumption(),
            self.config.power_unit,
        )
        return self

    def evaluate_pump_switches(self) -> Self:
        self._metrics[MetricName.PUMP_SWITCHES] = Metric(
            MetricName.PUMP_SWITCHES,
            self._compute_number_of_pump_switches(),
            None,
        )
        return self

    def evaluate_tank_switches(self) -> Self:
        self._metrics[MetricName.TANK_SWITCHES] = Metric(
            MetricName.TANK_SWITCHES,
            self._compute_number_of_tank_switches(),
            None,
        )

    def evaluate_variance_total_water_consumption(self) -> Self:
        self._metrics[MetricName.VARIANCE_TOTAL_WATER_CONSUMPTION] = Metric(
            MetricName.VARIANCE_TOTAL_WATER_CONSUMPTION,
            self._compute_variance_total_water_consumption(),
            self.config.water_unit,
        )

    def evaluate_gini_coefficient_of_total_water_consumption(self) -> Self:
        self._metrics[MetricName.GINI_COEFFICIENT] = Metric(
            MetricName.GINI_COEFFICIENT,
            self._compute_gini_coefficient_of_total_water_consumption(),
            None,
        )

    def evaluate_demand_met(self) -> Self:
        self._metrics[MetricName.DEMAND_MET] = Metric(
            MetricName.DEMAND_MET,
            self._compute_demand_met(),
            None,
        )

    def evaluate_percentage_demand_not_met(self) -> Self:
        self._metrics[MetricName.PERCENTAGE_DEMAND_NOT_MET] = Metric(
            MetricName.PERCENTAGE_DEMAND_NOT_MET,
            self._compute_percentage_demand_not_met(),
            "%",
        )

    def _compute_percentage_demand_not_met(self) -> float:
        expected_demand = pd.concat(self.wn_env.recorder.expected_demand)
        actual_demand = pd.concat(self.wn_env.recorder.demand)[expected_demand.columns]
        diff = (actual_demand.to_numpy() - expected_demand.to_numpy()).sum()
        return np.abs(diff) / expected_demand.to_numpy().sum() * 100

    def _compute_demand_met(self) -> bool:
        return self._compute_percentage_demand_not_met() / 100 < 0.001

    def _compute_gini_coefficient_of_total_water_consumption(self) -> float:
        x = self.wn_env.recorder.current_water_consumption_of_minor_agents
        x = np.sort(x)
        n = len(x)
        cumulative_sum = np.cumsum(x)
        gini = (n + 1 - 2 * np.sum(cumulative_sum) / cumulative_sum[-1]) / n
        return gini

    def _compute_variance_total_water_consumption(self) -> float:
        return (
            np.var(self.wn_env.recorder.current_water_consumption_of_minor_agents)
            * co.WATER_UNIT_TO_FACTOR[self.config.water_unit]
        )

    def _compute_cumulative_reward(self) -> float:
        return np.sum(self.reward)

    def _compute_discounted_reward(self) -> float:
        discounts = np.array([self.gamma**i for i in range(len(self.reward))])

        discounted_rewards = np.array(self.reward) * discounts
        return np.sum(discounted_rewards)

    def _compute_number_of_tank_switches(self) -> int:
        total_tank_switches = 0
        for i, _ in enumerate(self.wn_env.tanks):
            tank_status = np.array(
                [self.wn_env.recorder.tank_status[j][i] for j in self.range],
                dtype=np.int32,
            )
            total_tank_switches += (tank_status[1:] != tank_status[:-1]).sum()
        return int(total_tank_switches)

    def _compute_number_of_pump_switches(self) -> int:
        total_pump_switches = 0
        for i, _ in enumerate(self.wn_env.pumps):
            pump_curves = np.array(
                [int(self.wn_env.recorder.pump_curve[j][i]) for j in self.range],
                dtype=np.int32,
            )
            total_pump_switches += (pump_curves[1:] != pump_curves[:-1]).sum()
        return int(total_pump_switches)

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
            [
                self.wn_env.get_pump_efficiencies(i)
                for i in self.range
                if self.wn_env.get_pump_efficiencies(i) != 1
            ][1:]
        )
        return efficiencies.mean() * 100


def eval_scenario(
    scenario: Literal["coop", "base", "simple"],
    run_name: str | None = None,
    init_tank_levels: list[float] | None = None,
    store: bool = False,
    model_name: str | None = None,
    display: bool = True,
    print_reward: bool = True,
    plot: bool = False,
    to_pickle: bool = False,
    pickle_file_name: str | None = None,
    deterministic_demand: bool = True,
    outage: bool = False,
    start_time: int | None = None,
    seed: int | None = None,
    exclude_water_deviation_cost: bool = True,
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
    env.config.simulation.stop_time = 3600 * 24 * 7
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
    rewards = []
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
        rewards.append(reward)
        done = terminated or truncated
    if plot or store:
        plotter = ResultPlotter(env.wn_env, rewards=rewards)
        plotter.plot_all(combined=False, save_dir=co.PLOT_DIR if store else None)
    gamma = 0.99
    evaluator = Evaluator(
        env.wn_env,
        _config.EvalConfig(),
        reward=rewards,
        gamma=gamma,
    ).evaluate_all()
    if display:
        evaluator.display()
    if to_pickle:
        if pickle_file_name is None:
            init_tank_levels = init_tank_levels or [
                t.init_level for t in env.wn_env.tanks
            ]
            pickle_file_name = get_default_pickle_file_name(
                run_name, scenario, init_tank_levels, outage, start_time
            )
        store_wn_env_path = co.RESULT_EVAL_DIR / pickle_file_name
        with store_wn_env_path.open("wb") as f:
            # the simulator object cannot be pickled so we set it to None
            evaluator.wn_env.simulator = None
            pickle.dump(evaluator, f)
    return env, evaluator


def get_default_pickle_file_name(
    run_name: str | None,
    scenario: str,
    init_tank_levels: list[float],
    outage: bool = False,
    start_time: int | None = None,
) -> str:
    tank_levels_str = "_".join([f"{int(i*100)}" for i in init_tank_levels])
    pickle_file_name = f"{scenario}_{tank_levels_str}"
    if run_name:
        pickle_file_name = f"{run_name}_{pickle_file_name}"
    if outage:
        assert start_time is not None
        pickle_file_name = f"{pickle_file_name}_outage_{start_time}"
    return f"{pickle_file_name}.pkl"


def get_default_pickle_file_path(
    run_name: str | None,
    scenario: str,
    init_tank_levels: list[float],
    outage: bool = False,
    start_time: int | None = None,
) -> pl.Path:
    return co.RESULT_EVAL_DIR / get_default_pickle_file_name(
        run_name, scenario, init_tank_levels, outage, start_time
    )


if __name__ == "__main__":
    import itertools
    import tqdm

    tank_1_init_levels = np.linspace(0, 1, 11)
    tank_2_init_levels = np.linspace(0, 1, 11)
    tank_levels = [0.3, 0.3]
    outage = 3600 * 24 * 1
    for t1, t2 in tqdm.tqdm(
        itertools.product(tank_1_init_levels, tank_2_init_levels), total=121
    ):
        eval_scenario(
            scenario="simple",
            init_tank_levels=[t1, t2],
            print_reward=False,
            plot=False,
            outage=False,
            start_time=outage,
            to_pickle=True,
        )
        # eval_scenario(
        #     run_name="PPO_2024-12-16_10-07-17",
        #     scenario="coop",
        #     init_tank_levels=[t1, t2],
        #     print_reward=False,
        #     plot=False,
        #     outage=False,
        #     start_time=outage,
        #     to_pickle=True,
        # )
        # eval_scenario(
        #     run_name="PPO_2024-12-06_19-58-49",
        #     scenario="base",
        #     init_tank_levels=[t1, t2],
        #     print_reward=False,
        #     plot=False,
        #     outage=False,
        #     start_time=outage,
        #     to_pickle=True,
        # )

    # eval_scenario(
    #     scenario="coop",
    #     run_name="PPO_2024-12-15_15-46-53",
    #     init_tank_levels=tank_levels,
    #     print_reward=False,
    #     plot=False,
    #     outage=False,
    #     start_time=outage,
    #     to_pickle=True,
    # )

    # eval_scenario(
    #     run_name="PPO_2024-12-06_19-58-54",
    #     scenario="base",
    #     init_tank_levels=tank_levels,
    #     print_reward=False,
    #     plot=False,
    #     outage=False,
    #     start_time=outage,
    #     to_pickle=True,
    # )
