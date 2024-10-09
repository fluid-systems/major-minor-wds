import json
import pathlib as pl
from typing import TypeVar

import numpy as np
import wntr
from ray.rllib.policy.policy import Policy
from ray.tune.analysis import ExperimentAnalysis
from scipy.interpolate import interp1d

import major_minor_wds.common as co
import major_minor_wds.config as _config


def restore_policy(
    exp_name: str, metric: str | None = None, mode: str | None = None
) -> Policy:
    if metric is None:
        metric = "env_runners/episode_reward_mean"
    if mode is None:
        mode = "max"
    checkpoint_dir = co.RESULT_DIR / exp_name
    experiment = ExperimentAnalysis(checkpoint_dir)
    best_trial = experiment.get_best_trial(metric=metric, mode=mode)
    best_checkpoint = experiment.get_best_checkpoint(
        best_trial, metric=metric, mode=mode
    )
    return Policy.from_checkpoint(best_checkpoint)["default_policy"]


def extract_max_demand_from_network(
    wn: wntr.network.WaterNetworkModel, exclude: set[str] | None = None
) -> tuple[float, float]:
    max_demand = 0.0
    max_base_demand = 0.0
    for _, junction in wn.junctions():
        if junction.name in exclude:
            continue
        bases_demand = junction.demand_timeseries_list[0].base_value
        pattern = wn.get_pattern(junction.demand_timeseries_list[0].pattern_name)
        multiplier = pattern.multipliers if pattern else None
        demand = bases_demand if multiplier is None else bases_demand * max(multiplier)
        max_demand = max(max_demand, demand)
        max_base_demand = max(max_base_demand, bases_demand)
    return max_demand, max_base_demand


def extract_max_daily_water_usage_from_network(
    wn: wntr.network.WaterNetworkModel, hours: int = 24, exclude: set[str] | None = None
) -> float:
    max_daily_water_usage = 0.0
    exclude = exclude or set()
    for name, junction in wn.junctions():
        if name in exclude:
            continue
        bases_demand = junction.demand_timeseries_list[0].base_value
        pattern = wn.get_pattern(junction.demand_timeseries_list[0].pattern_name)
        multiplier = pattern.multipliers if pattern else None
        if multiplier is None:
            water_usage = bases_demand * hours * 3600
        else:
            water_usage = bases_demand * sum(multiplier[:hours]) * 3600
        max_daily_water_usage = max(max_daily_water_usage, water_usage)
    return max_daily_water_usage


def extract_min_daily_water_usage_from_network(
    wn: wntr.network.WaterNetworkModel,
    exclude: set[str],
    hours: int = 24,
) -> float:
    min_daily_water_usage = np.inf
    for _, junction in wn.junctions():
        if junction.name in exclude:
            continue
        bases_demand = junction.demand_timeseries_list[0].base_value
        pattern = wn.get_pattern(junction.demand_timeseries_list[0].pattern_name)
        multiplier = pattern.multipliers if pattern else None
        if multiplier is None:
            water_usage = bases_demand * hours * 3600
        else:
            water_usage = bases_demand * sum(multiplier[:hours]) * 3600
        min_daily_water_usage = min(min_daily_water_usage, water_usage)
    return min_daily_water_usage


def extract_groups_from_network(
    wn: wntr.network.WaterNetworkModel,
    patterns: list[str] | None = None,
    to_json: bool = False,
) -> list[_config.AgentGroupConfig] | None:
    if patterns is None:
        patterns = wn.pattern_name_list
    groups = [
        _config.AgentGroupConfig(name=pattern_name, junctions=[])
        for pattern_name in patterns
    ]
    name_to_idx = {group.name: idx for idx, group in enumerate(groups)}
    for _, junction in wn.junctions():
        pattern_name = junction.demand_timeseries_list[0].pattern_name
        if pattern_name in name_to_idx:
            groups[name_to_idx[pattern_name]].junctions.append(junction.name)
    if not to_json:
        return groups
    return json.dumps([group.model_dump() for group in groups])


def extract_junctions_to_exclude_from_network(
    wn: wntr.network.WaterNetworkModel,
    patterns_to_exclude: set[str] | None = None,
    exclude_zero_base_demand: bool = True,
    to_json: bool = False,
) -> list[str]:
    patterns = set(wn.pattern_name_list)
    patterns_to_exclude = patterns_to_exclude or set()
    junctions_to_exclude = []
    for _, junction in wn.junctions():
        pattern_name = junction.demand_timeseries_list[0].pattern_name
        if pattern_name in patterns_to_exclude:
            junctions_to_exclude.append(junction.name)
            continue
        if pattern_name not in patterns:
            junctions_to_exclude.append(junction.name)
        if (
            exclude_zero_base_demand
            and junction.demand_timeseries_list[0].base_value == 0
        ):
            junctions_to_exclude.append(junction.name)
    if not to_json:
        return junctions_to_exclude
    return json.dumps(junctions_to_exclude)


def remove_initial_settings(wn: wntr.network.WaterNetworkModel) -> None:
    for name in wn.control_name_list:
        wn.remove_control(name)
    for name in wn.pump_name_list:
        wn.remove_curve(name)
    for _, tank in wn.tanks():
        tank.min_level = 0.0
    for _, valve in wn.valves():
        valve.initial_status = 1
        valve._internal_status, valve._user_status = 1, 1


T = TypeVar("T", np.ndarray, float)


def normalize(
    x: T,
    x_min: np.ndarray | float,
    x_max: np.ndarray | float,
    upper_bound: float,
    lower_bound: float,
) -> T:
    return (upper_bound - lower_bound) * (x - x_min) / (x_max - x_min) + lower_bound


def compute_tank_dimensions(
    total_volume: float, n_tanks: int, d: float | None = None, h: float | None = None
) -> tuple[float, float]:
    if d is None and h is None:
        raise ValueError("Either d or h must be provided")
    if d is not None and h is not None:
        raise ValueError("Only one of d or h must be provided")
    if d is not None:
        h = total_volume / (n_tanks * np.pi * (d / 2) ** 2)
    else:
        d = 2 * np.sqrt(total_volume / (n_tanks * np.pi * h))
    return d, h


def generate_demand_pattern_from_model(
    wn: wntr.network.WaterNetworkModel,
    pattern_name: str,
    n_days: int,
    base_demand: float,
) -> list[float]:
    pattern = wn.get_pattern(pattern_name).multipliers
    interp_func = interp1d(range(len(pattern)), pattern, kind="cubic")
    new_x = np.linspace(0, len(pattern) - 1, 24)
    new_pattern = interp_func(new_x)
    mean = np.mean(new_pattern)
    demand = base_demand * new_pattern * (1 / mean)
    return list(demand) * n_days


if __name__ == "__main__":
    import major_minor_wds.common as co

    NETWORK_PATH = co.NETWORK_DIR / "anytown_modified.inp"
    wn = wntr.network.WaterNetworkModel(NETWORK_PATH)
    demand_pattern = generate_demand_pattern_from_model(wn, "1", 7, 0.00000484)
    print("Max demand: ", max(demand_pattern))
    print("Min demand: ", min(demand_pattern))
    print("Daily usage: ", sum(demand_pattern[:24]) * 3600)
    print(demand_pattern)
    # groups = extract_groups_from_network(wn, to_json=True)
    # exclude = extract_junctions_to_exclude_from_network(wn, to_json=False)
    # print(groups)
    # print(exclude)
    # print("len exclude", len(exclude))
    # exclude = set(exclude)
    # # exclude.add("J93")
    # max_demand, max_base_demand = extract_max_demand_from_network(wn, exclude=exclude)
    # print(max_demand)
    # print(max_base_demand)
    # max_daily_water_usage = extract_max_daily_water_usage_from_network(
    #     wn, exclude=exclude
    # )
    # print(max_daily_water_usage)
    # min_daily_water_usage = extract_min_daily_water_usage_from_network(wn, set(exclude))
    # print(min_daily_water_usage)
