import json
from typing import TypeVar

import numpy as np
import wntr


def extract_groups_from_network(
    wn: wntr.network.WaterNetworkModel,
    patterns: list[str] | None = None,
    to_json: bool = False,
) -> dict[str, list[str]] | None:
    if patterns is None:
        patterns = wn.pattern_name_list
    groups = {pattern_name: [] for pattern_name in patterns}
    for _, junction in wn.junctions():
        pattern_name = junction.demand_timeseries_list[0].pattern_name
        if pattern_name in groups:
            groups[pattern_name].append(junction.name)
    if not to_json:
        return groups
    return json.dumps(groups)


def extract_junctions_to_exclude_from_network(
    wn: wntr.network.WaterNetworkModel,
    patterns_to_exclude: set[str] | None = None,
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


if __name__ == "__main__":
    import major_minor_wds.common as co

    NETWORK_PATH = co.NETWORK_DIR / "CTOWN.inp"
    wn = wntr.network.WaterNetworkModel(NETWORK_PATH)
    groups = extract_groups_from_network(wn, to_json=True)
    exclude = extract_junctions_to_exclude_from_network(wn, to_json=True)
    print(groups)
    print(exclude)
    print("Total junctions:", len(wn.junction_name_list))
    print("Total: ", len(exclude) + sum(len(group) for group in groups.values()))
