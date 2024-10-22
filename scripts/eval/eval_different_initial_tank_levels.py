import itertools

import numpy as np
import tqdm

import major_minor_wds.common as co
from major_minor_wds.eval import MetricName, eval_scenario


def compute_heat_map(exp_name: str, scenario: str) -> None:
    tank_1_init_levels = np.linspace(0.2, 1, 9)
    tank_2_init_levels = np.linspace(0.2, 1, 9)
    size_1 = len(tank_1_init_levels)
    size_2 = len(tank_2_init_levels)
    init_levels_combinations = itertools.product(tank_1_init_levels, tank_2_init_levels)

    efficiencies = np.zeros((size_1 * size_2, 1))
    power = np.zeros((size_1 * size_2, 1))
    water_consumption = np.zeros((size_1 * size_2, 1))
    np.random.seed(41)
    for i, init_levels in enumerate(
        tqdm.tqdm(init_levels_combinations, total=size_1 * size_2)
    ):
        _, metric = eval_scenario(
            run_name=exp_name,
            scenario=scenario,
            init_tank_levels=init_levels,
            store=False,
            plot=False,
            print_reward=False,
            deterministic_demand=True,
        )
        efficiencies[i] = metric.get_metric(MetricName.MEAN_EFFICIENCY)
        power[i] = metric.get_metric(MetricName.MEAN_POWER_CONSUMPTION)
        water_consumption[i] = metric.get_metric(MetricName.TOTAL_WATER_CONSUMPTION)
    efficiencies = efficiencies.reshape(size_1, size_2)
    power = power.reshape(size_1, size_2)
    water_consumption = water_consumption.reshape(size_1, size_2)
    _save_results(efficiencies, scenario, "efficiency")
    _save_results(power, scenario, "power")
    _save_results(water_consumption, scenario, "water_consumption")


def _save_results(data: np.ndarray, scenario: str, typ: str) -> None:
    np.savetxt(
        co.RESULT_EVAL_DIR / f"{typ}_diff_init_tank_levels_{scenario}.csv",
        data,
        delimiter=",",
    )


compute_heat_map("PPO_2024-10-15_12-00-32", "coop")
compute_heat_map(None, "simple")
compute_heat_map("PPO_2024-10-09_12-17-04", "base")
