import itertools

import numpy as np
import tqdm

import major_minor_wds.common as co
from major_minor_wds.eval import MetricName, eval_scenario


def compute_heat_map(exp_name: str, scenario: str) -> None:
    tank_1_init_levels = np.linspace(0.0, 1, 11)
    tank_2_init_levels = np.linspace(0.0, 1, 11)
    size_1 = len(tank_1_init_levels)
    size_2 = len(tank_2_init_levels)
    init_levels_combinations = itertools.product(tank_1_init_levels, tank_2_init_levels)

    efficiencies = np.zeros((size_1 * size_2, 1))
    power = np.zeros((size_1 * size_2, 1))
    for i, init_levels in enumerate(tqdm.tqdm(init_levels_combinations)):
        _, metric = eval_scenario(
            run_name=exp_name,
            scenario=scenario,
            init_tank_levels=init_levels,
            store=False,
            plot=False,
            print_reward=False,
        )
        efficiencies[i] = metric.get_metric(MetricName.MEAN_EFFICIENCY)
        power[i] = metric.get_metric(MetricName.MEAN_POWER_CONSUMPTION)
    efficiencies = efficiencies.reshape(size_1, size_2)
    power = power.reshape(size_1, size_2)

    np.savetxt(
        co.RESULT_EVAL_DIR / f"eff_diff_init_tank_levels_{scenario}.csv",
        efficiencies,
        delimiter=",",
    )

    np.savetxt(
        co.RESULT_EVAL_DIR / f"power_diff_init_tank_levels_{scenario}.csv",
        power,
        delimiter=",",
    )


compute_heat_map(None, "simple")
