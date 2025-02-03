import itertools

import numpy as np
import tqdm

import major_minor_wds.common as co
from major_minor_wds.eval import (
    Evaluator,
    MetricName,
    eval_scenario,
    get_default_pickle_file_path,
)


def compute_heat_map(exp_name: str | None, scenario: str) -> None:
    tank_1_init_levels = np.linspace(0.2, 1, 9)
    tank_2_init_levels = np.linspace(0.2, 1, 9)
    size_1 = len(tank_1_init_levels)
    size_2 = len(tank_2_init_levels)
    init_levels_combinations = itertools.product(tank_1_init_levels, tank_2_init_levels)

    n_metric = len(MetricName)
    metrics = [np.zeros((size_1 * size_2,)) for _ in range(n_metric)]
    np.random.seed(41)
    for i, init_levels in enumerate(
        tqdm.tqdm(init_levels_combinations, total=size_1 * size_2)
    ):
        path = get_default_pickle_file_path(
            exp_name, scenario, init_tank_levels=init_levels
        )
        if not path.exists():
            _, evaluator = eval_scenario(
                run_name=exp_name,
                scenario=scenario,
                init_tank_levels=init_levels,
                store=False,
                plot=False,
                print_reward=False,
                deterministic_demand=True,
                exclude_water_deviation_cost=True,
            )
        else:
            evaluator = Evaluator.from_pickle_file(path)
        for j, metric_name in enumerate(MetricName):
            metrics[j][i] = evaluator.get_metric(metric_name)

    for i, metric_name in enumerate(MetricName):
        _save_results(metrics[i].reshape(size_1, size_2), scenario, metric_name)


def _save_results(data: np.ndarray, scenario: str, metric: MetricName) -> None:
    np.savetxt(
        co.RESULT_EVAL_DIR / f"{metric}_diff_init_tank_levels_{scenario}.csv",
        data,
        delimiter=",",
    )


if __name__ == "__main__":
    compute_heat_map("PPO_2024-12-16_10-07-17", "coop")
    compute_heat_map(None, "simple")
    compute_heat_map("PPO_2024-12-06_19-58-49", "base")
