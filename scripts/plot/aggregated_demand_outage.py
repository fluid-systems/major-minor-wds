import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import major_minor_wds.common as co
from major_minor_wds.eval import (
    Evaluator,
    Metric,
    MetricName,
    get_default_pickle_file_path,
)
from major_minor_wds.plotter import Labels, ResultPlotter

plt.switch_backend("pgf")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
plt.style.use(co.DATA_DIR / f"{co.STYLE}.mplstyle")

start_time = 3600 * 24
tank_levels = [0.3, 0.3]
outage = 3600 * 24 * 1
PATHS = [
    get_default_pickle_file_path(
        "PPO_2024-12-06_19-58-54",
        "base",
        tank_levels,
        outage=True,
        start_time=start_time,
    ),
    get_default_pickle_file_path(
        "PPO_2024-12-15_15-46-53",
        "coop",
        tank_levels,
        outage=True,
        start_time=start_time,
    ),
    # get_default_pickle_file_path(
    #     "PPO_2024-12-16_10-07-17",
    #     "coop",
    #     tank_levels,
    #     outage=True,
    #     start_time=start_time,
    # ),
]

linestyles = [":", "--"]
labels = [
    Labels.DESIRED(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.ACTUAL(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
titles = [
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
n_plots = len(PATHS)
fig, axs = plt.subplots(ncols=n_plots, figsize=(3.2, 2))
for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    aggregate_demand = [
        evaluator.wn_env.recorder.get_demands(i)[evaluator.wn_env.junction_names]
        .sum(axis=1)
        .iloc[0]
        for i in evaluator.range
    ]
    expected_demand = [
        evaluator.wn_env.recorder.get_expected_demands(i)[
            evaluator.wn_env.junction_names
        ]
        .sum(axis=1)
        .iloc[0]
        for i in evaluator.range
    ]
    for j, demand in enumerate([expected_demand, aggregate_demand]):
        axs[i].plot(
            np.arange(0, len(demand), 1),
            demand,
            color="black",
            linewidth=1.0,
            linestyle=linestyles[j],
            label=labels[j],
        )
    axs[i].axvline(x=24, color="black", linestyle="-.", linewidth=1.0)
    axs[i].set_xlim(0, len(aggregate_demand) + 1)
    axs[i].set_ylim(0, 0.7)
    axs[i].set_xticks(np.arange(0, len(aggregate_demand) + 1, 48))
    axs[i].set_xlabel(
        Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
    )
    axs[i].set_title(titles[i], fontsize=co.PLOT_FONT_SIZE)
    if i == 0:
        axs[i].set_ylabel(
            Labels.DEMAND(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
            fontsize=co.PLOT_FONT_SIZE,
        )

plt.legend(
    loc="lower right",
    fontsize=co.PLOT_FONT_SIZE,
    handletextpad=0.2,
    handlelength=1.5,
    bbox_to_anchor=(1.1, 0),
)
plt.tight_layout()
# plt.show()
tank_levels_str = "_".join([f"{int(i*100)}" for i in tank_levels])
plt.savefig(
    co.PLOT_DIR
    / f"demand_compare_{tank_levels_str}_outage_{start_time}.{co.PLOT_FILE_TYPE}"
)
