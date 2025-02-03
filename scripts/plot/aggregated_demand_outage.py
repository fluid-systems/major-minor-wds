import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import ResultPlotter, Labels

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

tank_levels = [0.3, 0.3]
tank_levels_str = "_".join([f"{int(i*10)}" for i in tank_levels])
outage = 3600 * 24 * 1
PATHS = [
    # co.RESULT_EVAL_DIR / f"base_{tank_levels_str}_{outage}.pkl",
    co.RESULT_EVAL_DIR / f"base_outage_{tank_levels_str}_{outage}.pkl",
    # co.RESULT_EVAL_DIR / f"coop_{tank_levels_str}_{outage}.pkl",
    co.RESULT_EVAL_DIR / f"coop_outage_{tank_levels_str}_{outage}.pkl",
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
fig, axs = plt.subplots(ncols=n_plots, figsize=(8, 3.8))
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
plt.savefig(co.PLOT_DIR / f"demand_outage.{co.PLOT_FILE_TYPE}")
