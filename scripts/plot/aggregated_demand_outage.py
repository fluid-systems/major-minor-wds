import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import ResultPlotter

plt.switch_backend("pgf")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
plt.style.use(co.DATA_DIR / "plot.mplstyle")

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
labels = ["desired", "actual"]
titles = ["Base Scenario", "Cooperative Scenario"]
n_plots = len(PATHS)
fig, axs = plt.subplots(ncols=n_plots, figsize=(3.3, 2))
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
    axs[i].axvline(x=24, color="black", linestyle=":", linewidth=1.0)
    axs[i].set_xlim(0, len(aggregate_demand) + 1)
    axs[i].set_ylim(0, 0.7)
    axs[i].set_xticks(np.arange(0, len(aggregate_demand) + 1, 48))
    axs[i].set_xlabel(r"Time in $\si{\hour}$", fontsize=10)
    axs[i].set_title(titles[i], fontsize=10)
    if i == 0:
        axs[i].set_ylabel(r"Demand in $\si{\cubic\meter\per\second}$", fontsize=10)

plt.legend(
    loc="lower right",
    fontsize=10,
    handletextpad=0.2,
    handlelength=1.5,
    bbox_to_anchor=(1.1, 0),
)
plt.tight_layout()
# plt.show()
plt.savefig(co.PLOT_DIR / "demand_outage.pdf")
