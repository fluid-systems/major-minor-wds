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

PATHS = [
    co.RESULT_EVAL_DIR / "base_10_10.pkl",
    co.RESULT_EVAL_DIR / "coop_10_10.pkl",
]

fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)

linestyles = [":", "--"]
labels = [r"Base Scenario", "Cooperative Scenario"]

for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    aggregate_demand = [
        evaluator.wn_env.recorder.get_demands(i)[evaluator.wn_env.junction_names]
        .sum(axis=1)
        .iloc[0]
        for i in evaluator.range
    ]
    ax.plot(
        np.arange(0, len(aggregate_demand), 1),
        aggregate_demand,
        color="black",
        linewidth=1.0,
        linestyle=linestyles[i],
        label=labels[i],
    )
ax.set_xlim(0, len(aggregate_demand) + 1)
ax.set_ylim(0)
ax.set_xticks(np.arange(0, len(aggregate_demand) + 1, 24))
ax.set_xlabel(r"Time in $\si{\hour}$", fontsize=10)
ax.set_ylabel(r"Demand in $\si{\cubic\meter\per\second}$", fontsize=10)
ax.legend(loc="lower right", fontsize=10)
plt.tight_layout()
# plt.show()
plt.savefig(co.PLOT_DIR / "demand_compare.pdf")
