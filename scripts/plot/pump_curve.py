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
    co.RESULT_EVAL_DIR / "simple_10_10.pkl",
    co.RESULT_EVAL_DIR / "base_10_10.pkl",
    co.RESULT_EVAL_DIR / "coop_10_10.pkl",
]

fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)

linestyles = ["-.", ":", "--"]
labels = ["Simple Control", "Base Scenario", "Cooperative Scenario"]

for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    pump = next(iter(evaluator.wn_env.pumps.values()))
    pump_curves = [
        int(evaluator.wn_env.get_pump_curve(pump, i)) for i in evaluator.range
    ][1:]
    ax.plot(
        np.arange(0, len(pump_curves), 1),
        pump_curves,
        color="black",
        linewidth=1.0,
        linestyle=linestyles[i],
        label=labels[i],
        drawstyle="steps-post",
    )
ax.set_xlim(0, len(pump_curves) + 1)
ax.set_ylim(0, 6)
ax.set_xticks(np.arange(0, len(pump_curves) + 1, 24))
ax.set_xlabel(r"Time in $\si{\hour}$", fontsize=8)
ax.set_ylabel(r"Pump Speed Curve", fontsize=8)
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
# plt.show()
plt.savefig(co.PLOT_DIR / "speed_curve_compare.pdf")
