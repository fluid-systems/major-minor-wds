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

PATHS = [
    co.RESULT_EVAL_DIR / "simple_10_10.pkl",
    co.RESULT_EVAL_DIR / "base_10_10.pkl",
    co.RESULT_EVAL_DIR / "coop_10_10.pkl",
]
linestyles = [":", "--"]
titles = [
    Labels.SIMPLE_CONTROL_STRATEGY(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
tank_names = ["Tank 1", "Tank 2"]
n_plots = len(PATHS)
fig, axs = plt.subplots(ncols=n_plots, figsize=(10, 3.8))
for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    tanks_tank_levels = [
        [evaluator.wn_env.get_tank_filled_ratio(tank, i) for i in evaluator.range]
        for tank in evaluator.wn_env.tanks
    ]
    for j, tank_levels in enumerate(tanks_tank_levels):
        axs[i].plot(
            np.arange(0, len(tank_levels), 1),
            tank_levels,
            color="black",
            linewidth=1.0,
            linestyle=linestyles[j],
            label=tank_names[j],
        )
    axs[i].set_title(titles[i], fontsize=co.PLOT_FONT_SIZE)
    axs[i].set_xlim(0, len(tank_levels) + 1)
    axs[i].set_ylim(0, 1.1)
    axs[i].set_xticks(np.arange(0, len(tank_levels) + 1, 48))
    axs[i].set_xlabel(
        Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
    )
    if i == 0:
        axs[i].set_ylabel(
            Labels.TANK_FILLED_RATIO(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
            fontsize=co.PLOT_FONT_SIZE,
        )
plt.legend(loc="upper right", fontsize=co.PLOT_FONT_SIZE)
plt.tight_layout()
plt.savefig(co.PLOT_DIR / f"tank_levels_compare.{co.PLOT_FILE_TYPE}")
