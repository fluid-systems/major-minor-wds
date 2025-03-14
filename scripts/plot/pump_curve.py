import pickle

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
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
plt.style.use(co.DATA_DIR / "plot.mplstyle")

init_tank_levels = [0.9, 0.9]
PATHS = [
    get_default_pickle_file_path(None, "simple", init_tank_levels),
    get_default_pickle_file_path("PPO_2024-12-06_19-58-49", "base", init_tank_levels),
    get_default_pickle_file_path("PPO_2024-12-16_10-07-17", "coop", init_tank_levels),
]

fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)

linestyles = ["-.", ":", "--"]
labels = [
    Labels.SIMPLE_CONTROL_STRATEGY(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]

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
ax.set_xlabel(
    Labels.TIME(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
)
ax.set_ylabel(r"Pump Speed Curve", fontsize=co.PLOT_FONT_SIZE)
ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
ax.legend(loc="upper right", fontsize=co.PLOT_FONT_SIZE, bbox_to_anchor=(1.1, 1.1))
plt.tight_layout()
# plt.show()
tank_levels_str = "_".join([f"{int(i*100)}" for i in init_tank_levels])
plt.savefig(co.PLOT_DIR / f"speed_curve_compare_{tank_levels_str}.{co.PLOT_FILE_TYPE}")
