import pickle

import matplotlib
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import numpy as np
import wntr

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


linestyles = [":", "--", "-"]
labels = [
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
n_plots = len(PATHS)
fig, axs = plt.subplots(ncols=n_plots, figsize=(8, 3.8))
for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    total_water_usage = (
        evaluator.wn_env.recorder.current_water_consumption_of_minor_agents
    )
    _total_water_usage = {
        name: usage[-1]
        for name, usage in evaluator.wn_env.recorder.water_consumption_of_junctions.items()
    }
    for (
        junction_name,
        usage,
    ) in _total_water_usage.items():
        junction = evaluator.wn_env.wn.get_node(junction_name)
        junction.total_water_usage = usage

    wntr.graphics.plot_network(
        evaluator.wn_env.wn,
        node_attribute=_total_water_usage,  # Use the custom dictionary as the attribute
        title="Network with Total Water Usage",
        node_size=20,
        node_cmap="viridis",  # Choose a color map (e.g., 'viridis' or 'coolwarm')
        node_colorbar_label="Total Water Usage (units)",
    )
    plt.show()
    axs[i].hist(
        total_water_usage,
        bins=15,
        facecolor=(0, 0, 0, 0),
        edgecolor="black",
        label=labels[i],
    )
    axs[i].set_xlim(1.5, 3.5)
    axs[i].set_xlabel(
        Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
        fontsize=co.PLOT_FONT_SIZE,
    )
    if i == 0:
        axs[i].set_ylabel(
            Labels.CONSUMERS(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
            fontsize=co.PLOT_FONT_SIZE,
        )
    axs[i].set_title(labels[i], fontsize=co.PLOT_FONT_SIZE)
    axs[i].set_ylim(0, 60_000)
    axs[i].set_yticks([0, 20_000, 40_000, 60_000])
    y_tick_labels = [i.get_text() for i in axs[i].get_yticklabels()]
    for j in range(len(y_tick_labels)):
        value = int(y_tick_labels[j].split("{")[1].split("}")[0])
        y_tick_labels[j] = f"$\\mathdefault{int(value/1000)}$"
    axs[i].set_yticklabels(y_tick_labels)
    axs[i].yaxis.get_offset_text().set_visible(False)

plt.tight_layout()
# plt.show()
plt.savefig(co.PLOT_DIR / f"total_water_usage_dist.{co.PLOT_FILE_TYPE}")
