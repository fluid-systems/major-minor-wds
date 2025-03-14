import pickle

import matplotlib
import matplotlib.lines as mlines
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
init_tank_levels = [0.9, 0.9]
PATHS = [
    get_default_pickle_file_path(None, "simple", init_tank_levels),
    get_default_pickle_file_path("PPO_2024-12-06_19-58-49", "base", init_tank_levels),
    get_default_pickle_file_path("PPO_2024-12-16_10-07-17", "coop", init_tank_levels),
]
linestyles = [":", "--"]
titles = [
    Labels.SIMPLE_CONTROL_STRATEGY(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
tank_names = ["Tank 1", "Tank 2"]
n_plots = len(PATHS)
fig, axs = plt.subplots(ncols=n_plots, figsize=(6.5, 2.2))
for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    pump = next(iter(evaluator.wn_env.pumps.values()))
    for j, pump_curve in enumerate(pump.pump_curves.values()):
        if j > 4:
            continue
        pump_curve.plot_head_flow_rate_curve(axs[i], color="black")
        axs[i].scatter(
            [pump_curve.q_bep],
            [pump_curve.h_bep],
            label=pump_curve.name,
            marker="x",
            color="black",
            zorder=11,
        )
    op_points = [
        evaluator.wn_env.recorder.get_operation_point_of_pump(pump.pump, k)
        for k in evaluator.range
    ]
    flow_rates = [op_point[0] for op_point in op_points if op_point[0] > 0]
    head = [op_point[1] for op_point in op_points if op_point[0] > 0]
    axs[i].scatter(
        flow_rates,
        head,
        color="black",
        marker="o",
        facecolors="white",
        label="Operation Points",
        s=15,
    )
    axs[i].set_xlim(0)
    axs[i].set_ylim(0)

    axs[i].set_title(titles[i], fontsize=co.PLOT_FONT_SIZE)
    axs[i].set_xlabel(
        Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
        fontsize=co.PLOT_FONT_SIZE,
    )
    if i == 0:
        axs[i].set_ylabel(
            Labels.HEAD(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
            fontsize=co.PLOT_FONT_SIZE,
        )
bep_label = mlines.Line2D(
    [],
    [],
    color="black",
    marker="x",
    linestyle="None",
    markersize=6,
    label="BEP",
)
op_label = mlines.Line2D(
    [],
    [],
    color="black",
    marker="o",
    linestyle="None",
    fillstyle="none",
    markersize=6,
    label="OP",
)
plt.legend(
    handles=[bep_label, op_label], fontsize=co.PLOT_FONT_SIZE, handletextpad=-0.2
)
plt.tight_layout()
# plt.show()
tank_levels_str = "_".join([f"{int(i*100)}" for i in init_tank_levels])
plt.savefig(
    co.PLOT_DIR / f"pump_curves_with_op_compare_{tank_levels_str}.{co.PLOT_FILE_TYPE}"
)

# plot zoomed in version

for path in PATHS[1:]:
    fig = plt.figure(figsize=(1.5, 1.5))
    ax = fig.add_subplot(111)
    evaluator: Evaluator = pickle.load(path.open("rb"))
    pump = next(iter(evaluator.wn_env.pumps.values()))
    for j, pump_curve in enumerate(pump.pump_curves.values()):
        if j > 4:
            continue
        pump_curve.plot_head_flow_rate_curve(ax, color="black")
        ax.scatter(
            [pump_curve.q_bep],
            [pump_curve.h_bep],
            label=pump_curve.name,
            marker="x",
            color="black",
            zorder=11,
        )
    op_points = [
        evaluator.wn_env.recorder.get_operation_point_of_pump(pump.pump, k)
        for k in evaluator.range
    ]
    flow_rates = [op_point[0] for op_point in op_points if op_point[0] > 0]
    head = [op_point[1] for op_point in op_points if op_point[0] > 0]
    ax.scatter(
        flow_rates,
        head,
        color="black",
        marker="o",
        facecolors="none",
        label="Operation Points",
        s=15,
    )
    ax.set_xlim(0.4, 0.6)
    ax.set_ylim(100, 200)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    plt.tight_layout()
    plt.savefig(
        co.PLOT_DIR
        / f"pump_curves_with_op_compare_zoomed_{path.stem}_{tank_levels_str}.pdf"
    )
