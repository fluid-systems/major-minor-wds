import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.lines as mlines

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
linestyles = [":", "--"]
titles = ["Simple Control Strategy", "Base Scenario", "Cooperative Scenario"]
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
        facecolors="none",
        label="Operation Points",
        s=15,
    )

    axs[i].set_title(titles[i], fontsize=10)
    axs[i].set_xlabel(r"Flow Rate in $\si{\cubic\meter\per\second}$", fontsize=10)
    if i == 0:
        axs[i].set_ylabel(r"Head in $\si{\meter}$", fontsize=10)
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
plt.legend(handles=[bep_label, op_label], fontsize=10, handletextpad=-0.2)
plt.tight_layout()
# plt.show()
plt.savefig(co.PLOT_DIR / "pump_curves_with_op_compare.pdf")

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
    plt.savefig(co.PLOT_DIR / f"pump_curves_with_op_compare_zoomed_{path.stem}.pdf")
