import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patheffects as pe
from matplotlib import pyplot as plt

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.plotter import Labels
from major_minor_wds.pump import Pump

plt.switch_backend("pgf")
mpl.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)

plt.style.use(co.DATA_DIR / f"{co.STYLE}.mplstyle")
FIG_SIZE = (5, 3.8)
MARK_BASE_LINE = False
OUTAGE = False
MARK_SIMPLE_STRATEGY = False
base_pump_curves = [[0.6, 300]]

pump_config = _config.PumpConfig(
    name="1",
    base_curve_points=base_pump_curves,
    q_bep=0.65,
    n_bep=0.8,
    n_0=0.0,
    n_lower_curves=4,
    n_higher_curves=4,
    increment=0.1,
)
pump = Pump.from_pump_config(None, pump_config)
fig = plt.figure(figsize=FIG_SIZE)
ax = fig.add_subplot(111)
for curve in pump.pump_curves.values():
    curve.plot_head_flow_rate_curve(ax, color="black")
    if MARK_BASE_LINE and curve.name == "5":
        line = ax.get_lines()[-1]
        line.set_path_effects([pe.withStroke(linewidth=6, foreground="yellow")])
    if OUTAGE:
        line = ax.get_lines()[-1]
        line.set_path_effects(
            [
                pe.withStroke(
                    linewidth=3, foreground="red" if curve.name != "1" else "green"
                )
            ]
        )
    if MARK_SIMPLE_STRATEGY and (curve.name == "1" or curve.name == "3"):
        line = ax.get_lines()[-1]
        line.set_path_effects([pe.withStroke(linewidth=6, foreground="green")])

    ax.scatter(
        [curve.q_bep],
        [curve.h_bep],
        label=curve.name,
        marker="x",
        color="black",
        zorder=11,
    )
bep_label = mlines.Line2D(
    [],
    [],
    color="black",
    marker="x",
    linestyle="None",
    markersize=10,
    label="BEP",
)
plt.legend(handles=[bep_label])
ax.set_xlabel(
    Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
)
ax.set_xlim(0)
ax.set_ylim(0)
ax.set_ylabel(
    Labels.HEAD(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
)
ax.set_xticks([i * 0.5 for i in range(int(ax.get_xlim()[1] / 0.5) + 1)])
plt.tight_layout()
suffix = ""
if OUTAGE:
    suffix += "_outage"
if MARK_SIMPLE_STRATEGY:
    suffix += "_marked_simple"
if MARK_BASE_LINE:
    suffix += "_marked_base"

plt.savefig(co.PLOT_DIR / f"pump_curve{suffix}.{co.PLOT_FILE_TYPE}")
# plt.show()
# fig = plt.figure()
# ax = fig.add_subplot(111)
# for curve in pump.pump_curves.values():
#     curve.plot_power_consumption(ax)
# plt.show()
fig = plt.figure(figsize=FIG_SIZE)
ax = fig.add_subplot(111)
for curve in pump.pump_curves.values():
    curve.plot_efficiency_curve(ax, color="black")
    if MARK_BASE_LINE and curve.name == "5":
        line = ax.get_lines()[-1]
        line.set_path_effects([pe.withStroke(linewidth=6, foreground="yellow")])
ax.set_ylabel(
    Labels.EFFICIENCY(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
    fontsize=co.PLOT_FONT_SIZE,
)
ax.set_xlabel(
    Labels.FLOW_RATE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE), fontsize=co.PLOT_FONT_SIZE
)
ax.set_ylim(0, 1)
ax.set_xticks([i * 0.5 for i in range(int(ax.get_xlim()[1] / 0.5) + 1)])
ax.set_xlim(0)
plt.tight_layout()
plt.savefig(
    co.PLOT_DIR
    / f"efficiency_curve{'_marked_base' if MARK_BASE_LINE else ''}.{co.PLOT_FILE_TYPE}"
)
