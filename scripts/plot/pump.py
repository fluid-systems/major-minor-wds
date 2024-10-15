import matplotlib
import numpy as np

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.pump import Pump

matplotlib.use("pgf")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
import matplotlib.lines as mlines
from matplotlib import pyplot as plt

plt.style.use(co.DATA_DIR / "plot.mplstyle")
base_pump_curves = [[0.6, 300]]

pump_config = _config.PumpConfig(
    name="1",
    base_curve_points=base_pump_curves,
    q_bep=0.65,
    n_bep=0.8,
    n_0=0.1,
    n_lower_curves=4,
    n_higher_curves=4,
    increment=0.1,
)
pump = Pump.from_pump_config(None, pump_config)
fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)
for curve in pump.pump_curves.values():
    curve.plot_head_flow_rate_curve(ax, color="black", linewidth=0.5)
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
ax.set_xlabel(r"Flow Rate in $\unit{\cubic\meter\per\second}$")
ax.set_ylabel(r"Head in $\unit{\meter}$")
plt.tight_layout()
plt.savefig(co.PLOT_DIR / "pump_curve.pgf")
# plt.show()
# fig = plt.figure()
# ax = fig.add_subplot(111)
# for curve in pump.pump_curves.values():
#     curve.plot_power_consumption(ax)
# plt.show()
fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)
for curve in pump.pump_curves.values():
    curve.plot_efficiency_curve(ax, color="black", linewidth=0.5)
ax.set_ylabel("Efficiency")
ax.set_xlabel(r"Flow Rate in $\unit{\cubic\meter\per\second}$")
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(co.PLOT_DIR / "efficiency_curve.pgf")
