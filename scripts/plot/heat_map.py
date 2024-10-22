import matplotlib
import numpy as np

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.pump import Pump
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.gridspec import GridSpec
from major_minor_wds.eval import MetricName

# matplotlib.use("pgf")
# matplotlib.rcParams.update(
#     {
#         "pgf.texsystem": "pdflatex",
#         "font.family": "serif",
#         "text.usetex": True,
#         "pgf.rcfonts": False,
#     }
# )
# import matplotlib.lines as mlines
from matplotlib import pyplot as plt


# plt.style.use(co.DATA_DIR / "plot.mplstyle")


SCENARIOS = ["simple", "coop"]
SCENARIOS = ["simple", "base", "coop"]


def plot_heat_map(metric: MetricName) -> None:
    v_min = np.inf
    v_max = -np.inf
    data = []
    for scenario in SCENARIOS:
        arr = np.loadtxt(
            co.RESULT_EVAL_DIR / f"{metric}_diff_init_tank_levels_{scenario}.csv",
            delimiter=",",
        )
        v_min = min(arr.min(), v_min)
        v_max = max(arr.max(), v_max)
        print(f"Mean {metric} {scenario}: {arr.mean()}")
        data.append(arr)

    fig = plt.figure(figsize=(10, 4))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.3)
    for i, scenario in enumerate(SCENARIOS):
        ax = fig.add_subplot(gs[i])
        im = ax.imshow(data[i], cmap="Greys", origin="lower", vmin=v_min, vmax=v_max)
        ax.set_title(scenario)

    cbar_ax = fig.add_subplot(gs[3])
    cbar = fig.colorbar(im, cax=cbar_ax)
    plt.title(metric)
    plt.tight_layout()
    plt.show()


for metric in MetricName:
    plot_heat_map(metric)
