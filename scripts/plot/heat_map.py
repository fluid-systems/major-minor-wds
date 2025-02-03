import pathlib as pl

import matplotlib
import numpy as np

from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

import major_minor_wds.common as co
from major_minor_wds.eval import MetricName

plt.switch_backend("pgf")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
import matplotlib.lines as mlines

plt.style.use(co.DATA_DIR / "plot.mplstyle")


SCENARIOS = ["simple", "coop"]
SCENARIOS = ["base", "coop"]
SCENARIOS = ["simple", "base", "coop"]
TITELS = ["Base Scenario", "Cooperative Scenario"]
TITELS = ["Simple Control Strategy", "Base Scenario", "Cooperative Scenario"]
TICKS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def plot_heat_map(metric: MetricName, save_dir: pl.Path | None = None) -> None:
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

    fig = plt.figure(figsize=(6.5, 2.2))
    gs = GridSpec(
        1, len(SCENARIOS) + 1, width_ratios=[1] * len(SCENARIOS) + [0.03], wspace=0.4
    )
    for i, scenario in enumerate(SCENARIOS):
        ax = fig.add_subplot(gs[i])
        im = ax.imshow(data[i], cmap="Greys", origin="lower", vmin=v_min, vmax=v_max)
        ax.set_title(TITELS[i], fontsize=10)
        ax.set_xticks(ticks=np.arange(data[i].shape[0])[::2], labels=TICKS[::2])
        ax.set_yticks(ticks=np.arange(data[i].shape[1])[::2], labels=TICKS[::2])
        ax.set_xlabel("Tank 1 Initial Fill Ratio", fontsize=10)
        if i == 0:
            ax.set_ylabel("Tank 2 Initial Fill Ratio", fontsize=10)
    cbar_ax = fig.add_subplot(gs[-1])
    cbar = fig.colorbar(im, cax=cbar_ax)
    # plt.title(metric)
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(save_dir / f"heat_map_{metric}.pdf")
    else:
        plt.show()


for metric in MetricName:
    plot_heat_map(metric, save_dir=co.PLOT_DIR)
plot_heat_map(MetricName.CUMULATIVE_REWARD, save_dir=None)
