import pickle

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import major_minor_wds.common as co
from major_minor_wds.eval import (
    Evaluator,
    Metric,
    MetricName,
    get_default_pickle_file_path,
)
from major_minor_wds.plotter import ResultPlotter

# plt.switch_backend("pgf")
# matplotlib.rcParams.update(
#     {
#         "pgf.texsystem": "pdflatex",
#         "font.family": "serif",
#         "text.usetex": True,
#         "pgf.rcfonts": False,
#     }
# )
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
labels = ["Simple Control", "Base Scenario", "Cooperative Scenario"]

for i, path in enumerate(PATHS):
    evaluator: Evaluator = pickle.load(path.open("rb"))
    reward = evaluator.reward
    ax.plot(
        np.arange(0, len(reward), 1),
        reward,
        color="black",
        linewidth=1.0,
        linestyle=linestyles[i],
        label=labels[i],
    )
ax.set_xlim(0, len(reward) + 1)
ax.set_xticks(np.arange(0, len(reward) + 1, 24))
ax.set_xlabel(r"Time in $\si{\hour}$", fontsize=10)
ax.set_ylabel(r"Reward", fontsize=10)
ax.set_ylim(top=0.5)
ax.legend(loc="upper right", fontsize=10, bbox_to_anchor=(1.1, 1.1))
plt.tight_layout()
plt.show()
tank_levels_str = "_".join([f"{int(i*100)}" for i in init_tank_levels])
# plt.savefig(co.PLOT_DIR / f"reward_compare_{tank_levels_str}.{co.PLOT_FILE_TYPE}")
