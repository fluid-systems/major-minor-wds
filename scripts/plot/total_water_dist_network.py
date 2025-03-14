import pickle
import matplotlib
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
import numpy as np
import wntr
import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import ResultPlotter, Labels

# Matplotlib settings for LaTeX integration
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
plt.style.use(co.DATA_DIR / f"{co.STYLE}.mplstyle")
plt.switch_backend("pgf")
# Configuration
tank_levels = [0.3, 0.3]
tank_levels_str = "_".join([f"{int(i * 10)}" for i in tank_levels])
outage = 3600 * 24 * 1
PATHS = [
    co.RESULT_EVAL_DIR / f"base_outage_{tank_levels_str}_{outage}.pkl",
    co.RESULT_EVAL_DIR / f"coop_outage_{tank_levels_str}_{outage}.pkl",
]
labels = [
    Labels.BASE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
    Labels.COOPERATIVE_SCENARIO(co.SET_PLOT_LANGUAGE, co.PlotCase.LOW),
]
n_plots = len(PATHS)

# Create figure and gridspec layout with space for colorbar
fig = plt.figure(figsize=(11, 4.2))
gs = fig.add_gridspec(1, n_plots + 1, width_ratios=[1] * n_plots + [0.05], wspace=0.4)

# Color map and global min/max for color scaling
cmap = plt.get_cmap("plasma")
global_min = float("inf")
global_max = float("-inf")

# Loop to load data and determine global min/max for water usage
usage_data_list = []
for path in PATHS:
    evaluator: Evaluator = pickle.load(path.open("rb"))
    usage_data = {
        name: usage[-1]
        for name, usage in evaluator.wn_env.recorder.water_consumption_of_junctions.items()
    }
    usage_data_list.append((evaluator, usage_data))
    global_min = 0  # min(global_min, min(usage_data.values()))
    global_max = 100  # max(global_max, max(usage_data.values()))
# Loop to plot each network with normalized color scale
for i, (evaluator, usage_data) in enumerate(usage_data_list):
    ax = fig.add_subplot(gs[0, i])

    # Calculate percentages
    total_usage = sum(usage_data.values())
    percentage_data = {
        junction_name: (usage / total_usage) * 100
        for junction_name, usage in usage_data.items()
    }

    # Add the percentage water usage attribute to each junction in the network model
    for junction_name, percentage in percentage_data.items():
        junction = evaluator.wn_env.wn.get_node(junction_name)
        junction.total_water_usage_percentage = percentage

    # Plot network on the specific axis
    wntr.graphics.plot_network(
        evaluator.wn_env.wn,
        node_attribute=percentage_data,  # Use percentage values
        node_size=40,
        ax=ax,
        add_colorbar=False,  # Disable individual colorbars
    )
    ax.set_title(labels[i], fontsize=co.PLOT_FONT_SIZE)

# Add a colorbar to the last column of the grid (separate space)
cbar_ax = fig.add_subplot(gs[0, -1])  # Colorbar subplot
sm = plt.cm.ScalarMappable(
    cmap=cmap, norm=plt.Normalize(vmin=global_min, vmax=global_max)
)
sm.set_array([])  # Empty array, but necessary for colorbar to work
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label(
    Labels.WATER_USAGE(co.SET_PLOT_LANGUAGE, co.SET_PLOT_CASE),
    fontsize=co.PLOT_FONT_SIZE,
)


# Adjust layout and save the plot
plt.savefig(
    co.PLOT_DIR / f"total_water_usage_dist_network.{co.PLOT_FILE_TYPE}",
    format=co.PLOT_FILE_TYPE,
)
# plt.show()
