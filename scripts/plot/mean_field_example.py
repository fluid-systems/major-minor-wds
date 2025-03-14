import matplotlib as mpl
import matplotlib.ticker
import numpy as np
from matplotlib import pyplot as plt

import major_minor_wds.common as co
from major_minor_wds.plotter import Labels

# plt.switch_backend("pgf")
# mpl.rcParams.update(
#     {
#         "pgf.texsystem": "pdflatex",
#         "font.family": "serif",
#         "text.usetex": True,
#         "pgf.rcfonts": False,
#     }
# )
plt.style.use(co.DATA_DIR / f"{co.STYLE}.mplstyle")
fig = plt.figure(figsize=(5, 3.8))
ax = fig.add_subplot(111)

demand = [5, 3, 9, 3, 8, 16, 11, 20, 3, 1]
ax.scatter(np.arange(1, 11, 1), demand, color="black", marker="x", s=20)
ax.set_xlim(0, 11)
ax.set_ylim(0)
ax.set_xticks(np.arange(1, 11, 1))
ax.set_ylabel("BEDARF in l/h", fontsize=co.PLOT_FONT_SIZE)
ax.set_xlabel("AGENT", fontsize=co.PLOT_FONT_SIZE)
plt.tight_layout()
plt.savefig(co.PLOT_DIR / f"demand_scatter.{co.PLOT_FILE_TYPE}")

fig, ax = plt.subplots(figsize=(5, 3.8))

# Normalize the histogram so that it represents a probability density
hist, bin_edges = np.histogram(demand, bins=[0, 5, 10, 15, 20], density=True)
hist /= hist.sum()

# Define the width and positions for bars
bar_width = 0.8 * np.diff(bin_edges)[0]  # Slightly reduce width for spacing
bar_positions = bin_edges[:-1] + 0.5 * np.diff(bin_edges)[0]  # Center bars in ticks

# Plot the histogram with bars centered on the ticks
ax.bar(
    bar_positions,
    hist,
    width=bar_width,
    color="white",
    edgecolor="black",
)

# Set limits and labels
ax.set_xlim(0, 20)
ax.set_ylim(0, 1.0)
ax.set_xticks([2.5, 7.5, 12.5, 17.5])
ax.set_xticklabels(["0-5", "5-10", "10-15", "15-20"])
ax.set_ylabel("HÄUFIGKEITSDICHTE in h/l", fontsize=co.PLOT_FONT_SIZE)
ax.set_xlabel("BEDARF in l/h", fontsize=co.PLOT_FONT_SIZE)

# Tight layout and save the plot
plt.tight_layout()
plt.savefig(co.PLOT_DIR / f"normalized_demand_histogram.{co.PLOT_FILE_TYPE}")
