import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
STYLE_SHEET = DATA_DIR / "FST.mplstyle"
# Data
values = [0.5, 0.2, 0.1, 0.2]
bins = [0, 5, 10, 15, 20]

# Plotting
plt.style.use(STYLE_SHEET)
bin_labels = [f"{bins[i]} - {bins[i+1]}" for i in range(len(bins) - 1)]

# Create the bar plot
plt.bar(bin_labels, values)

plt.xlabel("BEDARF in l/h")
plt.ylabel("HÄUFIGKEITSDICHTE in h/l")
plt.ylim(0, 1)
# plt.show()
plt.savefig(ROOT_DIR / "plots" / "demand_distribution.png")

agents = range(1, 11)
demands = [5, 3, 9, 3, 16, 8, 20, 11, 4, 1]
plt.figure()
plt.scatter(agents, demands, marker="x")
plt.xlabel("AGENT")
plt.ylabel("BEDARF in l/h")
plt.xticks(agents)
# plt.show()
plt.savefig(ROOT_DIR / "plots" / "demand_scatter.png")
