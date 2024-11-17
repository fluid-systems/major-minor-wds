import pickle
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import Labels, ResultPlotter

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

# Load the water network model
wn = wntr.network.WaterNetworkModel(co.NETWORK_DIR / "anytown_modified.inp")

# Create a figure and axis for plotting
fig, ax = plt.subplots(figsize=(8, 6))

# Plot the network with node attribute 'elevation'
wntr.graphics.plot_network(wn, node_attribute="elevation", ax=ax, node_size=40)

# Add grid to the plot
ax.grid(True)

# Customize title and axis labels
ax.set_title("Anytown Network Elevation", fontsize=co.PLOT_FONT_SIZE)
ax.set_xlabel("X Position", fontsize=co.PLOT_FONT_SIZE)
ax.set_ylabel("Y Position", fontsize=co.PLOT_FONT_SIZE)

# Display the plot
plt.tight_layout()
plt.show()
