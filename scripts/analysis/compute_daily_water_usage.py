import pathlib as pl
import numpy as np
import matplotlib.pyplot as plt


ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
STYLE_SHEET = DATA_DIR / "FST.mplstyle"
PLOT_DIR = ROOT_DIR / "plots"

max_demand = 0.01
water_usage = 0

FIG_WIDTH_PT = 510  # Get this from LaTeX using \the\textwidth


def calcFigsize(scale):
    """_summary_

    Args:
        scale (_type_): _description_

    Returns:
        _type_: right figure size for fig width_pt
    """
    fig_width_pt = FIG_WIDTH_PT  # Get this from LaTeX using \the\textwidth
    inches_per_pt = 1.0 / 72.27  # Convert pt to inch
    golden_mean = (np.sqrt(5.0) - 1.0) / 2.0  # Aesthetic ratio (you could change this)
    fig_width = fig_width_pt * inches_per_pt * scale  # width in inches
    fig_height = fig_width * golden_mean  # height in inches
    fig_size = [fig_width, fig_height]
    return fig_size


for time in range(24):
    water_usage += np.sin(np.pi / 24 * time) * max_demand * 3600

print("Daily water usage:", water_usage)

# plt.figure(figsize=calcFigsize(1.5))
plt.style.use(STYLE_SHEET)
x = range(25)
y = np.array([np.sin(np.pi / 24 * time) * max_demand for time in range(25)])
plt.plot(x, y, color="black")
std_y = 0.001
plt.fill_between(
    x,
    y - std_y,
    y + std_y,
    color="black",
    alpha=0.1,
)
plt.xlabel("ZEIT in h")
plt.yticks([0, max_demand], ["0", "MAX"])
plt.xticks(range(0, 25, 6))
plt.xlim(0, 24)
plt.ylim(0, max_demand + 0.001)
# plt.show()
plt.savefig(PLOT_DIR / "daily_water_usage_dist.png")
