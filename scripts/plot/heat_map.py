import matplotlib
import numpy as np

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.pump import Pump
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.gridspec import GridSpec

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


arr1 = np.loadtxt(
    co.RESULT_EVAL_DIR / "eff_diff_init_tank_levels_coop.csv", delimiter=","
)
arr2 = np.loadtxt(
    co.RESULT_EVAL_DIR / "eff_diff_init_tank_levels_coop.csv", delimiter=","
)
arr3 = np.loadtxt(
    co.RESULT_EVAL_DIR / "eff_diff_init_tank_levels_coop.csv", delimiter=","
)


fig = plt.figure(figsize=(10, 4))
gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.3)


ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])


vmin = min(arr1.min(), arr2.min(), arr3.min())
vmax = max(arr1.max(), arr2.max(), arr3.max())


im1 = ax1.imshow(arr1, cmap="Greys", origin="lower", vmin=vmin, vmax=vmax)
im2 = ax2.imshow(arr2, cmap="Greys", origin="lower", vmin=vmin, vmax=vmax)
im3 = ax3.imshow(arr3, cmap="Greys", origin="lower", vmin=vmin, vmax=vmax)


cbar_ax = fig.add_subplot(gs[3])
cbar = fig.colorbar(im3, cax=cbar_ax)


plt.tight_layout()
plt.show()
