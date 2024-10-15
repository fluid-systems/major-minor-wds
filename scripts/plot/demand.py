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
fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)

pattern = [
    3.354918974317274e-06,
    2.393561473157108e-06,
    2.238712137568758e-06,
    2.6734803095983504e-06,
    3.480975331292007e-06,
    4.4443065446958486e-06,
    5.346583291855999e-06,
    5.9752251540566084e-06,
    6.260049245926987e-06,
    6.302484059166005e-06,
    6.2141272646271865e-06,
    6.082352947181806e-06,
    5.930972120609917e-06,
    5.773496006226676e-06,
    5.621644557092483e-06,
    5.476083279121431e-06,
    5.333264880665486e-06,
    5.1897664637054165e-06,
    5.044393849404714e-06,
    4.8978021775417425e-06,
    4.750702565027823e-06,
    4.603806128774284e-06,
    4.457823985692448e-06,
    4.313467252693638e-06,
]
ax.plot(np.arange(0, 24, 1), pattern, color="black", linewidth=0.5)
ax.set_xlim(0, 24)
ax.set_ylim(0)
ax.set_xticks(np.arange(0, 25, 6))
ax.set_xlabel(r"Time in $\unit{\hour}$")
ax.set_ylabel(r"Demand in $\unit{\cubic\meter\per\second}$")
plt.tight_layout()
plt.savefig(co.PLOT_DIR / "demand.pgf")
