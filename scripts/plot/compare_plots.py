import pickle

import matplotlib.pyplot as plt
import numpy as np

import major_minor_wds.common as co
from major_minor_wds.environment.wn_env import WaterNetworkEnv
from major_minor_wds.plotter import ResultPlotter

PATHS = [
    co.RESULT_EVAL_DIR / "results_fixed_speed.pkl",
    co.RESULT_EVAL_DIR / "results_base_scenario.pkl",
    co.RESULT_EVAL_DIR / "results_coop_scenario.pkl",
]
N_PLOTS = len(PATHS)


def compare_plot(name: str):
    fig, axs = plt.subplots(ncols=N_PLOTS, figsize=(10, 4))

    for i, path in enumerate(PATHS):
        wn_env: WaterNetworkEnv = pickle.load(path.open("rb"))
        getattr(ResultPlotter(wn_env), f"plot_{name}")(ax=axs[i])
    plt.show()
    # fig.savefig(co.PLOT_DIR / f"{name}_compare.png")


compare_plot("pump_curves_with_op")
compare_plot("power_consumption")
compare_plot("tank_filled_ratio")
