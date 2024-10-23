import pickle

import matplotlib.pyplot as plt

import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import ResultPlotter

PATHS = [
    co.RESULT_EVAL_DIR / "simple.pkl",
    co.RESULT_EVAL_DIR / "base.pkl",
    co.RESULT_EVAL_DIR / "coop.pkl",
]
N_PLOTS = len(PATHS)
MARKERS = ["-.", "--", ":"]
GREYS = ["0.2", "0.5", "0.8"]


def compare_plot(name: str, single_plot: bool = False):
    n_plots = 1 if single_plot else N_PLOTS
    fig, axs = plt.subplots(ncols=n_plots)

    for i, path in enumerate(PATHS):
        evaluator: Evaluator = pickle.load(path.open("rb"))
        getattr(
            ResultPlotter(
                evaluator.wn_env,
                rewards=evaluator.reward,
                style_sheet_path=co.DATA_DIR / "plot.mplstyle",
            ),
            f"plot_{name}",
        )(
            ax=axs if single_plot else axs[i],
            linestyle=MARKERS[i] if single_plot else None,
            c=GREYS[i] if single_plot else None,
        )
        if single_plot:
            plt.legend(["Simple", "Base", "Coop"])
    plt.show()
    # fig.savefig(co.PLOT_DIR / f"{name}_compare.png")


compare_plot("rewards", single_plot=True)
compare_plot("pump_curves_with_op")
compare_plot("power_consumption")
compare_plot("tank_filled_ratio")
compare_plot("pump_efficiency")
compare_plot("aggregate_demand")
