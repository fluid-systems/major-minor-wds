import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import pathlib as pl
import numpy as np
import pandas as pd
from ray.tune.analysis import ExperimentAnalysis

import major_minor_wds.common as co
from major_minor_wds.eval import Evaluator, Metric, MetricName
from major_minor_wds.plotter import ResultPlotter

plt.switch_backend("pgf")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
    }
)
plt.style.use(co.DATA_DIR / "plot.mplstyle")

RUNS = [
    "PPO_2024-12-16_10-07-17",
    "PPO_2024-12-06_19-58-49",
    "PPO_2024-12-15_15-46-53",
    "PPO_2024-12-06_19-58-54",
]

for exp_name in RUNS:
    checkpoint_dir = co.RESULT_DIR / exp_name
    experiment = ExperimentAnalysis(checkpoint_dir)
    trial = experiment.trials[0]
    progress = pd.read_csv(pl.Path(trial.path) / "progress.csv", on_bad_lines="skip")
    reward_mean = progress["env_runners/episode_reward_mean"]
    total_timesteps = progress["agent_timesteps_total"]
    fig = plt.figure(figsize=(3.3, 2))
    ax = fig.add_subplot(111)
    ax.plot(total_timesteps, reward_mean, color="black", linewidth=1.0)
    ax.set_xlabel("Total Timesteps")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_ylim(top=0)
    plt.tight_layout()
    plt.savefig(co.PLOT_DIR / f"{exp_name}_reward_progress.pdf")
    # plt.show()
