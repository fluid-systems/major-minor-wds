import pathlib as pl

import numpy as np

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv

from wn_env import plot_results

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"


def convert_seconds_to_hours_minutes(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours}h {minutes}m"


if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
    wn_env.plot_pump_curve()
    env = WaterNetworkM3FCEnv(wn_env)
    while True:
        obs, r, terminated, _, _ = env.step([5, 1])
        print(
            f"Time: {convert_seconds_to_hours_minutes(env.wn_env.time)}, Reward: {r}, Terminated: {terminated}"
        )
        if terminated["__all__"]:
            break
    print("Done!")

    plot_results(wn_env)
