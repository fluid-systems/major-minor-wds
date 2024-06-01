import pathlib as pl

import numpy as np

from major_minor_wds.major_env import WaterNetworkM3FCEnv
from major_minor_wds.wn_env import WaterNetworkEnv


ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"

if __name__ == "__main__":
    wn_env = WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")
    env = WaterNetworkM3FCEnv(wn_env)
    for i in range(24):
        obs, r, _, _, _ = env.step([1, 1])
        print(r)
