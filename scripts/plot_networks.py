import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv


ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

wn_path = NETWORK_DIR / "Net1_KL.inp"

wn = wntr.network.WaterNetworkModel(wn_path)

wntr.graphics.plot_network(wn, node_labels=True, link_labels=False)
plt.show()
