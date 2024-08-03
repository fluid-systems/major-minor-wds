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

wn_path = NETWORK_DIR / "Net1.inp"

wn = wntr.network.WaterNetworkModel(wn_path)

tank_names = wn.tank_name_list
pump_names = wn.pump_name_list
wntr.graphics.plot_network(wn, node_attribute=tank_names, link_attribute=pump_names)
plt.show()
