import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv
import major_minor_wds.common as co


NETWORK_PATH = co.NETWORK_DIR / "CTOWN.inp"
NETWORK_PATH = co.NETWORK_DIR / "Net1.inp"


wn = wntr.network.WaterNetworkModel(NETWORK_PATH)

tank_names = wn.tank_name_list
pump_names = wn.pump_name_list
print(pump_names)
valve_names = wn.valve_name_list
ax = wntr.graphics.plot_network(
    wn,
    node_labels=True,
    link_labels=True,
    title=wn.name,
    node_size=20,
    link_width=2,
    link_attribute=valve_names,
)
plt.show()
fig = plt.figure()
ax = fig.add_subplot(111)
for pump_name in pump_names:
    wntr.graphics.plot_pump_curve(wn.get_link(pump_name), ax=ax)
ax.set_ylim(0, 150)
plt.show()
