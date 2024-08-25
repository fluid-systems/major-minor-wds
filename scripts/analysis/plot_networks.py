import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv
import major_minor_wds.common as co


NETWORK_PATH = co.NETWORK_DIR / "Net1.inp"
NETWORK_PATH = co.NETWORK_DIR / "CTOWN.inp"


wn = wntr.network.WaterNetworkModel(NETWORK_PATH)

junctions_with_zero_base_demand = [
    junction
    for _, junction in wn.junctions()
    if junction.demand_timeseries_list[0].base_value == 0
]
list(wn.junctions())[0][1].demand_timeseries_list[0].base_value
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
    node_attribute="elevation",
    link_attribute=pump_names + valve_names,
)
plt.show()
fig = plt.figure()
ax = fig.add_subplot(111)
for pump_name in pump_names:
    wntr.graphics.plot_pump_curve(wn.get_link(pump_name), ax=ax)
ax.set_ylim(0, 150)
plt.show()
