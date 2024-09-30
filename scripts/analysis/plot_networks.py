import itertools
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
import wntr

import major_minor_wds.plotter
from major_minor_wds.wn_env import WaterNetworkEnv
import major_minor_wds.common as co


NETWORK_PATH = co.NETWORK_DIR / "CTOWN.inp"
NETWORK_PATH = co.NETWORK_DIR / "modena.inp"
NETWORK_PATH = co.NETWORK_DIR / "L-TOWN.inp"
NETWORK_PATH = co.NETWORK_DIR / "Net3.inp"
NETWORK_PATH = co.NETWORK_DIR / "wsn1.inp"
NETWORK_PATH = co.NETWORK_DIR / "anytown.inp"


wn = wntr.network.WaterNetworkModel(NETWORK_PATH)

# patterns = wn.pattern_name_list
# aggregated_demand = []
# aggregated_demand = np.zeros((len(patterns), 168))
# mapping = {name: i for i, name in enumerate(patterns)}
# for _, junction in wn.junctions():
#     base = junction.demand_timeseries_list[0].base_value
#     pattern = junction.demand_timeseries_list[0].pattern
#     if pattern is None:
#         continue
#     name = pattern.name
#     i = mapping[name]
#     multiplier = junction.demand_timeseries_list[0].pattern.multipliers
#     demand = base * multiplier
#     aggregated_demand[i, :] += demand

# for i in range(len(patterns)):
#     plt.plot(aggregated_demand[i])
# plt.show()

# name_junctions_mapping = {}

# for _, junction in wn.junctions():
#     pattern_name = junction.demand_timeseries_list[0].pattern_name
#     if pattern_name not in name_junctions_mapping:
#         name_junctions_mapping[pattern_name] = []
#     name_junctions_mapping[pattern_name].append(junction)


# pattern_name = "PATTERN-1"
# junction_name = [junction.name for junction in name_junctions_mapping[pattern_name]]

tank_names = wn.tank_name_list
pump_names = wn.pump_name_list
# print(pump_names)
# valve_names = wn.valve_name_list

wntr.graphics.plot_pump_curve(wn.get_link("82"))
plt.show()
ax = wntr.graphics.plot_network(
    wn,
    # link_attribute=pump_names,
    # node_attribute=tank_names,
    title=wn.name,
)
plt.show()
# fig = plt.figure()
# ax = fig.add_subplot(111)
# for pump_name in pump_names:
#     wntr.graphics.plot_pump_curve(wn.get_link(pump_name), ax=ax)
# ax.set_ylim(0, 150)
# plt.show()
