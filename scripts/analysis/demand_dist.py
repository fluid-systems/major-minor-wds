import wntr
import matplotlib.pyplot as plt

import major_minor_wds.common as co

network_file = co.NETWORK_DIR / "CTOWN.inp"

wn = wntr.network.WaterNetworkModel(network_file)

junction: wntr.network.Junction = next(iter(wn.junctions()))[1]
base = junction.demand_timeseries_list.base_demand_list()
mul = junction.demand_timeseries_list.pattern_list()[0].multipliers
demand = base * mul
for _, pattern in wn.patterns():
    plt.plot(pattern.multipliers * base)
plt.show()
print(demand)
