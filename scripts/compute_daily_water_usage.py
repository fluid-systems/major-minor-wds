import numpy as np

max_demand = 0.01
water_usage = 0

for time in range(24):
    water_usage += np.sin(np.pi / 24 * time) * max_demand * 3600

print("Daily water usage:", water_usage)
