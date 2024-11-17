import viswaternet as vis
import matplotlib.pyplot as plt
import major_minor_wds.common as co

model = vis.VisWNModel(co.NETWORK_DIR / "anytown_modified.inp")
style = vis.NetworkStyle(
    node_size=50, tank_size=75, pump_size=75, reservoir_size=75, draw_base_legend=False
)
fig = plt.figure(figsize=(3.3, 2))
ax = fig.add_subplot(111)
model.plot_basic_elements(ax=ax, style=style)
plt.show()
