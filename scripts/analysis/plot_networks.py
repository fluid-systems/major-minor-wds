import itertools
import pathlib as pl

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import wntr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from shapely.geometry import LineString, Point

import major_minor_wds.common as co
import major_minor_wds.plotter

NETWORK_PATH = co.NETWORK_DIR / "CTOWN.inp"
NETWORK_PATH = co.NETWORK_DIR / "modena.inp"
NETWORK_PATH = co.NETWORK_DIR / "L-TOWN.inp"
NETWORK_PATH = co.NETWORK_DIR / "Net3.inp"
NETWORK_PATH = co.NETWORK_DIR / "wsn1.inp"
NETWORK_PATH = co.NETWORK_DIR / "anytown_modified.inp"

wn = wntr.network.WaterNetworkModel(NETWORK_PATH)

verts_epa_valve = [
    (-1, -1),
    (1, -1),
    (0, 0),
    (-1, -1),
    (-1, 1),
    (1, 1),
    (0, 0),
    (-1, 1),
]

lines_epa_valve = [
    Path.MOVETO,  # begin the figure in the lower right
    Path.LINETO,
    Path.LINETO,
    Path.LINETO,
    Path.MOVETO,
    Path.LINETO,
    Path.LINETO,
    Path.LINETO,
]

verts_epa_pump = [
    (-6.716386363636368628e01, 2.138990909090906456e01),
    (8.972136363636307621e00, 2.138990909090907167e01),
    (9.741136363636313078e00, 2.143790909090907348e01),
    (1.051713636363632354e01, 2.146190909090907439e01),
    (1.129913636363630580e01, 2.146190909090907439e01),
    (1.208113636363634491e01, 2.146190909090907439e01),
    (1.285713636363629853e01, 2.143790909090907348e01),
    (1.362613636363630398e01, 2.138990909090907167e01),
    (1.367413636363630580e01, 2.138990909090907167e01),
    (1.367413636363630580e01, 2.138690909090905734e01),
    (3.300213636363633896e01, 2.016290909090907135e01),
    (4.829913636363630758e01, 4.098909090909081065e00),
    (4.829913636363630758e01, -1.553809090909092028e01),
    (4.829913636363631468e01, -3.597309090909092077e01),
    (3.173413636363631696e01, -5.253809090909091850e01),
    (1.129913636363631468e01, -5.253809090909092561e01),
    (-8.463863636363662124e00, -5.253809090909092561e01),
    (-2.460786363636367113e01, -3.704409090909092583e01),
    (-2.564786363636366318e01, -1.754009090909093871e01),
    (-6.716386363636368628e01, -1.754009090909094226e01),
    (-6.716386363636368628e01, 2.138990909090906456e01),
    (-6.716386363636368628e01, 2.138990909090906456e01),
]

lines_epa_pump = [1, 2, 4, 4, 4, 4, 4, 4, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 79]

verts_epa_tank = np.array(
    [
        [609.77777778, 363.55555556],
        [669.77777778, 335.55555556],
        [696.77777778, 307.55555556],
        [723.77777778, 247.55555556],
        [753.77777778, 182.55555556],
        [753.77777778, -17.44444444],
        [723.77777778, -82.44444444],
        [679.77777778, -180.44444444],
        [605.77777778, -222.44444444],
        [476.77777778, -222.44444444],
        [394.77777778, -222.44444444],
        [394.77777778, -522.44444444],
        [394.77777778, -822.44444444],
        [39.77777778, -822.44444444],
        [-315.22222222, -822.44444444],
        [-315.22222222, -522.44444444],
        [-315.22222222, -222.44444444],
        [-398.22222222, -222.44444444],
        [-526.22222222, -221.44444444],
        [-596.22222222, -183.44444444],
        [-641.22222222, -87.44444444],
        [-662.22222222, -43.44444444],
        [-665.22222222, -22.44444444],
        [-665.22222222, 82.55555556],
        [-665.22222222, 187.55555556],
        [-662.22222222, 208.55555556],
        [-641.22222222, 252.55555556],
        [-613.22222222, 312.55555556],
        [-585.22222222, 339.55555556],
        [-525.22222222, 366.55555556],
        [-482.22222222, 386.55555556],
        [-462.22222222, 387.55555556],
        [39.77777778, 387.55555556],
        [559.77777778, 387.55555556],
        [609.77777778, 363.55555556],
        [609.77777778, 363.55555556],
    ]
)

lines_epa_tank = [
    1,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    2,
    2,
    79,
]

verts_epa_res = np.array(
    [
        [646.033, 171.767],
        [649.033, -283.233],
        [43.033, -283.233],
        [-562.967, -283.233],
        [-564.967, 19.767],
        [-568.967, 475.767],
        [-568.967, 600.767],
        [-564.967, 614.767],
        [-562.967, 620.767],
        [-548.967, 626.767],
        [-533.967, 626.767],
        [-507.967, 626.767],
        [-506.967, 625.767],
        [-506.967, 554.767],
        [-505.967, 514.767],
        [-504.967, 446.767],
        [-503.967, 404.767],
        [-502.967, 326.767],
        [37.033, 326.767],
        [577.033, 326.767],
        [578.033, 404.767],
        [580.033, 482.767],
        [584.033, 591.767],
        [586.033, 614.767],
        [586.033, 620.767],
        [600.033, 626.767],
        [615.033, 626.767],
        [643.033, 626.767],
        [646.033, 171.767],
        [646.033, 171.767],
    ]
)

lines_epa_res = [
    1,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    4,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    4,
    4,
    4,
    2,
    2,
    79,
]


epa_pump = Path(verts_epa_pump, lines_epa_pump)
epa_tank = Path(verts_epa_tank, lines_epa_tank)
epa_res = Path(verts_epa_res, lines_epa_res)

# Create GeoDataFrames for pipes, pumps, tanks, reservoirs, and junctions
pipe_geometries = []
pump_geometries = []
pump_symbols = []
tank_geometries = []
reservoir_geometries = []
junction_geometries = []

# Loop through pipes and create LineStrings
for pipe_name, pipe in wn.pipes():
    start_node = wn.get_node(pipe.start_node_name)
    end_node = wn.get_node(pipe.end_node_name)
    line = LineString(
        [
            (start_node.coordinates[0], start_node.coordinates[1]),
            (end_node.coordinates[0], end_node.coordinates[1]),
        ]
    )
    pipe_geometries.append(line)

# Loop through pumps and create LineStrings
for pump_name, pump in wn.pumps():
    start_node = wn.get_node(pump.start_node_name)
    end_node = wn.get_node(pump.end_node_name)
    line_coords = [
        (start_node.coordinates[0], start_node.coordinates[1]),
        (end_node.coordinates[0], end_node.coordinates[1]),
    ]
    line = LineString(line_coords)

    # Split the pump line into two segments
    midpoint = line.interpolate(0.5, normalized=True)
    first_segment = LineString([line_coords[0], (midpoint.x, midpoint.y)])
    second_segment = LineString([(midpoint.x, midpoint.y), line_coords[1]])

    pump_geometries.append(first_segment)
    pump_geometries.append(second_segment)
    pump_symbols.append(midpoint)

# Loop through tanks and create Point geometries
for tank_name, tank in wn.tanks():
    point = Point(tank.coordinates)
    tank_geometries.append(point)

# Loop through reservoirs and create Point geometries
for reservoir_name, reservoir in wn.reservoirs():
    x, y = reservoir.coordinates
    point = Point((x, y + 10))
    reservoir_geometries.append(point)

# Loop through junctions and create Point geometries
for junction_name, junction in wn.junctions():
    point = Point(junction.coordinates)
    junction_geometries.append(point)

# Create GeoDataFrames
pipes_gdf = gpd.GeoDataFrame(geometry=pipe_geometries)
pumps_gdf = gpd.GeoDataFrame(geometry=pump_geometries)
pumps_symbols_gdf = gpd.GeoDataFrame(geometry=pump_symbols)
tanks_gdf = gpd.GeoDataFrame(geometry=tank_geometries)
reservoirs_gdf = gpd.GeoDataFrame(geometry=reservoir_geometries)
junctions_gdf = gpd.GeoDataFrame(geometry=junction_geometries)

fig, ax = plt.subplots(figsize=(3.2, 3.2))

# Plot pipes
pipes_gdf.plot(ax=ax, color="black", linewidth=0.8, label="Pipes")
# Plot pump line segments (excluding the symbol itself)
pumps_gdf.plot(ax=ax, color="black", linewidth=0.8, label="Pumps")
# Plot junctions
junctions_gdf.plot(ax=ax, color="black", markersize=8, label="Junctions")
# Plot tanks and reservoirs
tanks_gdf.plot(ax=ax, color="black", markersize=8, label="Tanks")
reservoirs_gdf.plot(ax=ax, color="black", markersize=8, label="Reservoirs")

# Adjust scale factors
scale_factor = 0.17
scale_factor_pump = scale_factor * 10

# Add custom symbols for tanks and reservoirs
for idx, row in tanks_gdf.iterrows():
    patch = PathPatch(
        epa_tank,
        transform=mpl.transforms.Affine2D()
        .scale(scale_factor)
        .translate(row.geometry.x, row.geometry.y)
        + ax.transData,
        facecolor="black",
        edgecolor="black",
        alpha=1,
        zorder=10,
    )
    ax.add_patch(patch)

for idx, row in reservoirs_gdf.iterrows():
    patch = PathPatch(
        epa_res,
        transform=mpl.transforms.Affine2D()
        .scale(scale_factor)
        .translate(row.geometry.x, row.geometry.y)
        + ax.transData,
        facecolor="black",
        edgecolor="black",
        alpha=1,
        zorder=10,
    )
    ax.add_patch(patch)

# Add custom symbols for pumps at the midpoint of the link
for idx, row in pumps_symbols_gdf.iterrows():
    point = row.geometry
    patch = PathPatch(
        epa_pump,
        transform=mpl.transforms.Affine2D()
        .scale(scale_factor_pump)
        .rotate_deg(-30)
        .translate(point.x, point.y)
        + ax.transData,
        facecolor="black",
        edgecolor="black",
        alpha=1,
        zorder=10,
    )
    ax.add_patch(patch)

# Adjust axis
plt.axis("equal")
plt.axis("off")

plt.tight_layout()
# plt.show()
fig.subplots_adjust(0, 0, 1, 1)
plt.savefig(co.PLOT_DIR / "network.pdf", bbox_inches="tight", pad_inches=0.0)
