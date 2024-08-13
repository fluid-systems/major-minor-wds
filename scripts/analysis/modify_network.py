import pathlib as pl

import matplotlib.pyplot as plt
import wntr


def modify_network(network_file: pl.Path, output_path: pl.Path) -> None:
    wn = wntr.network.WaterNetworkModel(network_file)
    for control in wn.control_name_list:
        wn.remove_control(control)
    wn.remove_link("110")
    wn.add_junction(
        "ADDED_JUNCTION", elevation=700, coordinates=(50, 80), base_demand=0.0
    )
    wn.add_pipe(
        "ADDED_PIPE", "2", "ADDED_JUNCTION", length=200, diameter=18, roughness=100
    )
    wn.add_valve("ADDED_VALVE", "ADDED_JUNCTION", "12", diameter=0.1)
    wntr.graphics.plot_network(wn, node_labels=True, link_labels=True)
    wntr.network.io.write_inpfile(wn, output_path)
    plt.show()


if __name__ == "__main__":
    ROOT_DIR = pl.Path(__file__).parents[1]
    DATA_DIR = ROOT_DIR / "data"
    NETWORK_DIR = DATA_DIR / "networks"
    network_file = NETWORK_DIR / "Net1.inp"
    output_path = NETWORK_DIR / "Net1_modified.inp"
    modify_network(network_file, output_path)
