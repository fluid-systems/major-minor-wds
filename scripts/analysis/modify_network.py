import pathlib as pl

import matplotlib.pyplot as plt
import wntr

import major_minor_wds.common as co


def modify_network(network_file: pl.Path, output_path: pl.Path) -> None:
    wn = wntr.network.WaterNetworkModel(network_file)

    reservoir_65 = wn.get_node("65")
    reservoir_65_coords = reservoir_65.coordinates
    reservoir_65_base_head = reservoir_65.base_head
    link_65 = wn.get_link("78")
    wn.remove_link("78")

    reservoir_165 = wn.get_node("165")
    reservoir_165_coords = reservoir_165.coordinates
    reservoir_165_base_head = reservoir_165.base_head
    link_165 = wn.get_link("80")
    wn.remove_link("80")

    nodes_to_replace = [reservoir_65, reservoir_165]

    tank_diameter = 50  # m
    tank_min_level = 0  # m
    tank_max_level = 10  # m

    wn.remove_node("65")
    wn.remove_node("165")

    wn.add_tank(
        name="65",
        elevation=reservoir_65_base_head * 0.9,
        init_level=0,
        min_level=0.0,
        max_level=30,
        diameter=30,
        vol_curve=None,
        overflow=False,
        coordinates=reservoir_65_coords,
    )
    wn.add_tank(
        name="165",
        elevation=reservoir_165_base_head * 0.9,
        init_level=0,
        min_level=0.0,
        max_level=30,
        diameter=30,
        vol_curve=None,
        overflow=False,
        coordinates=reservoir_165_coords,
    )

    wn.add_pipe(
        name=link_65.name,
        start_node_name="60",
        end_node_name="65",
        length=link_65.length,
        diameter=link_65.diameter,
        roughness=link_65.roughness,
        minor_loss=link_65.minor_loss,
        initial_status="OPEN",
        check_valve=False,
    )
    wn.add_pipe(
        name=link_165.name,
        start_node_name="165",
        end_node_name="160",
        length=link_165.length,
        diameter=link_165.diameter,
        roughness=link_165.roughness,
        minor_loss=link_165.minor_loss,
        initial_status="OPEN",
        check_valve=False,
    )
    # connect the tanks to the network
    # remove the two reservoirs and replace them with tanks
    wntr.graphics.plot_network(wn, node_labels=True, link_labels=True)
    wntr.network.io.write_inpfile(wn, output_path)
    plt.show()


if __name__ == "__main__":
    network_file = co.NETWORK_DIR / "anytown.inp"
    output_path = co.NETWORK_DIR / "anytown_modified.inp"
    modify_network(network_file, output_path)
