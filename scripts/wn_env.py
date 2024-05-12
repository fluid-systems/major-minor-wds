import dataclasses
import pathlib as pl
from typing import Any, Self

import matplotlib.pyplot as plt
import wntr

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"
NETWORK_DIR = DATA_DIR / "networks"

file = NETWORK_DIR / "Net1.inp"

wn = wntr.network.WaterNetworkModel(file)
wntr.graphics.plot_network(wn, title=wn.name, node_labels=True)
plt.show()


@dataclasses.dataclass
class Results:
    network_results: Any

    def add(self, network_results) -> None:
        ...


@dataclasses.dataclass
class WaterNetworkEnv:
    wn: wntr.network.WaterNetworkModel
    controls: dict[str, wntr.network.controls.ControlAction]
    results: Results
    time: int = 0

    @classmethod
    def from_file(cls, wn_path: pl.Path) -> Self:
        wn = wntr.network.WaterNetworkModel(wn_path)
        pump_name = wn.pump_name_list[0]
        tank_name = wn.tank_name_list[0]
        for name in wn.control_name_list:
            wn.remove_control(name)

    def do_step(self) -> None:
        self.wn.options.hydraulic.required_pressure = 3  # 0.1 m
        self.wn.options.hydraulic.minimum_pressure = 0  # 0 m
        self.wn.options.hydraulic.pressure_exponent = 0.5

        self.wn.options.time.duration = self.time * 3600  #
        self.wn.options.time.hydraulic_timestep = 3600  # 1 h
        self.wn.options.time.report_timestep = 3600  # 1 h

        self.wn.options.hydraulic.demand_model = "PDD"
        network_setup = wntr.sim.WNTRSimulator(self.wn)
        network_results = network_setup.run_sim()
        self.time += 1
        self.results.add(network_results)

    def apply_actions(self, major_actions, minor_actions) -> None:
        ...

    def set_control(self, link_name: str, status: int) -> None:
        ...

    def get_state(self, name: str) -> Any:
        ...


if __name__ == "__main__":
    ...
