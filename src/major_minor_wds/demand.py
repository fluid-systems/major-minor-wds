import dataclasses

import numpy as np
import numpy.typing as npt
from matplotlib import pyplot as plt


@dataclasses.dataclass(frozen=True, slots=True)
class DemandPattern:
    base: float
    max_demand: float
    multiplier: npt.NDArray[np.float32] | None = None
    min_demand: float = 0.0

    def sample(
        self, hours: int, std: float | None = None, seed: int | None = None
    ) -> np.float32:
        if self.multiplier is None:
            return self.base
        normal_demand = self.get_demand(hours)
        if std is None:
            std = normal_demand * 0.1
        generator = np.random.default_rng(seed)
        demand = generator.normal(normal_demand, std)
        return self._clip(demand)

    def get_demand(self, hours: int) -> float:
        if self.multiplier is None:
            return self.base
        return self._clip(self.base * self.multiplier[hours])

    def _clip(self, demand: float) -> float:
        return min(max(self.min_demand, demand), self.max_demand)

    def plot(self, ax: plt.Axes | None = None, **kwargs) -> None:
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        x = (
            np.arange(0, len(self.multiplier))
            if self.multiplier is not None
            else [0, 1]
        )
        y = [self.get_demand(int(hour)) for hour in x]
        ax.plot(x, y, **kwargs)
        ax.set_xlabel("Hour")
        ax.set_ylabel("Demand [m³/s]")
        ax.set_title("Demand pattern")
        plt.show()
