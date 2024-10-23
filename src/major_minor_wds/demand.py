import dataclasses
from typing import Self

import numpy as np
import numpy.typing as npt
from matplotlib import pyplot as plt

import major_minor_wds.common as co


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
        return self._clip(
            self.base
            * self.multiplier[hours % len(self.multiplier)]
            * (1 - 0.019274918691409987)
        )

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


@dataclasses.dataclass(frozen=True, slots=True)
class NormalUsage:
    usage: float
    time_period: co.TimePeriod | None = None

    @classmethod
    def from_demand_pattern(
        cls, demand_pattern: DemandPattern, time_period: co.TimePeriod
    ) -> Self:
        assert demand_pattern.multiplier is not None
        number_of_hours = len(demand_pattern.multiplier)
        total_usage = (
            demand_pattern.multiplier.mean()
            * demand_pattern.base
            * 3600
            * number_of_hours
        )
        match time_period:
            case co.TimePeriod.DAILY:
                days = int(number_of_hours / 7)
                usage = total_usage / days
            case co.TimePeriod.WEEKLY:
                usage = total_usage
        return cls(usage=usage, time_period=time_period)
