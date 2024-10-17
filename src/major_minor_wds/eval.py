import dataclasses
from typing import Self

import numpy as np
import numpy.typing as npt

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.wn_env import WaterNetworkEnv


@dataclasses.dataclass(frozen=True, slots=True)
class Metric:
    name: str
    value: float
    unit: str | None = None

    def display(self) -> Self:
        print(f"{self.name}: {self.value} {self.unit if self.unit else ''}")
        return self


@dataclasses.dataclass(frozen=True, slots=True)
class Evaluator:
    wn_env: WaterNetworkEnv
    config: _config.EvalConfig = dataclasses.field(
        default_factory=lambda: _config.EvalConfig()
    )
    _metrics: list[Metric] = dataclasses.field(default_factory=list)

    @property
    def range(self) -> range:
        return range(len(self.wn_env.recorder.timestamps))

    @property
    def time_steps(self) -> npt.NDArray[np.int32]:
        return np.array(self.wn_env.recorder.time_step, dtype=np.int32)

    def evaluate_all(self) -> Self:
        self._metrics.clear()
        methods = [
            method
            for method in dir(self)
            if method.startswith("evaluate_") and method != "evaluate_all"
        ]
        for method in methods:
            getattr(self, method)()

        return self

    def display(self) -> Self:
        for metric in self._metrics:
            metric.display()
        return self

    def evaluate_total_energy_consumption(self) -> Self:
        self._metrics.append(
            Metric(
                "Total energy consumption",
                self._compute_total_energy_consumption(),
                self.config.energy_unit,
            )
        )
        return self

    def evaluate_total_water_consumption(self) -> Self:
        self._metrics.append(
            Metric(
                "Total water consumption",
                self._compute_total_water_consumption(),
                self.config.water_unit,
            )
        )
        return self

    def evaluate_daily_mean_water_consumption(self) -> Self:
        self._metrics.append(
            Metric(
                "Daily water consumption",
                self._compute_daily_mean_water_consumption(),
                self.config.water_unit,
            )
        )
        return self

    def _compute_total_energy_consumption(self) -> np.float32:
        power_consumptions = np.array(
            [self.wn_env.get_pump_power_consumptions(i) for i in self.range]
        )
        total_power_consumption: npt.NDArray[np.float32] = power_consumptions.sum(
            axis=1
        )
        total_energy_consumption = (total_power_consumption * self.time_steps).sum()
        return (
            total_energy_consumption * co.ENERGY_UNIT_TO_FACTOR[self.config.energy_unit]
        )

    def _compute_total_water_consumption(self) -> np.float32:
        total_consumption = np.array(
            [
                consumption[-1]
                for consumption in self.wn_env.recorder.water_consumption_of_junctions.values()
            ],
            dtype=np.float32,
        ).sum()
        return total_consumption * co.WATER_UNIT_TO_FACTOR[self.config.water_unit]

    def _compute_daily_mean_water_consumption(self) -> np.float32:
        days = self.wn_env.get_total_hours() // 24
        return self._compute_total_water_consumption() / days


if __name__ == "__main__":
    import major_minor_wds.common as co
    import major_minor_wds.config as _config
    from major_minor_wds.environment.base_scenario_env import BaseScenarioEnv

    env_config = _config.EnvConfig.from_json_path(
        co.CONFIG_DIR / "base_scenario_anytown_modified.json"
    )
    env_config.simulation.stop_time = 24 * 3600
    env = BaseScenarioEnv(env_config.model_dump())
    obs, _ = env.reset(options={"init_tank_level_ratios": [0] * 2})
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
    evaluator = Evaluator(env.wn_env)
    evaluator.evaluate_all().display()
