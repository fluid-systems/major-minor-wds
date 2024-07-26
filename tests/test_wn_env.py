import pathlib as pl

import numpy as np
import pytest

from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"


@pytest.fixture
def wn_env():
    pump_points = [
        (0.05, 21.56),
        (0.07, 42.26),
        (0.08, 55.20),
        (0.09, 69.85),
        (0.095, 77.83),
        (0.1, 86.24),
        (0.105, 95.08),
        (0.11, 104.35),
        (0.115, 114.05),
        (0.12, 124.18),
    ]
    return WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp", pump_points)


def test_reset_wn_env(wn_env: WaterNetworkEnv):
    for _ in range(10):
        wn_env.step(np.full((9,), 0.02), [5, 1])

    tank_level_prev = [
        wn_env.recorder.get_tank_level(wn_env.tank, i)
        for i in range(wn_env.log_step + 1)
    ]
    wn_env.reset()
    for _ in range(10):
        wn_env.step(np.full((9,), 0.02), [5, 1])
    tank_level_after = [
        wn_env.recorder.get_tank_level(wn_env.tank, i)
        for i in range(wn_env.log_step + 1)
    ]
    assert tank_level_after == pytest.approx(tank_level_prev, rel=1e-3, abs=1e-6)


def test_get_best_pump_curve(wn_env: WaterNetworkEnv):
    pump_curves = wn_env.pump_curves
    best_curves_q_pairs = [
        (0.005, "1"),
        (0.045, "2"),
        (0.065, "3"),
        (0.08, "4"),
        (0.095, "5"),
        (0.2, "10"),
    ]
    for q, best_curve in best_curves_q_pairs:
        curve = pump_curves.get_best_pump_curve(q)
        assert curve == best_curve


def test_total_water_consumption(wn_env: WaterNetworkEnv):
    wn_env.reset()
    time_step = 3600
    demand = 0.004
    for _ in range(10):
        wn_env.step(np.full((9,), demand), [5, 1], time_step=time_step)
    total_water_consumption = np.array(
        [
            wn_env.recorder.get_total_water_consumption_of_junction(
                junction, wn_env.log_step
            )
            for junction in wn_env.junctions
        ]
    )
    assert np.isclose(
        total_water_consumption,
        np.full((9,), demand * wn_env.log_step * time_step),
        rtol=1e-6,
        atol=1e-6,
    ).all()
