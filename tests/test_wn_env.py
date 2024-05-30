import pathlib as pl

import numpy as np
import pytest

from major_minor_wds.wn_env import WaterNetworkEnv

ROOT_DIR = pl.Path(__file__).parents[1]
DATA_DIR = ROOT_DIR / "data"


@pytest.fixture
def wn_env():
    return WaterNetworkEnv.from_file(DATA_DIR / "networks/Net1.inp")


def test_reset_wn_env(wn_env: WaterNetworkEnv):
    for _ in range(10):
        wn_env.step(np.full((9,), 0.02), [1, 1])

    tank_level_prev = [
        x.node["pressure"][wn_env.tank.name].iloc[-1]
        for x in wn_env.recorder.network_results
    ]
    wn_env.reset()
    for _ in range(10):
        wn_env.step(np.full((9,), 0.02), [1, 1])
    tank_level_after = [
        x.node["pressure"][wn_env.tank.name].iloc[-1]
        for x in wn_env.recorder.network_results
    ]
    assert tank_level_after == pytest.approx(tank_level_prev, rel=1e-3, abs=1e-6)
