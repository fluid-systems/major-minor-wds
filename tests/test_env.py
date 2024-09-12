import pytest

import major_minor_wds.common as co
import major_minor_wds.config as _config
from major_minor_wds.environment.cooperative_scenario_env_v2 import (
    CooperativeScenarioEnv,
)
from major_minor_wds.agents.minor_agent import MinorActions, MinorStates
from major_minor_wds.agents.major_agent import MajorActions, MajorStates


@pytest.fixture
def env() -> CooperativeScenarioEnv:
    config = _config.EnvConfig.from_json_path(co.CONFIG_DIR / "base_scenario_net1.json")
    config.simulation.seed = 42
    config.agents.normalize_observations = False
    return CooperativeScenarioEnv(config.model_dump())


def test_cooperative_env(env: CooperativeScenarioEnv) -> None:
    done = False
    env.action_space.seed(42)
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        assert reward <= 0.0
        minor_obs, major_obs = obs
        _check_minor_obs(minor_obs, env)
        done = terminated or truncated


def _check_minor_obs(obs: MinorStates, env: CooperativeScenarioEnv) -> None:
    max_desired_demand = env.config.agents.minor_agent.n_desired_demand_bins
    demand_mean_field = obs[0]
    assert demand_mean_field.sum() == pytest.approx(1.0)
    usage_mean_field = obs[1]
    assert usage_mean_field.sum() == pytest.approx(1.0)
    normal_usage = env.config.agents.minor_agent.normal_daily_water_usage
