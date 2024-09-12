import numpy as np
import pytest

from major_minor_wds.config import RewardConfig
from major_minor_wds.reward import Reward


@pytest.fixture
def reward():
    reward_config = RewardConfig(
        simulation_did_not_converge_cost_factor=1.0,
        demand_cost_factor=1.0,
        usage_cost_factor=1.0,
        unfair_usage_cost_factor=1.0,
        unfeasible_simulation_cost_factor=1.0,
        negative_pump_flow_rate_cost_factor=1.0,
        efficiency_cost_factor=1.0,
        better_efficiency_available_cost_factor=1.0,
        tank_filled_ratio_too_low_cost_factor=1.0,
        power_consumption_cost_factor=1.0,
        pump_switching_speed_cost_factor=1.0,
        tank_switching_cost_factor=1.0,
    )
    return Reward(reward_config)


def test_simulate_did_not_converge_cost(reward: Reward):
    assert reward.compute_simulation_did_not_converge_cost().collect() == -1


def test_demand_cost(reward: Reward):
    actual_demand = np.array([0.1, 0.2, 0.3, 0.4])
    desired_demand = np.array([0.11, 0.2, 0.5, 0.4])
    assert (
        reward.compute_demand_cost(
            actual_demand, desired_demand, max_demand=0.5
        ).collect()
        == -0.105
    )
    actual_demand = np.array([0.0, 0.0, 0.0, 0.0])
    desired_demand = np.array([0.5, 0.5, 0.5, 0.5])
    assert (
        reward.compute_demand_cost(
            actual_demand, desired_demand, max_demand=0.5
        ).collect()
        == -1
    )
    actual_demand = np.array([0.5])
    desired_demand = np.array([0.5])
    assert (
        reward.compute_demand_cost(
            actual_demand, desired_demand, max_demand=0.5
        ).collect()
        == 0
    )


def test_unfeasible_simulation_cost_factor(reward: Reward):
    pump_flow_rates = np.array([0.1, 0.2, 0.3, 0.4])
    max_flow_rates = np.array([0.2, 0.2, 0.2, 0.2])
    assert (
        reward.compute_infeasible_simulation_cost(
            pump_flow_rates, max_flow_rates
        ).collect()
        == -0.5
    )
    pump_flow_rates = np.array([0.2, 0.2, 0.2, 0.2])
    max_flow_rates = np.array([0.2, 0.2, 0.2, 0.2])
    assert (
        reward.compute_infeasible_simulation_cost(
            pump_flow_rates, max_flow_rates
        ).collect()
        == 0
    )
    pump_flow_rates = np.array([0.3, 0.3, 0.3, 0.3])
    max_flow_rates = np.array([0.2, 0.2, 0.2, 0.2])
    assert (
        reward.compute_infeasible_simulation_cost(
            pump_flow_rates, max_flow_rates
        ).collect()
        == -1
    )
    pump_flow_rates = np.array([-0.1])
    max_flow_rates = np.array([0.2])
    assert (
        reward.compute_infeasible_simulation_cost(
            pump_flow_rates, max_flow_rates
        ).collect()
        == 0
    )


def test_negative_pump_flow_rate_cost_factor(reward: Reward):
    pump_flow_rates = np.array([0.1, 0.2, 0.3, 0.4])
    assert reward.compute_negative_pump_flow_rate_cost(pump_flow_rates).collect() == 0
    pump_flow_rates = np.array([-0.1, 0.2, 0.3, 0.4])
    assert (
        reward.compute_negative_pump_flow_rate_cost(pump_flow_rates).collect() == -0.25
    )
    pump_flow_rates = np.array([-1])
    reward.config.negative_pump_flow_rate_cost_factor = 2
    assert reward.compute_negative_pump_flow_rate_cost(pump_flow_rates).collect() == -2


def test_efficiency_cost(reward: Reward):
    efficiency = np.array([0.8, 0.9, 0.9, 0.9])
    best_efficiency = np.array([0.8, 0.9, 0.8, 0.9])
    assert reward.compute_efficiency_cost(efficiency, best_efficiency).collect() == 0.0
    efficiency = np.array([0.5])
    best_efficiency = np.array([0.8])
    assert reward.compute_efficiency_cost(
        efficiency, best_efficiency
    ).collect() == pytest.approx(-0.375)

    efficiency = np.array([0.3, 0.3, 0.3, 0.3])
    best_efficiency = np.array([0.2, 0.2, 0.2, 0.2])
    assert reward.compute_efficiency_cost(efficiency, best_efficiency).collect() == 0
    efficiency = np.array([0.1])
    best_efficiency = np.array([1])
    assert reward.compute_efficiency_cost(efficiency, best_efficiency).collect() == -0.9


def test_pump_switching_cost(reward: Reward):
    current_pump_curves = np.array([1, 1, 1, 1])
    last_pump_curves = np.array([1, 1, 1, 1])
    assert (
        reward.compute_pump_switching_cost(
            current_pump_curves, last_pump_curves
        ).collect()
        == 0
    )
    current_pump_curves = np.array([1, 1, 1, 1])
    last_pump_curves = np.array([1, 1, 1, 0])
    assert (
        reward.compute_pump_switching_cost(
            current_pump_curves, last_pump_curves
        ).collect()
        == -0.25
    )
    current_pump_curves = np.array([9])
    last_pump_curves = np.array([0])
    assert (
        reward.compute_pump_switching_cost(
            current_pump_curves, last_pump_curves
        ).collect()
        == -1
    )


def test_tank_switching_cost(reward: Reward):
    current_tank_statuses = np.array([1, 1, 1, 1])
    last_tank_statuses = np.array([1, 1, 1, 1])
    assert (
        reward.compute_tank_switching_cost(
            current_tank_statuses, last_tank_statuses
        ).collect()
        == 0
    )
    current_tank_statuses = np.array([1, 0, 1, 1])
    last_tank_statuses = np.array([1, 1, 1, 0])
    assert (
        reward.compute_tank_switching_cost(
            current_tank_statuses, last_tank_statuses
        ).collect()
        == -0.5
    )
    current_tank_statuses = np.array([1])
    last_tank_statuses = np.array([0])
    assert (
        reward.compute_tank_switching_cost(
            current_tank_statuses, last_tank_statuses
        ).collect()
        == -1
    )


def test_power_consumption_cost(reward: Reward):
    power_consumption = np.array([100, 50])
    max_power_consumption = np.array([200, 100])
    min_power_consumption = np.array([0.0, 0.0])
    assert (
        reward.compute_power_consumption_cost(
            power_consumption, max_power_consumption, min_power_consumption
        ).collect()
        == -0.5
    )
    power_consumption = np.array([200, 100])
    max_power_consumption = np.array([200, 100])
    min_power_consumption = np.array([0.0, 0.0])
    assert (
        reward.compute_power_consumption_cost(
            power_consumption, max_power_consumption, min_power_consumption
        ).collect()
        == -1
    )
    power_consumption = np.array([0])
    max_power_consumption = np.array([100])
    min_power_consumption = np.array([0])
    assert (
        reward.compute_power_consumption_cost(
            power_consumption, max_power_consumption, min_power_consumption
        ).collect()
        == 0
    )


def test_usage_cost(reward: Reward):
    water_usage = np.array([0.2, 0.2, 0.3, 0.4])
    assert reward.compute_usage_cost(water_usage, True, 0.5).collect() == -0.45
    water_usage = np.array([0.5, 0.5])
    assert reward.compute_usage_cost(water_usage, True, 0.5).collect() == 0.0
    water_usage = np.array([0.0, 0.0])
    assert reward.compute_usage_cost(water_usage, False, 0.5).collect() == 0.0
    water_usage = np.array([1, 1])
    assert reward.compute_usage_cost(water_usage, True, 0.5).collect() == -1
    water_usage = np.array([10, -10])
    assert reward.compute_usage_cost(water_usage, True, 0.5).collect() == -1
    water_usage = np.array([0.4, 0.6, 0.3, 0.7])
    assert reward.compute_usage_cost(water_usage, True, 0.5).collect() == pytest.approx(
        -0.3
    )
