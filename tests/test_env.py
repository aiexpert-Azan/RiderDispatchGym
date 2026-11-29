from dataclasses import replace

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import pytest

from rider_dispatch_gym.env import RiderDispatchEnv
from rider_dispatch_gym.scenario import Scenario, generate_scenario


def test_gymnasium_check_env():
    check_env(RiderDispatchEnv(), skip_render_check=True)


def test_spaces_and_observations_are_valid():
    env = RiderDispatchEnv()
    observation, _ = env.reset(seed=8)
    assert env.action_space == gym.spaces.Discrete(31)
    assert env.observation_space.contains(observation)
    for _ in range(8):
        observation, _, terminated, _, _ = env.step(env.wait_action)
        assert env.observation_space.contains(observation)
        if terminated:
            break


def test_minute_zero_arrival_is_processed_once():
    env = RiderDispatchEnv()
    env.reset(seed=11)
    assert env.orders[0].status == "pending"
    env.step(env.wait_action)
    assert env.orders[0].status == "pending"
    assert 0 in env._arrivals_processed
    assert len(env._arrivals_processed) == 1
    assert env.orders[0].spec.order_id == 0


def test_valid_assignment_and_invalid_reason():
    env = RiderDispatchEnv()
    env.reset(seed=7)
    _, reward, _, _, info = env.step(0)
    assert env.orders[0].status == "assigned"
    assert info["invalid_reason"] is None
    assert reward <= 0
    _, reward, _, _, info = env.step(0)
    assert info["invalid_reason"] == "order_not_pending"
    assert reward == -2


def test_busy_rider_rejected():
    env = RiderDispatchEnv()
    scenario = generate_scenario(seed=12)
    orders = list(scenario.orders)
    orders[1] = replace(orders[1], arrival_time=0)
    env.reset(options={"scenario": Scenario(tuple(orders), scenario.rider_starts, scenario.seed)})
    env.step(0)
    _, reward, _, _, info = env.step(3)
    assert info["invalid_reason"] == "rider_busy"
    assert reward <= -2


def test_episode_finishes_and_accounts_for_all_orders():
    env = RiderDispatchEnv()
    observation, _ = env.reset(seed=2)
    for _ in range(env.max_time + 1):
        observation, _, terminated, truncated, _ = env.step(env.wait_action)
        assert env.observation_space.contains(observation)
        if terminated or truncated:
            break
    assert terminated
    assert env.metrics()["unresolved_orders"] == 10
    with pytest.raises(RuntimeError):
        env.step(env.wait_action)
