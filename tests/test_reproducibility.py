import numpy as np

from rider_dispatch_gym.baselines import run_baseline
from rider_dispatch_gym.env import RiderDispatchEnv


def test_seed_reproduces_scenario_and_transitions():
    env_a = RiderDispatchEnv()
    env_b = RiderDispatchEnv()
    obs_a, _ = env_a.reset(seed=123)
    obs_b, _ = env_b.reset(seed=123)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert env_a.scenario == env_b.scenario
    for action in (30, 0, 30, 30):
        obs_a, reward_a, done_a, _, _ = env_a.step(action)
        obs_b, reward_b, done_b, _, _ = env_b.step(action)
        np.testing.assert_array_equal(obs_a, obs_b)
        assert (reward_a, done_a) == (reward_b, done_b)


def test_baselines_report_expected_metrics():
    for policy in ("random", "greedy"):
        metrics = run_baseline(policy, seed=4)
        assert set(metrics) == {
            "reward",
            "deliveries",
            "unresolved_orders",
            "on_time_percentage",
            "average_delivery_duration",
            "late_minutes",
            "distance",
            "invalid_actions",
        }
        assert metrics["deliveries"] + metrics["unresolved_orders"] == 10
