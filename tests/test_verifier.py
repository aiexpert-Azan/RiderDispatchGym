from copy import deepcopy

from rider_dispatch_gym.env import RiderDispatchEnv
from rider_dispatch_gym.verifier import verify_trace


def complete_episode(seed: int = 17, include_invalid_action: bool = False) -> dict:
    env = RiderDispatchEnv()
    env.reset(seed=seed)
    first_action = include_invalid_action
    while True:
        if first_action:
            action = 3
            first_action = False
            _, _, terminated, _, _ = env.step(action)
            if terminated:
                return env.export_trace()
            continue
        pending = next((order for order in env.orders if order.status == "pending"), None)
        available = next((rider for rider in env.riders if rider.active_order is None), None)
        action = (
            pending.spec.order_id * 3 + available.rider_id
            if pending is not None and available is not None
            else env.wait_action
        )
        _, _, terminated, _, _ = env.step(action)
        if terminated:
            return env.export_trace()


def test_verifier_reproduces_reward():
    trace = complete_episode()
    report = verify_trace(trace)
    assert report["valid"], report["errors"]
    assert abs(report["recomputed_reward"] - trace["metrics"]["reward"]) < 1e-8


def test_verifier_replays_invalid_action_penalty():
    trace = complete_episode(include_invalid_action=True)
    report = verify_trace(trace)
    assert report["valid"], report["errors"]
    assert report["invalid_actions"] == 1
    assert trace["events"][0]["invalid_reason"] == "order_not_arrived"


def test_verifier_rejects_corrupted_trace():
    trace = deepcopy(complete_episode())
    trace["events"][0]["reward"] += 5
    trace["metrics"]["reward"] += 5
    report = verify_trace(trace)
    assert not report["valid"]
    assert any("reward" in error for error in report["errors"])


def test_verifier_rejects_non_integer_action():
    trace = deepcopy(complete_episode())
    trace["events"][0]["action"] = 30.5
    assert not verify_trace(trace)["valid"]


def test_verifier_rejects_corrupted_delivery_distance():
    trace = deepcopy(complete_episode())
    completion = next(
        completion
        for event in trace["events"]
        for completion in event["completions"]
    )
    completion["distance"] += 1
    assert not verify_trace(trace)["valid"]
