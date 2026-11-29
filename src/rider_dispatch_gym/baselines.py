import numpy as np

from rider_dispatch_gym.env import RiderDispatchEnv


def random_action(env: RiderDispatchEnv, rng: np.random.Generator) -> int:
    available = [
        order.spec.order_id * env.n_riders + rider.rider_id
        for order in env.orders
        if order.status == "pending"
        for rider in env.riders
        if rider.active_order is None
    ]
    return int(rng.choice(available + [env.wait_action]))


def greedy_action(env: RiderDispatchEnv) -> int:
    pending = [order for order in env.orders if order.status == "pending"]
    available = [rider for rider in env.riders if rider.active_order is None]
    if not pending or not available:
        return env.wait_action
    order = min(
        pending,
        key=lambda item: (
            item.spec.arrival_time + item.spec.deadline_minutes - env.current_time,
            item.spec.order_id,
        ),
    )
    rider = min(
        available,
        key=lambda item: (
            abs(item.location[0] - order.spec.restaurant[0])
            + abs(item.location[1] - order.spec.restaurant[1]),
            item.rider_id,
        ),
    )
    return order.spec.order_id * env.n_riders + rider.rider_id


def run_baseline(
    policy: str, seed: int, env: RiderDispatchEnv | None = None
) -> dict[str, float | int]:
    environment = env or RiderDispatchEnv()
    observation, _ = environment.reset(seed=seed)
    rng = np.random.default_rng(seed)
    while True:
        action = (
            random_action(environment, rng)
            if policy == "random"
            else greedy_action(environment)
            if policy == "greedy"
            else None
        )
        if action is None:
            raise ValueError(f"Unknown baseline policy: {policy}")
        observation, _, terminated, truncated, _ = environment.step(action)
        if terminated or truncated:
            return environment.metrics()
