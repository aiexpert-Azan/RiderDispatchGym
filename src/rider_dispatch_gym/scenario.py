from dataclasses import dataclass

import numpy as np

from rider_dispatch_gym.entities import OrderSpec


@dataclass(frozen=True)
class Scenario:
    orders: tuple[OrderSpec, ...]
    rider_starts: tuple[tuple[int, int], ...]
    seed: int | None = None


def generate_scenario(
    seed: int | None = None,
    n_orders: int = 10,
    n_riders: int = 3,
    shift_minutes: int = 180,
    grid_size: int = 20,
) -> Scenario:
    """Generate a deterministic synthetic scenario for a given seed."""
    rng = np.random.default_rng(seed)
    orders = []
    for order_id in range(n_orders):
        arrival = 0 if order_id == 0 else int(rng.integers(1, shift_minutes))
        restaurant = tuple(int(v) for v in rng.integers(0, grid_size + 1, size=2))
        customer = tuple(int(v) for v in rng.integers(0, grid_size + 1, size=2))
        orders.append(
            OrderSpec(
                order_id=order_id,
                arrival_time=arrival,
                restaurant=restaurant,
                customer=customer,
                prep_minutes=int(rng.integers(5, 21)),
                deadline_minutes=int(rng.integers(45, 121)),
            )
        )
    starts = tuple(
        tuple(int(v) for v in rng.integers(0, grid_size + 1, size=2))
        for _ in range(n_riders)
    )
    return Scenario(tuple(orders), starts, seed)
