import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rider_dispatch_gym.entities import Order, Rider
from rider_dispatch_gym.scenario import Scenario, generate_scenario


class RiderDispatchEnv(gym.Env):
    """Minute-stepped, synthetic rider dispatch environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_riders: int = 3,
        n_orders: int = 10,
        shift_minutes: int = 180,
        grid_size: int = 20,
        delivery_tail_minutes: int = 180,
    ) -> None:
        super().__init__()
        if n_riders != 3 or n_orders != 10:
            raise ValueError("The MVP action mapping requires exactly 3 riders and 10 orders.")
        if shift_minutes <= 0 or grid_size <= 0 or delivery_tail_minutes <= 0:
            raise ValueError("Shift, grid and delivery-tail sizes must be positive.")
        self.n_riders = n_riders
        self.n_orders = n_orders
        self.shift_minutes = shift_minutes
        self.grid_size = grid_size
        self.delivery_tail_minutes = delivery_tail_minutes
        self.max_time = shift_minutes + delivery_tail_minutes
        self.action_space = spaces.Discrete(n_orders * n_riders + 1)
        self.wait_action = n_orders * n_riders
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(1 + n_orders * 9 + n_riders * 6,), dtype=np.float32
        )
        self.scenario: Scenario | None = None
        self.orders: list[Order] = []
        self.riders: list[Rider] = []
        self.current_time = 0
        self._arrivals_processed: set[int] = set()
        self._events: list[dict[str, Any]] = []
        self._episode_reward = 0.0
        self._invalid_actions = 0
        self._done = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        scenario = options.get("scenario")
        if scenario is None:
            scenario_seed = (
                seed if seed is not None else int(self.np_random.integers(0, 2**32 - 1))
            )
            scenario = generate_scenario(
                seed=scenario_seed,
                n_orders=self.n_orders,
                n_riders=self.n_riders,
                shift_minutes=self.shift_minutes,
                grid_size=self.grid_size,
            )
        self._validate_scenario(scenario)
        self.scenario = scenario
        self.orders = [Order(spec) for spec in sorted(scenario.orders, key=lambda item: item.order_id)]
        self.riders = [
            Rider(rider_id=i, location=tuple(location))
            for i, location in enumerate(scenario.rider_starts)
        ]
        self.current_time = 0
        self._arrivals_processed = set()
        self._events = []
        self._episode_reward = 0.0
        self._invalid_actions = 0
        self._done = False
        self._process_arrivals(0)
        observation = self._observation()
        return observation, {"seed": scenario.seed}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.scenario is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")
        if not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer in [0, {self.wait_action}].")

        action_time = self.current_time
        event: dict[str, Any] = {
            "time": action_time,
            "action": int(action),
            "invalid_reason": None,
            "completions": [],
            "unresolved_at_termination": [],
            "reward": 0.0,
        }
        reward = 0.0
        if action != self.wait_action:
            order_id, rider_id = divmod(int(action), self.n_riders)
            reason = self._assignment_error(order_id, rider_id)
            if reason:
                reward -= 2.0
                self._invalid_actions += 1
                event["invalid_reason"] = reason
            else:
                self._assign(order_id, rider_id, action_time)

        self.current_time += 1
        self._process_arrivals(self.current_time)
        completed_now = [
            order
            for order in self.orders
            if order.status == "assigned" and order.delivery_time <= self.current_time
        ]
        for order in completed_now:
            rider = self.riders[order.assigned_rider]
            rider.location = order.spec.customer
            rider.active_order = None
            rider.available_at = self.current_time
            rider.destination = None
            order.status = "delivered"
            delivery_reward = (
                10.0
                - 0.05 * (order.delivery_time - order.assignment_time)
                - 0.50 * max(0, order.delivery_time - order.spec.arrival_time - order.spec.deadline_minutes)
                - 0.10 * order.distance
            )
            reward += delivery_reward
            event["completions"].append(
                {
                    "order_id": order.spec.order_id,
                    "rider_id": order.assigned_rider,
                    "pickup_time": order.pickup_time,
                    "delivery_time": order.delivery_time,
                    "distance": order.distance,
                    "reward": delivery_reward,
                }
            )

        terminated = self.current_time >= self.shift_minutes and not any(
            rider.active_order is not None for rider in self.riders
        )
        if self.current_time >= self.max_time and not terminated:
            terminated = True
            for rider in self.riders:
                if rider.active_order is not None:
                    order = self.orders[rider.active_order]
                    order.status = "unresolved"
                    rider.active_order = None
                    rider.destination = None
        if terminated:
            unresolved = [
                order.spec.order_id
                for order in self.orders
                if order.status in ("scheduled", "pending", "assigned")
            ]
            for order_id in unresolved:
                self.orders[order_id].status = "unresolved"
            reward -= 10.0 * len(unresolved)
            event["unresolved_at_termination"] = unresolved
            self._done = True
        event["reward"] = float(reward)
        self._events.append(event)
        self._episode_reward += reward
        observation = self._observation()
        info = {
            "time": self.current_time,
            "invalid_reason": event["invalid_reason"],
            "metrics": self.metrics() if terminated else None,
        }
        return observation, float(reward), terminated, False, info

    def metrics(self) -> dict[str, float | int]:
        delivered = [order for order in self.orders if order.status == "delivered"]
        late = [
            max(0, order.delivery_time - order.spec.arrival_time - order.spec.deadline_minutes)
            for order in delivered
        ]
        durations = [
            order.delivery_time - order.assignment_time for order in delivered
        ]
        distances = [order.distance for order in delivered]
        return {
            "reward": float(self._episode_reward),
            "deliveries": len(delivered),
            "unresolved_orders": sum(order.status == "unresolved" for order in self.orders),
            "on_time_percentage": (
                100.0 * sum(minutes == 0 for minutes in late) / len(delivered) if delivered else 0.0
            ),
            "average_delivery_duration": float(np.mean(durations)) if durations else 0.0,
            "late_minutes": int(sum(late)),
            "distance": int(sum(distances)),
            "invalid_actions": self._invalid_actions,
        }

    def export_trace(self, path: str | Path | None = None) -> dict[str, Any]:
        if self.scenario is None:
            raise RuntimeError("Call reset() before exporting a trace.")
        trace = {
            "version": 1,
            "config": {
                "n_riders": self.n_riders,
                "n_orders": self.n_orders,
                "shift_minutes": self.shift_minutes,
                "grid_size": self.grid_size,
                "delivery_tail_minutes": self.delivery_tail_minutes,
            },
            "scenario": {
                "seed": self.scenario.seed,
                "rider_starts": [list(point) for point in self.scenario.rider_starts],
                "orders": [
                    {
                        "order_id": spec.order_id,
                        "arrival_time": spec.arrival_time,
                        "restaurant": list(spec.restaurant),
                        "customer": list(spec.customer),
                        "prep_minutes": spec.prep_minutes,
                        "deadline_minutes": spec.deadline_minutes,
                    }
                    for spec in self.scenario.orders
                ],
            },
            "events": self._events,
            "metrics": self.metrics(),
            "complete": self._done,
        }
        if path is not None:
            Path(path).write_text(json.dumps(trace, indent=2), encoding="utf-8")
        return trace

    def _process_arrivals(self, time: int) -> None:
        for order in self.orders:
            order_id = order.spec.order_id
            if order_id not in self._arrivals_processed and order.spec.arrival_time <= time:
                order.status = "pending"
                self._arrivals_processed.add(order_id)

    def _assignment_error(self, order_id: int, rider_id: int) -> str | None:
        order = self.orders[order_id]
        if order.status == "scheduled":
            return "order_not_arrived"
        if order.status != "pending":
            return "order_not_pending"
        if self.riders[rider_id].active_order is not None:
            return "rider_busy"
        return None

    def _assign(self, order_id: int, rider_id: int, time: int) -> None:
        order = self.orders[order_id]
        rider = self.riders[rider_id]
        to_restaurant = self._manhattan(rider.location, order.spec.restaurant)
        to_customer = self._manhattan(order.spec.restaurant, order.spec.customer)
        pickup = max(time + to_restaurant, order.spec.arrival_time + order.spec.prep_minutes)
        delivery = pickup + to_customer
        order.status = "assigned"
        order.assigned_rider = rider_id
        order.assignment_time = time
        order.pickup_time = pickup
        order.delivery_time = delivery
        order.distance = to_restaurant + to_customer
        rider.active_order = order_id
        rider.available_at = delivery
        rider.destination = order.spec.customer

    def _observation(self) -> np.ndarray:
        values = [min(self.current_time, self.max_time) / self.max_time]
        for order in self.orders:
            spec = order.spec
            arrived = spec.order_id in self._arrivals_processed
            pending = order.status == "pending"
            values.extend(
                [
                    float(pending),
                    float(arrived),
                    spec.restaurant[0] / self.grid_size,
                    spec.restaurant[1] / self.grid_size,
                    spec.customer[0] / self.grid_size,
                    spec.customer[1] / self.grid_size,
                    min(max(0, self.current_time - spec.arrival_time), self.max_time)
                    / self.max_time,
                    min(max(0, spec.arrival_time + spec.prep_minutes - self.current_time), self.max_time)
                    / self.max_time,
                    min(
                        max(-self.max_time, spec.arrival_time + spec.deadline_minutes - self.current_time)
                        + self.max_time,
                        2 * self.max_time,
                    )
                    / (2 * self.max_time),
                ]
            )
        for rider in self.riders:
            destination = rider.destination or rider.location
            remaining = max(0, rider.available_at - self.current_time)
            values.extend(
                [
                    rider.location[0] / self.grid_size,
                    rider.location[1] / self.grid_size,
                    float(rider.active_order is not None),
                    min(remaining, self.max_time) / self.max_time,
                    destination[0] / self.grid_size,
                    destination[1] / self.grid_size,
                ]
            )
        observation = np.asarray(values, dtype=np.float32)
        if not self.observation_space.contains(observation):
            raise RuntimeError("Internal observation is outside observation_space.")
        return observation

    def _validate_scenario(self, scenario: Scenario) -> None:
        if len(scenario.orders) != self.n_orders or len(scenario.rider_starts) != self.n_riders:
            raise ValueError("Scenario order/rider counts do not match environment configuration.")
        ids = [order.order_id for order in scenario.orders]
        if sorted(ids) != list(range(self.n_orders)):
            raise ValueError("Scenario order IDs must be unique and contiguous from zero.")
        for order in scenario.orders:
            if not (0 <= order.arrival_time < self.shift_minutes):
                raise ValueError("Order arrivals must fall inside the arrival shift.")
            if order.prep_minutes < 0 or order.deadline_minutes <= 0:
                raise ValueError("Preparation must be non-negative and deadlines positive.")
            for point in (order.restaurant, order.customer):
                if any(not 0 <= coordinate <= self.grid_size for coordinate in point):
                    raise ValueError("Scenario coordinates must lie inside the grid.")
        if any(
            any(not 0 <= coordinate <= self.grid_size for coordinate in point)
            for point in scenario.rider_starts
        ):
            raise ValueError("Rider start coordinates must lie inside the grid.")

    @staticmethod
    def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
