"""Independent replay verifier for serialized RiderDispatch-Gym traces."""

from math import isclose
from typing import Any


def verify_trace(trace: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    try:
        config = trace["config"]
        scenario = trace["scenario"]
        events = trace["events"]
        orders_data = scenario["orders"]
        rider_starts = scenario["rider_starts"]
        shift = int(config["shift_minutes"])
        max_time = shift + int(config["delivery_tail_minutes"])
        n_riders = int(config["n_riders"])
        n_orders = int(config["n_orders"])
        if n_riders != 3 or n_orders != 10 or len(orders_data) != n_orders:
            raise ValueError("unexpected rider or order count")
        if len(rider_starts) != n_riders:
            raise ValueError("rider start count does not match configuration")
        orders = {int(item["order_id"]): dict(item, status="scheduled") for item in orders_data}
        if set(orders) != set(range(n_orders)):
            raise ValueError("order IDs must be unique and contiguous")
        riders = [
            {"location": tuple(start), "active": None, "destination": None}
            for start in rider_starts
        ]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return _report([f"invalid trace structure: {exc}"], 0.0, 0, [])

    total_reward = 0.0
    invalid_actions = 0
    deliveries: list[dict[str, Any]] = []
    terminated = False

    def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def close_number(actual: Any, expected: float, label: str) -> None:
        if not isinstance(actual, (int, float)) or not isclose(
            float(actual), expected, rel_tol=1e-7, abs_tol=1e-6
        ):
            errors.append(f"{label}: expected {expected}, got {actual!r}")

    for index, event in enumerate(events):
        if terminated:
            errors.append(f"event {index}: action occurs after termination")
            break
        if not isinstance(event, dict):
            errors.append(f"event {index}: event must be an object")
            break
        expected_time = index
        if event.get("time") != expected_time:
            errors.append(f"event {index}: expected action time {expected_time}")
        if expected_time >= max_time:
            errors.append(f"event {index}: action exceeds episode time limit")
            break
        try:
            action_value = event["action"]
        except (KeyError, TypeError, ValueError):
            errors.append(f"event {index}: missing or invalid action")
            break
        if isinstance(action_value, bool) or not isinstance(action_value, int):
            errors.append(f"event {index}: action must be an integer")
            break
        action = action_value
        if action < 0 or action > 30:
            errors.append(f"event {index}: action outside [0, 30]")
            break

        for order in orders.values():
            if order["status"] == "scheduled" and order["arrival_time"] <= expected_time:
                order["status"] = "pending"

        step_reward = 0.0
        expected_invalid_reason = None
        if action != 30:
            order_id, rider_id = divmod(action, 3)
            order = orders[order_id]
            if expected_time < order["arrival_time"]:
                expected_invalid_reason = "order_not_arrived"
            elif order["status"] != "pending":
                expected_invalid_reason = "order_not_pending"
            elif riders[rider_id]["active"] is not None:
                expected_invalid_reason = "rider_busy"

            if expected_invalid_reason:
                step_reward -= 2.0
                invalid_actions += 1
            else:
                rider = riders[rider_id]
                to_restaurant = manhattan(rider["location"], tuple(order["restaurant"]))
                to_customer = manhattan(tuple(order["restaurant"]), tuple(order["customer"]))
                pickup_time = max(
                    expected_time + to_restaurant,
                    order["arrival_time"] + order["prep_minutes"],
                )
                delivery_time = pickup_time + to_customer
                order.update(
                    status="assigned",
                    rider=rider_id,
                    assignment_time=expected_time,
                    pickup_time=pickup_time,
                    delivery_time=delivery_time,
                    distance=to_restaurant + to_customer,
                )
                rider["active"] = order_id
                rider["destination"] = tuple(order["customer"])

        if event.get("invalid_reason") != expected_invalid_reason:
            errors.append(
                f"event {index}: invalid reason should be {expected_invalid_reason!r}"
            )

        next_time = expected_time + 1
        expected_completions = []
        for order_id in range(n_orders):
            order = orders[order_id]
            if order["status"] != "assigned" or order["delivery_time"] > next_time:
                continue
            rider_id = order["rider"]
            duration = order["delivery_time"] - order["assignment_time"]
            late_minutes = max(
                0,
                order["delivery_time"]
                - order["arrival_time"]
                - order["deadline_minutes"],
            )
            delivery_reward = (
                10.0 - 0.05 * duration - 0.50 * late_minutes - 0.10 * order["distance"]
            )
            step_reward += delivery_reward
            expected_completions.append(
                {
                    "order_id": order_id,
                    "rider_id": rider_id,
                    "pickup_time": order["pickup_time"],
                    "delivery_time": order["delivery_time"],
                    "distance": order["distance"],
                    "reward": delivery_reward,
                }
            )
            order["status"] = "delivered"
            riders[rider_id]["location"] = tuple(order["customer"])
            riders[rider_id]["active"] = None
            riders[rider_id]["destination"] = None
            deliveries.append(
                {
                    "order_id": order_id,
                    "duration": duration,
                    "late_minutes": late_minutes,
                    "distance": order["distance"],
                }
            )

        should_terminate = next_time >= shift and all(
            rider["active"] is None for rider in riders
        )
        if next_time >= max_time and not should_terminate:
            should_terminate = True
            for rider in riders:
                if rider["active"] is not None:
                    orders[rider["active"]]["status"] = "unresolved"
                    rider["active"] = None
                    rider["destination"] = None
        expected_unresolved = []
        if should_terminate:
            expected_unresolved = [
                order_id
                for order_id in range(n_orders)
                if orders[order_id]["status"] in ("scheduled", "pending", "assigned")
            ]
            for order_id in expected_unresolved:
                orders[order_id]["status"] = "unresolved"
            step_reward -= 10.0 * len(expected_unresolved)
            terminated = True

        logged_completions = event.get("completions")
        if not isinstance(logged_completions, list) or len(logged_completions) != len(
            expected_completions
        ):
            errors.append(f"event {index}: completion list does not match replay")
        else:
            for completion_index, (actual, expected) in enumerate(
                zip(logged_completions, expected_completions)
            ):
                if not isinstance(actual, dict):
                    errors.append(
                        f"event {index} completion {completion_index}: completion must be an object"
                    )
                    continue
                for key in ("order_id", "rider_id", "pickup_time", "delivery_time", "distance"):
                    if actual.get(key) != expected[key]:
                        errors.append(
                            f"event {index} completion {completion_index}: "
                            f"{key} should be {expected[key]!r}"
                        )
                close_number(
                    actual.get("reward"),
                    expected["reward"],
                    f"event {index} completion {completion_index} reward",
                )

        if event.get("unresolved_at_termination") != expected_unresolved:
            errors.append(f"event {index}: unresolved orders do not match replay")
        close_number(event.get("reward"), step_reward, f"event {index} reward")
        total_reward += step_reward

    if bool(trace.get("complete")) != terminated:
        errors.append("trace complete flag does not match replay")
    reported_metrics = trace.get("metrics")
    if not isinstance(reported_metrics, dict):
        errors.append("trace metrics are missing")
    else:
        unresolved_count = sum(order["status"] == "unresolved" for order in orders.values())
        late = [item["late_minutes"] for item in deliveries]
        durations = [item["duration"] for item in deliveries]
        distances = [item["distance"] for item in deliveries]
        expected_metrics = {
            "reward": total_reward,
            "deliveries": len(deliveries),
            "unresolved_orders": unresolved_count,
            "on_time_percentage": (
                100.0 * sum(minutes == 0 for minutes in late) / len(late) if late else 0.0
            ),
            "average_delivery_duration": sum(durations) / len(durations) if durations else 0.0,
            "late_minutes": sum(late),
            "distance": sum(distances),
            "invalid_actions": invalid_actions,
        }
        for key, expected in expected_metrics.items():
            actual = reported_metrics.get(key)
            if isinstance(expected, float):
                close_number(actual, expected, f"metrics.{key}")
            elif actual != expected:
                errors.append(f"metrics.{key}: expected {expected}, got {actual!r}")

    return _report(errors, total_reward, invalid_actions, deliveries)


def _report(
    errors: list[str], total_reward: float, invalid_actions: int, deliveries: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "valid": not errors,
        "errors": errors,
        "recomputed_reward": float(total_reward),
        "deliveries": len(deliveries),
        "invalid_actions": invalid_actions,
    }
