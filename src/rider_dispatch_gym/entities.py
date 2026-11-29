from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class OrderSpec:
    order_id: int
    arrival_time: int
    restaurant: tuple[int, int]
    customer: tuple[int, int]
    prep_minutes: int
    deadline_minutes: int


@dataclass
class Order:
    spec: OrderSpec
    status: str = "scheduled"
    assigned_rider: Optional[int] = None
    assignment_time: Optional[int] = None
    pickup_time: Optional[int] = None
    delivery_time: Optional[int] = None
    distance: Optional[int] = None


@dataclass
class Rider:
    rider_id: int
    location: tuple[int, int]
    active_order: Optional[int] = None
    available_at: int = 0
    destination: Optional[tuple[int, int]] = None
