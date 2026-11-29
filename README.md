# RiderDispatch-Gym

A compact, synthetic Gymnasium environment for experimenting with Deep Reinforcement
Learning-based food delivery rider dispatch. The prototype is designed for local CPU
development and PPO training on a Kaggle GPU; it contains no frontend, maps, cloud
services, or real delivery data.

## Environment and assumptions

- Three riders and ten fixed order slots per episode.
- Orders arrive dynamically during a 180-minute shift; slot 0 arrives at minute zero.
- Episodes continue until the shift has ended and any active deliveries finish, with
  a 180-minute completion tail.
- Each rider can carry one order at a time.
- Order preparation starts at its arrival. A rider waits at the restaurant if they
  arrive before preparation completes.
- Customers have a deadline measured from order arrival. Delivery completion after
  that deadline is late.
- Coordinates are integer points on a 0–20 grid. Travel time and distance both use
  Manhattan distance, with one grid unit per minute.
- Scenarios are synthetic and reproducible by seed.

## Observation and action spaces

The observation is a normalized `float32` flat `Box` with 109 values. It includes:

1. Normalized current time.
2. Nine values for every order slot, in slot order: pending flag, arrived flag,
   restaurant x/y, customer x/y, order age, preparation time remaining, and deadline
   slack.
3. Six values for every rider, in rider order: location x/y, busy flag, remaining
   busy time, and current delivery destination x/y.

The action space is `Discrete(31)`. Actions 0–29 map to
`order_slot = action // 3`, `rider = action % 3`; action 30 waits one minute.
Invalid assignments are rejected, recorded with a reason in the step info and trace,
penalized, and still advance time by one minute.

## Reward

On each delivered order:

```text
10 - 0.05 * delivery_minutes - 0.50 * late_minutes - 0.10 * total_manhattan_distance
```

Here, delivery minutes are measured from assignment to delivery. Late minutes are
delivery time beyond the order's arrival-relative deadline. Invalid assignments cost
`-2`; each unresolved order costs `-10` at episode termination; waiting has no direct
reward. All penalties and delivery rewards are included in per-step and episode reward.

## Independent trace verifier

`rider_dispatch_gym.verifier.verify_trace()` replays the JSON scenario and event log
without calling environment reward or scheduling helpers. It reconstructs order
arrival/pending state, rider availability, one-order capacity, pickup/delivery times,
distances, completion and lateness rewards, invalid-action penalties, and terminal
unresolved penalties. It rejects inconsistencies in logged events, rewards, and
summary metrics and returns a structured report with `valid`, `errors`, and the
recomputed reward.

## Installation and tests

From the repository root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
```

If PowerShell blocks activation, run commands using `.\.venv\Scripts\python.exe`
instead.

## Baselines

```powershell
python scripts\run_baselines.py --episodes 5 --seed 0
```

The command reports mean reward, deliveries, unresolved orders, on-time percentage,
average delivery duration, late minutes, distance, and invalid actions for random
and greedy policies. Greedy dispatch chooses the pending order with the tightest
arrival-relative deadline slack, then the nearest available rider.

## PPO on Kaggle

The PPO training script uses Stable-Baselines3 `PPO("MlpPolicy", ...)` and the same
flat normalized observation and action encoding used for local inference. See
[kaggle/README.md](kaggle/README.md) for executable notebook cells. The initial run
uses 20,000 timesteps and writes the model, training configuration, episode metrics,
and observation/action metadata. No local PPO training is required.

## Local CPU inference

Download and place the Kaggle model at `models/ppo_rider_dispatch.zip`, then run:

```powershell
python scripts\run_trained_agent.py --seed 2025 --trace artifacts\local_episode.json
```

The script loads PPO on CPU, uses deterministic predictions, prints dispatch
metrics, saves the complete JSON trace, and checks it with the independent verifier.
Use `scripts\evaluate.py` to evaluate held-out seeds.

## Limitations and future FYP extensions

This is a small, single-shift, deterministic-after-seeding simulator with static
Manhattan travel, synthetic order distributions, a simple deadline and prep model,
and one delivery per rider. It does not model traffic, rider breaks, cancellations,
weather, customer behavior, batching, stochastic travel/preparation, or real
operational constraints. Possible research extensions include calibrated
stochastic scenarios, richer rider/order state, fairness and service-level metrics,
dispatch heuristics and ablations, domain randomization, and evaluation against
privacy-reviewed real or suitably anonymized data in the separate FYP.
