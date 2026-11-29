import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from rider_dispatch_gym.env import RiderDispatchEnv
from rider_dispatch_gym.verifier import verify_trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a downloaded PPO model on CPU.")
    parser.add_argument("--model", type=Path, default=Path("models/ppo_rider_dispatch.zip"))
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--trace", type=Path, default=Path("artifacts/local_episode.json"))
    args = parser.parse_args()
    if args.model == Path("models/ppo_rider_dispatch.zip"):
        model = PPO.load("models/ppo_rider_dispatch.zip", device="cpu")
    else:
        model = PPO.load(str(args.model), device="cpu")
    env = RiderDispatchEnv()
    observation, _ = env.reset(seed=args.seed)
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
        if terminated or truncated:
            break
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    trace = env.export_trace(args.trace)
    report = verify_trace(trace)
    print(f"Metrics: {json.dumps(env.metrics(), sort_keys=True)}")
    print(f"Trace: {args.trace}")
    print(f"Verification: {json.dumps(report, sort_keys=True)}")
    if not report["valid"]:
        raise SystemExit("Independent trace verification failed.")
    env.close()


if __name__ == "__main__":
    main()
