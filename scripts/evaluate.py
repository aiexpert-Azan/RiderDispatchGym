import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from rider_dispatch_gym.env import RiderDispatchEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PPO policy on held-out seeds.")
    parser.add_argument("--model", type=Path, default=Path("models/ppo_rider_dispatch.zip"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model = PPO.load(str(args.model), device="cpu")
    results = []
    for seed in args.seeds:
        env = RiderDispatchEnv()
        observation, _ = env.reset(seed=seed)
        while True:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
            if terminated or truncated:
                results.append({"seed": seed, **env.metrics()})
                break
        env.close()
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
