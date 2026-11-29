import argparse
import csv
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rider_dispatch_gym.env import RiderDispatchEnv


class EpisodeMetricsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.episodes: list[dict[str, int | float]] = []

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done and "episode" in info:
                self.episodes.append(
                    {
                        "timesteps": int(self.num_timesteps),
                        "episode_reward": float(info["episode"]["r"]),
                        "episode_length": int(info["episode"]["l"]),
                    }
                )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on synthetic dispatch scenarios.")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ppo"))
    args = parser.parse_args()
    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    actual_device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    print(f"Training device: {actual_device}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = Monitor(RiderDispatchEnv())
    env.reset(seed=args.seed)
    callback = EpisodeMetricsCallback()
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        device=actual_device,
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps, callback=callback)
    model.save(str(args.output_dir / "ppo_rider_dispatch.zip"))

    with (args.output_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("timesteps", "episode_reward", "episode_length")
        )
        writer.writeheader()
        writer.writerows(callback.episodes)
    (args.output_dir / "training_config.json").write_text(
        json.dumps(
            {
                "timesteps": args.timesteps,
                "seed": args.seed,
                "requested_device": args.device,
                "actual_device": actual_device,
                "policy": "MlpPolicy",
                "environment": {
                    "n_riders": env.n_riders,
                    "n_orders": env.n_orders,
                    "shift_minutes": env.shift_minutes,
                    "grid_size": env.grid_size,
                    "delivery_tail_minutes": env.delivery_tail_minutes,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "model": "PPO",
                "policy": "MlpPolicy",
                "observation_shape": list(env.observation_space.shape),
                "observation_features": (
                    ["normalized_time"]
                    + [
                        f"order_{i}_{feature}"
                        for i in range(env.n_orders)
                        for feature in (
                            "pending", "arrived", "restaurant_x", "restaurant_y",
                            "customer_x", "customer_y", "age", "prep_remaining",
                            "deadline_slack",
                        )
                    ]
                    + [
                        f"rider_{i}_{feature}"
                        for i in range(env.n_riders)
                        for feature in (
                            "x", "y", "busy", "remaining_busy", "destination_x",
                            "destination_y",
                        )
                    ]
                ),
                "action_mapping": "0-29: order_slot = action // 3, rider = action % 3; 30: WAIT",
                "synthetic_scenarios_only": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    env.close()


if __name__ == "__main__":
    main()
