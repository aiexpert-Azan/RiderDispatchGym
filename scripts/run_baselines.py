import argparse
import json

from rider_dispatch_gym.baselines import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic dispatch baselines.")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for policy in ("random", "greedy"):
        results = [
            run_baseline(policy, args.seed + episode)
            for episode in range(args.episodes)
        ]
        averages = {
            key: sum(result[key] for result in results) / len(results)
            for key in results[0]
        }
        print(f"{policy}: {json.dumps(averages, sort_keys=True)}")


if __name__ == "__main__":
    main()
