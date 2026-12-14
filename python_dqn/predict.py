"""Predict one-shot (debug). Production: predict_server.py via Java."""
from __future__ import annotations

import argparse

from predict_core import predict_step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--episode", type=int, default=1)
    args = parser.parse_args()

    try:
        action_index = predict_step(args.episode, args.step)
        print(f"predict.py: ep={args.episode} step={args.step} action={action_index}")
    except ValueError as exc:
        print(f"predict.py: {exc}")


if __name__ == "__main__":
    main()
