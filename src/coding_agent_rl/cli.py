from __future__ import annotations

import argparse

from .config import TrainConfig
from .trainer import Trainer


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a coding agent with RL.")
    ap.add_argument("--config", default="configs/default.json")
    args = ap.parse_args()
    Trainer(TrainConfig.from_json(args.config)).train()


if __name__ == "__main__":
    main()
