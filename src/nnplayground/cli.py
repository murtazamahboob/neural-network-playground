"""Command line interface: ``nnplayground train --dataset circles``."""

from __future__ import annotations

import argparse

from .datasets import DATASET_NAMES, make_dataset
from .mlp import ACTIVATIONS, MLP


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nnplayground",
        description="Train a from-scratch MLP on a 2-D playground dataset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train on one dataset and report metrics")
    train.add_argument("--dataset", choices=DATASET_NAMES, default="circles")
    train.add_argument("--hidden", default="8,6",
                       help="comma-separated hidden layer sizes, e.g. 8,6")
    train.add_argument("--activation", choices=ACTIVATIONS, default="tanh")
    train.add_argument("--epochs", type=int, default=800)
    train.add_argument("--learning-rate", type=float, default=0.35)
    args = parser.parse_args(argv)

    hidden = tuple(int(part) for part in args.hidden.split(",") if part.strip())
    points, labels = make_dataset(args.dataset)
    model = MLP(hidden=hidden, activation=args.activation,
                learning_rate=args.learning_rate)
    history = model.train(points, labels, epochs=args.epochs)
    print(f"dataset={args.dataset} hidden={hidden} activation={args.activation} "
          f"epochs={args.epochs}")
    print(f"loss {history[0]:.4f} -> {model.loss(points, labels):.4f}  "
          f"accuracy {model.accuracy(points, labels):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
