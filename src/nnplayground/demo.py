"""Deterministic demo: train the playground MLP on every dataset."""

from __future__ import annotations

import json
from pathlib import Path

from .datasets import DATASET_NAMES, make_dataset
from .mlp import MLP

EPOCHS = 800


def run_demo() -> dict:
    results = {}
    for name in DATASET_NAMES:
        points, labels = make_dataset(name)
        model = MLP(hidden=(8, 6), activation="tanh")
        history = model.train(points, labels, epochs=EPOCHS)
        results[name] = {
            "points": len(points),
            "epochs": EPOCHS,
            "initial_loss": round(history[0], 4),
            "final_loss": round(model.loss(points, labels), 4),
            "accuracy": round(model.accuracy(points, labels), 4),
        }
    return results


def main() -> None:
    results = run_demo()
    print("Neural Network Playground - from-scratch MLP (hidden 8-6, tanh, momentum)")
    print(f"{'dataset':<10} {'points':>6} {'epochs':>6} {'loss start':>11} "
          f"{'loss end':>9} {'accuracy':>9}")
    for name, row in results.items():
        print(f"{name:<10} {row['points']:>6} {row['epochs']:>6} "
              f"{row['initial_loss']:>11.4f} {row['final_loss']:>9.4f} "
              f"{row['accuracy']:>9.4f}")
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = ["# Neural Network Playground - demo summary", "",
             "| dataset | points | epochs | loss start | loss end | accuracy |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in results.items():
        lines.append(f"| {name} | {row['points']} | {row['epochs']} | "
                     f"{row['initial_loss']:.4f} | {row['final_loss']:.4f} | "
                     f"{row['accuracy']:.4f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote outputs/summary.json and outputs/report.md")


if __name__ == "__main__":
    main()
