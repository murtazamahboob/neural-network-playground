"""Deterministic 2-D classification datasets for the playground.

Every dataset is generated from a seeded ``random.Random`` so the Python
demo, the tests, and repeated runs all see byte-identical data.  Points
live roughly in ``[-1.2, 1.2]^2`` and labels are 0 / 1.
"""

from __future__ import annotations

import math
import random

Point = tuple[float, float]
Dataset = tuple[list[Point], list[int]]

DATASET_NAMES = ("xor", "circles", "moons", "spiral", "blobs")


def _shuffle(points: list[Point], labels: list[int], rng: random.Random) -> Dataset:
    order = list(range(len(points)))
    rng.shuffle(order)
    return [points[i] for i in order], [labels[i] for i in order]


def make_dataset(name: str, n: int = 240, seed: int = 7, noise: float = 0.08) -> Dataset:
    """Return ``(points, labels)`` for one of :data:`DATASET_NAMES`."""
    if name not in DATASET_NAMES:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASET_NAMES}")
    if n < 4:
        raise ValueError("n must be at least 4")
    rng = random.Random(seed)
    points: list[Point] = []
    labels: list[int] = []
    half = n // 2

    if name == "xor":
        for _ in range(n):
            x = rng.uniform(-1.0, 1.0)
            y = rng.uniform(-1.0, 1.0)
            if abs(x) < 0.12 or abs(y) < 0.12:  # keep a clean margin at the axes
                x += 0.18 if x >= 0 else -0.18
                y += 0.18 if y >= 0 else -0.18
            points.append((x, y))
            labels.append(1 if (x > 0) != (y > 0) else 0)
    elif name == "circles":
        for i in range(n):
            label = i % 2
            radius = 0.38 if label == 0 else 0.92
            angle = rng.uniform(0.0, 2.0 * math.pi)
            r = radius + rng.gauss(0.0, noise)
            points.append((r * math.cos(angle), r * math.sin(angle)))
            labels.append(label)
    elif name == "moons":
        for i in range(n):
            label = i % 2
            angle = rng.uniform(0.0, math.pi)
            if label == 0:
                x, y = math.cos(angle), math.sin(angle) - 0.25
            else:
                x, y = 1.0 - math.cos(angle), -math.sin(angle) + 0.45
            points.append((x * 0.85 - 0.42 + rng.gauss(0.0, noise),
                           y * 0.85 + rng.gauss(0.0, noise)))
            labels.append(label)
    elif name == "spiral":
        for label in (0, 1):
            for i in range(half):
                t = i / max(half - 1, 1)
                angle = t * 3.2 * math.pi + label * math.pi
                r = 0.12 + 0.85 * t
                points.append((r * math.cos(angle) + rng.gauss(0.0, noise * 0.6),
                               r * math.sin(angle) + rng.gauss(0.0, noise * 0.6)))
                labels.append(label)
    else:  # blobs
        centres = ((-0.55, -0.45), (0.55, 0.45))
        for label in (0, 1):
            cx, cy = centres[label]
            for _ in range(half):
                points.append((cx + rng.gauss(0.0, 0.28),
                               cy + rng.gauss(0.0, 0.28)))
                labels.append(label)

    return _shuffle(points, labels, rng)
