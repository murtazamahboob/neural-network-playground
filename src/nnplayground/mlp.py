"""A tiny multilayer perceptron written from scratch (stdlib only).

The same maths runs in the browser app (``web/index.html``): full-batch
gradient descent with momentum on binary cross-entropy, tanh / ReLU /
sigmoid hidden activations, and a sigmoid output.  Weights are plain
nested lists so the model is easy to inspect, serialise, and test —
including a numerical gradient check in the test suite.
"""

from __future__ import annotations

import math
import random

from .datasets import Point

ACTIVATIONS = ("tanh", "relu", "sigmoid")


def _activate(name: str, z: float) -> float:
    if name == "tanh":
        return math.tanh(z)
    if name == "relu":
        return z if z > 0.0 else 0.0
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _activate_derivative(name: str, z: float, a: float) -> float:
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return 1.0 if z > 0.0 else 0.0
    return a * (1.0 - a)


class MLP:
    """Binary classifier: 2 inputs -> hidden layers -> 1 sigmoid output."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (8, 6),
        activation: str = "tanh",
        learning_rate: float = 0.35,
        momentum: float = 0.85,
        seed: int = 11,
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if not hidden or any(h < 1 for h in hidden):
            raise ValueError("hidden must contain at least one positive layer size")
        self.hidden = hidden
        self.activation = activation
        self.learning_rate = learning_rate
        self.momentum = momentum
        rng = random.Random(seed)
        sizes = (2, *hidden, 1)
        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            scale = math.sqrt(2.0 / fan_in)
            self.weights.append(
                [[rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)
        self._velocity_w = [[[0.0] * len(row) for row in layer] for layer in self.weights]
        self._velocity_b = [[0.0] * len(layer) for layer in self.biases]
        self.epoch = 0

    # -- forward ---------------------------------------------------------
    def _forward(self, point: Point) -> tuple[list[list[float]], list[list[float]]]:
        """Return (pre-activations, activations) per layer, input included."""
        zs: list[list[float]] = []
        acts: list[list[float]] = [[point[0], point[1]]]
        current = acts[0]
        last = len(self.weights) - 1
        for layer, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            z = [sum(w * a for w, a in zip(row, current)) + b
                 for row, b in zip(weights, biases)]
            if layer == last:
                a = [_activate("sigmoid", v) for v in z]
            else:
                a = [_activate(self.activation, v) for v in z]
            zs.append(z)
            acts.append(a)
            current = a
        return zs, acts

    def predict_proba(self, point: Point) -> float:
        return self._forward(point)[1][-1][0]

    def predict(self, point: Point) -> int:
        return 1 if self.predict_proba(point) >= 0.5 else 0

    # -- loss / metrics --------------------------------------------------
    def loss(self, points: list[Point], labels: list[int]) -> float:
        total = 0.0
        for point, label in zip(points, labels):
            p = min(1.0 - 1e-12, max(1e-12, self.predict_proba(point)))
            total += -(label * math.log(p) + (1 - label) * math.log(1.0 - p))
        return total / len(points)

    def accuracy(self, points: list[Point], labels: list[int]) -> float:
        correct = sum(1 for point, label in zip(points, labels)
                      if self.predict(point) == label)
        return correct / len(points)

    # -- training --------------------------------------------------------
    def gradients(
        self, points: list[Point], labels: list[int]
    ) -> tuple[list[list[list[float]]], list[list[float]]]:
        """Exact full-batch gradients of the mean cross-entropy loss."""
        grad_w = [[[0.0] * len(row) for row in layer] for layer in self.weights]
        grad_b = [[0.0] * len(layer) for layer in self.biases]
        self._last_loss = 0.0
        for point, label in zip(points, labels):
            zs, acts = self._forward(point)
            prob = min(1.0 - 1e-12, max(1e-12, acts[-1][0]))
            self._last_loss += -(label * math.log(prob)
                                 + (1 - label) * math.log(1.0 - prob))
            # Output delta for sigmoid + cross-entropy simplifies to p - y.
            delta = [acts[-1][0] - label]
            for layer in range(len(self.weights) - 1, -1, -1):
                for j, d in enumerate(delta):
                    grad_b[layer][j] += d
                    for k, a in enumerate(acts[layer]):
                        grad_w[layer][j][k] += d * a
                if layer > 0:
                    prev = []
                    for k in range(len(acts[layer])):
                        back = sum(self.weights[layer][j][k] * delta[j]
                                   for j in range(len(delta)))
                        prev.append(back * _activate_derivative(
                            self.activation, zs[layer - 1][k], acts[layer][k]))
                    delta = prev
        n = len(points)
        self._last_loss /= n
        grad_w = [[[g / n for g in row] for row in layer] for layer in grad_w]
        grad_b = [[g / n for g in layer] for layer in grad_b]
        return grad_w, grad_b

    def train_epoch(self, points: list[Point], labels: list[int]) -> float:
        """One momentum update; returns the loss *before* the update."""
        grad_w, grad_b = self.gradients(points, labels)
        current_loss = self._last_loss
        for layer in range(len(self.weights)):
            for j in range(len(self.weights[layer])):
                self._velocity_b[layer][j] = (
                    self.momentum * self._velocity_b[layer][j]
                    - self.learning_rate * grad_b[layer][j]
                )
                self.biases[layer][j] += self._velocity_b[layer][j]
                for k in range(len(self.weights[layer][j])):
                    self._velocity_w[layer][j][k] = (
                        self.momentum * self._velocity_w[layer][j][k]
                        - self.learning_rate * grad_w[layer][j][k]
                    )
                    self.weights[layer][j][k] += self._velocity_w[layer][j][k]
        self.epoch += 1
        return current_loss

    def train(
        self, points: list[Point], labels: list[int], epochs: int = 600
    ) -> list[float]:
        """Train for ``epochs`` full-batch steps; return the loss history."""
        return [self.train_epoch(points, labels) for _ in range(epochs)]

    def decision_grid(self, resolution: int = 25, extent: float = 1.25) -> list[list[float]]:
        """Predicted probability over a square grid (rows = y, top first)."""
        grid: list[list[float]] = []
        for row in range(resolution):
            y = extent - 2.0 * extent * row / (resolution - 1)
            grid.append([
                self.predict_proba((-extent + 2.0 * extent * col / (resolution - 1), y))
                for col in range(resolution)
            ])
        return grid
