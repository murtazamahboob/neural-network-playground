import pytest

from nnplayground.datasets import make_dataset
from nnplayground.mlp import ACTIVATIONS, MLP


def test_probabilities_are_in_unit_interval():
    model = MLP()
    for point in [(0.0, 0.0), (1.0, -1.0), (-2.0, 2.0)]:
        assert 0.0 < model.predict_proba(point) < 1.0
        assert model.predict(point) in (0, 1)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_every_activation_trains(activation):
    points, labels = make_dataset("blobs", n=80)
    model = MLP(hidden=(6,), activation=activation)
    history = model.train(points, labels, epochs=60)
    assert history[-1] < history[0]


def test_invalid_activation_rejected():
    with pytest.raises(ValueError):
        MLP(activation="gelu")


def test_invalid_hidden_rejected():
    with pytest.raises(ValueError):
        MLP(hidden=())
    with pytest.raises(ValueError):
        MLP(hidden=(0,))


def test_gradient_check_against_numerical_gradients():
    points, labels = make_dataset("circles", n=24)
    model = MLP(hidden=(4, 3))
    grad_w, grad_b = model.gradients(points, labels)
    eps = 1e-6
    checked = 0
    for layer in range(len(model.weights)):
        for j in range(len(model.weights[layer])):
            for k in range(len(model.weights[layer][j])):
                original = model.weights[layer][j][k]
                model.weights[layer][j][k] = original + eps
                plus = model.loss(points, labels)
                model.weights[layer][j][k] = original - eps
                minus = model.loss(points, labels)
                model.weights[layer][j][k] = original
                numerical = (plus - minus) / (2 * eps)
                assert numerical == pytest.approx(grad_w[layer][j][k], abs=1e-5)
                checked += 1
            original = model.biases[layer][j]
            model.biases[layer][j] = original + eps
            plus = model.loss(points, labels)
            model.biases[layer][j] = original - eps
            minus = model.loss(points, labels)
            model.biases[layer][j] = original
            numerical = (plus - minus) / (2 * eps)
            assert numerical == pytest.approx(grad_b[layer][j], abs=1e-5)
            checked += 1
    assert checked > 30


def test_learns_xor():
    points, labels = make_dataset("xor", n=160)
    model = MLP(hidden=(8, 6))
    model.train(points, labels, epochs=400)
    assert model.accuracy(points, labels) >= 0.98


def test_learns_circles():
    points, labels = make_dataset("circles", n=160)
    model = MLP(hidden=(8, 6))
    model.train(points, labels, epochs=400)
    assert model.accuracy(points, labels) >= 0.98


def test_training_is_deterministic():
    points, labels = make_dataset("moons", n=80)
    first, second = MLP(), MLP()
    assert first.train(points, labels, epochs=30) == second.train(
        points, labels, epochs=30)


def test_decision_grid_shape_and_range():
    grid = MLP().decision_grid(resolution=11)
    assert len(grid) == 11
    assert all(len(row) == 11 for row in grid)
    assert all(0.0 < value < 1.0 for row in grid for value in row)
