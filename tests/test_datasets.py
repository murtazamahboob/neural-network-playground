import pytest

from nnplayground.datasets import DATASET_NAMES, make_dataset


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_dataset_shape_and_labels(name):
    points, labels = make_dataset(name, n=120)
    assert len(points) == len(labels) == 120
    assert set(labels) == {0, 1}
    assert all(len(p) == 2 for p in points)


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_dataset_is_deterministic(name):
    assert make_dataset(name) == make_dataset(name)


def test_dataset_seed_changes_data():
    assert make_dataset("circles", seed=1) != make_dataset("circles", seed=2)


def test_unknown_dataset_rejected():
    with pytest.raises(ValueError):
        make_dataset("not-a-dataset")


def test_too_few_points_rejected():
    with pytest.raises(ValueError):
        make_dataset("xor", n=2)


def test_xor_labels_follow_quadrant_rule():
    points, labels = make_dataset("xor")
    for (x, y), label in zip(points, labels):
        assert label == (1 if (x > 0) != (y > 0) else 0)
