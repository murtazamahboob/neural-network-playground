"""Interactive Neural Network Playground: from-scratch MLP + browser app."""

from .datasets import DATASET_NAMES, make_dataset
from .mlp import ACTIVATIONS, MLP

__all__ = ["ACTIVATIONS", "DATASET_NAMES", "MLP", "make_dataset"]
__version__ = "1.0.0"
