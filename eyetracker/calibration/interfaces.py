from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


class CalibrationModel(ABC):
    @property
    @abstractmethod
    def is_fitted(self) -> bool:
        """Whether the model can produce predictions."""

    @abstractmethod
    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        sample_weights: NDArray[np.float64] | None = None,
    ) -> None:
        """Fit the personal correction layer."""

    @abstractmethod
    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict one `[screen_x, screen_y]` point."""

    @abstractmethod
    def adapt(
        self,
        features: NDArray[np.float64],
        target: NDArray[np.float64],
        weight: float = 0.15,
    ) -> None:
        """Apply a conservative online correction to the personal layer."""

    @abstractmethod
    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict[str, object]) -> CalibrationModel:
        """Restore a fitted model."""


def stack_training_data(
    samples: Sequence[object],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    features = np.asarray([sample.features for sample in samples], dtype=np.float64)
    targets = np.asarray(
        [[sample.target_x, sample.target_y] for sample in samples],
        dtype=np.float64,
    )
    weights = np.asarray([sample.weight for sample in samples], dtype=np.float64)
    return features, targets, weights
