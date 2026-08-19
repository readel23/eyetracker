from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from eyetracker.gaze.models import GazePrediction, GazeRay
from eyetracker.vision.models import FaceObservation, HeadPose


@runtime_checkable
class RayCorrector(Protocol):
    def correct_prediction(
        self, gaze: GazePrediction, pose: HeadPose, face: FaceObservation
    ) -> GazePrediction: ...

    def correct_feature_direction(
        self, features: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...

    def correct_feature_ray(self, features: NDArray[np.float64], ray: GazeRay) -> GazeRay: ...

    def to_dict(self) -> dict[str, object]: ...


class ChainedRayCorrector:
    """Apply independently fitted physical-ray stages in pipeline order."""

    def __init__(self, stages: tuple[RayCorrector, ...]) -> None:
        if not stages:
            raise ValueError("a ray-correction chain needs at least one stage")
        self.stages = stages

    def correct_prediction(
        self, gaze: GazePrediction, pose: HeadPose, face: FaceObservation
    ) -> GazePrediction:
        corrected = gaze
        for stage in self.stages:
            corrected = stage.correct_prediction(corrected, pose, face)
        return corrected

    def correct_feature_direction(
        self, features: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        corrected = np.asarray(direction, dtype=np.float64)
        for stage in self.stages:
            corrected = stage.correct_feature_direction(features, corrected)
        return corrected

    def correct_feature_ray(self, features: NDArray[np.float64], ray: GazeRay) -> GazeRay:
        corrected = ray
        for stage in self.stages:
            corrected = stage.correct_feature_ray(features, corrected)
        return corrected

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "ray-correction-chain",
            "stages": [stage.to_dict() for stage in self.stages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Self:
        if data.get("type") != "ray-correction-chain":
            raise ValueError("unsupported ray-correction chain type")
        raw_stages = data.get("stages")
        if not isinstance(raw_stages, list):
            raise TypeError("ray-correction chain stages are invalid")
        stages = tuple(
            ray_corrector_from_dict(stage) for stage in raw_stages if isinstance(stage, dict)
        )
        if len(stages) != len(raw_stages):
            raise ValueError("ray-correction chain contains an invalid stage")
        return cls(stages)


def ray_corrector_from_dict(data: dict[str, object]) -> RayCorrector:
    corrector_type = data.get("type")
    if corrector_type == "pose-consistent-ray":
        from eyetracker.gaze.pose_consistency import PoseConsistentRayCorrector

        return PoseConsistentRayCorrector.from_dict(data)
    if corrector_type == "personal-gaze-ray":
        from eyetracker.gaze.personal_calibration import PersonalGazeRayCorrector

        return PersonalGazeRayCorrector.from_dict(data)
    if corrector_type == "binocular-iris-ray":
        from eyetracker.gaze.binocular_iris import BinocularIrisRayCorrector

        return BinocularIrisRayCorrector.from_dict(data)
    if corrector_type == "ray-correction-chain":
        return ChainedRayCorrector.from_dict(data)
    raise ValueError(f"unsupported ray corrector type: {corrector_type}")
