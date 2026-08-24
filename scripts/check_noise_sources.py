"""Where in the pipeline is the 0.63 deg of gaze wander actually born?

Finding 39 excluded brightness, head-pose jitter and crop alignment one at a
time, which narrowed the question without answering it. This answers it by
decomposition instead: hold one input constant, vary the other, and see how
much wander survives.

Every case runs the shipped normalization and the shipped network, and every
case is measured in the *normalized* frame -- the network's own output,
before de-normalization -- so that changing the pose does not move the
measurement through a second path and confuse the attribution.

  A   one crop, inferred repeatedly        is inference deterministic at all
  C   one frozen image, real pose per      noise the geometric pipeline
      frame                                injects through the warp
  D   real image per frame, one frozen     noise the image itself injects,
      pose                                 sensor and eye together
  F   real image and real pose             the 0.63 deg baseline

If C and D add up to F, the decomposition is complete and whichever is
larger is where the work belongs. If A is not exactly zero the whole
investigation is measuring the wrong thing.

The backbone embedding is recorded alongside, because "the network is noisy"
is not actionable while "the embedding is stable and the regression head is
not" would be. Reported as the embedding's relative temporal spread, which
is comparable across cases even though its units are not degrees.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.geometry import (
    compute_normalizing_rotation,
    normalized_camera_matrix,
    perspective_normalization_matrix,
)
from eyetracker.vision.face_model import FACE_CENTER_MODEL_MM

CASES = ("A", "C", "D", "F")
FILTERS = ("none", "blur0.3", "blur0.5", "blur1.0", "denoise", "resample")


def read_image(path: Path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def build_crop(image, rotation, translation, config, camera_matrix, face_scale):
    """Production's normalization warp, with image and pose supplied separately."""
    matrix, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64).reshape(3, 1))
    centre = np.asarray(translation, dtype=np.float64).reshape(3) + matrix @ (
        FACE_CENTER_MODEL_MM * face_scale
    )
    normalizing = compute_normalizing_rotation(centre, matrix)
    projection = perspective_normalization_matrix(
        camera_matrix,
        normalized_camera_matrix(config.image_size, config.normalized_focal_length),
        normalizing,
        float(np.linalg.norm(centre)),
        config.normalized_distance_mm,
    )
    return cv2.warpPerspective(
        image,
        projection,
        config.image_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def filtered(crop, name):
    """Cheap image treatments, applied to the crop the network actually sees.

    Case D isolates image-borne noise, so running these inside it asks
    directly whether that noise is sensor texture -- which a mild blur or a
    denoiser removes -- or the eye genuinely moving, which none of them can
    touch.
    """
    if name == "none":
        return crop
    if name.startswith("blur"):
        sigma = float(name[4:])
        return cv2.GaussianBlur(crop, (0, 0), sigma)
    if name == "denoise":
        return cv2.fastNlMeansDenoisingColored(crop, None, 3, 3, 7, 21)
    small = cv2.resize(crop, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)


def spread_of(values: np.ndarray) -> float:
    deviation = np.median(np.abs(values - np.median(values, axis=0)), axis=0) * 1.4826
    return float(np.hypot(*deviation))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--phase", default="still")
    parser.add_argument("--targets", type=int, default=8)
    parser.add_argument("--frames", type=int, default=24)
    arguments = parser.parse_args()

    metadata = json.loads((arguments.dataset / "metadata.json").read_text(encoding="utf-8"))
    stored = metadata["capture_context"]["calibration"]["camera_intrinsics"]
    intrinsics = CameraIntrinsics(
        camera_index=0,
        calibration_width=int(stored["calibration_width"]),
        calibration_height=int(stored["calibration_height"]),
        matrix=np.asarray(stored["matrix"], dtype=np.float64),
        distortion=np.asarray(stored["distortion"], dtype=np.float64),
        rms_error=0.0,
        image_count=1,
        face_scale=float(stored.get("face_scale", 1.0)),
    )
    config = GazeConfig()
    estimator = ETHXGazeEstimator(config, intrinsics)

    with (arguments.dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("phase") == arguments.phase]
    grouped: dict[tuple[float, float], list[dict]] = {}
    for row in rows:
        key = (round(float(row["target_x"]), 1), round(float(row["target_y"]), 1))
        grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)[: arguments.targets]

    angle_spreads: dict[str, list[float]] = {case: [] for case in CASES}
    embedding_spreads: dict[str, list[float]] = {case: [] for case in CASES}

    for key in keys:
        selected = grouped[key][: arguments.frames]
        images, rotations, translations = [], [], []
        for row in selected:
            image = read_image(arguments.dataset / row["frame_path"])
            with np.load(arguments.dataset / row["features_path"]) as bundle:
                rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3)
                translation = np.asarray(
                    bundle["head_translation_vector"], dtype=np.float64
                ).reshape(3)
            if image is None:
                continue
            images.append(image)
            rotations.append(rotation)
            translations.append(translation)
        if len(images) < 12:
            continue

        middle = len(images) // 2
        frozen_image = images[middle]
        frozen_rotation, frozen_translation = rotations[middle], translations[middle]
        scaled = intrinsics.scaled(images[0].shape[1], images[0].shape[0])

        for case in CASES:
            angles, embeddings = [], []
            for index in range(len(images)):
                image = frozen_image if case in ("A", "C") else images[index]
                rotation = frozen_rotation if case in ("A", "D") else rotations[index]
                translation = frozen_translation if case in ("A", "D") else translations[index]
                crop = build_crop(
                    image, rotation, translation, config, scaled.matrix, intrinsics.face_scale
                )
                pitch, yaw, embedding = estimator.infer_normalized_angles(crop)
                angles.append([np.degrees(pitch), np.degrees(yaw)])
                embeddings.append(embedding)
            values = np.asarray(angles, dtype=np.float64)
            angle_spreads[case].append(spread_of(values))
            stack = np.asarray(embeddings, dtype=np.float64)
            centre = np.median(stack, axis=0)
            scale = float(np.median(np.linalg.norm(stack - centre, axis=1)))
            reference = float(np.median(np.linalg.norm(stack, axis=1))) or 1.0
            embedding_spreads[case].append(scale / reference)

    print(f"{arguments.dataset.name}   phase {arguments.phase}   {len(keys)} targets")
    print(
        f"\n  {'case':<5s}{'image':<9s}{'pose':<9s}{'wander deg':>12s}{'px':>7s}{'embedding':>12s}"
    )
    labels = {
        "A": ("frozen", "frozen"),
        "C": ("frozen", "real"),
        "D": ("real", "frozen"),
        "F": ("real", "real"),
    }
    for case in CASES:
        if not angle_spreads[case]:
            continue
        wander = float(np.median(angle_spreads[case]))
        image_label, pose_label = labels[case]
        print(
            f"  {case:<5s}{image_label:<9s}{pose_label:<9s}{wander:12.3f}"
            f"{wander * 52:7.1f}{float(np.median(embedding_spreads[case])):12.4f}"
        )
    print(
        "\n  Wander is the within-target spread of the network's normalized"
        "\n  output, so nothing downstream of inference is involved. A is the"
        "\n  determinism check and must be zero. If C and D roughly add to F,"
        "\n  the larger one is where the noise lives."
    )


if __name__ == "__main__":
    main()
