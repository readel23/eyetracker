"""Why does a pose correction not survive into the next calibration?

The transfer test gave a flat, low answer: fitting the local pose correction on
another session recovers about a third of what fitting it inside the session
does, and that fraction does not improve when the other session was recorded
five minutes earlier instead of a week. Something that fails as badly at five
minutes as at a week is not decaying with time. It is being replaced.

Between two calibration runs five minutes apart, the person, the room and the
lens are the same. What is not the same is everything the run measures for
itself: the automatic pinhole focal lengths, the principal point, the camera
position and orientation relative to the monitor. Finding 20 already recorded a
26% spread of focal lengths from a fixed lens. Every one of those enters the
ray before it reaches the screen, so a session's pose response is a response of
the estimator seen through that session's own geometry.

If that is the mechanism, sessions whose geometry came out similar should
transfer to each other and sessions whose geometry came out differently should
not. This measures that directly, over every ordered pair of sessions.

The obvious rival explanation is coverage: a pair transfers well simply because
the training session happened to visit the head positions the test session
visits. That is measured alongside and reported next to the geometry term, so
neither can be credited with the other's effect.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_pose_gain_law import session_frames
from scripts.check_pose_model_ceiling import scale_pose
from scripts.check_sixdof_leak import RUNS, load_run

NEIGHBOURS = 25
SAMPLE = 150  # test frames per pair; enough for a median, cheap enough for 1600 pairs


def read_geometry(path: Path) -> dict | None:
    with np.load(path, allow_pickle=True) as data:
        if "metadata_json" not in data.files:
            return None
        metadata = json.loads(str(data["metadata_json"]))
    geometry = metadata.get("geometry") or {}
    intrinsics = (metadata.get("context") or {}).get("camera_intrinsics") or {}
    matrix = intrinsics.get("matrix")
    offset = geometry.get("camera_offset_mm")
    rotation = geometry.get("camera_rotation_deg")
    if not matrix or not offset or not rotation:
        return None
    return {
        "fx": float(matrix[0][0]),
        "fy": float(matrix[1][1]),
        "offset": np.asarray(offset, dtype=np.float64),
        "rotation": np.asarray(rotation, dtype=np.float64),
        "face_scale": float(intrinsics.get("face_scale") or np.nan),
    }


def geometry_distance(first: dict, second: dict) -> float:
    """One number for how differently two runs measured the same rig.

    Focal length enters as a relative difference because it is a scale, camera
    position in centimetres and orientation in degrees, all weighted so that a
    typical disagreement in each contributes comparably.
    """
    focal = abs(first["fx"] - second["fx"]) / max(first["fx"], second["fx"])
    position = float(np.linalg.norm(first["offset"] - second["offset"])) / 10.0
    orientation = float(np.linalg.norm(first["rotation"] - second["rotation"]))
    return 100.0 * focal + position + orientation


def predict(train_pose, train_residual, query_pose, neighbours):
    """Inverse-distance interpolation, vectorised over the query frames."""
    distance = np.linalg.norm(query_pose[:, None, :] - train_pose[None, :, :], axis=2)
    take = np.argpartition(distance, min(neighbours, distance.shape[1] - 1), axis=1)[:, :neighbours]
    rows = np.arange(len(query_pose))[:, None]
    weight = 1.0 / np.maximum(distance[rows, take], 0.03) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    return (weight[:, :, None] * train_residual[take]).sum(axis=1)


def coverage(train_pose: np.ndarray, query_pose: np.ndarray) -> float:
    """Share of test frames with a training frame nearby in pose space."""
    distance = np.linalg.norm(query_pose[:, None, :] - train_pose[None, :, :], axis=2)
    return float(np.mean(distance.min(axis=1) < 0.25))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float(ra @ rb / denominator) if denominator > 0 else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--ray", choices=("neural", "corrected"), default="neural")
    parser.add_argument("--json", type=Path, default=None)
    arguments = parser.parse_args()

    sessions: list[dict] = []
    for path in sorted(arguments.runs.glob("calibration-*.npz")):
        try:
            run = load_run(path)
            geometry = read_geometry(path)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"skip {path.name}: {error}")
            continue
        if run is None or geometry is None:
            continue
        frames = session_frames(run, arguments.ray)
        if frames is None or len(frames["pose"]) < 200:
            continue
        step = max(1, len(frames["pose"]) // SAMPLE)
        sessions.append(
            {
                "name": run["name"][len("calibration-") : len("calibration-") + 13],
                "scaled": scale_pose(frames["pose"]),
                "residual": frames["residual"],
                "sample": slice(None, None, step),
                "geometry": geometry,
            }
        )

    if len(sessions) < 10:
        print(f"only {len(sessions)} usable sessions")
        return 1

    print(
        f"{len(sessions)} sessions, {arguments.ray} ray, "
        f"{len(sessions) * (len(sessions) - 1)} ordered pairs\n"
    )

    pairs: list[dict] = []
    for test_index, test in enumerate(sessions):
        query = test["scaled"][test["sample"]]
        truth = test["residual"][test["sample"]]
        before = float(np.median(np.hypot(*truth.T)))
        for train_index, train in enumerate(sessions):
            if train_index == test_index:
                continue
            prediction = predict(train["scaled"], train["residual"], query, NEIGHBOURS)
            after = float(np.median(np.hypot(*(truth - prediction).T)))
            pairs.append(
                {
                    "test": test["name"],
                    "train": train["name"],
                    "gain": 1.0 - after / max(before, 1e-9),
                    "geometry_distance": geometry_distance(test["geometry"], train["geometry"]),
                    "coverage": coverage(train["scaled"], query),
                }
            )

    gains = np.asarray([p["gain"] for p in pairs])
    distances = np.asarray([p["geometry_distance"] for p in pairs])
    covers = np.asarray([p["coverage"] for p in pairs])

    print(f"median transfer gain over all pairs: {np.median(gains):.0%}")
    print(f"pairs that help at all: {np.mean(gains > 0):.0%}\n")

    print("transfer gain by how differently the two runs measured the rig")
    edges = np.percentile(distances, [0, 20, 40, 60, 80, 100])
    print(f"{'geometry distance':>20s} {'pairs':>6s} {'median gain':>12s} {'coverage':>10s}")
    bands = []
    for low, high in pairwise(edges):
        mask = (distances >= low) & (distances <= high)
        if mask.sum() < 10:
            continue
        bands.append(
            {
                "low": float(low),
                "high": float(high),
                "pairs": int(mask.sum()),
                "median_gain": float(np.median(gains[mask])),
                "median_coverage": float(np.median(covers[mask])),
            }
        )
        print(
            f"{low:9.1f}-{high:9.1f} {mask.sum():6d} {np.median(gains[mask]):11.0%} "
            f"{np.median(covers[mask]):9.0%}"
        )

    print("\nand by how well the training session covered the test session's poses")
    cover_edges = np.percentile(covers, [0, 20, 40, 60, 80, 100])
    print(f"{'coverage':>20s} {'pairs':>6s} {'median gain':>12s} {'geometry':>10s}")
    for low, high in pairwise(cover_edges):
        mask = (covers >= low) & (covers <= high)
        if mask.sum() < 10:
            continue
        print(
            f"{low:9.0%}-{high:9.0%} {mask.sum():6d} {np.median(gains[mask]):11.0%} "
            f"{np.median(distances[mask]):9.1f}"
        )

    print("\nrank correlation of transfer gain with")
    print(f"  geometry distance {spearman(distances, gains):6.2f}")
    print(f"  pose coverage     {spearman(covers, gains):6.2f}")

    # Within the best-covered pairs only, so coverage cannot explain a geometry
    # effect and vice versa.
    well_covered = covers >= np.percentile(covers, 60)
    print(
        f"\nwithin the best-covered {well_covered.sum()} pairs, geometry correlation "
        f"{spearman(distances[well_covered], gains[well_covered]):.2f}"
    )
    close_geometry = distances <= np.percentile(distances, 40)
    print(
        f"within the {close_geometry.sum()} closest-geometry pairs, coverage correlation "
        f"{spearman(covers[close_geometry], gains[close_geometry]):.2f}"
    )

    if arguments.json:
        arguments.json.write_text(
            json.dumps(
                {
                    "ray": arguments.ray,
                    "pairs": pairs,
                    "bands": bands,
                    "correlation_geometry": spearman(distances, gains),
                    "correlation_coverage": spearman(covers, gains),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {arguments.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
