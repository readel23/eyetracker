"""Decompose within-fixation jitter across pipeline stages for a recorded run.

Pure read-only diagnostic: groups validation frames by the target they were
collected for (a stationary fixation) and reports P90 dispersion at each
stage -- landmark detection, solvePnP head pose, RAW neural gaze angle, and
the ray-space-corrected gaze angle -- both in native units and reprojected
screen pixels. This isolates whether jitter in the final displayed point
originates upstream (unstable landmarks/pose) or downstream (the appearance
model's own frame-to-frame angular noise, and any amplification introduced
by ray-space correction), without needing a fresh live-camera capture.

Usage:
    python scripts/analyze_stage_jitter.py path\\to\\calibration-*.npz
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from eyetracker.evaluation.regression import _monitor
from eyetracker.gaze.models import GazeRay
from eyetracker.screen.ray_intersection import intersect_gaze_ray_with_monitor


def _angular_deg(vectors: np.ndarray, ref: np.ndarray) -> np.ndarray:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    r = ref / np.linalg.norm(ref)
    dots = np.clip(v @ r, -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def _p90(x: np.ndarray) -> float:
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def _project(origins: np.ndarray, directions: np.ndarray, monitor) -> np.ndarray:
    points = []
    for origin, direction in zip(origins, directions, strict=True):
        hit = intersect_gaze_ray_with_monitor(GazeRay(origin, direction), monitor)
        points.append([hit.raw_x, hit.raw_y])
    return np.asarray(points, dtype=np.float64)


def analyze(path: str, min_frames: int = 4) -> None:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        monitor = _monitor(metadata)
        # Calibration-run bundles (schema v14) prefix validation arrays with
        # "validation_" and carry per-frame solvePnP evidence; benchmark-run
        # bundles store the same run-level arrays unprefixed and currently omit
        # landmark/rotation/translation evidence. Support both, degrading
        # gracefully when an optional array is absent.
        prefix = "validation_" if "validation_targets" in archive.files else ""
        targets = np.asarray(archive[f"{prefix}targets"], dtype=np.float64)
        regions = (
            np.asarray(archive[f"{prefix}regions"], dtype="U64")
            if f"{prefix}regions" in archive.files
            else np.full(len(targets), "unknown", dtype="U64")
        )
        landmarks = (
            np.asarray(archive[f"{prefix}head_pose_landmark_points_px"], dtype=np.float64)
            if f"{prefix}head_pose_landmark_points_px" in archive.files
            else None
        )
        rotations = (
            np.asarray(archive[f"{prefix}head_pose_rotation_vectors"], dtype=np.float64)
            if f"{prefix}head_pose_rotation_vectors" in archive.files
            else None
        )
        translations = (
            np.asarray(archive[f"{prefix}head_pose_translation_vectors_mm"], dtype=np.float64)
            if f"{prefix}head_pose_translation_vectors_mm" in archive.files
            else None
        )
        raw_origin = np.asarray(archive[f"{prefix}neural_raw_gaze_origins"], dtype=np.float64)
        raw_direction = np.asarray(archive[f"{prefix}neural_raw_gaze_directions"], dtype=np.float64)
        corrected_key_origin = f"{prefix}gaze_origins"
        corrected_key_direction = f"{prefix}gaze_directions"
        corrected_origin = (
            np.asarray(archive[corrected_key_origin], dtype=np.float64)
            if corrected_key_origin in archive.files
            else None
        )
        corrected_direction = (
            np.asarray(archive[corrected_key_direction], dtype=np.float64)
            if corrected_key_direction in archive.files
            else None
        )

    rounded = np.round(targets, 4)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)

    header = (
        f"{'target':>18} {'region':>13} {'n':>3} | {'lmk_px':>7} {'rot_deg':>8} "
        f"{'trans_mm':>9} | {'raw_deg':>8} {'raw_px':>7} | {'corr_deg':>9} {'corr_px':>8}"
    )
    print(header)
    print("-" * len(header))

    columns = {
        name: [] for name in ("lmk", "rot", "trans", "raw_deg", "raw_px", "corr_deg", "corr_px")
    }

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}" if value < 100 else f"{value:.1f}"

    for index, target in enumerate(unique):
        mask = inverse == index
        if int(mask.sum()) < min_frames:
            continue
        region = regions[mask][0]

        lmk_jit = rot_jit = trans_jit = None
        if landmarks is not None:
            centroid = landmarks[mask].mean(axis=1)
            lmk_jit = _p90(np.linalg.norm(centroid - np.median(centroid, axis=0), axis=1))
        if rotations is not None:
            rot_jit = _p90(
                np.degrees(
                    np.linalg.norm(rotations[mask] - np.median(rotations[mask], axis=0), axis=1)
                )
            )
        if translations is not None:
            trans_jit = _p90(
                np.linalg.norm(translations[mask] - np.median(translations[mask], axis=0), axis=1)
            )

        raw_dir = raw_direction[mask]
        raw_ang = _p90(_angular_deg(raw_dir, np.median(raw_dir, axis=0)))
        raw_screen = _project(raw_origin[mask], raw_dir, monitor)
        raw_px = _p90(np.linalg.norm(raw_screen - np.median(raw_screen, axis=0), axis=1))

        corr_ang = corr_px = None
        if corrected_direction is not None and corrected_origin is not None:
            corr_dir = corrected_direction[mask]
            corr_ang = _p90(_angular_deg(corr_dir, np.median(corr_dir, axis=0)))
            corr_screen = _project(corrected_origin[mask], corr_dir, monitor)
            corr_px = _p90(np.linalg.norm(corr_screen - np.median(corr_screen, axis=0), axis=1))

        print(
            f"{target!s:>18} {region:>13} {int(mask.sum()):>3} | {fmt(lmk_jit):>7} {fmt(rot_jit):>8} "
            f"{fmt(trans_jit):>9} | {fmt(raw_ang):>8} {fmt(raw_px):>7} | {fmt(corr_ang):>9} {fmt(corr_px):>8}"
        )
        for name, value in (
            ("lmk", lmk_jit),
            ("rot", rot_jit),
            ("trans", trans_jit),
            ("raw_deg", raw_ang),
            ("raw_px", raw_px),
            ("corr_deg", corr_ang),
            ("corr_px", corr_px),
        ):
            if value is not None:
                columns[name].append(value)

    print()
    print("Median across targets of per-target P90 jitter:")
    for name, label, unit in (
        ("lmk", "landmark centroid", "px"),
        ("rot", "solvePnP head-pose rotation", "deg"),
        ("trans", "solvePnP head-pose translation", "mm"),
        ("raw_deg", "RAW neural gaze angle", "deg"),
        ("raw_px", "RAW ray screen projection", "px"),
        ("corr_deg", "ray-space corrected angle", "deg"),
        ("corr_px", "ray-space corrected screen", "px"),
    ):
        values = columns[name]
        print(
            f"  {label:38s}{np.median(values):.3f} {unit}"
            if values
            else f"  {label:38s}n/a (not recorded in this run)"
        )
    if columns["raw_px"] and columns["corr_px"]:
        amplification = np.median(columns["corr_px"]) / max(np.median(columns["raw_px"]), 1e-9)
        print(f"  correction-stage noise amplification factor: {amplification:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Path to a calibration-*.npz run bundle")
    parser.add_argument("--min-frames", type=int, default=4)
    args = parser.parse_args()
    analyze(args.run, args.min_frames)


if __name__ == "__main__":
    main()
