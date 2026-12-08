"""Teach the encoder to stop changing its answer when the crop shifts a pixel.

The defect is measured, not guessed. Translating the normalized crop by one
pixel moves the predicted gaze by roughly 0.4 deg, and the wander that
dominates still-head accuracy is 0.6 deg of which only about a third is the
eye actually moving (docs/RESEARCH_LOG.md, Findings 39-42). Nothing applied
after the network reaches it: filtering, averaging, denoising, pose
smoothing and alignment ensembles are all measured and closed.

Three terms, and each is here to stop a specific failure:

  consistency   the point of the exercise -- the same physical gaze under a
                gaze-preserving perturbation should give the same answer.
                Two forms: `cons` compares a shifted crop against the
                unshifted one, `jac` compares symmetric shifts against each
                other and divides by the step, which penalises the
                derivative itself rather than a difference
  anchor        the new model must stay near the old one's answer. Without
                it the cheapest way to be consistent is to ignore the input
                and always predict the same direction
  supervised    optional, off by default. The only ground truth available is
                the screen target, and converting it to a gaze angle folds in
                this user's optical-to-visual axis offset -- 5.4 deg measured
                here -- which the downstream personal calibration already
                owns. Training on it would move that correction into the
                network and make the model quietly user-specific

Only translation is perturbed, because translation is the axis whose cost
was measured. Scale and rotation come later, separately, so that whatever
improves can be attributed.

Splits are by phase: this trains on `calibration` only. `still` selects the
checkpoint and `motion` is never fitted on, because neighbouring frames of
one fixation are far too correlated for a random split to mean anything.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from check_noise_sources import build_crop, read_image

from eyetracker.camera.calibration import CameraIntrinsics
from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator


def load_crops(dataset: Path, phase: str, intrinsics: CameraIntrinsics, config: GazeConfig):
    """Every training crop, built once through production's own warp."""
    with (dataset / "samples.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if (row.get("phase") or "") == phase]
    crops, targets = [], []
    for row in rows:
        image = read_image(dataset / row["frame_path"])
        if image is None:
            continue
        with np.load(dataset / row["features_path"]) as bundle:
            rotation = np.asarray(bundle["head_rotation_vector"], dtype=np.float64).reshape(3)
            translation = np.asarray(bundle["head_translation_vector"], dtype=np.float64).reshape(3)
        scaled = intrinsics.scaled(image.shape[1], image.shape[0])
        crops.append(
            build_crop(image, rotation, translation, config, scaled.matrix, intrinsics.face_scale)
        )
        targets.append([float(row["target_x"]), float(row["target_y"])])
    return crops, np.asarray(targets, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("cons", "jac", "temporal"), default="jac")
    parser.add_argument("--shift-px", type=float, default=0.5)
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--anchor-weight", type=float, default=20.0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--trainable", default="layer4", help="'all' or a module name prefix")
    arguments = parser.parse_args()

    import torch
    from torch.nn.functional import affine_grid, grid_sample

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

    crops, targets = load_crops(arguments.dataset, "calibration", intrinsics, config)
    if not crops:
        raise SystemExit("no calibration crops found")
    print(f"loaded {len(crops)} training crops")

    # Frames grouped by the dot the user was looking at. Within one group the
    # ground-truth gaze is constant by construction -- the dot did not move --
    # so any difference the network reports between two of them is error, and
    # no synthetic perturbation has to be invented to expose it.
    fixations: dict[tuple[float, float], list[int]] = {}
    for index, target in enumerate(targets):
        fixations.setdefault((round(target[0], 1), round(target[1], 1)), []).append(index)
    partner = np.arange(len(crops))
    for members in fixations.values():
        if len(members) > 1:
            for index in members:
                others = [other for other in members if other != index]
                partner[index] = int(np.random.default_rng(index).choice(others))
    print(f"grouped into {len(fixations)} fixations")

    # The same preprocessing the estimator uses, done once for the whole set.
    stack = np.stack(
        [np.asarray(estimator._prepare_input(crop), dtype=np.float32)[0] for crop in crops]
    )
    inputs = torch.from_numpy(stack)

    model = estimator._load_torch_model(Path(config.model_path))
    # Never put this model in train() mode. ResNet-18 is full of BatchNorm,
    # and train() would switch it to batch statistics and start overwriting
    # the pretrained running ones. On a first attempt that alone showed up as
    # 0.7 deg of apparent drift from stock -- a mode difference, not a weight
    # change -- and it would have silently corrupted the checkpoint for
    # inference. Gradients flow through eval-mode BatchNorm perfectly well;
    # only the statistics stay frozen, which is what fine-tuning on 691
    # frames wants anyway.
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(arguments.trainable == "all")
    if arguments.trainable != "all":
        trained = 0
        for name, parameter in model.named_parameters():
            if arguments.trainable in name:
                parameter.requires_grad_(True)
                trained += parameter.numel()
        print(f"training {trained / 1e6:.2f}M parameters matching '{arguments.trainable}'")

    # The anchor targets are the stock model's own answers, captured before a
    # single weight moves.
    with torch.inference_mode():
        anchors = torch.cat(
            [model(inputs[index : index + 16])[0] for index in range(0, len(inputs), 16)]
        ).clone()

    def shifted(batch, dx_px, dy_px):
        """Sub-pixel translation, differentiable and in the network's own frame."""
        count = batch.shape[0]
        height, width = batch.shape[2], batch.shape[3]
        theta = torch.zeros((count, 2, 3), dtype=batch.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        # grid_sample works in normalized [-1, 1] coordinates, so a pixel is
        # 2/width of the grid.
        theta[:, 0, 2] = -2.0 * dx_px / width
        theta[:, 1, 2] = -2.0 * dy_px / height
        grid = affine_grid(theta, list(batch.shape), align_corners=False)
        return grid_sample(batch, grid, align_corners=False, padding_mode="border")

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=arguments.learning_rate,
        weight_decay=0.0,
    )
    generator = torch.Generator().manual_seed(20260824)
    order = torch.arange(len(inputs))
    step_seconds = []

    for epoch in range(arguments.epochs):
        order = order[torch.randperm(len(order), generator=generator)]
        totals = {"consistency": 0.0, "anchor": 0.0}
        batches = 0
        for start in range(0, len(order), arguments.batch):
            index = order[start : start + arguments.batch]
            batch = inputs[index]
            began = time.perf_counter()

            if arguments.mode == "temporal":
                # The partner is a different frame of the same fixation, so
                # the pair shares a ground truth without sharing an image.
                current = model(batch)[0]
                other = model(inputs[torch.from_numpy(partner)[index]])[0]
                consistency = (other - current).pow(2).sum(dim=1).mean()
            elif arguments.mode == "jac":
                offsets = torch.randn(2, generator=generator)
                offsets = offsets / max(float(offsets.norm()), 1e-6) * arguments.shift_px
                plus = model(shifted(batch, float(offsets[0]), float(offsets[1])))[0]
                minus = model(shifted(batch, -float(offsets[0]), -float(offsets[1])))[0]
                # Divide by the full step so the term is a derivative and its
                # weight does not silently change with `shift_px`.
                consistency = ((plus - minus) / (2.0 * arguments.shift_px)).pow(2).sum(dim=1).mean()
                current = model(batch)[0]
            else:
                offsets = (torch.rand(2, generator=generator) * 2.0 - 1.0) * arguments.shift_px
                current = model(batch)[0]
                moved = model(shifted(batch, float(offsets[0]), float(offsets[1])))[0]
                consistency = (moved - current).pow(2).sum(dim=1).mean()

            anchor = (current - anchors[index]).pow(2).sum(dim=1).mean()
            loss = arguments.consistency_weight * consistency + arguments.anchor_weight * anchor

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step_seconds.append(time.perf_counter() - began)
            totals["consistency"] += float(consistency.detach())
            totals["anchor"] += float(anchor.detach())
            batches += 1

        # Reported in degrees rather than as raw squared radians: the whole
        # point is to weigh a sensitivity against a drift, and that trade is
        # unreadable in the units the loss happens to use.
        # For the temporal mode this is a within-fixation disagreement in
        # degrees rather than a per-pixel slope, but both are "how much the
        # answer moves when it should not", so one column serves.
        sensitivity_deg = np.degrees(np.sqrt(totals["consistency"] / batches))
        drift_deg = np.degrees(np.sqrt(totals["anchor"] / batches))
        print(
            f"epoch {epoch + 1}/{arguments.epochs}  "
            f"sensitivity {sensitivity_deg:.3f} deg/px  "
            f"drift from stock {drift_deg:.3f} deg  "
            f"{np.median(step_seconds):.2f}s per step"
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), arguments.output)
        print(f"  checkpoint written to {arguments.output}")


if __name__ == "__main__":
    main()
