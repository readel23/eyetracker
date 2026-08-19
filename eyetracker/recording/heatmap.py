from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def export_heatmap(
    csv_path: Path,
    output_path: Path,
    width: int,
    height: int,
    kernel_size: int = 101,
    minimum_confidence: float = 0.2,
) -> int:
    if kernel_size < 3:
        raise ValueError("heatmap kernel must be at least 3 pixels")
    if kernel_size % 2 == 0:
        kernel_size += 1
    accumulator = np.zeros((height, width), dtype=np.float32)
    accepted = 0
    with csv_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row.get("valid", "").lower() != "true":
                continue
            confidence = float(row["confidence"])
            if confidence < minimum_confidence:
                continue
            x = round(float(row["filtered_x"]))
            y = round(float(row["filtered_y"]))
            if 0 <= x < width and 0 <= y < height:
                accumulator[y, x] += confidence
                accepted += 1
    blurred = cv2.GaussianBlur(accumulator, (kernel_size, kernel_size), 0)
    if float(blurred.max()) > 0:
        normalized = np.uint8(np.clip(blurred / blurred.max() * 255.0, 0, 255))
    else:
        normalized = np.zeros_like(blurred, dtype=np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    alpha = normalized[..., None].astype(np.float32) / 255.0
    canvas = np.uint8(colored.astype(np.float32) * alpha)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"could not write heatmap to {output_path}")
    return accepted
