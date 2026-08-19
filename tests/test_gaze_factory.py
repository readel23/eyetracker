from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import onnxruntime as ort
import pytest

from eyetracker.config import GazeConfig
from eyetracker.gaze.ethxgaze import ETHXGazeEstimator
from eyetracker.gaze.factory import create_gaze_estimator


def test_gaze_factory_returns_none_when_disabled() -> None:
    assert create_gaze_estimator(replace(GazeConfig(), enabled=False)) is None


def test_gaze_factory_rejects_unknown_backend_before_model_loading() -> None:
    with pytest.raises(ValueError, match="unsupported gaze backend"):
        create_gaze_estimator(replace(GazeConfig(), backend="unknown"))


def test_explicit_directml_reports_missing_provider(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"model")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    with pytest.raises(RuntimeError, match="DirectML provider is not installed"):
        ETHXGazeEstimator(GazeConfig(model_path=checkpoint, device="directml"))


def test_auto_prefers_directml_and_uses_required_session_options(
    tmp_path: Path, monkeypatch
) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    captured: dict[str, object] = {}

    class FakeSession:
        def __init__(self, path, sess_options, providers) -> None:
            captured["path"] = path
            captured["options"] = sess_options
            captured["providers"] = providers

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(ETHXGazeEstimator, "_ensure_onnx_model", lambda *_: onnx_path)

    estimator = ETHXGazeEstimator(GazeConfig(model_path=checkpoint, device="auto"))

    assert estimator._ort_backend_name == "onnx-directml"
    assert captured["providers"] == ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert captured["options"].enable_mem_pattern is False


def test_auto_falls_back_to_cpu_when_directml_session_fails(tmp_path: Path, monkeypatch) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"model")
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"onnx")
    attempts: list[list[str]] = []

    class FakeSession:
        def __init__(self, path, sess_options, providers) -> None:
            del path, sess_options
            attempts.append(providers)
            if providers[0] == "DmlExecutionProvider":
                raise RuntimeError("simulated DirectML device failure")

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(ETHXGazeEstimator, "_ensure_onnx_model", lambda *_: onnx_path)

    estimator = ETHXGazeEstimator(GazeConfig(model_path=checkpoint, device="auto"))

    assert attempts == [
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert estimator._ort_backend_name == "onnx-cpu"
