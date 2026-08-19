from __future__ import annotations

from pathlib import Path

from scripts.download_models import MODELS, sha256_file


def test_sha256_file_and_all_model_pins_are_complete(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"OpenGaze reproducible model artifact")
    assert (
        sha256_file(payload) == "71a88698630c4003b9924dd5b6baf9ff88486194cb4a353178851b78be952a2b"
    )
    assert len(MODELS) == 2
    assert all(len(model.sha256) == 64 for model in MODELS)
    assert all("latest" not in model.url and "resolve/main" not in model.url for model in MODELS)
