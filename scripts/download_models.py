from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
ETH_XGAZE_URL = (
    "https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18/"
    "resolve/a0b30c142c2f15eb4ca7a3d222e686b7280cfd0d/model.safetensors?download=true"
)


@dataclass(frozen=True, slots=True)
class ModelDownload:
    name: str
    url: str
    relative_path: Path
    minimum_bytes: int
    sha256: str


MODELS = (
    ModelDownload(
        "MediaPipe Face Landmarker",
        FACE_LANDMARKER_URL,
        Path("models/face_landmarker.task"),
        1_000_000,
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    ModelDownload(
        "ETH-XGaze ResNet-18",
        ETH_XGAZE_URL,
        Path("models/eth_xgaze_resnet18.safetensors"),
        40_000_000,
        "d1c91b2aa6a0c73856c16890d337afdecdb05563ed52182dfdb77742f1c856bc",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(model: ModelDownload, root: Path) -> None:
    destination = root / model.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        destination.is_file()
        and destination.stat().st_size >= model.minimum_bytes
        and sha256_file(destination) == model.sha256
    ):
        print(f"Ready: {model.name} ({destination.stat().st_size / 1_048_576:0.1f} MiB)")
        return
    temporary = destination.with_name(destination.name + ".download")
    print(f"Downloading {model.name} to {destination}")
    request = urllib.request.Request(model.url, headers={"User-Agent": "OpenGaze/0.1"})
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        temporary.open("wb") as output,
    ):
        shutil.copyfileobj(response, output)
    if temporary.stat().st_size < model.minimum_bytes:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded {model.name} is unexpectedly small")
    actual_hash = sha256_file(temporary)
    if actual_hash != model.sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded {model.name} failed SHA-256 verification: {actual_hash}")
    temporary.replace(destination)
    print(f"Ready: {model.name} ({destination.stat().st_size / 1_048_576:0.1f} MiB)")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    try:
        for model in MODELS:
            download(model, root)
    except Exception as exc:  # noqa: BLE001 - CLI must clean partial downloads
        for partial in root.glob("models/*.download"):
            partial.unlink(missing_ok=True)
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
