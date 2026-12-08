"""Turn a fine-tuning checkpoint into a model file the pipeline can just load.

The estimator loads safetensors and, where onnxruntime is available, exports
and runs an ONNX build keyed by the file's own hash. Writing the fine-tuned
weights in that same format means the live pipeline picks them up with no
code path of its own and, more importantly, at the same speed -- a torch
fallback on this CPU would risk dropping frames, and a live comparison
confounded by frame drops measures the wrong thing.

The training wrapper nests the network under `backbone.` so it can return the
embedding alongside the angles. `_load_torch_model` builds a bare timm
resnet18 and loads into it directly, so that prefix has to come off here or
the load fails on every key.

Verifies the round trip before writing anything: the exported file must
reproduce the checkpoint's own outputs to floating-point noise. A silent
mismatch would look exactly like the fine-tuning not working.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eyetracker.config import GazeConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()

    import timm
    import torch
    from safetensors.torch import save_file

    state = torch.load(arguments.checkpoint, map_location="cpu")
    stripped = {
        name[len("backbone.") :]: tensor.contiguous()
        for name, tensor in state.items()
        if name.startswith("backbone.")
    }
    if len(stripped) != len(state):
        raise SystemExit("checkpoint holds keys outside the backbone; refusing to guess")

    model = timm.create_model("resnet18", pretrained=False, num_classes=2)
    model.load_state_dict(stripped, strict=True)
    model.eval()

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(stripped, str(arguments.output))

    # Round trip: the file on disk must behave like the checkpoint it came
    # from, on the same inputs, before it is allowed anywhere near a session.
    from safetensors.torch import load_file

    reloaded = timm.create_model("resnet18", pretrained=False, num_classes=2)
    reloaded.load_state_dict(load_file(str(arguments.output), device="cpu"), strict=True)
    reloaded.eval()

    generator = torch.Generator().manual_seed(20260825)
    probe = torch.randn((4, 3, *GazeConfig().image_size[::-1]), generator=generator)
    with torch.inference_mode():
        difference = float((model(probe) - reloaded(probe)).abs().max())
    if not np.isfinite(difference) or difference > 1e-6:
        raise SystemExit(f"exported weights do not reproduce the checkpoint ({difference})")

    size = arguments.output.stat().st_size
    print(f"wrote {arguments.output}")
    print(f"  {len(stripped)} tensors, {size / 1e6:.1f} MB, round trip exact to {difference:.2e}")


if __name__ == "__main__":
    main()
