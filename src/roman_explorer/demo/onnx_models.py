"""ONNX versions of the models, for running Try It in the browser with onnxruntime-web.

Both graphs take raw sigma-unit stamps (N, 64, 64) and include the asinh input stretch, so
the browser only has to hand over pixels:

- ``anomaly.onnx``: anomaly encoder → (N, 256) embedding (not normalised, like ``embed``).
- ``artefact.onnx``: artefact-head encoder + head + softmax → (N, 5) class probabilities.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from roman_explorer.data.transforms import ASINH_SCALE, ASINH_SOFTENING
from roman_explorer.models.encoder import Encoder
from roman_explorer.train.artefact_head import ArtefactHead

OPSET = 17


def asinh_stretch(x: torch.Tensor) -> torch.Tensor:
    """Same stretch as training, written with ops the ONNX exporter supports."""
    z = x / ASINH_SOFTENING
    a = z.abs()
    return torch.sign(z) * torch.log(a + torch.sqrt(a * a + 1.0)) / ASINH_SCALE


class AnomalyNet(nn.Module):
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(asinh_stretch(x[:, None]))


class ArtefactNet(nn.Module):
    def __init__(self, encoder: Encoder, head: ArtefactHead):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.head(self.encoder(asinh_stretch(x[:, None]))), dim=1)


def export(model: nn.Module, path: Path, output: str) -> Path:
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(2, 64, 64),),
        str(path),
        input_names=["stamps"],
        output_names=[output],
        dynamic_axes={"stamps": {0: "n"}, output: {0: "n"}},
        opset_version=OPSET,
        dynamo=False,
    )
    return path


def run_onnx(path: Path, stamps: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"stamps": np.asarray(stamps, dtype=np.float32)})[0]


def max_abs_diff(model: nn.Module, path: Path, stamps: np.ndarray) -> float:
    """Largest difference between PyTorch and ONNX Runtime outputs on the given stamps."""
    with torch.no_grad():
        ref = model.eval()(torch.as_tensor(stamps, dtype=torch.float32)).numpy()
    return float(np.abs(run_onnx(path, stamps) - ref).max())
