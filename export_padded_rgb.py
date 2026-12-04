"""8の倍数の入力を要求する等倍RGBモデルのONNX出力処理。"""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from onnx_export_common import export_onnx


def verify_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256が一致しません: {path}")


class PaddedRgb(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        height, width = rgb.shape[-2:]
        padded = F.pad(rgb, (0, (-width) % 8, 0, (-height) % 8), mode="reflect")
        return self.model(padded)[..., :height, :width].clamp(0, 1)


def export_padded_rgb(model: nn.Module, reference: nn.Module, destination: Path) -> None:
    """異なる2解像度を作者実装と比較し、検証済みのONNXだけを配置する。"""
    torch.set_num_threads(1)
    wrapped = PaddedRgb(model).eval()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work, torch.no_grad():
        output = Path(work) / destination.name
        export_onnx(
            wrapped, torch.rand(1, 3, 32, 48), str(output),
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        )
        onnx.checker.check_model(str(output))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        for height, width in ((32, 48), (35, 41)):
            rgb = rng.random((1, 3, height, width), dtype=np.float32)
            padded = F.pad(torch.from_numpy(rgb), (0, (-width) % 8, 0, (-height) % 8), mode="reflect")
            expected = reference(padded)[..., :height, :width].clamp(0, 1).numpy()
            actual, = session.run(None, {"input": rgb})
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=5e-5)
        output.replace(destination)
    print(f"[OK] {destination}")
