#!/usr/bin/env python3
"""İvme-Denoise-v1をHWEncのRGBノイズ除去用ONNXへ変換する。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from onnx_export_common import export_onnx


def load_model(directory: Path) -> nn.Module:
    source = directory / "modeling_ivmetron.py"
    weights = directory / "model.safetensors"
    for path, expected_hash in (
        (source, "3b58714b2f7711131e48434cb47c732dac8a70519f4195998fde43a2ba990bd9"),
        (weights, "65a50548807330e1e5844a922f7efb81c9f4b69f4a77cabb5156a3c486fa2f5a"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"SHA-256が一致しません: {path}")

    spec = importlib.util.spec_from_file_location("modeling_ivmetron", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"モデル定義を読み込めません: {source}")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    model = upstream.BSNet(C=96, blocks=(3, 3, 3), dilations=(1, 2, 4), mix_k=1)
    model.load_state_dict(load_file(weights))
    return model.eval()


class IvmeDenoise(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, rgb_sigma: torch.Tensor) -> torch.Tensor:
        height, width = rgb_sigma.shape[-2:]
        padded = F.pad(rgb_sigma, (0, (-width) % 8, 0, (-height) % 8), mode="reflect")
        # HWEncの4番目のチャンネルはσ/255。作者実装は0～255の値を受け取る。
        # RGBとσを同じテンソルから切り出すため、σのリサイズは不要。
        return self.model(padded[:, :3], padded[:, 3:4] * 255.0)[..., :height, :width].clamp(0, 1)


def verify(path: Path, model: nn.Module) -> None:
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    for height, width, sigma in ((32, 48, 15), (35, 41, 25)):
        rgb = rng.random((1, 3, height, width), dtype=np.float32)
        padded = F.pad(torch.from_numpy(rgb), (0, (-width) % 8, 0, (-height) % 8), mode="reflect")
        expected = model(padded, torch.tensor([sigma], dtype=torch.float32))[..., :height, :width].clamp(0, 1).numpy()
        sigma_plane = np.full((1, 1, height, width), sigma / 255.0, dtype=np.float32)
        actual, = session.run(None, {"input": np.concatenate((rgb, sigma_plane), axis=1)})
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=5e-5)
        print(f"  [OK] {width}x{height}, σ={sigma}: 最大絶対誤差 {np.max(np.abs(actual - expected)):.3g}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, type=Path, help="作者配布のコードと重みの保存先")
    parser.add_argument("--output", required=True, type=Path, help="モデル出力ディレクトリ")
    args = parser.parse_args()

    torch.set_num_threads(1)
    upstream_model = load_model(args.models_dir)
    model = IvmeDenoise(upstream_model).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "ivme_denoise_v1.onnx"
    # 検証に成功したモデルだけを配置し、失敗時は既存の出力を残す。
    with tempfile.TemporaryDirectory(dir=args.output) as temporary, torch.no_grad():
        path = Path(temporary) / destination.name
        export_onnx(
            model, torch.rand(1, 4, 32, 48), str(path),
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        )
        verify(path, upstream_model)
        path.replace(destination)
    print(f"[OK] {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
