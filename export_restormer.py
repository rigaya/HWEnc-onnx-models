#!/usr/bin/env python3
"""Restormerの公式実写ノイズ除去モデルを等倍RGBのONNXに変換する。"""

import argparse
import runpy
from pathlib import Path

import torch

from export_padded_rgb import export_padded_rgb, verify_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, type=Path, help="作者のモデル定義と重みの保存先")
    parser.add_argument("--output", required=True, type=Path, help="モデル出力ディレクトリ")
    args = parser.parse_args()
    source = args.models_dir / "restormer_arch.py"
    weights = args.models_dir / "real_denoising.pt"
    verify_sha256(source, "3be243fa3c8e2cb2c9459eeac062b04d6084dbcc328292dae1c3e52ba6f7434a")
    verify_sha256(weights, "00a111b47930c0192a4abf347be99894d625ebab523495b09189aa1f44de8fa1")
    architecture = runpy.run_path(str(source))["Restormer"]
    reference = torch.jit.load(str(weights), map_location="cpu").eval()
    model = architecture(LayerNorm_type="BiasFree").eval()
    model.load_state_dict(reference.state_dict())
    export_padded_rgb(model, reference, args.output / "restormer_real_denoising.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
