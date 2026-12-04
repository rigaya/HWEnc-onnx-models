#!/usr/bin/env python3
"""作者配布の実写・VHS修復、PULSE拡大用ONNXを検証して配置する。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import onnx


MODELS = (
    ("2xLiveActionV1_SPAN_490000.onnx", "liveaction", "bfa72f3c6347076aed140d0836cee30c27ea434c047beeaf9466469483836ecc"),
    ("2xVHS2HD-RealPLKSR.onnx", "vhs2hd", "2b7ec70d9216f847ef46bcec91bb14202112911823f639d171365973ae14c826"),
    ("2x_pulse_fast.onnx", "pulse", "66c8905a7671901623a1f74333a259c39e4b6238069b1fc2c64036672d8421fc"),
)


def import_model(source: Path, destination: Path, expected_hash: str) -> None:
    """元モデルを改変せず、ハッシュとONNX形式を検証してコピーする。"""
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"SHA-256が一致しません: {source}: {actual_hash}")
    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError(f"1入力・1出力のモデルではありません: {source}")
    for value in (*model.graph.input, *model.graph.output):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT or len(tensor.shape.dim) != 4:
            raise ValueError(f"FP32のNCHWテンソルではありません: {value.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(f"[OK] {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, type=Path, help="配布済みONNXの保存先")
    parser.add_argument("--output", required=True, type=Path, help="モデル出力ルート")
    parser.add_argument("--family", choices=[family for _, family, _ in MODELS],
                        help="指定したモデルのみ配置（省略時はLiveActionとVHS2HD）")
    args = parser.parse_args()
    for filename, family, expected_hash in MODELS:
        if family == args.family or (args.family is None and family != "pulse"):
            import_model(args.models_dir / filename, args.output / family / filename, expected_hash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
