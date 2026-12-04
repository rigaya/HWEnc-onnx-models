#!/usr/bin/env python3
"""公式HDRTVDMのTriSegNetと重みをSDR→HDR変換用ONNXに出力する。"""

import argparse
import runpy
from pathlib import Path

import torch

from export_padded_rgb import export_padded_rgb, verify_sha256


WEIGHTS = (
    ("params.pth", "hdrtvdm", "3388f71f90af661017f6df17193f5c353111d8a8dff9e6a7726a3468d364535c"),
    ("params_3DM.pth", "hdrtvdm_3dm", "49690f7bb2b901648fdbdb62ce601cf49a92220fb48a4a2a90efba08db61428d"),
    ("params_DaVinci.pth", "hdrtvdm_davinci", "f7b31e3f63c711a667abe5c7823056210ae1765723efeac4dc52cf3f9ea37f20"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path, help="公式HDRTVDMのルート")
    parser.add_argument("--output", required=True, type=Path, help="モデル出力ディレクトリ")
    args = parser.parse_args()
    method = args.repo_root / "method"
    source = method / "network.py"
    verify_sha256(source, "bd9579523fc89f8c31062b25ea712cce1eb87be7e4ea5ea833ffaa8baf88e124")
    architecture = runpy.run_path(str(source))["TriSegNet"]
    for filename, name, sha256 in WEIGHTS:
        weights = method / filename
        verify_sha256(weights, sha256)
        model = architecture().eval()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        export_padded_rgb(model, model, args.output / f"{name}.onnx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
