# HWEnc-onnx-models

[**日本語版はこちら / Japanese**](README.ja.md)

Build tools for ONNX models used by `--vpp-onnx` and `--vpp-rife-ov` in
QSVEnc / NVEnc / VCEEnc. NVEnc/QSVEncのONNXデインターレーサーは次を使用する:
`--vpp-onnx-deint`、VHSフィールド修復は`--vpp-vhs-restore`を使用する。
内部台帳は`onnx_deint_models.json`を共有する。

汎用`--vpp-onnx`の34ファミリー・263モデル（FP32 251 + INT8 12）、RIFE 10モデル、
DDD（MIT）、vhs-restore PAL/SECAM（GPL-3.0）を一括生成する。
DDD is downloaded from a fixed upstream commit and converted from its pinned
checkpoint with `export_ddd.py`.

## Quick Start

### Linux

```bash
# 1. Set up venv (first time only)
bash setup_env.sh

# 2. Full build (download + convert + INT8 quantization + manifests)
.venv_onnx/bin/python run_all.py --output /path/to/output

# 3. Dry run (print plan without executing)
.venv_onnx/bin/python run_all.py --output /path/to/output --dry-run
```

### Windows

```bat
REM 1. Set up venv (first time only)
setup_env.bat

REM 2. Full build
.venv_onnx\Scripts\python run_all.py --output C:\path\to\output

REM 3. Dry run
.venv_onnx\Scripts\python run_all.py --output C:\path\to\output --dry-run
```

## run_all.py Options

| Option | Description |
|--------|-------------|
| `--output PATH` | Output root directory (required) |
| `--skip-download` | Skip venv setup and downloads |
| `--skip-convert` | Skip FP32 ONNX conversion |
| `--skip-int8` | Skip INT8 quantization |
| `--jobs N` | Parallel conversion workers (default: 1) |
| `--dry-run` | Print plan without executing |

## Output Directory Structure

```
output/
├── _work/              # Intermediate data (can be deleted after build)
│   ├── repos/          #   Cloned source repositories
│   ├── realesrgan/     #   Real-ESRGAN .pth weights
│   └── realcugan_weights/ # Real-CUGAN .pth weights
├── acnet/              # Converted ONNX models (one dir per family)
├── anime3d/
├── anime4k_gan/
├── anime4k_restore/
├── anime4k_upscale/
├── arnet/
├── artcnn/
├── bsrgan/
├── dncnn/
├── dpsr/
├── drunet/
├── edvr/               # QSVEnc/NVEnc --vpp-onnx frames=5
├── edsr/
├── esrgan/
├── fdncnn/
├── ffdnet/
├── fsrcnnx/
├── hdrtvdm/            # SDRからHDRへの等倍変換
├── hdrtvnetpp/
├── ivme/               # 等倍ノイズ除去
├── nnedi3/
├── pulse/              # PULSE Fastの2倍拡大モデル
├── ravu/
├── realcugan/
├── realesrgan/
├── restormer/          # 実写ノイズ除去
├── rife/               # --vpp-rife-ov models; excluded from models.json
├── ddd/                # generated DDD.onnx and LICENSE.txt
├── srmd/
├── waifu2x/
├── websr/
├── models.json              # --vpp-onnx model manifest
├── rife_ov_models.json      # --vpp-rife-ov model manifest
└── onnx_deint_models.json   # インタレ解除・VHS修復共通マニフェスト
```

`onnx_deint_models.json`の`architecture`は`ddd`と`vhs_restore`の内部テンソル契約。
`model=`には登録名を指定する。ONNXの直接パスは受け付けない。
`onnx_models_<version>_deint.zip`にDDDとvhs-restore、各ライセンス、共通マニフェストを収録する。
RIFEモデルと専用マニフェストは`onnx_models_<version>_rife.zip`に収録する。必要なアーカイブを同じディレクトリに展開する。
ST-DeInt download, conversion, and manifest generation are all skipped.

### バックエンド別フィールド処理用マニフェスト

| Backend | Option | Manifest | Registered names |
|---------|--------|----------|------------------|
| NVEnc/QSVEnc | `--vpp-onnx-deint model=<name>` | `onnx_deint_models.json` | `DDD` |
| NVEnc/QSVEnc | `--vpp-vhs-restore model=<name>` | `onnx_deint_models.json` | `vhs_restore_pal`、`vhs_restore_secam` |

## Model Families

| Family | Source Type | FP32 | INT8 | Total |
|--------|-----------|------|------|-------|
| acnet | GLSL | 12 | - | 12 |
| anime3d | GLSL | 2 | - | 2 |
| anime4k_gan | GLSL | 6 | - | 6 |
| anime4k_restore | GLSL | 6 | - | 6 |
| anime4k_upscale | GLSL | 10 | - | 10 |
| arnet | GLSL | 16 | - | 16 |
| artcnn | ONNX (upstream) | 18 | 6 | 24 |
| bsrgan | PyTorch .pth | 3 | - | 3 |
| dncnn | PyTorch .pth | 6 | - | 6 |
| dpsr | PyTorch .pth | 4 | 1 | 5 |
| ddd | PyTorch .pt | 1 | - | 1 |
| drunet | PyTorch .pth | 4 | 1 | 5 |
| edvr | PyTorch .pth | 2 | - | 2 |
| edsr | PyTorch .pth | 3 | - | 3 |
| esrgan | PyTorch .pth | 5 | - | 5 |
| fdncnn | PyTorch .pth | 4 | - | 4 |
| ffdnet | PyTorch .pth | 4 | - | 4 |
| fbcnn | PyTorch .pth | 4 | - | 4 |
| fsrcnnx | C++ header | 4 | - | 4 |
| hdrtvdm | PyTorch .pth | 3 | - | 3 |
| hdrtvnetpp | PyTorch .pth | 2 | - | 2 |
| ivme | Safetensors | 1 | - | 1 |
| pulse | ONNX（作者配布） | 1 | - | 1 |
| liveaction | ONNX（作者配布） | 1 | - | 1 |
| vhs2hd | ONNX（作者配布） | 1 | - | 1 |
| vhs_restore | PyTorch .pth | 2 | - | 2 |
| nnedi3 | Python weights | 10 | - | 10 |
| nafnet | PyTorch .pth | 4 | - | 4 |
| ravu | Python weights | 21 | - | 21 |
| realcugan | PyTorch .pth | 12 | 2 | 14 |
| realesrgan | PyTorch .pth | 8 | 2 | 10 |
| restormer | TorchScript .pt | 1 | - | 1 |
| rife | upstream ONNX archive | 10 | - | 10 |
| srmd | PyTorch .pth | 6 | - | 6 |
| superimage | PyTorch .pth | 24 | - | 24 |
| waifu2x | JSON weights | 34 | - | 34 |
| websr | JSON weights | 9 | - | 9 |
| **--vpp-onnx Total** | | **251** | **12** | **263** |

DDD is a dedicated deinterlacer model and is not included in the generic
`--vpp-onnx` total above. Its dynamic-H/W ONNX contract is
`(1,9,H,W) -> (1,3,H,W)`; it returns the missing field and QSVEnc performs
field weaving after inference.

## Conversion Source Types

### GLSL Shader Parsing
Extracts weights from Anime4K, ACNet, ARNet, and FSRCNNX shaders and builds ONNX graphs.

### Python Weights (RAVU, NNEDI3)
Converts trained weights from bjin/mpv-prescalers via `torch.onnx.export`.

### PyTorch .pth Weights
Converts pretrained models from KAIR, EDSR, Real-ESRGAN, Real-CUGAN, BSRGAN, etc. via `torch.onnx.export`.
HDRTVNet++ SDR-to-HDR models are converted from the official pretrained weights.

DDD is converted from the fixed MIT upstream checkpoint into a dynamic-H/W
`(1,9,H,W) -> (1,3,H,W)` missing-field model. QSVEnc performs field weaving
after inference; the model is distributed in the dedicated DDD archive.

EDVR-M is converted from the MMagic REDS checkpoint to the identical BasicSR
architecture and exported as fixed-resolution, 15-channel models containing five
RGB frames. QSVEnc/NVEnc apply `frames=5` from the registry automatically. The
deformable-convolution decomposition depends on the spatial shape, so the release
contains 128x128 and 160x88 inputs. Additional multiples-of-four can be generated
with `export_edvr.py --size WIDTHxHEIGHT`.

### JSON Weights
Builds ONNX graphs from waifu2x and websr JSON weight files.

### Upstream ONNX
ArtCNN models are pre-built ONNX files published by the author.

### INT8 Quantization
Generates INT8 ONNX from FP32 ONNX using nncf (Neural Network Compression Framework) Post-Training Quantization.

## Requirements

- Python 3.10+
- PyTorch (CPU)
- ONNX
- onnxscript
- NumPy
- SciPy
- nncf
- onnxruntime
- safetensors
- einops
- deform-conv2d-onnx-exporter

`setup_env.sh` (Linux) or `setup_env.bat` (Windows) creates the venv and installs all dependencies.

## File Structure

| File | Description |
|------|-------------|
| `run_all.py` | Integrated runner (download → convert → INT8 → manifests) |
| `setup_env.sh` | Python venv setup (Linux) |
| `setup_env.bat` | Python venv setup (Windows) |
| `quantize_int8.py` | INT8 quantization via nncf |
| `export_*.py` | Per-family FP32 ONNX conversion scripts |
| `export_ddd.py` | Converts the fixed MIT DDD checkpoint to dynamic-H/W `(1,9,H,W) -> (1,3,H,W)` missing-field ONNX |
| `export_edvr.py` | Converts EDVR-M REDS x4 to fixed-resolution, five-frame 15-channel ONNX models |
| `extract_rife.py` | Extracts RIFE ONNX from the official archive and verifies SHA-256 and I/O shapes |
| `convert_edsr.py` | EDSR conversion script |
| `convert_ravu_*.py` | RAVU conversion scripts (4 files, called by export_ravu.py) |
| `extract_anime4k_upscale_gan_glsl.py` | Anime4K GAN GLSL parsing helper |
| `package_archives.py` | main、fbcnn/nafnet、デインターレース、RIFEのアーカイブを作成 |
| `requirements.txt` | Python dependencies |

## License

Each model's license follows its upstream repository.
A `LICENSE.txt` is placed in each `<family>/` directory with full provenance details.

| Family | License | Author / Copyright |
|--------|---------|-------------------|
| ACNet, ARNet | MIT | TianZerL (ACNetGLSL) |
| Anime4K (anime3d, anime4k_gan, anime4k_restore, anime4k_upscale) | MIT | bloc97 |
| ArtCNN | MIT | Joao Chrisostomo |
| BSRGAN | MIT (KAIR) / Apache-2.0 (BSRGAN repo) | Kai Zhang |
| DnCNN, DPSR, DRUNet, ESRGAN, FDnCNN, FFDNet, SRMD | MIT | Kai Zhang (KAIR) |
| EDSR | MIT | Sanghyun Son |
| EDVR | Apache-2.0 | BasicSR Authors / OpenMMLab |
| FSRCNNX | **GPL-3.0** (igv's trained weights) | igv, nessotrin, TianZerL |
| HDRTVDM | MPL-2.0 | Cheng Guoほか |
| Restormer実写ノイズ除去 | コードMIT、重みAFL-3.0 | Syed Waqas Zamirほか |
| HDRTVNet++ | MIT | Hoven Li |
| FBCNN | Apache-2.0 | Jiaxi Jiang, Kai Zhang, Radu Timofte |
| NAFNet | MIT | megvii-model |
| NNEDI3 | **LGPL-3.0** (trained weights) | bjin |
| RAVU | **LGPL-3.0** (trained weights) | bjin |
| Real-CUGAN | MIT | bilibili |
| Real-ESRGAN | BSD-3-Clause | Xintao Wang |
| RIFE v4.x | MIT | Megvii, hzwer |
| İvme-Denoise-v1 | Apache-2.0 | İvmeLabs |
| PULSE Fast | MIT | Philip Hofmann |
| LiveActionV1 SPAN | Apache-2.0（NOTICE同梱） | jcj83429 |
| VHS2HD RealPLKSR | CC-BY-SA-4.0 | starinspace |
| vhs-restore PAL/SECAM | GPL-3.0 | itewreed |
| DDD | MIT | Vincent van de Schaft (fixed upstream commit) |
| super-image (PAN, CARN, A2N, AWSRN, MSRN) | Apache-2.0 | Eugene Siow et al. |
| waifu2x | MIT | nagadomi, nihui (ncnn topology) |
| websr | MIT | sb2702, bloc97 |

**Note on FSRCNNX:** The weights originate from
[igv/FSRCNN-TensorFlow](https://github.com/igv/FSRCNN-TensorFlow) (GPL-3.0),
not from the MIT-licensed Anime4KCPP code that bundles them.
See `licenses/fsrcnnx.txt` for details.

The conversion scripts in this repository are licensed under the MIT License.

## Generated result counts

標準パイプラインは汎用`--vpp-onnx`の263モデル（FP32 251 + INT8 12）、RIFE 10モデル、
DDD、vhs-restore 2モデルと各マニフェストを生成する。ST-DeIntは取得・生成しない。

## 実写・VHS修復モデルの追加

LiveActionV1 SPANとVHS2HD RealPLKSRは作者配布のONNXを改変せずSHA-256検証後に収録する。
汎用`--vpp-onnx`の登録名は`2xliveactionv1_span_490000`、`2xvhs2hd-realplksr`。
各モデルはRGB入力・2倍拡大で、ライセンスはそれぞれApache-2.0（NOTICE同梱）、CC-BY-SA-4.0。

vhs-restore PAL/SECAM（GPL-3.0）は`export_vhs_restore.py`でCompact重みから変換する。
登録名は`vhs_restore_pal`、`vhs_restore_secam`、マニフェストの`architecture`は`vhs_restore`。
汎用`models.json`には登録せず、DDDと同じ`onnx_deint_models.json`に登録する。
`--vpp-vhs-restore`はフィールドを上下配置→等倍修復→元の配置へ復元→デインターレースの順で処理し、
作者の事前ノイズ除去は含まない。`mode=bob`は倍fps、`mode=normal`は元のfps。
ONNXはフィールド修復を担当し、インタレ解除は既存のGPU版Bwdifが行う。

`onnx_models_<version>_deint.zip`にDDD、vhs-restore、各ライセンスと共通マニフェストを収録する。
GPLモデルの元のPTH重みと再現用変換器は`vhs_restore/source/`に同梱する。
旧DDD専用アーカイブを使っている場合も、新しいデインターレース用アーカイブを同じディレクトリに展開する。

## PULSE FastとIvme-Denoise-v1

`_main.zip`の展開先を`--vpp-onnx-model-dir`で指定し、PULSE Fastは
`--vpp-onnx model=2x_pulse_fast`、İvmeは`--vpp-onnx model=ivme_denoise_v1,noise=15`で使用する。
[モデルの入力条件](README.ja.md#pulse-fastとivme-denoise-v1)は日本語版を参照。

## HDRTVDMとRestormer

HDRTVDMは`hdrtvdm`、`hdrtvdm_3dm`、`hdrtvdm_davinci`をBT.709 SDRからBT.2020/PQへの変換に使用する。
Restormerの実写ノイズ除去は`--vpp-onnx model=restormer_real_denoising`で選択する。
[出力メタデータを含むコマンド例とモデルの出典](README.ja.md#hdrtvdmとrestormer)は日本語版を参照。
