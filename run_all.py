#!/usr/bin/env python3
"""One-shot ONNX model builder for QSVEnc/NVEnc --vpp-onnx.

Runs the whole pipeline in one go:

    Phase 1: build the local venv (setup_env.sh / setup_env.bat)
    Phase 2: download repos + pretrained weights
    Phase 3: run every export_*.py to convert weights/GLSL/JSON to ONNX
    Phase 4: scan the output tree and emit models.json

Usage:
    python run_all.py --output /path/to/output_dir
    python run_all.py --output OUT --skip-download
    python run_all.py --output OUT --skip-convert
    python run_all.py --output OUT --dry-run
    python run_all.py --output OUT --jobs 4

Layout produced under --output:
    output/_work/repos/...        cloned source repos (intermediate)
    output/_work/realesrgan/...   Real-ESRGAN .pth weights (intermediate)
    output/_work/realcugan_weights/...  Real-CUGAN .pth weights (intermediate)
    output/<family>/              converted ONNX files
    output/models.json            manifest (key = stem.lower(), path relative)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
if sys.platform == "win32":
    VENV_PYTHON = SCRIPT_DIR / ".venv_onnx" / "Scripts" / "python.exe"
    SETUP_ENV_SCRIPT = SCRIPT_DIR / "setup_env.bat"
else:
    VENV_PYTHON = SCRIPT_DIR / ".venv_onnx" / "bin" / "python"
    SETUP_ENV_SCRIPT = SCRIPT_DIR / "setup_env.sh"

# ---------------------------------------------------------------------------
# Download tables (ported from setup_models.py, extended with the repos the
# new export_*.py scripts need: Anime4K, websr, Real-CUGAN/ailab).
# ---------------------------------------------------------------------------

REPOS = [
    ("ArtCNN", "https://github.com/Artoriuz/ArtCNN/archive/refs/heads/main.zip", "_work/repos/ArtCNN"),
    ("KAIR", "https://github.com/cszn/KAIR/archive/refs/heads/master.zip", "_work/repos/KAIR"),
    ("Real-ESRGAN", "https://github.com/xinntao/Real-ESRGAN/archive/refs/heads/master.zip", "_work/repos/Real-ESRGAN"),
    ("waifu2x", "https://github.com/nagadomi/waifu2x/archive/refs/heads/master.zip", "_work/repos/waifu2x"),
    ("waifu2x-ncnn-vulkan", "https://github.com/nihui/waifu2x-ncnn-vulkan/archive/refs/heads/master.zip", "_work/repos/waifu2x-ncnn-vulkan"),
    ("Anime4KCPP", "https://github.com/TianZerL/Anime4KCPP/archive/refs/heads/master.zip", "_work/repos/Anime4KCPP"),
    ("ACNetGLSL", "https://github.com/TianZerL/ACNetGLSL/archive/refs/heads/master.zip", "_work/repos/ACNetGLSL"),
    ("Anime4K", "https://github.com/bloc97/Anime4K/archive/refs/heads/master.zip", "_work/repos/Anime4K"),
    ("websr", "https://github.com/sb2702/websr/archive/refs/heads/main.zip", "_work/repos/websr"),
    ("Real-CUGAN", "https://github.com/bilibili/ailab/archive/refs/heads/main.zip", "_work/repos/Real-CUGAN"),
    ("FBCNN", "https://github.com/jiaxi-jiang/FBCNN/archive/refs/heads/main.zip", "_work/repos/FBCNN"),
    ("mpv-prescalers", "https://github.com/bjin/mpv-prescalers/archive/refs/heads/source.zip", "_work/repos/mpv-prescalers"),
    ("HDRTVNet-plus", "https://github.com/xiaom233/HDRTVNet-plus/archive/refs/heads/main.zip", "_work/repos/HDRTVNet-plus"),
    ("HDRTVDM", "https://codeload.github.com/AndreGuo/HDRTVDM/zip/886e1023cfc621e6ad0ebfe7442fca593f94bf5f", "_work/repos/HDRTVDM"),
    # DDD は upstream の固定コミットから取得し、export_ddd.py で再現可能に変換する。
    ("DDD", "https://github.com/vincentvdschaft/Disney-Deep-Deinterlacing/archive/ea3442a2a403b91f950a6f4688e872ed0fe60460.zip", "_work/repos/DDD"),
    ("BasicSR", "https://github.com/XPixelGroup/BasicSR/archive/refs/tags/v1.4.2.zip", "_work/repos/BasicSR"),
]

# 作者の固定コミットまたは配布アセットを取得し、変換段階でSHA-256を検証する。
RESTORATION_ONNX = [
    ("https://raw.githubusercontent.com/jcj83429/upscaling/5d8cdd2e17750b64be39ccab3a8763d91128fe15/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.onnx", "_work/restoration/2xLiveActionV1_SPAN_490000.onnx"),
    ("https://github.com/starinspace/StarinspaceUpscale/releases/download/Models/2xVHS2HD-RealPLKSR.onnx", "_work/restoration/2xVHS2HD-RealPLKSR.onnx"),
]
PULSE_ONNX = (
    "https://huggingface.co/Phips/PULSE/resolve/88198f08a21166c9b934cdca4760eaf1a250cb9d/onnx/2x_pulse_fast.onnx",
    "_work/pulse/2x_pulse_fast.onnx",
)
IVME_FILES = [
    (f"https://huggingface.co/IvmeLabs/Ivme-Denoise-v1/resolve/a24c28a30e65cee740c65f86166326bf724838cc/{name}",
     f"_work/ivme/{name}")
    for name in ("model.safetensors", "modeling_ivmetron.py")
]
RESTORMER_FILES = [
    ("https://raw.githubusercontent.com/swz30/Restormer/68dc6ac472db26f16361150cb7a96a1bc87da93f/basicsr/models/archs/restormer_arch.py",
     "_work/restormer/restormer_arch.py"),
    ("https://huggingface.co/spaces/swzamir/Restormer/resolve/e84ed63364332633d10d3aacd7d228ef756ba936/real_denoising.pt",
     "_work/restormer/real_denoising.pt"),
]
VHS_RESTORE_WEIGHTS = [
    (f"https://raw.githubusercontent.com/itewreed/vhs-decode-tools/a8ed1a7fc0070d671b3ff2204e655a8c36c8e3fd/1x_vhs-restore_{system}_compact_80k.pth", f"_work/vhs_restore/1x_vhs-restore_{system}_compact_80k.pth")
    for system in ("pal", "secam")
]

REALCUGAN_WEIGHTS_URL = "https://github.com/bilibili/ailab/releases/download/Real-CUGAN/updated_weights.zip"
ANIME4K_RELEASE_URL = "https://github.com/bloc97/Anime4K/releases/download/v4.0.1/Anime4K_v4.0.zip"
RIFE_MODELS_URL = "https://github.com/AmusementClub/vs-mlrt/releases/download/model-20220923/rife_v8.7z"

# R4F32 ONNX models were removed from ArtCNN main after commit e13ac6c7 (2026-05-12).
ARTCNN_EXTRA_ONNX = [
    ("https://github.com/Artoriuz/ArtCNN/raw/e13ac6c7/ONNX/Experiments/ArtCNN_R4F32.onnx", "artcnn/ArtCNN_R4F32.onnx"),
    ("https://github.com/Artoriuz/ArtCNN/raw/e13ac6c7/ONNX/Experiments/ArtCNN_R4F32_DN.onnx", "artcnn/ArtCNN_R4F32_DN.onnx"),
]

REALESRGAN_RELEASES = [
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", "_work/realesrgan/realesr-animevideov3.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", "_work/realesrgan/realesr-general-x4v3.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth", "_work/realesrgan/realesr-general-wdn-x4v3.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", "_work/realesrgan/RealESRGAN_x4plus.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", "_work/realesrgan/RealESRGAN_x4plus_anime_6B.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth", "_work/realesrgan/RealESRGAN_x2plus.pth"),
    ("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth", "_work/realesrgan/RealESRNet_x4plus.pth"),
]

FBCNN_RELEASES = [
    ("https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth", "_work/fbcnn/fbcnn_color.pth"),
    ("https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_gray.pth", "_work/fbcnn/fbcnn_gray.pth"),
]

NAFNET_RELEASES = [
    (f"https://huggingface.co/nyanko7/nafnet-models/resolve/main/{filename}", f"_work/nafnet/{filename}")
    for filename in ("NAFNet-GoPro-width32.pth", "NAFNet-REDS-width64.pth", "NAFNet-SIDD-width32.pth", "NAFNet-SIDD-width64.pth")
]

EDVR_RELEASES = [
    (
        "https://download.openmmlab.com/mmediting/restorers/edvr/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth",
        "_work/edvr/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth",
    ),
]

SUPERIMAGE_MODELS = [
    ("pan", "pan"), ("pan-bam", "pan_bam"), ("carn", "carn"), ("carn-bam", "carn_bam"),
    ("a2n", "a2n"), ("awsrn-bam", "awsrn_bam"), ("msrn", "msrn"), ("msrn-bam", "msrn_bam"),
]
SUPERIMAGE_RELEASES = [
    (f"https://huggingface.co/eugenesiow/{repo}/resolve/main/pytorch_model_{scale}x.pt", f"_work/superimage/{key}_{scale}x.pt")
    for repo, key in SUPERIMAGE_MODELS for scale in (2, 3, 4)
]

EDSR_WEIGHTS = [
    ("https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x2-1bc95232.pt", "_work/edsr/edsr_baseline_x2-1bc95232.pt"),
    ("https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x3-abf2a44e.pt", "_work/edsr/edsr_baseline_x3-abf2a44e.pt"),
    ("https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt", "_work/edsr/edsr_baseline_x4-6b446fab.pt"),
]

KAIR_MODELS = [
    # export_kair_rrdb.py
    "ESRGAN.pth", "RealSR_DPED.pth", "RealSR_JPEG.pth", "FSSR_DPED.pth", "FSSR_JPEG.pth",
    # export_bsrgan.py
    "BSRGAN.pth", "BSRGANx2.pth", "BSRNet.pth",
    # export_dpsr.py
    "dpsr_x2.pth", "dpsr_x3.pth", "dpsr_x4.pth", "dpsr_x4_gan.pth",
    # export_drunet.py
    "drunet_color.pth", "drunet_deblocking_color.pth", "drunet_gray.pth", "drunet_deblocking_grayscale.pth",
    # export_kair_denoise.py (DnCNN)
    "dncnn_gray_blind.pth", "dncnn_color_blind.pth", "dncnn3.pth", "dncnn_15.pth", "dncnn_25.pth", "dncnn_50.pth",
    # export_kair_denoise.py (FDnCNN)
    "fdncnn_gray.pth", "fdncnn_gray_clip.pth", "fdncnn_color.pth", "fdncnn_color_clip.pth",
    # export_kair_denoise.py (FFDNet)
    "ffdnet_gray.pth", "ffdnet_gray_clip.pth", "ffdnet_color.pth", "ffdnet_color_clip.pth",
    # export_srmd.py
    "srmd_x2.pth", "srmd_x3.pth", "srmd_x4.pth", "srmdnf_x2.pth", "srmdnf_x3.pth", "srmdnf_x4.pth",
]


# ---------------------------------------------------------------------------
# Conversion table. Placeholders are filled per-run:
#   {repos}  = output/_work/repos
#   {work}   = output/_work
#   {out}    = output          (model output root)
# Each export_*.py takes its inputs and an --output directory; failures are
# logged and skipped so one broken family does not abort the whole run.
# ---------------------------------------------------------------------------

CONVERT_COMMANDS = [
    ("import_restoration_models.py", ["--models-dir", "{work}/restoration", "--output", "{out}"]),
    ("import_restoration_models.py", ["--models-dir", "{work}/pulse", "--output", "{out}", "--family", "pulse"]),
    ("export_ivme.py", ["--models-dir", "{work}/ivme", "--output", "{out}/ivme"]),
    ("export_restormer.py", ["--models-dir", "{work}/restormer", "--output", "{out}/restormer"]),
    ("export_vhs_restore.py", ["--models-dir", "{work}/vhs_restore", "--output", "{out}/vhs_restore"]),
    # --- GLSL based (self-contained, read shaders straight from the repos) ---
    ("export_acnet.py", ["--glsl-dir", "{repos}/ACNetGLSL/glsl/acnet", "--output", "{out}/acnet"]),
    ("export_arnet.py", ["--glsl-dir", "{repos}/ACNetGLSL/glsl/arnet", "--output", "{out}/arnet"]),
    ("export_fsrcnnx.py", ["--param-header", "{repos}/Anime4KCPP/core/internal/AC/Core/Internal/Model/Param/FSRCNNX.p", "--output", "{out}/fsrcnnx"]),
    ("export_anime4k_upscale_cnn.py", ["--glsl-dir", "{repos}/Anime4K/glsl/Upscale", "--output", "{out}/anime4k_upscale"]),
    ("export_anime4k_restore.py", ["--glsl-dir", "{repos}/Anime4K/glsl/Restore", "--output", "{out}/anime4k_restore"]),
    ("export_anime3d.py", ["--glsl-dir", "{repos}/Anime4K/glsl/Upscale", "--output", "{out}/anime3d"]),
    ("export_anime4k_gan.py", ["--glsl-dir", "{repos}/Anime4K/glsl/Upscale", "--output", "{out}/anime4k_gan"]),

    # --- .pth based (network definitions imported from the external repos) ---
    ("export_realesrgan.py", ["--models-dir", "{work}/realesrgan", "--output", "{out}/realesrgan"]),
    ("export_fbcnn.py", ["--repo-root", "{repos}/FBCNN", "--weights-dir", "{work}/fbcnn", "--output", "{out}/fbcnn"]),
    ("export_nafnet.py", ["--weights-dir", "{work}/nafnet", "--output", "{out}/nafnet"]),
    ("export_edvr.py", ["--repo-root", "{repos}/BasicSR", "--weights", "{work}/edvr/edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth", "--output", "{out}/edvr"]),
    ("export_superimage.py", ["--repo-root", str(SCRIPT_DIR), "--weights-dir", "{work}/superimage", "--output", "{out}/superimage"]),
    ("export_bsrgan.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}/bsrgan"]),
    ("export_dpsr.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}/dpsr"]),
    ("export_drunet.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}/drunet"]),
    # kair_denoise creates dncnn/fdncnn/ffdnet subdirs under --output itself.
    ("export_kair_denoise.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}"]),
    ("export_kair_rrdb.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}/esrgan"]),
    ("export_srmd.py", ["--repo-root", "{repos}/KAIR", "--weights-dir", "{repos}/KAIR/model_zoo", "--output", "{out}/srmd"]),
    ("export_realcugan.py", ["--repo-root", "{repos}/Real-CUGAN/Real-CUGAN", "--weights-dir", "{work}/realcugan_weights", "--output", "{out}/realcugan"]),
    ("convert_edsr.py", ["--scale", "2", "--weights", "{work}/edsr/edsr_baseline_x2-1bc95232.pt", "--output", "{out}/edsr/edsr_baseline_x2.onnx"]),
    ("convert_edsr.py", ["--scale", "3", "--weights", "{work}/edsr/edsr_baseline_x3-abf2a44e.pt", "--output", "{out}/edsr/edsr_baseline_x3.onnx"]),
    ("convert_edsr.py", ["--scale", "4", "--weights", "{work}/edsr/edsr_baseline_x4-6b446fab.pt", "--output", "{out}/edsr/edsr_baseline_x4.onnx"]),

    # --- JSON based ---
    ("export_waifu2x.py", ["--models-dir", "{repos}/waifu2x/models", "--output", "{out}/waifu2x"]),
    ("export_waifu2x_cunet.py", ["--param-dir", "{repos}/waifu2x-ncnn-vulkan/models/models-cunet", "--json-dir", "{repos}/waifu2x/models/cunet/art", "--output", "{out}/waifu2x"]),
    ("export_websr.py", ["--json-dir", "{repos}/websr/weights/anime4k", "--output", "{out}/websr"]),

    # --- RAVU (trained weights from mpv-prescalers, LGPL-3.0) ---
    ("export_ravu.py", ["--repo-root", "{repos}/mpv-prescalers", "--output", "{out}/ravu"]),
    ("export_nnedi3.py", ["--repo-root", "{repos}/mpv-prescalers", "--output", "{out}/nnedi3"]),

    # --- SDR-to-HDR (HDRTVNet++ の学習済み重み, MIT) ---
    ("export_hdrtvnetpp.py", ["--repo-root", "{repos}/HDRTVNet-plus", "--weights-dir", "{repos}/HDRTVNet-plus/pretrained_models", "--output", "{out}/hdrtvnetpp"]),
    ("export_hdrtvdm.py", ["--repo-root", "{repos}/HDRTVDM", "--output", "{out}/hdrtvdm"]),
    # Disney Deep Deinterlacing (MIT、固定コミットの checkpoint SHA-256 を検証)
    ("export_ddd.py", ["--checkpoint", "{repos}/DDD/pretrained_checkpoint/model_state_dict.pt", "--output", "{out}/ddd"]),
    # RIFE is distributed as verified prebuilt ONNX files in the upstream archive.
    ("extract_rife.py", ["--archive", "{work}/rife_v8.7z", "--output", "{out}/rife"]),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--output", required=True, type=Path, help="Output root directory")
    parser.add_argument("--skip-download", action="store_true", help="Skip venv setup + downloads")
    parser.add_argument("--skip-convert", action="store_true", help="Skip the export/convert phase")
    parser.add_argument("--skip-int8", action="store_true", help="Skip INT8 quantization phase")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without doing anything")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel conversion workers")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Download helpers (ported verbatim from setup_models.py)
# ---------------------------------------------------------------------------

def download_file(url: str, dest: Path, dry_run: bool) -> bool:
    if dest.exists():
        print(f"    [SKIP] {dest.name}")
        return True
    print(f"    [DL] {dest.name}")
    print(f"      {url}")
    if dry_run:
        return True
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        tmp_dest = dest.with_name(dest.name + ".tmp")
        tmp_dest.unlink(missing_ok=True)
        for _ in range(3):
            try:
                with urllib.request.urlopen(url) as response, tmp_dest.open("wb") as out_file:
                    shutil.copyfileobj(response, out_file)
                tmp_dest.replace(dest)
                return True
            except (OSError, urllib.error.URLError) as err:
                last_error = err
                tmp_dest.unlink(missing_ok=True)
        print(f"    [FAIL] {url}: {last_error}")
    except Exception as err:
        print(f"    [FAIL] {url}: {err}")
    return False


def move_inner_contents_up(dest: Path) -> None:
    inner_dirs = [item for item in dest.iterdir() if item.is_dir()]
    if not inner_dirs:
        return
    inner = inner_dirs[0]
    if inner.name == dest.name:
        return
    for item in inner.iterdir():
        shutil.move(str(item), str(dest / item.name))
    try:
        inner.rmdir()
    except OSError:
        pass


def download_repo(name: str, url: str, dest: Path, work_dir: Path, dry_run: bool) -> None:
    if dest.is_dir():
        print(f"  [SKIP] {name} (already exists: {dest})")
        return
    zip_path = work_dir / f"{name}.zip"
    print(f"  [DL] {name}")
    print(f"    {url}")
    if dry_run:
        print(f"  [UNZIP] -> {dest}")
        return
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        if not download_file(url, zip_path, False):
            return
        size = zip_path.stat().st_size / 1048576
        print(f"    {size:.1f} MB")
        print(f"  [UNZIP] -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dest)
        zip_path.unlink(missing_ok=True)
        move_inner_contents_up(dest)
        print("    OK")
    except Exception as err:
        print(f"    [FAIL] {name}: {err}")


# ---------------------------------------------------------------------------
# Phase 1: venv
# ---------------------------------------------------------------------------

def setup_venv(dry_run: bool) -> None:
    print("[PHASE 1] venv setup")
    print(f"  {SETUP_ENV_SCRIPT}")
    if dry_run:
        return
    try:
        if sys.platform == "win32":
            subprocess.run([str(SETUP_ENV_SCRIPT)], check=True, shell=True)
        else:
            subprocess.run(["bash", str(SETUP_ENV_SCRIPT)], check=True)
    except subprocess.CalledProcessError as err:
        print(f"  [FAIL] {SETUP_ENV_SCRIPT.name}: return code {err.returncode}")
    except Exception as err:
        print(f"  [FAIL] {SETUP_ENV_SCRIPT.name}: {err}")


# ---------------------------------------------------------------------------
# Phase 2: download
# ---------------------------------------------------------------------------

def download_phase(output: Path, dry_run: bool) -> None:
    print("[PHASE 2] download repos + weights")
    work_dir = output / "_work"

    for name, url, rel_dest in REPOS:
        download_repo(name, url, output / rel_dest, work_dir, dry_run)

    print("  Downloading pretrained weights from GitHub Releases...")
    for url, rel_dest in REALESRGAN_RELEASES:
        download_file(url, output / rel_dest, dry_run)

    print("  Downloading FBCNN, NAFNet, and super-image weights...")
    for url, rel_dest in FBCNN_RELEASES + NAFNET_RELEASES + SUPERIMAGE_RELEASES:
        download_file(url, output / rel_dest, dry_run)

    print("  Downloading EDVR-M weights...")
    for url, rel_dest in EDVR_RELEASES:
        download_file(url, output / rel_dest, dry_run)

    print("  実写・VHS修復モデルをダウンロード...")
    for url, rel_dest in RESTORATION_ONNX + VHS_RESTORE_WEIGHTS:
        download_file(url, output / rel_dest, dry_run)

    print("  PULSE、İvme、Restormerのモデルをダウンロード...")
    for url, rel_dest in [PULSE_ONNX, *IVME_FILES, *RESTORMER_FILES]:
        download_file(url, output / rel_dest, dry_run)

    print("  Downloading EDSR baseline weights...")
    for url, rel_dest in EDSR_WEIGHTS:
        download_file(url, output / rel_dest, dry_run)

    for name in KAIR_MODELS:
        url = f"https://github.com/cszn/KAIR/releases/download/v1.0/{name}"
        download_file(url, output / "_work/repos/KAIR/model_zoo" / name, dry_run)

    # Anime4K Denoise GLSL are only in the v4.0.1 release zip, not the git repo
    supplement_anime4k_glsl(output, dry_run)

    # SRMD needs .mat files from kernels/ in the same dir as the .pth weights
    copy_kair_mat_files(output, dry_run)

    print("  Downloading Real-CUGAN weights...")
    download_realcugan_weights(output, dry_run)

    print("  Downloading RIFE ONNX archive...")
    download_file(RIFE_MODELS_URL, output / "_work/rife_v8.7z", dry_run)

    # ArtCNN ships pre-built ONNX (incl. int8); just copy them in, no export.
    copy_artcnn(output, dry_run)

    # R4F32 models removed from ArtCNN main; fetch from pinned commit.
    for url, rel_dest in ARTCNN_EXTRA_ONNX:
        download_file(url, output / rel_dest, dry_run)

    if not dry_run:
        try:
            work_dir.rmdir()
        except OSError:
            pass


def supplement_anime4k_glsl(output: Path, dry_run: bool) -> None:
    """Download Anime4K v4.0.1 release zip and extract Denoise GLSL shaders
    that are not in the git repo but are needed by export_anime4k_upscale_cnn.py."""
    upscale_dir = output / "_work/repos/Anime4K/glsl/Upscale"
    needed = [f"Anime4K_Upscale_Denoise_CNN_x2_{s}.glsl" for s in ("S", "M", "L", "VL", "UL")]
    if all((upscale_dir / n).exists() for n in needed):
        print(f"  [SKIP] Anime4K Denoise GLSL (already present)")
        return
    zip_path = output / "_work" / "Anime4K_v4.0.zip"
    print(f"  [DL] Anime4K v4.0.1 release (for Denoise GLSL)")
    if dry_run:
        return
    try:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if not download_file(ANIME4K_RELEASE_URL, zip_path, False):
            return
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                fname = Path(member).name
                if fname in needed:
                    with archive.open(member) as src, (upscale_dir / fname).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        copied = sum(1 for n in needed if (upscale_dir / n).exists())
        print(f"    OK ({copied}/{len(needed)} Denoise GLSL extracted)")
    except Exception as err:
        print(f"    [FAIL] Anime4K Denoise GLSL: {err}")


def copy_kair_mat_files(output: Path, dry_run: bool) -> None:
    """Copy .mat files from KAIR/kernels/ to KAIR/model_zoo/ for SRMD export."""
    kernels_dir = output / "_work/repos/KAIR/kernels"
    model_zoo = output / "_work/repos/KAIR/model_zoo"
    mat_files = ["srmd_pca_matlab.mat", "kernels_bicubicx234.mat"]
    for name in mat_files:
        src = kernels_dir / name
        dst = model_zoo / name
        if dst.exists():
            continue
        if dry_run:
            print(f"    [COPY] {src} -> {dst}")
            continue
        if src.is_file():
            shutil.copy2(src, dst)
            print(f"    [COPY] {name} -> model_zoo/")
        else:
            print(f"    [WARN] {src} not found")


def download_realcugan_weights(output: Path, dry_run: bool) -> None:
    dest_dir = output / "_work/realcugan_weights"
    zip_path = output / "_work" / "realcugan_weights.zip"
    if dest_dir.is_dir() and any(dest_dir.glob("*.pth")):
        print(f"  [SKIP] Real-CUGAN weights (already exists: {dest_dir})")
        return
    print(f"  [DL] Real-CUGAN weights")
    print(f"    {REALCUGAN_WEIGHTS_URL}")
    if dry_run:
        return
    try:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if not download_file(REALCUGAN_WEIGHTS_URL, zip_path, False):
            return
        dest_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                if member.endswith(".pth"):
                    fname = Path(member).name
                    with archive.open(member) as src, (dest_dir / fname).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        count = len(list(dest_dir.glob("*.pth")))
        print(f"    OK ({count} .pth files)")
    except Exception as err:
        print(f"    [FAIL] Real-CUGAN weights: {err}")


def copy_artcnn(output: Path, dry_run: bool) -> None:
    src = output / "_work/repos/ArtCNN/ONNX"
    dst = output / "artcnn"
    print(f"  [ARTCNN] copy {src} -> {dst}")
    if dry_run:
        return
    if not src.is_dir():
        print(f"    [SKIP] ArtCNN ONNX dir not found: {src}")
        return
    try:
        copied = 0
        for onnx_file in src.rglob("*.onnx"):
            target = dst / onnx_file.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(onnx_file, target)
                copied += 1
        print(f"    OK ({copied} files)")
    except Exception as err:
        print(f"    [FAIL] ArtCNN copy: {err}")


POSTCONVERT_ALIASES = [
    ("realesrgan", "RealESRGAN_x4plus_anime_6B.onnx", "realesrgan_anime_6b.onnx"),
    ("realcugan", "up2x_latest_no_denoise.onnx", "upcunet2x_no_denoise.onnx"),
]


def create_postconvert_aliases(output: Path, dry_run: bool) -> None:
    for subdir, src_name, dst_name in POSTCONVERT_ALIASES:
        parent = output / subdir
        src = parent / src_name
        dst = parent / dst_name
        if dst.exists():
            print(f"  [SKIP] {dst_name} (already exists)")
            continue
        if dry_run:
            print(f"  [ALIAS] {subdir}/{src_name} -> {dst_name}")
            continue
        if not src.exists():
            print(f"  [WARN] {subdir}/{src_name} not found, cannot create {dst_name}")
            continue
        shutil.copy2(src, dst)
        print(f"  [ALIAS] {subdir}/{src_name} -> {dst_name}")


# ---------------------------------------------------------------------------
# Phase 3: convert
# ---------------------------------------------------------------------------

def build_commands(output: Path) -> list[list[str]]:
    fields = {
        "repos": str(output / "_work/repos"),
        "work": str(output / "_work"),
        "out": str(output),
    }
    commands: list[list[str]] = []
    for script, args in CONVERT_COMMANDS:
        cmd = [str(VENV_PYTHON), str(SCRIPT_DIR / script)]
        cmd += [a.format(**fields) for a in args]
        commands.append(cmd)
    return commands


def run_command(command: list[str], dry_run: bool) -> int:
    print("[CONVERT] " + " ".join(command))
    if dry_run:
        return 0
    try:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0:
            print(f"[FAIL] return code {completed.returncode}: {' '.join(command)}")
        return completed.returncode
    except Exception as err:
        print(f"[FAIL] {' '.join(command)}: {err}")
        return 1


def convert_phase(output: Path, jobs: int, dry_run: bool) -> None:
    print("[PHASE 3] convert weights/GLSL/JSON -> ONNX")
    if not dry_run and not VENV_PYTHON.exists():
        print(f"  [WARN] venv python not found: {VENV_PYTHON}")
        print("  [WARN] run without --skip-download first, or run setup_env.sh")
    commands = build_commands(output)
    worker_count = max(1, jobs)
    if worker_count == 1 or dry_run:
        for command in commands:
            run_command(command, dry_run)
        return
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(run_command, command, False) for command in commands]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as err:
                print(f"[FAIL] conversion worker: {err}")


# ---------------------------------------------------------------------------
# Phase 3.5: INT8 quantization
# ---------------------------------------------------------------------------

def quantize_phase(output: Path, dry_run: bool) -> None:
    print("[PHASE 3.5] INT8 quantization (nncf)")
    cmd = [str(VENV_PYTHON), str(SCRIPT_DIR / "quantize_int8.py"),
           "--onnx-dir", str(output), "--output", str(output)]
    if dry_run:
        cmd.append("--dry-run")
    run_command(cmd, False)


# ---------------------------------------------------------------------------
# License files
# ---------------------------------------------------------------------------

LICENSES_DIR = SCRIPT_DIR / "licenses"

LICENSE_MAP = {
    "acnet": "acnet.txt",
    "anime3d": "anime3d.txt",
    "anime4k_gan": "anime4k_gan.txt",
    "anime4k_restore": "anime4k_restore.txt",
    "anime4k_upscale": "anime4k_upscale.txt",
    "arnet": "arnet.txt",
    "artcnn": "artcnn.txt",
    "bsrgan": "bsrgan.txt",
    "dncnn": "dncnn.txt",
    "dpsr": "dpsr.txt",
    "ddd": "ddd.txt",
    "drunet": "drunet.txt",
    "edvr": "edvr.txt",
    "esrgan": "esrgan.txt",
    "edsr": "edsr.txt",
    "fdncnn": "fdncnn.txt",
    "ffdnet": "ffdnet.txt",
    "fbcnn": "fbcnn.txt",
    "fsrcnnx": "fsrcnnx.txt",
    "hdrtvnetpp": "hdrtvnetpp.txt",
    "hdrtvdm": "hdrtvdm.txt",
    "ivme": "ivme.txt",
    "liveaction": "liveaction.txt",
    "pulse": "pulse.txt",
    "restormer": "restormer.txt",
    "vhs2hd": "vhs2hd.txt",
    "vhs_restore": "vhs_restore.txt",
    "nnedi3": "nnedi3.txt",
    "nafnet": "nafnet.txt",
    "ravu": "ravu.txt",
    "realcugan": "realcugan.txt",
    "realesrgan": "realesrgan.txt",
    "rife": "rife.txt",
    "srmd": "srmd.txt",
    "superimage": "superimage.txt",
    "waifu2x": "waifu2x.txt",
    "websr": "websr.txt",
}


def install_licenses(output: Path, dry_run: bool) -> None:
    print("[LICENSE] install license files")
    copied = 0
    for family, filename in LICENSE_MAP.items():
        src = LICENSES_DIR / filename
        dst = output / family / "LICENSE.txt"
        if not src.exists():
            print(f"  [WARN] {src} not found")
            continue
        if not (output / family).is_dir():
            if not dry_run:
                continue
        if dry_run:
            print(f"  [LICENSE] {family}/LICENSE.txt")
            copied += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    print(f"  {copied} license files installed")


# ---------------------------------------------------------------------------
# Phase 4: models.json
# ---------------------------------------------------------------------------

# RIFE、DDD、vhs-restoreは専用フィルター用なので、汎用models.jsonには登録しない。
# stdeintは現在生成しないが、再利用した出力に残る旧生成物の混入も防止する。
SCAN_EXCLUDE = {"_work", "rife", "stdeint", "ddd", "vhs_restore"}


def generate_models_json(output: Path, dry_run: bool) -> None:
    print("[PHASE 4] generate models.json")
    output_path = output / "models.json"
    if dry_run:
        print(f"  [SCAN] {output}/**/*.onnx -> {output_path}")
        return

    models: dict[str, dict] = {}
    duplicates = 0
    for onnx_file in sorted(output.rglob("*.onnx")):
        rel = onnx_file.relative_to(output)
        if rel.parts[0] in SCAN_EXCLUDE:
            continue
        key = onnx_file.stem.lower()
        if key in models:
            duplicates += 1
            print(f"  [DUP] key '{key}' already registered, skipping {rel}")
            continue
        entry = {"path": str(rel.as_posix())}
        if rel.parts[0] in {"nnedi3", "hdrtvdm", "restormer"}:
            entry["fp32"] = True
        if rel.parts[0] == "edvr":
            entry["frames"] = 5
        if key.endswith("_ycbcr"):
            entry["colorspace"] = "ycbcr"
        if rel.parts[0] in {"ivme", "pulse", "restormer"}:
            entry["colorspace"] = "rgb"
        if rel.parts[0] in {"hdrtvnetpp", "hdrtvdm"}:
            entry["colorspace"] = "rgb"
            entry["colormatrix_out"] = "bt2020nc"
        models[key] = entry

    manifest = {"version": 1, "models": models}
    try:
        output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  [OK] {output_path}")
        print(f"  models: {len(models)} (duplicates skipped: {duplicates})")
    except Exception as err:
        print(f"  [FAIL] models.json: {err}")


def generate_rife_ov_models_json(output: Path, dry_run: bool) -> None:
    print("[PHASE 4] generate rife_ov_models.json")
    output_path = output / "rife_ov_models.json"
    if dry_run:
        print(f"  [SCAN] {output}/rife/*.onnx -> {output_path}")
        return

    models: dict[str, dict] = {}
    for onnx_file in sorted((output / "rife").glob("*.onnx")):
        # エンコーダCLIではモデル名内のドットを直接パスと判定するため、
        # レジストリのキーではアンダースコアへ置換する。
        key = onnx_file.stem.lower().replace(".", "_")
        models[key] = {"path": str(onnx_file.relative_to(output).as_posix())}

    manifest = {"version": 1, "models": models}
    try:
        output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  [OK] {output_path}")
        print(f"  models: {len(models)}")
    except Exception as err:
        print(f"  [FAIL] rife_ov_models.json: {err}")


def generate_onnx_deint_models_json(output: Path, dry_run: bool) -> None:
    """生成したデインターレース用ONNXモデルのマニフェストを出力する。"""
    print("[PHASE 4] generate onnx_deint_models.json")
    output_path = output / "onnx_deint_models.json"
    if dry_run:
        print(f"  [SCAN] {output}/ddd/DDD.onnx, {output}/vhs_restore/*.onnx -> {output_path}")
        return

    models: dict[str, dict[str, str]] = {}
    ddd_model_path = output / "ddd" / "DDD.onnx"
    if ddd_model_path.is_file():
        models["DDD"] = {
            "path": str(ddd_model_path.relative_to(output).as_posix()),
            "architecture": "ddd",
        }

    for system in ("pal", "secam"):
        model_path = output / "vhs_restore" / f"vhs_restore_{system}.onnx"
        if model_path.is_file():
            models[model_path.stem] = {
                "path": model_path.relative_to(output).as_posix(),
                "architecture": "vhs_restore",
            }

    manifest = {"version": 1, "models": models}
    try:
        output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  [OK] {output_path}")
        print(f"  models: {len(models)}")
    except Exception as err:
        print(f"  [FAIL] onnx_deint_models.json: {err}")


# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    output = args.output

    print(f"[RUN_ALL] output: {output}")
    print(f"[RUN_ALL] jobs:   {max(1, args.jobs)}")
    print(f"[RUN_ALL] dry-run: {args.dry_run}")

    if not args.skip_download:
        setup_venv(args.dry_run)
        download_phase(output, args.dry_run)
    else:
        print("[SKIP] download phase (--skip-download)")

    if not args.skip_convert:
        convert_phase(output, args.jobs, args.dry_run)
    else:
        print("[SKIP] convert phase (--skip-convert)")

    # Post-convert aliases (source ONNX must exist by now)
    create_postconvert_aliases(output, args.dry_run)

    if not args.skip_int8:
        quantize_phase(output, args.dry_run)
    else:
        print("[SKIP] INT8 quantization (--skip-int8)")

    install_licenses(output, args.dry_run)
    generate_models_json(output, args.dry_run)
    generate_rife_ov_models_json(output, args.dry_run)
    generate_onnx_deint_models_json(output, args.dry_run)
    print("[RUN_ALL] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
