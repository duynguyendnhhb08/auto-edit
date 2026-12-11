"""Build a standalone portable Windows AutoEditStudio.exe with bundled FFmpeg + Whisper + Web UI."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "build_assets"
BIN_DIR = ASSETS_DIR / "bin"


def _make_icon(ico_path: Path) -> Path:
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Rounded indigo-cyan badge
    draw.rounded_rectangle([12, 12, 244, 244], radius=52, fill=(79, 70, 229, 255))
    draw.rounded_rectangle([24, 24, 232, 232], radius=44, outline=(6, 182, 212, 255), width=8)
    # Play triangle + "AE" styling
    draw.polygon([(92, 74), (92, 182), (186, 128)], fill=(255, 255, 255, 255))
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    return ico_path


def _stage_ffmpeg() -> tuple[Path, Path]:
    from static_ffmpeg import run as static_ffmpeg_run  # type: ignore

    ff, fp = static_ffmpeg_run.get_or_fetch_platform_executables_else_raise()
    ff_p = Path(ff)
    fp_p = Path(fp)
    if not ff_p.exists() or not fp_p.exists():
        raise RuntimeError("Không tìm thấy static-ffmpeg binaries để đóng gói vào EXE.")
    if ff_p.stat().st_size < 20_000_000 or fp_p.stat().st_size < 20_000_000:
        raise RuntimeError(
            f"FFmpeg binary quá nhỏ (có thể là shim thay vì binary độc lập): "
            f"ffmpeg={ff_p.stat().st_size}, ffprobe={fp_p.stat().st_size}"
        )

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    dst_ff = BIN_DIR / "ffmpeg.exe"
    dst_fp = BIN_DIR / "ffprobe.exe"
    shutil.copy2(ff_p, dst_ff)
    shutil.copy2(fp_p, dst_fp)
    print(f"Staged FFmpeg:  {dst_ff} ({dst_ff.stat().st_size / 1e6:.1f} MB)")
    print(f"Staged FFprobe: {dst_fp} ({dst_fp.stat().st_size / 1e6:.1f} MB)")
    return dst_ff, dst_fp


def main():
    ico_path = _make_icon(ASSETS_DIR / "app.ico")
    dst_ff, dst_fp = _stage_ffmpeg()

    sep = ";" if sys.platform == "win32" else ":"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        "AutoEditStudio",
        "--icon",
        str(ico_path),
        # Bundle frontend Web UI & FFmpeg/FFprobe binaries
        "--add-data",
        f"{ROOT / 'frontend'}{sep}frontend",
        "--add-binary",
        f"{dst_ff}{sep}bin",
        "--add-binary",
        f"{dst_fp}{sep}bin",
        # Collect native libs & assets for Whisper / VAD / ONNX / CTranslate2
        "--collect-data",
        "faster_whisper",
        "--collect-binaries",
        "ctranslate2",
        "--collect-binaries",
        "onnxruntime",
        "--collect-data",
        "onnxruntime",
        "--collect-submodules",
        "uvicorn",
        "--collect-submodules",
        "fastapi",
        "--collect-submodules",
        "starlette",
        "--collect-submodules",
        "pydantic",
        "--collect-submodules",
        "huggingface_hub",
        "--hidden-import",
        "multipart",
        "--hidden-import",
        "python_multipart",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "PIL",
        "--hidden-import",
        "tokenizers",
        # Exclude unused heavy modules to keep EXE slim
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "scipy",
        "--exclude-module",
        "torch",
        str(ROOT / "app.py"),
    ]

    print("Running PyInstaller...")
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)

    exe_path = ROOT / "dist" / "AutoEditStudio.exe"
    if not exe_path.exists():
        raise RuntimeError("Build hoàn tất nhưng không tìm thấy dist/AutoEditStudio.exe")
    print("=" * 64)
    print(f"BUILD THÀNH CÔNG: {exe_path} ({exe_path.stat().st_size / 1e6:.1f} MB)")
    print("=" * 64)


if __name__ == "__main__":
    main()
