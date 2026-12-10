"""Application configuration and environment auto-detection (portable EXE + dev compatible)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Optional


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller-packaged executable."""
    return bool(getattr(sys, "frozen", False))


def _resolve_resource_dir() -> Path:
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def _resolve_app_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resolve_writable_data_dir(app_dir: Path) -> Path:
    preferred = app_dir / "data"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except Exception:
        local_appdata = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        fallback = local_appdata / "AutoEditStudio" / "data"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


RESOURCE_DIR = _resolve_resource_dir()
APP_DIR = _resolve_app_dir()
BASE_DIR = APP_DIR
DATA_DIR = _resolve_writable_data_dir(APP_DIR)
TEMPLATES_DIR = DATA_DIR / "templates"
UPLOADS_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
OUTPUTS_DIR = DATA_DIR / "outputs"
FRONTEND_DIR = RESOURCE_DIR / "frontend"

for _d in (DATA_DIR, TEMPLATES_DIR, UPLOADS_DIR, JOBS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Hard invariant requested by user: every source cut MUST be strictly under 8.0 seconds.
HARD_MAX_CLIP_SECONDS = 7.95
DEFAULT_MAX_CLIP_SECONDS = 7.5
DEFAULT_MIN_CLIP_SECONDS = 1.5


def detect_capcut_drafts_dir() -> Optional[Path]:
    """Locate CapCut Desktop's com.lveditor.draft folder on Windows."""
    env_override = os.environ.get("CAPCUT_DRAFTS_DIR")
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates = [
            Path(local_appdata) / "CapCut" / "User Data" / "Projects" / "com.lveditor.draft",
            Path(local_appdata) / "JianyingPro" / "User Data" / "Projects" / "com.lveditor.draft",
        ]
        for c in candidates:
            if c.exists():
                return c
    return None


def detect_capcut_exe() -> Optional[Path]:
    """Locate CapCut.exe on Windows."""
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        exe = Path(local_appdata) / "CapCut" / "Apps" / "CapCut.exe"
        if exe.exists():
            return exe
    return None


def detect_capcut_jp_font() -> str:
    """Find CapCut's built-in Japanese font (ja.ttf), falling back to Windows Yu Gothic."""
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        apps_dir = Path(local_appdata) / "CapCut" / "Apps"
        if apps_dir.exists():
            version_dirs = sorted(
                [p for p in apps_dir.iterdir() if p.is_dir() and p.name[0].isdigit()],
                key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split(".")],
                reverse=True,
            )
            for vdir in version_dirs:
                ja_font = vdir / "Resources" / "Font" / "SystemFont" / "ja.ttf"
                if ja_font.exists():
                    return ja_font.as_posix()

    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for fname in ("YuGothB.ttc", "YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"):
        p = windir / "Fonts" / fname
        if p.exists():
            return p.as_posix()
    return ""


def detect_capcut_app_version() -> str:
    """Return latest installed CapCut version string (e.g. '9.3.0')."""
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        apps_dir = Path(local_appdata) / "CapCut" / "Apps"
        if apps_dir.exists():
            version_dirs = sorted(
                [p.name for p in apps_dir.iterdir() if p.is_dir() and p.name[0].isdigit()],
                key=lambda s: [int(x) if x.isdigit() else 0 for x in s.split(".")],
                reverse=True,
            )
            if version_dirs:
                parts = version_dirs[0].split(".")
                return ".".join(parts[:3]) if len(parts) >= 3 else version_dirs[0]
    return "9.3.0"


def detect_windows_jp_font_name() -> str:
    """Return an installed Japanese font family name for libass/FFmpeg rendering."""
    windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = [
        ("YuGothB.ttc", "Yu Gothic"),
        ("YuGothM.ttc", "Yu Gothic"),
        ("meiryo.ttc", "Meiryo"),
        ("msgothic.ttc", "MS Gothic"),
        ("NotoSansJP-Regular.otf", "Noto Sans JP"),
    ]
    for fname, family in candidates:
        if (windir / fname).exists():
            return family
    return "Arial"


_FFMPEG_BIN: Optional[str] = None
_FFPROBE_BIN: Optional[str] = None


def resolve_ffmpeg_binaries() -> tuple[str, str]:
    """Locate bundled ffmpeg/ffprobe first, then PATH, static-ffmpeg, or CapCut."""
    global _FFMPEG_BIN, _FFPROBE_BIN
    if _FFMPEG_BIN and _FFPROBE_BIN:
        return _FFMPEG_BIN, _FFPROBE_BIN

    ff: Optional[str] = None
    fp: Optional[str] = None

    # 1. Bundled inside PyInstaller EXE or next to executable
    for base in (RESOURCE_DIR / "bin", APP_DIR / "bin"):
        for cand_ff in (base / "ffmpeg.exe", base / "ffmpeg.EXE", base / "ffmpeg"):
            if not ff and cand_ff.exists():
                ff = str(cand_ff)
        for cand_fp in (base / "ffprobe.exe", base / "ffprobe.EXE", base / "ffprobe"):
            if not fp and cand_fp.exists():
                fp = str(cand_fp)

    # 2. System PATH
    ff = ff or shutil.which("ffmpeg")
    fp = fp or shutil.which("ffprobe")

    # 3. static-ffmpeg package
    if not ff or not fp:
        try:
            import static_ffmpeg  # type: ignore

            static_ffmpeg.add_paths()
            ff = ff or shutil.which("ffmpeg")
            fp = fp or shutil.which("ffprobe")
        except Exception:
            pass

    # 4. CapCut bundled ffmpeg fallback
    if not ff:
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            apps_dir = Path(local_appdata) / "CapCut" / "Apps"
            if apps_dir.exists():
                for cand in sorted(apps_dir.rglob("ffmpeg.exe"), reverse=True):
                    ff = str(cand)
                    break

    if not ff:
        raise RuntimeError(
            "Không tìm thấy ffmpeg. Hãy tải lại bản phát hành đầy đủ hoặc cài FFmpeg vào PATH."
        )

    _FFMPEG_BIN = ff
    _FFPROBE_BIN = fp or ""
    return _FFMPEG_BIN, _FFPROBE_BIN
