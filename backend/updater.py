"""GitHub Releases Auto-Updater for AutoEdit Studio (frozen EXE & dev modes)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx

from .config import DATA_DIR, is_frozen
from .version import APP_NAME, APP_VERSION, GITHUB_RELEASES_API, GITHUB_RELEASES_WEB

SETTINGS_FILE = DATA_DIR / "updater_settings.json"
UPDATES_DIR = DATA_DIR / "updates"
UPDATES_DIR.mkdir(parents=True, exist_ok=True)

_STATE_LOCK = threading.Lock()
_UPDATE_STATE: dict = {
    "current_version": APP_VERSION,
    "latest_version": APP_VERSION,
    "update_available": False,
    "state": "idle",  # idle | checking | available | downloading | applying | up_to_date | error
    "percent": 0,
    "message": "",
    "release_url": GITHUB_RELEASES_WEB,
    "release_notes": "",
    "asset_name": "",
    "asset_url": "",
    "asset_size": 0,
    "is_frozen": is_frozen(),
    "auto_install": True,
    "checked_at": "",
    "error": None,
}


def load_updater_settings() -> dict:
    default = {"auto_check": True, "auto_install": True}
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            default.update(data)
        except Exception:
            pass
    return default


def save_updater_settings(auto_check: Optional[bool] = None, auto_install: Optional[bool] = None) -> dict:
    cur = load_updater_settings()
    if auto_check is not None:
        cur["auto_check"] = bool(auto_check)
    if auto_install is not None:
        cur["auto_install"] = bool(auto_install)
    SETTINGS_FILE.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    with _STATE_LOCK:
        _UPDATE_STATE["auto_install"] = cur["auto_install"]
    return cur


def parse_semver(tag: str) -> tuple[int, ...]:
    cleaned = (tag or "").strip().lstrip("vV")
    nums = [int(x) for x in re.findall(r"\d+", cleaned)]
    return tuple(nums) if nums else (0, 0, 0)


def is_newer_version(latest: str, current: str = APP_VERSION) -> bool:
    lv = parse_semver(latest)
    cv = parse_semver(current)
    max_len = max(len(lv), len(cv))
    lv_pad = lv + (0,) * (max_len - len(lv))
    cv_pad = cv + (0,) * (max_len - len(cv))
    return lv_pad > cv_pad


def get_update_status() -> dict:
    settings = load_updater_settings()
    with _STATE_LOCK:
        st = dict(_UPDATE_STATE)
        st["auto_check"] = settings["auto_check"]
        st["auto_install"] = settings["auto_install"]
        st["is_frozen"] = is_frozen()
        return st


def _pick_windows_asset(assets: list[dict]) -> Optional[dict]:
    """Prefer standalone .exe, fall back to .zip Windows bundle."""
    exes = [a for a in assets if str(a.get("name", "")).lower().endswith(".exe")]
    if exes:
        return exes[0]
    zips = [a for a in assets if str(a.get("name", "")).lower().endswith(".zip")]
    if zips:
        return zips[0]
    return None


def check_for_updates(trigger_auto_install: bool = False) -> dict:
    """Query GitHub Releases API for the latest version."""
    with _STATE_LOCK:
        _UPDATE_STATE["state"] = "checking"
        _UPDATE_STATE["message"] = "Đang kiểm tra bản cập nhật mới từ GitHub..."
        _UPDATE_STATE["error"] = None

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"{APP_NAME}/{APP_VERSION}",
    }
    try:
        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(GITHUB_RELEASES_API, headers=headers)
            if resp.status_code == 404:
                with _STATE_LOCK:
                    _UPDATE_STATE.update(
                        {
                            "state": "up_to_date",
                            "update_available": False,
                            "latest_version": APP_VERSION,
                            "message": f"Đang chạy phiên bản v{APP_VERSION}.",
                            "checked_at": datetime.now().isoformat(timespec="seconds"),
                        }
                    )
                return get_update_status()
            resp.raise_for_status()
            data = resp.json()

        tag = str(data.get("tag_name") or APP_VERSION)
        latest_clean = tag.lstrip("vV")
        release_url = str(data.get("html_url") or GITHUB_RELEASES_WEB)
        release_notes = str(data.get("body") or "").strip()
        asset = _pick_windows_asset(data.get("assets") or [])
        newer = is_newer_version(latest_clean, APP_VERSION)

        with _STATE_LOCK:
            _UPDATE_STATE.update(
                {
                    "latest_version": latest_clean,
                    "update_available": newer,
                    "state": "available" if newer else "up_to_date",
                    "message": (
                        f"Có bản cập nhật mới v{latest_clean}!"
                        if newer
                        else f"Bạn đang dùng phiên bản mới nhất (v{APP_VERSION})."
                    ),
                    "release_url": release_url,
                    "release_notes": release_notes[:2000],
                    "asset_name": str(asset.get("name") or "") if asset else "",
                    "asset_url": str(asset.get("browser_download_url") or "") if asset else "",
                    "asset_size": int(asset.get("size") or 0) if asset else 0,
                    "checked_at": datetime.now().isoformat(timespec="seconds"),
                    "error": None,
                }
            )

        # Auto-install if enabled, running as frozen .exe, and asset is present
        settings = load_updater_settings()
        if (
            trigger_auto_install
            and newer
            and settings.get("auto_install")
            and is_frozen()
            and asset
            and asset.get("browser_download_url")
        ):
            start_download_and_apply()

        return get_update_status()
    except Exception as exc:
        with _STATE_LOCK:
            _UPDATE_STATE.update(
                {
                    "state": "error",
                    "message": f"Không kiểm tra được cập nhật: {exc}",
                    "error": str(exc),
                    "checked_at": datetime.now().isoformat(timespec="seconds"),
                }
            )
        return get_update_status()


def _spawn_windows_swap_script(downloaded_file: Path, target_exe: Path, pid: int) -> None:
    """Create and launch a detached Windows .bat script to swap the running EXE and relaunch."""
    script_path = UPDATES_DIR / "apply_update.bat"
    is_zip = downloaded_file.suffix.lower() == ".zip"
    app_dir = target_exe.parent
    exe_name = target_exe.name

    if is_zip:
        bat = f"""@echo off
chcp 65001 >nul
echo Waiting for {exe_name} (PID {pid}) to exit...
set /a tries=0
:waitloop
tasklist /FI "PID eq {pid}" 2>nul | find "{pid}" >nul
if "%ERRORLEVEL%"=="0" (
    set /a tries+=1
    if %tries% GEQ 25 goto forcekill
    timeout /t 1 /nobreak >nul
    goto waitloop
)
goto apply
:forcekill
taskkill /F /PID {pid} >nul 2>&1
timeout /t 1 /nobreak >nul
:apply
echo Extracting update...
powershell -NoProfile -Command "Expand-Archive -LiteralPath '{downloaded_file}' -DestinationPath '{app_dir}' -Force"
if exist "{target_exe}" (
    start "" "{target_exe}"
)
del /f /q "{downloaded_file}" >nul 2>&1
"""
    else:
        backup_exe = target_exe.with_suffix(".exe.old")
        bat = f"""@echo off
chcp 65001 >nul
echo Waiting for {exe_name} (PID {pid}) to exit...
set /a tries=0
:waitloop
tasklist /FI "PID eq {pid}" 2>nul | find "{pid}" >nul
if "%ERRORLEVEL%"=="0" (
    set /a tries+=1
    if %tries% GEQ 25 goto forcekill
    timeout /t 1 /nobreak >nul
    goto waitloop
)
goto apply
:forcekill
taskkill /F /PID {pid} >nul 2>&1
timeout /t 1 /nobreak >nul
:apply
if exist "{backup_exe}" del /f /q "{backup_exe}" >nul 2>&1
move /y "{target_exe}" "{backup_exe}" >nul 2>&1
move /y "{downloaded_file}" "{target_exe}" >nul 2>&1
if exist "{target_exe}" (
    start "" "{target_exe}"
    timeout /t 2 /nobreak >nul
    if exist "{backup_exe}" del /f /q "{backup_exe}" >nul 2>&1
) else (
    if exist "{backup_exe}" move /y "{backup_exe}" "{target_exe}" >nul 2>&1
)
"""
    script_path.write_text(bat, encoding="utf-8")

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    subprocess.Popen(
        ["cmd.exe", "/c", str(script_path)],
        cwd=str(UPDATES_DIR),
        creationflags=creationflags,
        close_fds=True,
    )


def _download_worker():
    with _STATE_LOCK:
        asset_url = _UPDATE_STATE.get("asset_url") or ""
        asset_name = _UPDATE_STATE.get("asset_name") or f"{APP_NAME}.exe"
        latest_ver = _UPDATE_STATE.get("latest_version") or "latest"
        _UPDATE_STATE.update(
            {
                "state": "downloading",
                "percent": 1,
                "message": f"Đang tải bản cập nhật v{latest_ver} ({asset_name})...",
                "error": None,
            }
        )

    if not asset_url:
        with _STATE_LOCK:
            _UPDATE_STATE.update(
                {
                    "state": "error",
                    "message": "Bản release trên GitHub chưa có file .exe/.zip đính kèm.",
                    "error": "Missing release asset",
                }
            )
        return

    part_path = UPDATES_DIR / f"{asset_name}.part"
    final_path = UPDATES_DIR / asset_name
    headers = {"User-Agent": f"{APP_NAME}/{APP_VERSION}"}

    try:
        with httpx.Client(timeout=None, follow_redirects=True) as client:
            with client.stream("GET", asset_url, headers=headers) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                with part_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = min(98, int((downloaded / total) * 100))
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total / (1024 * 1024)
                            with _STATE_LOCK:
                                _UPDATE_STATE["percent"] = pct
                                _UPDATE_STATE["message"] = (
                                    f"Đang tải v{latest_ver}: {mb_done:.1f} / {mb_tot:.1f} MB ({pct}%)"
                                )

        # Basic integrity check
        if part_path.stat().st_size < 100_000:
            raise RuntimeError("File cập nhật tải về quá nhỏ hoặc bị lỗi.")
        if final_path.suffix.lower() == ".exe":
            with part_path.open("rb") as f:
                if f.read(2) != b"MZ":
                    raise RuntimeError("File .exe tải về không hợp lệ.")
        elif final_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(part_path, "r") as zf:
                if not zf.namelist():
                    raise RuntimeError("File .zip tải về bị rỗng.")

        os.replace(part_path, final_path)

        if is_frozen():
            with _STATE_LOCK:
                _UPDATE_STATE.update(
                    {
                        "state": "applying",
                        "percent": 100,
                        "message": f"Đã tải xong v{latest_ver}! Đang cài đặt và tự khởi động lại...",
                    }
                )
            _spawn_windows_swap_script(final_path, Path(sys.executable).resolve(), os.getpid())

            def _delayed_exit():
                time.sleep(1.5)
                os._exit(0)

            threading.Thread(target=_delayed_exit, daemon=True).start()
        else:
            with _STATE_LOCK:
                _UPDATE_STATE.update(
                    {
                        "state": "up_to_date",
                        "percent": 100,
                        "message": f"Đã tải bản mới v{latest_ver} về {final_path}. (Đang chạy chế độ dev nên không tự thay thế EXE).",
                    }
                )
    except Exception as exc:
        if part_path.exists():
            try:
                part_path.unlink()
            except Exception:
                pass
        with _STATE_LOCK:
            _UPDATE_STATE.update(
                {
                    "state": "error",
                    "message": f"Lỗi khi tải/cài bản cập nhật: {exc}",
                    "error": str(exc),
                }
            )


def start_download_and_apply() -> dict:
    with _STATE_LOCK:
        if _UPDATE_STATE.get("state") in ("downloading", "applying"):
            return dict(_UPDATE_STATE)
    threading.Thread(target=_download_worker, daemon=True).start()
    return get_update_status()


def start_background_startup_check() -> None:
    """Check GitHub Releases shortly after app startup without delaying launch."""
    settings = load_updater_settings()
    if not settings.get("auto_check", True):
        return

    def _run():
        time.sleep(2.5)
        check_for_updates(trigger_auto_install=True)

    threading.Thread(target=_run, daemon=True).start()
