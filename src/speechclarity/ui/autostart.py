"""Per-user Windows autostart helper using HKCU\\...\\Run with --minimized launch."""

from __future__ import annotations

import sys
from pathlib import Path

from speechclarity.config import PROJECT_ROOT

AUTOSTART_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_VALUE_NAME = "SpeechClarity"

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore[assignment]


def default_autostart_exe() -> Path:
    """Return the executable path used for Windows autostart."""
    if bool(getattr(sys, "frozen", False)):
        return Path(sys.executable).resolve()
    return (PROJECT_ROOT / "dist" / "SpeechClarity" / "SpeechClarity.exe").resolve()


def build_autostart_command(exe_path: Path | None = None) -> str:
    """Build the quoted autostart command line launching silently into tray."""
    target = Path(exe_path).resolve() if exe_path is not None else default_autostart_exe()
    return f'"{target}" --minimized'


def get_autostart_command(value_name: str = AUTOSTART_VALUE_NAME) -> str | None:
    """Return the configured HKCU Run command string, or None when absent."""
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTOSTART_RUN_KEY, 0, winreg.KEY_READ) as k:
            value, _reg_type = winreg.QueryValueEx(k, value_name)
            return str(value)
    except OSError:
        return None


def is_autostart_enabled(value_name: str = AUTOSTART_VALUE_NAME) -> bool:
    """Return True if SpeechClarity is registered in HKCU Run."""
    cmd = get_autostart_command(value_name=value_name)
    return bool(cmd and cmd.strip())


def set_autostart_enabled(
    enabled: bool,
    *,
    exe_path: Path | None = None,
    value_name: str = AUTOSTART_VALUE_NAME,
) -> tuple[bool, str | None]:
    """Enable or disable per-user Windows autostart; returns (ok, error_message)."""
    if winreg is None:
        return False, "Автозапуск поддерживается только в Windows."
    try:
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            AUTOSTART_RUN_KEY,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            if enabled:
                cmd = build_autostart_command(exe_path)
                winreg.SetValueEx(key, value_name, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, value_name)
                except FileNotFoundError:
                    pass
        return True, None
    except OSError as exc:
        return False, str(exc)
