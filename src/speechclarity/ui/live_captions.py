"""Windows Live Captions (Win+Ctrl+L) trigger with safe no-op off Windows/in tests."""

from __future__ import annotations

import ctypes
from collections.abc import Callable

from speechclarity.ui.hotkey import (
    INPUT_KEYBOARD,
    KEYEVENTF_KEYUP,
    _Input,
    _is_noop_environment,
    _KeybdInput,
)

VK_LWIN = 0x5B
VK_CONTROL = 0x11
VK_L = 0x4C


def trigger_windows_live_captions(
    *,
    win32_sender: Callable[[], bool] | None = None,
) -> bool:
    """Toggle Windows Live Captions via Win+Ctrl+L (safe no-op off Windows/tests)."""
    if win32_sender is not None:
        return bool(win32_sender())
    if _is_noop_environment():
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        inputs = (_Input * 6)(
            _Input(type=INPUT_KEYBOARD, ki=_KeybdInput(wVk=VK_LWIN, wScan=0, dwFlags=0)),
            _Input(type=INPUT_KEYBOARD, ki=_KeybdInput(wVk=VK_CONTROL, wScan=0, dwFlags=0)),
            _Input(type=INPUT_KEYBOARD, ki=_KeybdInput(wVk=VK_L, wScan=0, dwFlags=0)),
            _Input(
                type=INPUT_KEYBOARD,
                ki=_KeybdInput(wVk=VK_L, wScan=0, dwFlags=KEYEVENTF_KEYUP),
            ),
            _Input(
                type=INPUT_KEYBOARD,
                ki=_KeybdInput(wVk=VK_CONTROL, wScan=0, dwFlags=KEYEVENTF_KEYUP),
            ),
            _Input(
                type=INPUT_KEYBOARD,
                ki=_KeybdInput(wVk=VK_LWIN, wScan=0, dwFlags=KEYEVENTF_KEYUP),
            ),
        )
        sent = int(user32.SendInput(6, ctypes.byref(inputs), ctypes.sizeof(_Input)))
        return sent == 6
    except Exception:
        return False
