"""Layout-independent global hotkey manager for Windows (safe no-op elsewhere)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import sys
from typing import Protocol

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

from speechclarity.domain.call_level import HotkeySpec

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
MAPVK_VSC_TO_VK = 1
VK_LMENU = 0xA4
VK_PAUSE = 0x13
VK_OEM_3 = 0xC0
VK_MASK_KEY = 0xE8
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

_DEFAULT_HOTKEY_ID = 0x5C17
_MODIFIER_MAP = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
}
_SCANCODE_VK_FALLBACK = {
    0x29: VK_OEM_3,
    0x02: 0x31,
}

HOTKEY_PRESETS: tuple[HotkeySpec, ...] = (
    HotkeySpec(
        modifiers=("win",),
        scancode=0x29,
        left_alt_only=False,
        mask_key=False,
        label="Win + ~/ё",
    ),
    HotkeySpec(
        modifiers=("ctrl", "alt"),
        scancode=0x29,
        left_alt_only=False,
        mask_key=False,
        label="Ctrl + Alt + ~/ё",
    ),
    HotkeySpec(
        modifiers=("ctrl",),
        scancode=0x29,
        left_alt_only=False,
        mask_key=False,
        label="Ctrl + ~/ё",
    ),
    HotkeySpec(
        modifiers=("alt",),
        scancode=0x02,
        left_alt_only=True,
        mask_key=False,
        label="Alt + 1",
    ),
    HotkeySpec(
        modifiers=("alt",),
        scancode=0x29,
        left_alt_only=True,
        mask_key=False,
        label="Left Alt + ~/ё",
    ),
)
DEFAULT_CALL_HOTKEY = HOTKEY_PRESETS[0]


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", wt.DWORD),
        ("wParamL", wt.WORD),
        ("wParamH", wt.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [
        ("mi", _MouseInput),
        ("ki", _KeybdInput),
        ("hi", _HardwareInput),
    ]


class _Input(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wt.DWORD),
        ("u", _InputUnion),
    ]


class HotkeyWin32API(Protocol):
    """Minimal Win32 hotkey API surface for unit-testable registration and filtering."""

    def map_scancode_to_vk(self, scancode: int) -> int: ...

    def register_hotkey(self, hotkey_id: int, modifiers: int, vk: int) -> bool: ...

    def unregister_hotkey(self, hotkey_id: int) -> None: ...

    def is_key_down(self, vk: int) -> bool: ...

    def send_mask_keyup(self, vk: int = VK_MASK_KEY) -> None: ...


class _CtypesWin32API:
    """Real Win32 user32 wrapper via ctypes (instantiated only on Windows)."""

    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def map_scancode_to_vk(self, scancode: int) -> int:
        sc = int(scancode)
        mapped = int(self._user32.MapVirtualKeyW(sc, MAPVK_VSC_TO_VK))
        if mapped:
            return mapped
        return _SCANCODE_VK_FALLBACK.get(sc, VK_OEM_3)

    def register_hotkey(self, hotkey_id: int, modifiers: int, vk: int) -> bool:
        return bool(self._user32.RegisterHotKey(None, int(hotkey_id), int(modifiers), int(vk)))

    def unregister_hotkey(self, hotkey_id: int) -> None:
        self._user32.UnregisterHotKey(None, int(hotkey_id))

    def is_key_down(self, vk: int) -> bool:
        return bool(int(self._user32.GetAsyncKeyState(int(vk))) & 0x8000)

    def send_mask_keyup(self, vk: int = VK_MASK_KEY) -> None:
        inp = _Input(
            type=INPUT_KEYBOARD,
            ki=_KeybdInput(wVk=int(vk), wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0),
        )
        self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_Input))


def _is_noop_environment() -> bool:
    if sys.platform != "win32":
        return True
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    return "--smoke" in sys.argv


def _build_candidates(
    spec: HotkeySpec, api: HotkeyWin32API
) -> list[tuple[int, int, bool, str]]:
    vk = api.map_scancode_to_vk(spec.scancode) or _SCANCODE_VK_FALLBACK.get(
        int(spec.scancode), VK_OEM_3
    )
    tilde_vk = api.map_scancode_to_vk(0x29) or VK_OEM_3
    mods = MOD_NOREPEAT
    for name in spec.modifiers:
        mods |= _MODIFIER_MAP.get(name.strip().lower(), 0)
    left_alt_only = bool(spec.left_alt_only and (mods & MOD_ALT))

    candidates: list[tuple[int, int, bool, str]] = [
        (mods, vk, left_alt_only, spec.label),
        (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, tilde_vk, False, "Ctrl + Alt + ~/ё"),
        (MOD_NOREPEAT, VK_PAUSE, False, "Pause"),
    ]
    deduped: list[tuple[int, int, bool, str]] = []
    seen: set[tuple[int, int]] = set()
    for cand in candidates:
        key = (cand[0], cand[1])
        if key not in seen:
            seen.add(key)
            deduped.append(cand)
    return deduped


class _HotkeyEventFilter(QAbstractNativeEventFilter):
    """Native Windows message filter intercepting WM_HOTKEY on the GUI thread."""

    def __init__(self, manager: GlobalHotkeyManager) -> None:
        super().__init__()
        self._manager = manager

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        raw_type = bytes(event_type) if event_type is not None else b""
        if raw_type not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0
        try:
            msg = wt.MSG.from_address(int(message))
        except (TypeError, ValueError, OSError):
            return False, 0
        if msg.message != WM_HOTKEY:
            return False, 0
        handled = self._manager.handle_native_hotkey(int(msg.wParam))
        return handled, 0


class GlobalHotkeyManager(QObject):
    """Registers a global toggle hotkey with fallback combinations and Left Alt filtering."""

    triggered = Signal()

    def __init__(
        self,
        spec: HotkeySpec | None = None,
        *,
        enabled: bool = True,
        hotkey_id: int = _DEFAULT_HOTKEY_ID,
        win32_api: HotkeyWin32API | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.spec: HotkeySpec = (spec or HotkeySpec()).model_copy(deep=True)
        self._enabled = bool(enabled)
        self._hotkey_id = int(hotkey_id)
        self._injected_api = win32_api
        self._api: HotkeyWin32API | None = None
        self._filter: _HotkeyEventFilter | None = None
        self.is_registered = False
        self.active_label = self.spec.label
        self.using_fallback = False
        self.last_error: str | None = None
        self._active_left_alt_only = self.spec.left_alt_only

    def _resolve_api(self) -> HotkeyWin32API | None:
        if self._injected_api is not None:
            return self._injected_api
        if _is_noop_environment():
            return None
        if self._api is None:
            self._api = _CtypesWin32API()
        return self._api

    def register(self) -> bool:
        """Register primary hotkey (or Ctrl+Alt+ё / Pause fallback). Safe no-op if disabled."""
        self.unregister()
        self.active_label = self.spec.label
        self.using_fallback = False
        self.last_error = None
        if not self._enabled:
            return False

        api = self._resolve_api()
        if api is None:
            return False

        for idx, (mods, vk, left_alt_only, label) in enumerate(_build_candidates(self.spec, api)):
            if api.register_hotkey(self._hotkey_id, mods, vk):
                self.is_registered = True
                self.active_label = label
                self.using_fallback = idx > 0
                self._active_left_alt_only = left_alt_only
                self._install_filter()
                return True

        self.last_error = "Не удалось зарегистрировать глобальную горячую клавишу."
        return False

    def unregister(self) -> None:
        """Unregister active hotkey and remove native message filter."""
        self._remove_filter()
        if self.is_registered:
            api = self._resolve_api()
            if api is not None:
                api.unregister_hotkey(self._hotkey_id)
        self.is_registered = False

    def set_spec(self, spec: HotkeySpec) -> bool:
        """Update hotkey specification and re-register immediately if enabled."""
        self.spec = spec.model_copy(deep=True)
        return self.register()

    def handle_native_hotkey(self, hotkey_id: int) -> bool:
        """Validate hotkey ID, Left Alt constraint, optional mask_key, and emit triggered."""
        if not self.is_registered or int(hotkey_id) != self._hotkey_id:
            return False
        api = self._resolve_api()
        if api is None:
            return False
        if self._active_left_alt_only and not api.is_key_down(VK_LMENU):
            return False
        if self.spec.mask_key:
            api.send_mask_keyup(VK_MASK_KEY)
        self.triggered.emit()
        return True

    def _install_filter(self) -> None:
        app = QCoreApplication.instance()
        if app is None or self._filter is not None:
            return
        self._filter = _HotkeyEventFilter(self)
        app.installNativeEventFilter(self._filter)

    def _remove_filter(self) -> None:
        if self._filter is None:
            return
        app = QCoreApplication.instance()
        if app is not None:
            app.removeNativeEventFilter(self._filter)
        self._filter = None
