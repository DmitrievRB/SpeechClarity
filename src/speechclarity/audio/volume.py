"""Windows Core Audio system volume controller and fake test implementation."""

from __future__ import annotations

import ctypes
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class VolumeControlError(RuntimeError):
    """Raised when reading or setting the system audio volume fails."""


@dataclass(frozen=True, slots=True)
class VolumeState:
    """Snapshot of the default output endpoint's system volume."""

    percent: float
    level_db: float | None = None
    muted: bool = False
    min_db: float | None = None
    max_db: float | None = None


@runtime_checkable
class VolumeController(Protocol):
    """Protocol for reading and controlling system output volume."""

    def is_available(self) -> bool: ...

    def get_volume(self) -> VolumeState: ...

    def set_volume_percent(self, percent: float) -> VolumeState: ...

    def set_mute(self, muted: bool) -> None: ...


class FakeVolumeController:
    """In-memory volume controller for tests and headless smoke runs."""

    def __init__(self, initial_percent: float = 100.0, *, muted: bool = False) -> None:
        self._percent = max(0.0, min(100.0, float(initial_percent)))
        self._muted = bool(muted)
        self.history: list[float] = []

    def is_available(self) -> bool:
        return True

    def _compute_db(self, percent: float) -> float:
        if percent <= 0.0:
            return -96.0
        return round(-60.0 * (1.0 - percent / 100.0), 2)

    def get_volume(self) -> VolumeState:
        return VolumeState(
            percent=round(self._percent, 1),
            level_db=self._compute_db(self._percent),
            muted=self._muted,
            min_db=-96.0,
            max_db=0.0,
        )

    def set_volume_percent(self, percent: float) -> VolumeState:
        clamped = max(0.0, min(100.0, float(percent)))
        self._percent = clamped
        if clamped > 0.0:
            self._muted = False
        self.history.append(round(clamped, 1))
        return self.get_volume()

    def set_mute(self, muted: bool) -> None:
        self._muted = bool(muted)


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, guid_str: str) -> None:
        parsed = uuid.UUID(guid_str)
        super().__init__(
            parsed.time_low,
            parsed.time_mid,
            parsed.time_hi_version,
            (ctypes.c_ubyte * 8).from_buffer_copy(parsed.bytes[8:]),
        )


_CLSID_MM_DEVICE_ENUMERATOR = _GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
_IID_IMM_DEVICE_ENUMERATOR = _GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
_IID_IAUDIO_ENDPOINT_VOLUME = _GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
_COINIT_APARTMENTTHREADED = 0x2
_RPC_E_CHANGED_MODE = 0x80010106
_CLSCTX_ALL = 23
_E_RENDER = 0
_E_CONSOLE = 1


def _com_vtable(ptr: ctypes.c_void_p) -> ctypes.POINTER(ctypes.c_void_p):
    return ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents


def _com_release(ptr: ctypes.c_void_p) -> None:
    if ptr and ptr.value:
        vt = _com_vtable(ptr)
        release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])
        release(ptr)


def _check_hr(hr: int, op: str) -> None:
    if hr < 0:
        raise VolumeControlError(f"{op} failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")


@contextmanager
def _open_endpoint_volume() -> Iterator[ctypes.c_void_p]:
    if sys.platform != "win32":
        raise VolumeControlError("WindowsVolumeController is only supported on Windows")

    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED)
    need_uninit = hr_init in (0, 1)
    if not need_uninit and (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE:
        _check_hr(hr_init, "CoInitializeEx")

    p_enum = ctypes.c_void_p()
    p_dev = ctypes.c_void_p()
    p_vol = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_MM_DEVICE_ENUMERATOR),
            None,
            _CLSCTX_ALL,
            ctypes.byref(_IID_IMM_DEVICE_ENUMERATOR),
            ctypes.byref(p_enum),
        )
        _check_hr(hr, "CoCreateInstance(MMDeviceEnumerator)")

        enum_vt = _com_vtable(p_enum)
        get_default = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(enum_vt[4])
        _check_hr(
            get_default(p_enum, _E_RENDER, _E_CONSOLE, ctypes.byref(p_dev)),
            "GetDefaultAudioEndpoint",
        )

        dev_vt = _com_vtable(p_dev)
        activate = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(_GUID),
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(dev_vt[3])
        _check_hr(
            activate(
                p_dev,
                ctypes.byref(_IID_IAUDIO_ENDPOINT_VOLUME),
                _CLSCTX_ALL,
                None,
                ctypes.byref(p_vol),
            ),
            "IMMDevice::Activate(IAudioEndpointVolume)",
        )
        yield p_vol
    finally:
        _com_release(p_vol)
        _com_release(p_dev)
        _com_release(p_enum)
        if need_uninit:
            ole32.CoUninitialize()


class WindowsVolumeController:
    """Controls the default Windows playback endpoint via Core Audio COM (ctypes)."""

    def is_available(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            self.get_volume()
        except Exception:
            return False
        return True

    def get_volume(self) -> VolumeState:
        with _open_endpoint_volume() as p_vol:
            vt = _com_vtable(p_vol)
            get_scalar = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)
            )(vt[9])
            get_db = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)
            )(vt[8])
            get_mute = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL)
            )(vt[15])
            get_range = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            )(vt[20])

            scalar = ctypes.c_float()
            db = ctypes.c_float()
            muted = wintypes.BOOL()
            min_db = ctypes.c_float()
            max_db = ctypes.c_float()
            step_db = ctypes.c_float()

            _check_hr(get_scalar(p_vol, ctypes.byref(scalar)), "GetMasterVolumeLevelScalar")
            _check_hr(get_db(p_vol, ctypes.byref(db)), "GetMasterVolumeLevel")
            _check_hr(get_mute(p_vol, ctypes.byref(muted)), "GetMute")
            range_ok = get_range(
                p_vol, ctypes.byref(min_db), ctypes.byref(max_db), ctypes.byref(step_db)
            ) >= 0

            return VolumeState(
                percent=round(max(0.0, min(100.0, scalar.value * 100.0)), 1),
                level_db=round(float(db.value), 2),
                muted=bool(muted.value),
                min_db=round(float(min_db.value), 2) if range_ok else None,
                max_db=round(float(max_db.value), 2) if range_ok else None,
            )

    def set_volume_percent(self, percent: float) -> VolumeState:
        clamped = max(0.0, min(100.0, float(percent)))
        with _open_endpoint_volume() as p_vol:
            vt = _com_vtable(p_vol)
            if clamped > 0.0:
                set_mute = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, wintypes.BOOL, ctypes.c_void_p
                )(vt[14])
                _check_hr(set_mute(p_vol, False, None), "SetMute")
            set_scalar = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p
            )(vt[7])
            _check_hr(
                set_scalar(p_vol, ctypes.c_float(clamped / 100.0), None),
                "SetMasterVolumeLevelScalar",
            )
        return self.get_volume()

    def set_mute(self, muted: bool) -> None:
        with _open_endpoint_volume() as p_vol:
            vt = _com_vtable(p_vol)
            set_mute = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, wintypes.BOOL, ctypes.c_void_p
            )(vt[14])
            _check_hr(set_mute(p_vol, bool(muted), None), "SetMute")


def create_default_volume_controller() -> VolumeController | None:
    """Return a working WindowsVolumeController on win32, otherwise None."""
    if sys.platform != "win32":
        return None
    controller = WindowsVolumeController()
    return controller if controller.is_available() else None
