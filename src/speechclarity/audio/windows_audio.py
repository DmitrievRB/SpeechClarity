"""Windows Core Audio endpoint inspection and emergency direct-output restore."""

from __future__ import annotations

import ctypes
import os
import sys
import uuid
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from speechclarity.audio.devices import clean_device_label, is_excluded_output_name


@dataclass(frozen=True, slots=True)
class AudioEndpointInfo:
    """Active Windows Core Audio playback endpoint."""

    id: str
    name: str


def is_vbcable_endpoint_name(name: str) -> bool:
    """Return True if endpoint name refers to VB-Cable input sink."""
    low = name.lower()
    return any(tok in low for tok in ("cable input", "cable in", "vb-audio"))


def open_windows_sound_settings() -> bool:
    """Open Windows Sound settings page (`ms-settings:sound`)."""
    if sys.platform != "win32":
        return False
    try:
        os.startfile("ms-settings:sound")  # type: ignore[attr-defined]
        return True
    except OSError:
        return False


@runtime_checkable
class WindowsAudioRouter(Protocol):
    """Abstraction for querying and restoring the Windows default playback device."""

    def get_default_output_endpoint(self) -> AudioEndpointInfo | None: ...

    def is_vbcable_default_output(self) -> bool: ...

    def list_active_output_endpoints(self) -> list[AudioEndpointInfo]: ...

    def restore_direct_output(
        self, preferred_name: str | None = None
    ) -> tuple[bool, str | None]: ...

    def open_sound_settings(self) -> bool: ...


class FakeWindowsAudioRouter:
    """Deterministic in-memory WindowsAudioRouter double for offscreen tests."""

    def __init__(
        self,
        *,
        default_endpoint: AudioEndpointInfo | None = None,
        endpoints: list[AudioEndpointInfo] | None = None,
        allow_switch: bool = True,
    ) -> None:
        self.default_endpoint = default_endpoint
        self.endpoints = list(endpoints) if endpoints is not None else []
        self.allow_switch = allow_switch
        self.restore_calls: list[str | None] = []
        self.open_settings_calls = 0

    def get_default_output_endpoint(self) -> AudioEndpointInfo | None:
        return self.default_endpoint

    def is_vbcable_default_output(self) -> bool:
        return (
            self.default_endpoint is not None
            and is_vbcable_endpoint_name(self.default_endpoint.name)
        )

    def list_active_output_endpoints(self) -> list[AudioEndpointInfo]:
        return list(self.endpoints)

    def restore_direct_output(
        self, preferred_name: str | None = None
    ) -> tuple[bool, str | None]:
        self.restore_calls.append(preferred_name)
        if not self.allow_switch:
            return False, None
        target = _pick_target_endpoint(self.endpoints, preferred_name)
        if target is None:
            return False, None
        self.default_endpoint = target
        return True, target.name

    def open_sound_settings(self) -> bool:
        self.open_settings_calls += 1
        return True


def _pick_target_endpoint(
    endpoints: list[AudioEndpointInfo], preferred_name: str | None
) -> AudioEndpointInfo | None:
    physical = [e for e in endpoints if not is_excluded_output_name(e.name)]
    if not physical:
        return None
    if preferred_name:
        needle = preferred_name.strip().lower()
        clean = clean_device_label(preferred_name).lower()
        for ep in physical:
            if ep.name.strip().lower() == needle or clean_device_label(ep.name).lower() == clean:
                return ep
        for ep in physical:
            if needle in ep.name.lower() or clean in clean_device_label(ep.name).lower():
                return ep
    return physical[0]


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, guid_str: str) -> None:
        u = uuid.UUID(guid_str)
        super().__init__(
            u.time_low,
            u.time_mid,
            u.time_hi_version,
            (ctypes.c_ubyte * 8).from_buffer_copy(u.bytes[8:]),
        )


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", wintypes.DWORD)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.WORD),
        ("r1", wintypes.WORD),
        ("r2", wintypes.WORD),
        ("r3", wintypes.WORD),
        ("pwszVal", ctypes.c_wchar_p),
        ("pad", ctypes.c_ulonglong),
    ]


_CLSID_ENUM = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_ENUM = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_CLSID_POLICY = "{870AF99C-171D-4F9E-AF0D-E63DF40C2BC9}"
_IID_POLICY = "{F8679F50-850A-41CF-9C72-430F290290C8}"
_PKEY_FRIENDLY_FMTID = "{A45C254E-DF1C-4EFD-8020-67D146A850E0}"
_VT_LPWSTR = 31


def _vt(ptr: ctypes.c_void_p) -> ctypes.POINTER(ctypes.c_void_p):
    return ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents


def _rel(ptr: ctypes.c_void_p) -> None:
    if ptr and ptr.value:
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(_vt(ptr)[2])(ptr)


@contextmanager
def _com_scope():
    ole32 = ctypes.windll.ole32
    hr = ole32.CoInitializeEx(None, 0x2)
    need_uninit = hr in (0, 1)
    try:
        yield ole32
    finally:
        if need_uninit:
            ole32.CoUninitialize()


def _read_endpoint_info(ole32, p_dev: ctypes.c_void_p) -> AudioEndpointInfo | None:
    dvt = _vt(p_dev)
    p_id = ctypes.c_wchar_p()
    if ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p))(dvt[5])(
        p_dev, ctypes.byref(p_id)
    ) < 0:
        return None
    dev_id = p_id.value or ""
    ole32.CoTaskMemFree(p_id)

    p_store = ctypes.c_void_p()
    name = dev_id
    if ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)
    )(dvt[4])(p_dev, 0, ctypes.byref(p_store)) >= 0:
        try:
            svt = _vt(p_store)
            pkey = _PROPERTYKEY(_GUID(_PKEY_FRIENDLY_FMTID), 14)
            pv = _PROPVARIANT()
            if ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(_PROPERTYKEY),
                ctypes.POINTER(_PROPVARIANT),
            )(svt[5])(p_store, ctypes.byref(pkey), ctypes.byref(pv)) >= 0:
                if pv.vt == _VT_LPWSTR and pv.pwszVal:
                    name = str(pv.pwszVal)
                ole32.PropVariantClear(ctypes.byref(pv))
        finally:
            _rel(p_store)
    return AudioEndpointInfo(id=dev_id, name=name) if dev_id else None


class CoreAudioRouter:
    """Windows Core Audio implementation of WindowsAudioRouter (no-op off Windows)."""

    def get_default_output_endpoint(self) -> AudioEndpointInfo | None:
        if sys.platform != "win32":
            return None
        try:
            with _com_scope() as ole32:
                p_enum, p_dev = ctypes.c_void_p(), ctypes.c_void_p()
                try:
                    if ole32.CoCreateInstance(
                        ctypes.byref(_GUID(_CLSID_ENUM)),
                        None,
                        23,
                        ctypes.byref(_GUID(_IID_ENUM)),
                        ctypes.byref(p_enum),
                    ) < 0:
                        return None
                    hr = ctypes.WINFUNCTYPE(
                        ctypes.c_long,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(_vt(p_enum)[4])(p_enum, 0, 1, ctypes.byref(p_dev))
                    if hr < 0 or not p_dev.value:
                        return None
                    return _read_endpoint_info(ole32, p_dev)
                finally:
                    _rel(p_dev)
                    _rel(p_enum)
        except Exception:
            return None

    def is_vbcable_default_output(self) -> bool:
        ep = self.get_default_output_endpoint()
        return ep is not None and is_vbcable_endpoint_name(ep.name)

    def list_active_output_endpoints(self) -> list[AudioEndpointInfo]:
        if sys.platform != "win32":
            return []
        result: list[AudioEndpointInfo] = []
        try:
            with _com_scope() as ole32:
                p_enum, p_coll = ctypes.c_void_p(), ctypes.c_void_p()
                try:
                    if ole32.CoCreateInstance(
                        ctypes.byref(_GUID(_CLSID_ENUM)),
                        None,
                        23,
                        ctypes.byref(_GUID(_IID_ENUM)),
                        ctypes.byref(p_enum),
                    ) < 0:
                        return []
                    if ctypes.WINFUNCTYPE(
                        ctypes.c_long,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        wintypes.DWORD,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(_vt(p_enum)[3])(p_enum, 0, 1, ctypes.byref(p_coll)) < 0:
                        return []
                    cvt = _vt(p_coll)
                    count = wintypes.UINT()
                    if ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT)
                    )(cvt[3])(p_coll, ctypes.byref(count)) < 0:
                        return []
                    get_item = ctypes.WINFUNCTYPE(
                        ctypes.c_long,
                        ctypes.c_void_p,
                        wintypes.UINT,
                        ctypes.POINTER(ctypes.c_void_p),
                    )(cvt[4])
                    for idx in range(count.value):
                        p_dev = ctypes.c_void_p()
                        if get_item(p_coll, idx, ctypes.byref(p_dev)) >= 0 and p_dev.value:
                            try:
                                info = _read_endpoint_info(ole32, p_dev)
                                if info is not None:
                                    result.append(info)
                            finally:
                                _rel(p_dev)
                finally:
                    _rel(p_coll)
                    _rel(p_enum)
        except Exception:
            return []
        return result

    def set_default_output_endpoint(self, endpoint_id: str) -> bool:
        if sys.platform != "win32" or not endpoint_id:
            return False
        try:
            with _com_scope() as ole32:
                p_pc = ctypes.c_void_p()
                try:
                    if ole32.CoCreateInstance(
                        ctypes.byref(_GUID(_CLSID_POLICY)),
                        None,
                        23,
                        ctypes.byref(_GUID(_IID_POLICY)),
                        ctypes.byref(p_pc),
                    ) < 0:
                        return False
                    set_def = ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_int
                    )(_vt(p_pc)[13])
                    return all(set_def(p_pc, endpoint_id, role) >= 0 for role in (0, 1, 2))
                finally:
                    _rel(p_pc)
        except Exception:
            return False

    def restore_direct_output(
        self, preferred_name: str | None = None
    ) -> tuple[bool, str | None]:
        endpoints = self.list_active_output_endpoints()
        target = _pick_target_endpoint(endpoints, preferred_name)
        if target is None:
            return False, None
        if self.set_default_output_endpoint(target.id):
            return True, target.name
        return False, None

    def open_sound_settings(self) -> bool:
        return open_windows_sound_settings()
