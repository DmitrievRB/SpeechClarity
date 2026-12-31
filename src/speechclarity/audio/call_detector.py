"""WASAPI active call session detection for user-selected audio applications."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Sequence
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from speechclarity.audio.windows_audio import _GUID, _com_scope, _rel, _vt
from speechclarity.domain.call_level import WatchedCallApp

AudioFlow = Literal["render", "capture"]

_CLSID_ENUM = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
_IID_ENUM = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
_IID_SESSION_MGR2 = "{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}"
_IID_SESSION_CTL2 = "{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}"
_AUDIO_SESSION_STATE_INACTIVE = 0
_AUDIO_SESSION_STATE_ACTIVE = 1
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


@dataclass(frozen=True, slots=True)
class WasapiSessionInfo:
    """Snapshot of one Windows WASAPI audio session."""

    pid: int
    process_name: str
    flow: AudioFlow
    active: bool = True
    process_path: str = ""


@dataclass(frozen=True, slots=True)
class DetectedCallInfo:
    """Detected active call application from WASAPI sessions."""

    app_name: str
    process_name: str
    pid: int
    flow: AudioFlow


@runtime_checkable
class CallSessionProvider(Protocol):
    """Source of active audio sessions and audio-capable processes."""

    def list_active_sessions(self) -> list[WasapiSessionInfo]: ...

    def list_audio_processes(self) -> list[str]: ...


class FakeCallSessionProvider:
    """In-memory session provider for deterministic offscreen tests."""

    def __init__(
        self,
        sessions: list[WasapiSessionInfo] | None = None,
        audio_processes: list[str] | None = None,
    ) -> None:
        self.sessions: list[WasapiSessionInfo] = list(sessions or [])
        self.audio_processes: list[str] | None = (
            list(audio_processes) if audio_processes is not None else None
        )

    def list_active_sessions(self) -> list[WasapiSessionInfo]:
        return list(self.sessions)

    def list_audio_processes(self) -> list[str]:
        if self.audio_processes is not None:
            return list(self.audio_processes)
        seen: dict[str, str] = {}
        for sess in self.sessions:
            name = Path(sess.process_name.strip()).name
            key = name.lower()
            if name and key not in seen:
                seen[key] = name
        return sorted(seen.values(), key=str.lower)


def _match_watched_app(
    proc: str,
    proc_path: str,
    watched_map: dict[str, WatchedCallApp],
    dir_apps: list[WatchedCallApp],
) -> WatchedCallApp | None:
    app = watched_map.get(proc)
    if app is not None:
        return app
    if not proc_path or not dir_apps:
        return None
    norm_path = proc_path.strip().replace("/", "\\").lower()
    for candidate in dir_apps:
        prefix = candidate.app_dir
        if prefix and norm_path.startswith(prefix + "\\"):
            return candidate
    return None


def detect_active_call(
    sessions: Sequence[WasapiSessionInfo],
    watched_apps: Sequence[WatchedCallApp],
    *,
    self_pid: int | None = None,
) -> DetectedCallInfo | None:
    """Identify an active call from WASAPI render/capture sessions against watched_apps.

    Apps with ``trigger_flow="capture"`` match only on active microphone sessions.
    Apps with ``trigger_flow="any"`` match on capture or render (preferring capture).
    When ``app_dir`` is set, helper processes inside the same folder also match.
    """
    if not watched_apps:
        return None
    own_pid = os.getpid() if self_pid is None else int(self_pid)
    watched_map = {app.process_name.lower(): app for app in watched_apps}
    dir_apps = [app for app in watched_apps if app.app_dir]
    render_match: DetectedCallInfo | None = None

    for sess in sessions:
        if not sess.active or sess.pid <= 0 or sess.pid == own_pid:
            continue
        proc = Path(sess.process_name.strip().replace("\\", "/")).name.lower()
        if not proc:
            continue
        app = _match_watched_app(proc, sess.process_path, watched_map, dir_apps)
        if app is None:
            continue
        if app.trigger_flow == "capture" and sess.flow != "capture":
            continue
        if sess.flow == "capture":
            return DetectedCallInfo(
                app_name=app.display_name,
                process_name=proc,
                pid=int(sess.pid),
                flow="capture",
            )
        if render_match is None:
            render_match = DetectedCallInfo(
                app_name=app.display_name,
                process_name=proc,
                pid=int(sess.pid),
                flow="render",
            )
    return render_match


def _is_noop_environment() -> bool:
    if sys.platform != "win32":
        return True
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    return "--smoke" in sys.argv


def _query_process_info(pid: int) -> tuple[str, str]:
    if pid <= 0 or sys.platform != "win32":
        return "", ""
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return "", ""
    try:
        buf_len = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
            full_path = buf.value
            return Path(full_path).name, full_path
        return "", ""
    finally:
        kernel32.CloseHandle(handle)


def _collect_device_sessions(
    p_dev: ctypes.c_void_p,
    flow: AudioFlow,
    seen: set[tuple[int, AudioFlow]],
    *,
    include_inactive: bool = False,
) -> list[WasapiSessionInfo]:
    out: list[WasapiSessionInfo] = []
    allowed_states = (
        (_AUDIO_SESSION_STATE_INACTIVE, _AUDIO_SESSION_STATE_ACTIVE)
        if include_inactive
        else (_AUDIO_SESSION_STATE_ACTIVE,)
    )
    p_mgr = ctypes.c_void_p()
    p_enum = ctypes.c_void_p()
    try:
        if (
            ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(_GUID),
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(_vt(p_dev)[3])(
                p_dev, ctypes.byref(_GUID(_IID_SESSION_MGR2)), 23, None, ctypes.byref(p_mgr)
            )
            < 0
            or not p_mgr.value
        ):
            return out
        if (
            ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )(_vt(p_mgr)[5])(p_mgr, ctypes.byref(p_enum))
            < 0
            or not p_enum.value
        ):
            return out
        count = ctypes.c_int()
        if (
            ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int))(
                _vt(p_enum)[3]
            )(p_enum, ctypes.byref(count))
            < 0
        ):
            return out
        get_sess = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
        )(_vt(p_enum)[4])
        for idx in range(max(0, count.value)):
            p_sc = ctypes.c_void_p()
            p_sc2 = ctypes.c_void_p()
            try:
                if get_sess(p_enum, idx, ctypes.byref(p_sc)) < 0 or not p_sc.value:
                    continue
                state = ctypes.c_int()
                if (
                    ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
                    )(_vt(p_sc)[3])(p_sc, ctypes.byref(state))
                    < 0
                    or state.value not in allowed_states
                ):
                    continue
                if (
                    ctypes.WINFUNCTYPE(
                        ctypes.c_long,
                        ctypes.c_void_p,
                        ctypes.POINTER(_GUID),
                        ctypes.POINTER(ctypes.c_void_p),
                    )(_vt(p_sc)[0])(
                        p_sc, ctypes.byref(_GUID(_IID_SESSION_CTL2)), ctypes.byref(p_sc2)
                    )
                    < 0
                    or not p_sc2.value
                ):
                    continue
                pid = wintypes.DWORD()
                if (
                    ctypes.WINFUNCTYPE(
                        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)
                    )(_vt(p_sc2)[14])(p_sc2, ctypes.byref(pid))
                    < 0
                ):
                    continue
                key = (int(pid.value), flow)
                if key[0] <= 0 or key in seen:
                    continue
                proc, proc_path = _query_process_info(key[0])
                if proc:
                    seen.add(key)
                    out.append(
                        WasapiSessionInfo(
                            pid=key[0],
                            process_name=proc,
                            flow=flow,
                            active=(state.value == _AUDIO_SESSION_STATE_ACTIVE),
                            process_path=proc_path,
                        )
                    )
            finally:
                _rel(p_sc2)
                _rel(p_sc)
    finally:
        _rel(p_enum)
        _rel(p_mgr)
    return out


class WindowsCallSessionProvider:
    """WASAPI COM session enumerator (safe no-op off Windows and in test/smoke runs)."""

    def _enumerate_sessions(self, *, include_inactive: bool) -> list[WasapiSessionInfo]:
        if _is_noop_environment():
            return []
        sessions: list[WasapiSessionInfo] = []
        seen: set[tuple[int, AudioFlow]] = set()
        try:
            with _com_scope() as ole32:
                p_enum = ctypes.c_void_p()
                try:
                    if (
                        ole32.CoCreateInstance(
                            ctypes.byref(_GUID(_CLSID_ENUM)),
                            None,
                            23,
                            ctypes.byref(_GUID(_IID_ENUM)),
                            ctypes.byref(p_enum),
                        )
                        < 0
                        or not p_enum.value
                    ):
                        return []
                    for flow_id, flow_name in ((0, "render"), (1, "capture")):
                        p_coll = ctypes.c_void_p()
                        try:
                            if (
                                ctypes.WINFUNCTYPE(
                                    ctypes.c_long,
                                    ctypes.c_void_p,
                                    ctypes.c_int,
                                    wintypes.DWORD,
                                    ctypes.POINTER(ctypes.c_void_p),
                                )(_vt(p_enum)[3])(p_enum, flow_id, 1, ctypes.byref(p_coll))
                                < 0
                                or not p_coll.value
                            ):
                                continue
                            cvt = _vt(p_coll)
                            dev_count = wintypes.UINT()
                            if (
                                ctypes.WINFUNCTYPE(
                                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT)
                                )(cvt[3])(p_coll, ctypes.byref(dev_count))
                                < 0
                            ):
                                continue
                            get_item = ctypes.WINFUNCTYPE(
                                ctypes.c_long,
                                ctypes.c_void_p,
                                wintypes.UINT,
                                ctypes.POINTER(ctypes.c_void_p),
                            )(cvt[4])
                            for i in range(dev_count.value):
                                p_dev = ctypes.c_void_p()
                                if get_item(p_coll, i, ctypes.byref(p_dev)) >= 0 and p_dev.value:
                                    try:
                                        sessions.extend(
                                            _collect_device_sessions(
                                                p_dev,
                                                flow_name,  # type: ignore[arg-type]
                                                seen,
                                                include_inactive=include_inactive,
                                            )
                                        )
                                    finally:
                                        _rel(p_dev)
                        finally:
                            _rel(p_coll)
                finally:
                    _rel(p_enum)
        except Exception:
            return []
        return sessions

    def list_active_sessions(self) -> list[WasapiSessionInfo]:
        return self._enumerate_sessions(include_inactive=False)

    def list_audio_processes(self) -> list[str]:
        own_pid = os.getpid()
        seen: dict[str, str] = {}
        for sess in self._enumerate_sessions(include_inactive=True):
            if sess.pid <= 0 or sess.pid == own_pid:
                continue
            name = Path(sess.process_name.strip()).name
            key = name.lower()
            if name and key not in seen:
                seen[key] = name
        return sorted(seen.values(), key=str.lower)


class CallAutoDetector:
    """Debounced state machine turning WASAPI sessions into start/end call decisions."""

    def __init__(self, *, confirm_polls: int = 2, end_confirm_polls: int = 2) -> None:
        self.confirm_polls = max(1, int(confirm_polls))
        self.end_confirm_polls = max(1, int(end_confirm_polls))
        self._pending_key: tuple[str, int] | None = None
        self._detect_streak = 0
        self._inactive_streak = 0
        self._suppressed_key: tuple[str, int] | None = None
        self._active_auto_key: tuple[str, int] | None = None
        self.detected_app: str | None = None

    def reset(self) -> None:
        self._pending_key = None
        self._detect_streak = 0
        self._inactive_streak = 0
        self._active_auto_key = None
        self.detected_app = None

    def suppress_active_auto_call(self) -> None:
        if self._active_auto_key is not None:
            self._suppressed_key = self._active_auto_key
            self._active_auto_key = None
        self.detected_app = None

    def step(
        self,
        sessions: Sequence[WasapiSessionInfo],
        watched_apps: Sequence[WatchedCallApp],
        *,
        is_call_active: bool,
        call_source: str | None,
    ) -> tuple[Literal["none", "start", "end"], DetectedCallInfo | None]:
        detected = detect_active_call(sessions, watched_apps)
        if detected is None:
            self._pending_key = None
            self._detect_streak = 0
            self._suppressed_key = None
            if is_call_active and call_source == "auto":
                self._inactive_streak += 1
                if self._inactive_streak >= self.end_confirm_polls:
                    self._inactive_streak = 0
                    self._active_auto_key = None
                    self.detected_app = None
                    return "end", None
            else:
                self._inactive_streak = 0
            return "none", None

        self._inactive_streak = 0
        key = (detected.process_name, detected.pid)
        if is_call_active:
            self._pending_key = None
            self._detect_streak = 0
            return "none", detected
        if self._suppressed_key == key:
            return "none", detected

        if self._pending_key != key:
            self._pending_key = key
            self._detect_streak = 1
        else:
            self._detect_streak += 1

        if self._detect_streak >= self.confirm_polls:
            self._detect_streak = 0
            self._active_auto_key = key
            self.detected_app = detected.app_name
            return "start", detected
        return "none", detected
