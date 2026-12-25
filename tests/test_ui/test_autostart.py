"""Unit tests for Windows per-user autostart helper and tray toggle."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DATASET_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.ui import autostart

main_module = importlib.import_module("speechclarity.ui.main")


class _FakeRegKey:
    def __init__(self, store: dict[str, tuple[int, str]]) -> None:
        self._store = store

    def __enter__(self) -> _FakeRegKey:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


def _install_fake_winreg(monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[int, str]]:
    store: dict[str, tuple[int, str]] = {}

    def _open_key(_root: object, _subkey: str, _res: int, _access: int) -> _FakeRegKey:
        return _FakeRegKey(store)

    def _create_key(_root: object, _subkey: str, _res: int, _access: int) -> _FakeRegKey:
        return _FakeRegKey(store)

    def _query_value(_key: _FakeRegKey, name: str) -> tuple[str, int]:
        if name not in store:
            raise FileNotFoundError(name)
        reg_type, val = store[name]
        return val, reg_type

    def _set_value(_key: _FakeRegKey, name: str, _res: int, reg_type: int, val: str) -> None:
        store[name] = (reg_type, val)

    def _delete_value(_key: _FakeRegKey, name: str) -> None:
        if name not in store:
            raise FileNotFoundError(name)
        del store[name]

    fake_winreg = SimpleNamespace(
        HKEY_CURRENT_USER=object(),
        KEY_READ=1,
        KEY_SET_VALUE=2,
        REG_SZ=1,
        OpenKey=_open_key,
        CreateKeyEx=_create_key,
        QueryValueEx=_query_value,
        SetValueEx=_set_value,
        DeleteValue=_delete_value,
    )
    monkeypatch.setattr(autostart, "winreg", fake_winreg)
    return store


def test_autostart_command_enable_disable_and_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _install_fake_winreg(monkeypatch)
    exe = tmp_path / "SpeechClarity.exe"
    cmd = autostart.build_autostart_command(exe)
    assert cmd == f'"{exe.resolve()}" --minimized'

    assert autostart.is_autostart_enabled() is False
    assert autostart.get_autostart_command() is None

    ok, err = autostart.set_autostart_enabled(True, exe_path=exe)
    assert ok is True and err is None
    assert autostart.is_autostart_enabled() is True
    assert autostart.get_autostart_command() == cmd
    assert store[autostart.AUTOSTART_VALUE_NAME] == (1, cmd)

    ok, err = autostart.set_autostart_enabled(False)
    assert ok is True and err is None
    assert autostart.is_autostart_enabled() is False

    # Deleting again is idempotent.
    ok, err = autostart.set_autostart_enabled(False)
    assert ok is True and err is None

    def _fail_create(*_args: object) -> None:
        raise OSError("access denied")

    monkeypatch.setattr(autostart.winreg, "CreateKeyEx", _fail_create)
    ok, err = autostart.set_autostart_enabled(True, exe_path=exe)
    assert ok is False
    assert err is not None and "access denied" in err


def test_main_window_tray_autostart_toggle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = {"enabled": True}

    def _fake_is_enabled() -> bool:
        return state["enabled"]

    def _fake_set_enabled(flag: bool) -> tuple[bool, str | None]:
        state["enabled"] = bool(flag)
        return True, None

    monkeypatch.setattr(main_module, "is_autostart_enabled", _fake_is_enabled)
    monkeypatch.setattr(main_module, "set_autostart_enabled", _fake_set_enabled)

    main_module.create_application([])
    repo = StimulusRepository.from_dataset_dir(DATASET_DIR)
    window = main_module.MainWindow(
        repository=repo,
        audio_backend=FakeAudioBackend(),
        results_dir=tmp_path,
        start_view="sound_control",
        enable_tray=True,
    )
    assert window.tray_autostart_action is not None
    assert window.tray_autostart_action.isChecked() is True

    window.tray_autostart_action.trigger()
    assert state["enabled"] is False
    assert window.tray_autostart_action.isChecked() is False

    window.tray_autostart_action.trigger()
    assert state["enabled"] is True
    assert window.tray_autostart_action.isChecked() is True
    window.quit_application()
