"""Offscreen tests for GlobalHotkeyManager, CallModeController, and MainWindow integration."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.core.call_logger import CALL_LOGS_SUBDIR
from speechclarity.core.call_reference import DEFAULT_FALLBACK_REF_PRE_DB
from speechclarity.domain.call_level import (
    CALL_AUTO_LEVEL_FILENAME,
    CallAutoLevelProfile,
    HotkeySpec,
)
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings
from speechclarity.ui.call_mode_controller import CallModeController
from speechclarity.ui.hotkey import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_WIN,
    VK_LMENU,
    VK_MASK_KEY,
    VK_OEM_3,
    VK_PAUSE,
    GlobalHotkeyManager,
)
from speechclarity.ui.main import MainWindow, create_application


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


class _FakeWin32HotkeyAPI:
    def __init__(self, *, fail_mods: set[int] | None = None, mapped_vk: int = 0) -> None:
        self.fail_mods = fail_mods or set()
        self.mapped_vk = mapped_vk
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered: list[int] = []
        self.down_vks: set[int] = {VK_LMENU}
        self.mask_keyups: list[int] = []

    def map_scancode_to_vk(self, scancode: int) -> int:
        assert scancode == 0x29
        return self.mapped_vk or VK_OEM_3

    def register_hotkey(self, hotkey_id: int, modifiers: int, vk: int) -> bool:
        if modifiers in self.fail_mods:
            return False
        self.registered.append((hotkey_id, modifiers, vk))
        return True

    def unregister_hotkey(self, hotkey_id: int) -> None:
        self.unregistered.append(hotkey_id)

    def is_key_down(self, vk: int) -> bool:
        return vk in self.down_vks

    def send_mask_keyup(self, vk: int = VK_MASK_KEY) -> None:
        self.mask_keyups.append(vk)


def _inject_speech(stream: FakeLiveStream, *, blocks: int = 120, level_db: float = -16.0) -> None:
    for idx in range(blocks):
        is_loud = (idx % 6) < 3
        pre_e = 10.0 ** (-18.0 / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        post_e = 10.0 ** (level_db / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        peak = 0.25 if is_loud else 0.001
        stream.inject_feature(pre_e, pre_e * 0.6, post_e, peak, 0.05)


def test_hotkey_manager_noop_and_win32_rules(qapp) -> None:
    # Default environment under pytest/offscreen is safe no-op.
    noop = GlobalHotkeyManager(enabled=True)
    assert noop.register() is False
    assert noop.is_registered is False

    # Default HotkeySpec registers Win + ~/ё.
    api_default = _FakeWin32HotkeyAPI(mapped_vk=0)
    mgr_default = GlobalHotkeyManager(win32_api=api_default)
    assert mgr_default.register() is True
    assert mgr_default.active_label == "Win + ~/ё"
    assert mgr_default.using_fallback is False
    assert api_default.registered == [(mgr_default._hotkey_id, MOD_WIN | MOD_NOREPEAT, VK_OEM_3)]
    mgr_default.unregister()

    # Primary Left Alt registration, VK_LMENU filter, and optional mask_key.
    alt_spec = HotkeySpec(
        modifiers=("alt",),
        scancode=0x29,
        left_alt_only=True,
        mask_key=True,
        label="Left Alt + ~/ё",
    )
    api = _FakeWin32HotkeyAPI(mapped_vk=0)
    mgr = GlobalHotkeyManager(spec=alt_spec, win32_api=api)
    fired = 0
    mgr.triggered.connect(lambda: nonlocal_hit())

    def nonlocal_hit() -> None:
        nonlocal fired
        fired += 1

    assert mgr.register() is True
    assert mgr.using_fallback is False
    assert api.registered == [(mgr._hotkey_id, MOD_ALT | MOD_NOREPEAT, VK_OEM_3)]

    api.down_vks.clear()  # Simulate Right Alt (VK_LMENU not pressed)
    assert mgr.handle_native_hotkey(mgr._hotkey_id) is False
    assert fired == 0

    api.down_vks.add(VK_LMENU)
    assert mgr.handle_native_hotkey(mgr._hotkey_id) is True
    assert fired == 1
    assert api.mask_keyups == [VK_MASK_KEY]
    mgr.unregister()
    assert api.unregistered == [mgr._hotkey_id]

    # Fallbacks: Ctrl+Alt+ё, then Pause.
    alt_fb_spec = HotkeySpec(
        modifiers=("alt",),
        scancode=0x29,
        left_alt_only=True,
        mask_key=False,
        label="Left Alt + ~/ё",
    )
    api_fb1 = _FakeWin32HotkeyAPI(fail_mods={MOD_ALT | MOD_NOREPEAT})
    mgr_fb1 = GlobalHotkeyManager(spec=alt_fb_spec, win32_api=api_fb1)
    assert mgr_fb1.register() is True
    assert mgr_fb1.using_fallback is True
    assert api_fb1.registered[0][1] == (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT)
    mgr_fb1.unregister()

    api_fb2 = _FakeWin32HotkeyAPI(
        fail_mods={MOD_ALT | MOD_NOREPEAT, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT}
    )
    mgr_fb2 = GlobalHotkeyManager(spec=alt_fb_spec, win32_api=api_fb2)
    assert mgr_fb2.register() is True
    assert mgr_fb2.active_label == "Pause"
    assert api_fb2.registered[0][2] == VK_PAUSE
    mgr_fb2.unregister()


def test_controller_lifecycle_preserves_active_enhancer(qapp, tmp_path: Path) -> None:
    enhancer_path = tmp_path / ACTIVE_ENHANCER_FILENAME
    settings = SoundEnhancerSettings(enabled=True, volume_db=-2.0)
    settings.save_json(enhancer_path)
    original_bytes = enhancer_path.read_bytes()

    stream = FakeLiveStream(settings=settings)
    stream.start()
    controller = CallModeController(
        repository=None,
        live_stream=stream,
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        ref_calculator=lambda _repo, _s: -22.0,
    )

    assert controller._poll_timer.isActive() is False
    assert controller.profile.hotkey.label == "Win + ~/ё"
    assert controller.hotkey_label == "Win + ~/ё"
    controller.start_call()
    assert controller.is_active is True
    assert controller._poll_timer.isActive() is True
    assert controller.overlay.isHidden() is False
    assert stream.processor.call_trim_db == pytest.approx(0.0)

    # First speech burst (~2.1 s active) -> provisional (70%)
    _inject_speech(stream, blocks=48, level_db=-16.0)
    upd1 = controller.poll_now()
    assert upd1 is not None
    assert upd1.phase in ("provisional", "locked")
    assert stream.processor.call_trim_db < 0.0

    # More speech -> locked
    _inject_speech(stream, blocks=120, level_db=-16.0)
    upd2 = controller.poll_now()
    assert upd2 is not None and upd2.phase == "locked"

    # Manual adjustment locks immediately, remeasure restarts listening
    controller.overlay.louder_button.click()
    assert controller.session.phase == "locked"
    controller.overlay.remeasure_button.click()
    assert controller.session.phase == "listening"

    # Graceful end_call starts smooth return ramp toward 0 dB
    summary = controller.end_call(immediate=False)
    assert summary is not None
    assert controller.is_active is False
    assert controller._poll_timer.isActive() is False
    assert controller.overlay.isHidden() is True
    assert (tmp_path / CALL_AUTO_LEVEL_FILENAME).exists()
    assert enhancer_path.read_bytes() == original_bytes

    if controller._return_timer.isActive():
        for _ in range(20):
            if not controller._return_timer.isActive():
                break
            controller._on_return_ramp_tick()
    assert stream.processor.call_trim_db == pytest.approx(0.0)

    # Immediate end_call clears trim right away
    controller.start_call()
    controller.user_adjust(3.0)
    assert stream.processor.call_trim_db == pytest.approx(3.0)
    controller.end_call(immediate=True)
    assert stream.processor.call_trim_db == pytest.approx(0.0)
    controller.shutdown()


def test_controller_disabled_banner_background_ref_and_reset(qapp, tmp_path: Path) -> None:
    settings = SoundEnhancerSettings(enabled=False, volume_db=0.0)
    stream = FakeLiveStream(settings=settings)
    enabled_requests = 0

    def _calc(_repo, _s) -> float:
        return -19.5

    controller = CallModeController(
        repository=None,
        live_stream=stream,
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        ref_calculator=_calc,
    )
    controller.enable_processing_requested.connect(lambda: nonlocal_inc())

    def nonlocal_inc() -> None:
        nonlocal enabled_requests
        enabled_requests += 1

    controller.start_call()
    assert controller.overlay.disabled_banner.isHidden() is False
    controller.overlay.enable_processing_button.click()
    assert enabled_requests == 1

    # Wait briefly for background ref_pre_db thread to signal main thread
    deadline = time.monotonic() + 1.5
    while controller.profile.ref_pre_db is None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert controller.profile.ref_pre_db == pytest.approx(-19.5)

    controller.profile.bias_db = 2.5
    controller.profile.learned_calls = 4
    controller.reset_learning()
    reloaded = CallAutoLevelProfile.model_validate_json(
        (tmp_path / CALL_AUTO_LEVEL_FILENAME).read_text(encoding="utf-8")
    )
    assert reloaded.bias_db == 0.0
    assert reloaded.learned_calls == 0
    assert reloaded.history == []
    controller.shutdown()


def test_main_window_wizard_power_off_details_and_tray(qapp, tmp_path: Path) -> None:
    settings = SoundEnhancerSettings(enabled=True, volume_db=0.0)
    stream = FakeLiveStream(settings=settings)
    stream.start()
    window = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream,
        results_dir=tmp_path,
        start_view="sound_control",
        enable_tray=True,
        enable_hotkeys=False,
        initial_enhancer_state=(settings, True, None),
    )

    assert window.tray_call_action is not None
    assert window.tray_call_action.text() == "Звонок (Win + ~/ё)"

    # Details card switches hotkey preset, persists it, and updates tray text
    window.open_details_view()
    assert window.details_view.call_hotkey_combo.currentText() == "Win + ~/ё"
    window.details_view.call_hotkey_combo.setCurrentText("Ctrl + Alt + ~/ё")
    assert window.tray_call_action.text() == "Звонок (Ctrl + Alt + ~/ё)"
    saved_profile = CallAutoLevelProfile.model_validate_json(
        (tmp_path / CALL_AUTO_LEVEL_FILENAME).read_text(encoding="utf-8")
    )
    assert saved_profile.hotkey.label == "Ctrl + Alt + ~/ё"

    # Details card reflects learned state and resets it
    window.call_controller.profile.bias_db = 1.5
    window.call_controller.profile.learned_calls = 2
    window.open_details_view()
    assert "Обучено звонков: 2" in window.details_view.call_learning_status_label.text()
    window.details_view.reset_call_learning_button.click()
    assert window.call_controller.profile.learned_calls == 0
    assert window.call_controller.profile.bias_db == 0.0

    # Turning power off ends active call immediately
    window.call_controller.start_call()
    window.call_controller.user_adjust(3.0)
    assert window.call_controller.is_active is True
    window.sound_control_view.power_button.setChecked(False)
    assert window.call_controller.is_active is False
    assert stream.processor.call_trim_db == pytest.approx(0.0)

    # Opening tuning wizard ends active call immediately
    window.sound_control_view.power_button.setChecked(True)
    window.call_controller.start_call()
    window.call_controller.user_adjust(-1.5)
    window.open_tuning_wizard()
    assert window.call_controller.is_active is False
    assert stream.processor.call_trim_db == pytest.approx(0.0)

    window.quit_application()


def test_controller_remeasure_syncs_live_stream_trim(qapp, tmp_path: Path) -> None:
    settings = SoundEnhancerSettings(enabled=True, volume_db=0.0)
    stream = FakeLiveStream(settings=settings)
    stream.start()
    controller = CallModeController(
        repository=None,
        live_stream=stream,
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        ref_calculator=lambda _repo, _s: -22.0,
    )

    controller.start_call()
    controller.user_adjust(3.0)
    assert stream.processor.call_trim_db == pytest.approx(3.0)

    # Simulate stream trim drifting out of sync before remeasure().
    stream.processor.set_call_trim_db(0.0)
    update = controller.remeasure()
    assert update is not None
    assert update.phase == "listening"
    assert update.target_trim_db == pytest.approx(3.0)
    assert stream.processor.call_trim_db == pytest.approx(3.0)

    controller.shutdown()


def test_controller_start_call_ignores_stale_cached_ref_until_recomputed(
    qapp, tmp_path: Path
) -> None:
    stale_profile = CallAutoLevelProfile(
        ref_pre_db=-30.0,
        enhancer_fingerprint="stale",
    )
    stale_profile.save_json(tmp_path / CALL_AUTO_LEVEL_FILENAME)

    settings = SoundEnhancerSettings(enabled=True, volume_db=0.0)
    stream = FakeLiveStream(settings=settings)
    stream.start()
    release_ref = False

    def _slow_calc(_repo, _s) -> float:
        deadline = time.monotonic() + 1.0
        while not release_ref and time.monotonic() < deadline:
            time.sleep(0.01)
        return -18.5

    controller = CallModeController(
        repository=None,
        live_stream=stream,
        settings_provider=lambda: settings,
        results_dir=tmp_path,
        enable_hotkeys=False,
        ref_calculator=_slow_calc,
    )

    assert controller.session.ref_pre_db == pytest.approx(DEFAULT_FALLBACK_REF_PRE_DB)
    controller.start_call()
    assert controller.session.ref_pre_db == pytest.approx(DEFAULT_FALLBACK_REF_PRE_DB)

    release_ref = True
    deadline = time.monotonic() + 1.5
    while controller.profile.enhancer_fingerprint == "stale" and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert controller.profile.ref_pre_db == pytest.approx(-18.5)
    assert controller.session.ref_pre_db == pytest.approx(-18.5)
    controller.shutdown()


def test_controller_diagnostic_logging_and_details_toggle(qapp, tmp_path: Path) -> None:
    settings = SoundEnhancerSettings(enabled=True, volume_db=-1.0)
    stream = FakeLiveStream(settings=settings)
    stream.start()
    window = MainWindow(
        repository=None,
        audio_backend=FakeAudioBackend(),
        live_stream=stream,
        results_dir=tmp_path,
        start_view="sound_control",
        enable_tray=False,
        enable_hotkeys=False,
        initial_enhancer_state=(settings, True, None),
    )

    controller = window.call_controller
    assert controller.profile.diagnostics_logging_enabled is True
    window.open_details_view()
    assert window.details_view.call_logging_checkbox.isChecked() is True

    controller.start_call(source="hotkey")
    _inject_speech(stream, blocks=48, level_db=-16.0)
    controller.poll_now()
    controller.user_adjust(1.5)
    controller.remeasure()
    controller.end_call(immediate=True, reason="overlay_close")

    log_files = sorted((tmp_path / CALL_LOGS_SUBDIR).glob("call_log_*.jsonl"))
    assert len(log_files) == 1
    events = [
        json.loads(line)
        for line in log_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    names = [e["event"] for e in events]
    assert "call_start" in names
    assert "sample" in names
    assert "user_adjust" in names
    assert "remeasure" in names
    assert names[-1] == "call_end"
    assert events[0]["source"] == "hotkey"
    assert events[-1]["reason"] == "overlay_close"

    # Toggle logging off from DetailsView and confirm persistence + silence
    count_before = len(events)
    window.details_view.call_logging_checkbox.setChecked(False)
    saved_profile = CallAutoLevelProfile.model_validate_json(
        (tmp_path / CALL_AUTO_LEVEL_FILENAME).read_text(encoding="utf-8")
    )
    assert saved_profile.diagnostics_logging_enabled is False
    controller.start_call(source="manual")
    controller.user_adjust(1.5)
    controller.end_call(immediate=True, reason="manual")
    events_after = [
        json.loads(line)
        for line in log_files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events_after) == count_before

    window.quit_application()
