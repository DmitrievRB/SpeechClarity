"""Offscreen PySide6 tests for the 5-step Sound Enhancer tuning wizard."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import signal as sp_signal

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ, SAMPLE_RATE_HZ
from speechclarity.core.speech_tuning_session import SpeechTuningConfig
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import (
    BandResult,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
    SoundEnhancerSettings,
)
from speechclarity.dsp import compute_rms
from speechclarity.ui.main import MainWindow, create_application
from speechclarity.ui.wizard_view import TuningWizardView


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _asymmetric_profile() -> HearingProfile:
    left_gains = {500: -1.0, 1000: 0.0, 2000: 2.5, 3000: 4.0, 4000: 6.5, 6000: 8.0}
    right_gains = {500: 0.5, 1000: 1.0, 2000: 1.5, 3000: 2.0, 4000: 3.5, 6000: 5.0}
    bands = [
        BandResult(
            band_hz=freq,
            ear="left",
            voice_gender="combined",
            threshold_db=10.0 + left_gains[freq],
            recommended_gain_db=left_gains[freq],
        )
        for freq in DEFAULT_BANDS_HZ
    ] + [
        BandResult(
            band_hz=freq,
            ear="right",
            voice_gender="combined",
            threshold_db=10.0 + right_gains[freq],
            recommended_gain_db=right_gains[freq],
        )
        for freq in DEFAULT_BANDS_HZ
    ]
    return HearingProfile(
        timestamp=datetime(2026, 12, 24, 15, 30, tzinfo=UTC),
        headphones_model="Sony WH-1000XM5",
        settings=ProfileExportSettings(telephone_filter_300_3400hz=False, ear_mode="separate"),
        metrics=ProfileMetrics(confidence_score=1.0),
        bands=bands,
    )


def test_wizard_full_5_step_flow_honest_preview_and_apply(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    wizard = TuningWizardView(
        repo,
        backend,
        live_stream=live_stream,
        results_dir=tmp_path,
    )
    applied_events: list[SoundEnhancerSettings] = []
    wizard.settings_applied.connect(applied_events.append)

    # Step 1 (index 0): embedded TestView abort safety + completion updates L/R EQ
    assert wizard.stack.count() == 5
    assert wizard.current_step() == 0
    assert not wizard.next_button.isHidden()
    assert wizard.apply_button.isHidden()

    wizard.eq_step.set_headphones_model("Walker WBT-83")
    cfg = ToneSweepConfig(bands_hz=(1000, 4000), start_dbfs=-48.0, coarse_step_db=12.0)
    wizard.eq_step.start_test(config=cfg)
    assert wizard.eq_step.is_testing()
    wizard.eq_step.test_view.abort_button.click()
    assert not wizard.eq_step.is_testing()
    assert wizard.current_step() == 0

    wizard.eq_step.start_test(config=cfg)
    while wizard.eq_step.is_testing():
        prompt = wizard.eq_step.test_view.tone_session.current_prompt  # type: ignore[union-attr]
        assert prompt is not None
        target = -24.0 if prompt.ear == "left" and prompt.band_hz == 4000 else -36.0
        if prompt.level_dbfs >= target:
            wizard.eq_step.test_view.heard_button.click()
        else:
            wizard.eq_step.test_view.not_heard_button.click()

    assert wizard.settings.measured_eq_db is not None
    assert "Повторить" in wizard.eq_step.start_test_button.text()

    # Load full 6-band asymmetric profile to validate all 6 L/R bands cleanly
    profile = _asymmetric_profile()
    wizard.set_profile(profile)
    assert wizard.settings.eq_left_db[4000] == pytest.approx(6.5)
    assert wizard.settings.eq_right_db[4000] == pytest.approx(3.5)
    assert wizard.eq_step.eq_table.rowCount() == 6

    # Step 2 (index 1): Express 4-AFC sibilant tuning with replay limit & L/R refinement
    wizard.next_button.click()
    assert wizard.current_step() == 1
    tune_cfg = SpeechTuningConfig(bands_hz=(4000,), trials_per_band_per_ear=2)
    assert wizard.speech_tuning_step.start_session(config=tune_cfg, seed=7) is True
    assert wizard.speech_tuning_step.is_running()
    first_prompt = wizard.speech_tuning_step.session.current_prompt  # type: ignore[union-attr]
    assert first_prompt is not None
    visible_choices = [b for b in wizard.speech_tuning_step.choice_buttons if not b.isHidden()]
    assert 3 <= len(visible_choices) <= 4
    assert wizard.speech_tuning_step.replay_button.isEnabled() is True
    wizard.speech_tuning_step.replay_button.click()
    assert wizard.speech_tuning_step.replay_button.isEnabled() is False
    assert wizard.speech_tuning_step.replay_current(blocking=False) is False

    while wizard.speech_tuning_step.is_running():
        prompt = wizard.speech_tuning_step.session.current_prompt  # type: ignore[union-attr]
        assert prompt is not None
        if prompt.ear == "left":
            wizard.speech_tuning_step.unheard_button.click()
        else:
            wizard.speech_tuning_step.submit_response(prompt.target_text)

    report = wizard.speech_tuning_step.last_report
    assert report is not None
    assert wizard.speech_tuning_step.report_table.rowCount() == 2
    assert wizard.settings.eq_left_db[4000] == pytest.approx(8.5)
    assert wizard.settings.eq_right_db[4000] == pytest.approx(3.5)
    assert "Повторить" in wizard.speech_tuning_step.start_button.text()

    # Step 3 (index 2): Clarity with midband match, sibilants, and instant preview restart
    wizard.next_button.click()
    assert wizard.current_step() == 2
    assert wizard.clarity_step.match_mode == "midband"
    clarity_items = [
        wizard.clarity_step.preview_combo.itemText(i)
        for i in range(wizard.clarity_step.preview_combo.count())
    ]
    assert any("Гц]" in text for text in clarity_items)
    wizard.clarity_step.set_value(8.0, emit=True)
    assert wizard.settings.clarity == pytest.approx(8.0)

    wizard.clarity_step.set_correction_enabled(False)
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_before = backend.played[-1].audio
    played_before_toggle = len(backend.played)
    # Toggling After while preview is active restarts playback immediately.
    wizard.clarity_step.set_correction_enabled(True)
    assert len(backend.played) == played_before_toggle + 1
    clarity_after = backend.played[-1].audio
    assert clarity_after.ndim == 2 and clarity_after.shape[1] == 2
    assert not np.allclose(clarity_after[:, 0], clarity_after[:, 1])

    mid_bp = sp_signal.butter(4, [300.0, 2000.0], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    hf_hp = sp_signal.butter(4, 2500.0, btype="highpass", fs=SAMPLE_RATE_HZ, output="sos")
    before_mid = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(clarity_before, axis=1)))
    after_mid = compute_rms(sp_signal.sosfilt(mid_bp, np.mean(clarity_after, axis=1)))
    before_hf = compute_rms(sp_signal.sosfilt(hf_hp, np.mean(clarity_before, axis=1)))
    after_hf = compute_rms(sp_signal.sosfilt(hf_hp, np.mean(clarity_after, axis=1)))
    assert after_mid == pytest.approx(before_mid, rel=0.05)
    assert after_hf > before_hf * 1.35
    assert float(np.max(np.abs(clarity_after))) <= 1.0

    # Releasing slider restarts preview immediately too.
    played_before_release = len(backend.played)
    wizard.clarity_step.slider.sliderReleased.emit()
    assert len(backend.played) == played_before_release + 1

    # Step 4 (index 3): Dynamic Boost with peak_loud match and dynamic loud->quiet stimulus
    wizard.next_button.click()
    assert wizard.current_step() == 3
    assert wizard.dynamic_step.match_mode == "peak_loud"
    wizard.dynamic_step.set_value(8.0, emit=True)
    assert wizard.settings.dynamic_boost == pytest.approx(8.0)

    wizard.dynamic_step.set_correction_enabled(False)
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_before = backend.played[-1].audio
    raw_id = wizard.dynamic_step.preview_combo.currentData()
    raw_len = repo.load_audio(str(raw_id)).size
    assert dyn_before.shape[0] > raw_len * 2

    wizard.dynamic_step.set_correction_enabled(True)
    dyn_after = backend.played[-1].audio
    assert dyn_after.ndim == 2 and dyn_after.shape[1] == 2
    assert not np.allclose(dyn_after[:, 0], dyn_after[:, 1])
    quiet_start = dyn_before.shape[0] - raw_len
    assert compute_rms(dyn_after[quiet_start:]) > compute_rms(dyn_before[quiet_start:]) * 1.4
    assert float(np.max(np.abs(dyn_after))) <= 1.0

    # Step 5 (index 4): Volume (-18..+12 dB) WITHOUT matching + male/female comparison
    wizard.next_button.click()
    assert wizard.current_step() == 4
    assert wizard.volume_step.match_mode == "none"
    assert wizard.volume_step.match_rms is False
    assert wizard.volume_step.value() == pytest.approx(0.0)
    assert not wizard.apply_button.isHidden()
    assert wizard.next_button.isHidden()

    assert wizard.volume_step.select_next_by_gender("female") is True
    wizard.volume_step.set_value(6.0, emit=True)
    wizard.volume_step.set_correction_enabled(False)
    assert wizard.volume_step.play_preview(blocking=False) is True
    vol_before = backend.played[-1].audio
    wizard.volume_step.set_correction_enabled(True)
    vol_loud = backend.played[-1].audio
    assert compute_rms(vol_loud) > compute_rms(vol_before) * 1.5
    assert float(np.max(np.abs(vol_loud))) <= 1.0

    wizard.volume_step.set_value(-12.0, emit=True)
    vol_quiet = backend.played[-1].audio
    assert compute_rms(vol_quiet) < compute_rms(vol_before) * 0.5

    assert wizard.volume_step.select_next_by_gender("male") is True
    counts = wizard.volume_step.listened_gender_counts()
    assert counts["female"] >= 1
    assert counts["male"] >= 1

    # Restore target volume and click Apply
    wizard.volume_step.set_value(3.5, emit=True)
    wizard.apply_button.click()

    expected_path = tmp_path / "active_enhancer.json"
    assert expected_path.exists()
    loaded = SoundEnhancerSettings.load_json(expected_path)
    assert loaded.enabled is True
    assert loaded.headphones_model == "Sony WH-1000XM5"
    assert loaded.eq_left_db[4000] == pytest.approx(8.5)
    assert loaded.eq_right_db[4000] == pytest.approx(3.5)
    assert loaded.clarity == pytest.approx(8.0)
    assert loaded.dynamic_boost == pytest.approx(8.0)
    assert loaded.volume_db == pytest.approx(3.5)
    assert loaded.measured_eq_db == {
        "left": dict(loaded.eq_left_db),
        "right": dict(loaded.eq_right_db),
    }
    assert loaded.measured_clarity == pytest.approx(8.0)
    assert loaded.measured_dynamic_boost == pytest.approx(8.0)
    assert loaded.measured_volume_db == pytest.approx(3.5)

    assert len(applied_events) == 1
    assert applied_events[0].model_dump() == loaded.model_dump()
    assert len(live_stream.settings_history) == 1
    assert live_stream.settings_history[0].model_dump() == loaded.model_dump()


def test_wizard_skip_speech_tuning_preserves_draft_eq_and_handles_missing_repo(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    wizard = TuningWizardView(repo, backend, results_dir=tmp_path)
    wizard.set_profile(_asymmetric_profile())

    wizard.go_to_step(1)
    assert wizard.current_step() == 1
    wizard.speech_tuning_step.skip_button.click()
    assert wizard.current_step() == 2
    assert wizard.settings.eq_left_db[4000] == pytest.approx(6.5)
    assert wizard.settings.eq_right_db[4000] == pytest.approx(3.5)

    # Abort inside Step 2 leaves draft EQ untouched.
    wizard.go_to_step(1)
    cfg = SpeechTuningConfig(bands_hz=(4000,), trials_per_band_per_ear=1)
    assert wizard.speech_tuning_step.start_session(config=cfg) is True
    wizard.speech_tuning_step.abort_button.click()
    assert not wizard.speech_tuning_step.is_running()
    assert wizard.settings.eq_left_db[4000] == pytest.approx(6.5)

    # Missing repository disables Start but keeps Skip working.
    no_repo_wizard = TuningWizardView(None, backend, results_dir=tmp_path / "norepo")
    no_repo_wizard.go_to_step(1)
    assert no_repo_wizard.speech_tuning_step.start_button.isEnabled() is False
    no_repo_wizard.speech_tuning_step.skip_button.click()
    assert no_repo_wizard.current_step() == 2


def test_wizard_skip_step1_and_rerun_eq_preserves_other_sliders(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    wizard = TuningWizardView(repo, backend, results_dir=tmp_path)

    wizard.go_to_step(2)
    wizard.clarity_step.set_value(4.5, emit=True)
    wizard.go_to_step(3)
    wizard.dynamic_step.set_value(3.0, emit=True)
    wizard.go_to_step(4)
    wizard.volume_step.set_value(-2.5, emit=True)

    # Re-applying EQ via set_profile preserves tuned Clarity/Dynamic/Volume
    wizard.set_profile(_asymmetric_profile())
    assert wizard.clarity_step.value() == pytest.approx(4.5)
    assert wizard.dynamic_step.value() == pytest.approx(3.0)
    assert wizard.volume_step.value() == pytest.approx(-2.5)
    assert wizard.settings.clarity == pytest.approx(4.5)

    # Also test applying flat settings directly fills all measured_* fields
    flat_wizard = TuningWizardView(
        repo,
        backend,
        results_dir=tmp_path / "flat",
    )
    flat_wizard.go_to_step(4)
    saved = flat_wizard.apply_settings()
    assert saved.enabled is True
    assert saved.measured_eq_db is not None
    assert saved.measured_clarity == 0.0
    assert saved.measured_dynamic_boost == 0.0
    assert saved.measured_volume_db == 0.0
    assert (tmp_path / "flat" / "active_enhancer.json").exists()


def test_main_window_wizard_integration_preserves_legacy_flow(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    window = MainWindow(
        repository=repo,
        audio_backend=backend,
        live_stream=live_stream,
        results_dir=tmp_path,
    )

    profile = _asymmetric_profile()
    window._on_test_completed(profile)
    assert window.stack.currentWidget() is window.report_view

    window.open_wizard_button.click()
    assert window.stack.currentWidget() is window.wizard_view
    assert window.wizard_view.settings.eq_left_db[6000] == pytest.approx(8.0)

    window.wizard_view.go_to_step(4)
    window.wizard_view.apply_button.click()
    assert window.active_enhancer_settings is not None
    assert window.active_enhancer_settings.enabled is True
    assert len(live_stream.settings_history) == 1
    assert (tmp_path / "active_enhancer.json").exists()

    window.wizard_view.home_button.click()
    assert window.stack.currentWidget() is window.report_view
    window.close()


def test_wizard_steps_use_cumulative_before_baseline_and_lock_slider_in_before_mode(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    wizard = TuningWizardView(repo, backend, results_dir=tmp_path)
    wizard.set_profile(_asymmetric_profile())

    # Step 3 (Clarity=0): "До" and "После" both contain Step 1 EQ and match identically.
    wizard.go_to_step(2)
    wizard.clarity_step.set_value(0.0, emit=True)
    wizard.clarity_step.set_correction_enabled(False)
    assert wizard.clarity_step.slider.isEnabled() is False
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_before = backend.played[-1].audio

    wizard.clarity_step.set_correction_enabled(True)
    assert wizard.clarity_step.slider.isEnabled() is True
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_zero_after = backend.played[-1].audio
    assert np.allclose(clarity_before, clarity_zero_after)

    # Raising Clarity=8 boosts HF while keeping midband matched.
    wizard.clarity_step.set_value(8.0, emit=True)
    clarity_boost_after = backend.played[-1].audio
    assert not np.allclose(clarity_before, clarity_boost_after)
    mid_bp = sp_signal.butter(4, [300.0, 2000.0], btype="bandpass", fs=SAMPLE_RATE_HZ, output="sos")
    assert compute_rms(
        sp_signal.sosfilt(mid_bp, np.mean(clarity_boost_after, axis=1))
    ) == pytest.approx(
        compute_rms(sp_signal.sosfilt(mid_bp, np.mean(clarity_before, axis=1))), rel=0.05
    )

    # Step 4 (Dynamic Boost=0, Clarity=8): "До" equals EQ + Clarity, same as "После".
    wizard.go_to_step(3)
    wizard.dynamic_step.set_value(0.0, emit=True)
    wizard.dynamic_step.set_correction_enabled(False)
    assert wizard.dynamic_step.slider.isEnabled() is False
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_before = backend.played[-1].audio

    wizard.dynamic_step.set_correction_enabled(True)
    assert wizard.dynamic_step.slider.isEnabled() is True
    dyn_zero_after = backend.played[-1].audio
    assert np.allclose(dyn_before, dyn_zero_after)

    # Raising Dynamic Boost=8 lifts the quiet tail of the dynamic stimulus.
    wizard.dynamic_step.set_value(8.0, emit=True)
    dyn_boost_after = backend.played[-1].audio
    assert not np.allclose(dyn_before, dyn_boost_after)
    raw_len = repo.load_audio(str(wizard.dynamic_step.preview_combo.currentData())).size
    quiet_start = dyn_before.shape[0] - raw_len
    assert compute_rms(dyn_boost_after[quiet_start:]) > (
        compute_rms(dyn_before[quiet_start:]) * 1.4
    )
