"""Offscreen PySide6 tests for the 4-step Sound Enhancer tuning wizard."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.config import DATASET_DIR, DEFAULT_BANDS_HZ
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


def test_wizard_full_4_step_flow_rms_rules_and_apply(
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

    # Step 1: embedded TestView abort safety + completion updates L/R EQ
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
    assert wizard.settings.measured_eq_db == {
        "left": dict(wizard.settings.eq_left_db),
        "right": dict(wizard.settings.eq_right_db),
    }
    assert wizard.eq_step.eq_table.rowCount() == 6

    # Step 2: Clarity with honest RMS matching
    wizard.next_button.click()
    assert wizard.current_step() == 1
    assert wizard.clarity_step.match_rms is True
    wizard.clarity_step.set_value(7.0, emit=True)
    assert wizard.settings.clarity == pytest.approx(7.0)
    assert wizard.settings.measured_clarity == pytest.approx(7.0)

    wizard.clarity_step.set_correction_enabled(False)
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_before = backend.played[-1].audio
    wizard.clarity_step.set_correction_enabled(True)
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_after = backend.played[-1].audio
    assert not np.allclose(clarity_before, clarity_after)
    assert compute_rms(clarity_after) == pytest.approx(compute_rms(clarity_before), rel=0.05)
    assert float(np.max(np.abs(clarity_after))) <= 1.0

    # Step 3: Dynamic Boost with honest RMS matching
    wizard.next_button.click()
    assert wizard.current_step() == 2
    assert wizard.dynamic_step.match_rms is True
    wizard.dynamic_step.set_value(8.0, emit=True)
    assert wizard.settings.dynamic_boost == pytest.approx(8.0)
    assert wizard.settings.measured_dynamic_boost == pytest.approx(8.0)

    wizard.dynamic_step.set_correction_enabled(False)
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_before = backend.played[-1].audio
    wizard.dynamic_step.set_correction_enabled(True)
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_after = backend.played[-1].audio
    assert not np.allclose(dyn_before, dyn_after)
    assert compute_rms(dyn_after) == pytest.approx(compute_rms(dyn_before), rel=0.05)
    assert float(np.max(np.abs(dyn_after))) <= 1.0

    # Step 4: Volume (-18..+12 dB) WITHOUT RMS matching + male/female comparison
    wizard.next_button.click()
    assert wizard.current_step() == 3
    assert wizard.volume_step.match_rms is False
    assert wizard.volume_step.value() == pytest.approx(0.0)
    assert not wizard.apply_button.isHidden()
    assert wizard.next_button.isHidden()

    # Cycle both female and male phrases and verify counts
    assert wizard.volume_step.select_next_by_gender("female") is True
    wizard.volume_step.set_value(6.0, emit=True)
    wizard.volume_step.set_correction_enabled(False)
    assert wizard.volume_step.play_preview(blocking=False) is True
    vol_before = backend.played[-1].audio
    wizard.volume_step.set_correction_enabled(True)
    assert wizard.volume_step.play_preview(blocking=False) is True
    vol_loud = backend.played[-1].audio
    assert compute_rms(vol_loud) > compute_rms(vol_before) * 1.5
    assert float(np.max(np.abs(vol_loud))) <= 1.0

    wizard.volume_step.set_value(-12.0, emit=True)
    assert wizard.volume_step.play_preview(blocking=False) is True
    vol_quiet = backend.played[-1].audio
    assert compute_rms(vol_quiet) < compute_rms(vol_before) * 0.5

    assert wizard.volume_step.select_next_by_gender("male") is True
    assert wizard.volume_step.play_preview(blocking=False) is True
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
    assert loaded.eq_left_db[4000] == pytest.approx(6.5)
    assert loaded.eq_right_db[4000] == pytest.approx(3.5)
    assert loaded.clarity == pytest.approx(7.0)
    assert loaded.dynamic_boost == pytest.approx(8.0)
    assert loaded.volume_db == pytest.approx(3.5)
    assert loaded.measured_eq_db == {
        "left": dict(loaded.eq_left_db),
        "right": dict(loaded.eq_right_db),
    }
    assert loaded.measured_clarity == pytest.approx(7.0)
    assert loaded.measured_dynamic_boost == pytest.approx(8.0)
    assert loaded.measured_volume_db == pytest.approx(3.5)

    assert len(applied_events) == 1
    assert applied_events[0].model_dump() == loaded.model_dump()
    assert len(live_stream.settings_history) == 1
    assert live_stream.settings_history[0].model_dump() == loaded.model_dump()


def test_wizard_skip_step1_and_rerun_eq_preserves_other_sliders(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    wizard = TuningWizardView(repo, backend, results_dir=tmp_path)

    wizard.go_to_step(1)
    wizard.clarity_step.set_value(4.5, emit=True)
    wizard.go_to_step(2)
    wizard.dynamic_step.set_value(3.0, emit=True)
    wizard.go_to_step(3)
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
    flat_wizard.go_to_step(3)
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

    window.wizard_view.go_to_step(3)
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

    # Step 2 (Clarity=0): "До" and "После" both contain Step 1 EQ and match identically.
    wizard.go_to_step(1)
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

    # Raising Clarity=8 changes "После" vs "До" with matched RMS.
    wizard.clarity_step.set_value(8.0, emit=True)
    assert wizard.clarity_step.play_preview(blocking=False) is True
    clarity_boost_after = backend.played[-1].audio
    assert not np.allclose(clarity_before, clarity_boost_after)
    assert compute_rms(clarity_boost_after) == pytest.approx(
        compute_rms(clarity_before), rel=0.05
    )

    # Step 3 (Dynamic Boost=0, Clarity=8): "До" equals EQ + Clarity, same as "После".
    wizard.go_to_step(2)
    wizard.dynamic_step.set_value(0.0, emit=True)
    wizard.dynamic_step.set_correction_enabled(False)
    assert wizard.dynamic_step.slider.isEnabled() is False
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_before = backend.played[-1].audio
    assert np.allclose(dyn_before, clarity_boost_after)

    wizard.dynamic_step.set_correction_enabled(True)
    assert wizard.dynamic_step.slider.isEnabled() is True
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_zero_after = backend.played[-1].audio
    assert np.allclose(dyn_before, dyn_zero_after)

    # Raising Dynamic Boost=8 changes "После" vs "До" with matched RMS.
    wizard.dynamic_step.set_value(8.0, emit=True)
    assert wizard.dynamic_step.play_preview(blocking=False) is True
    dyn_boost_after = backend.played[-1].audio
    assert not np.allclose(dyn_before, dyn_boost_after)
    assert compute_rms(dyn_boost_after) == pytest.approx(compute_rms(dyn_before), rel=0.05)
