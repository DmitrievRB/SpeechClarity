"""Offscreen unit tests for CallAutoLevelOverlay."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QEnterEvent, QMouseEvent, QWheelEvent

from speechclarity.core.call_auto_level import TrimUpdate
from speechclarity.ui.call_overlay import COLLAPSE_DELAY_MS, CallAutoLevelOverlay
from speechclarity.ui.main import create_application


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


def _make_update(
    *,
    phase: str = "listening",
    trim_db: float = 0.0,
    active_sec: float = 1.0,
    confidence: float = 0.6,
    is_speech_now: bool = True,
    active_level_db: float | None = -20.0,
    limit_reason=None,
    message_key: str | None = None,
    user_override: bool = False,
) -> TrimUpdate:
    return TrimUpdate(
        phase=phase,  # type: ignore[arg-type]
        target_trim_db=trim_db,
        ideal_trim_db=trim_db,
        active_sec=active_sec,
        wall_sec=active_sec,
        confidence=confidence,
        is_speech_now=is_speech_now,
        active_level_db=active_level_db,
        post_noise_db=-62.0,
        peak_p99_db=-6.0,
        limit_reason=limit_reason,
        message_key=message_key,
        user_override=user_override,
    )


def test_overlay_flags_and_no_focus(qapp) -> None:
    overlay = CallAutoLevelOverlay()
    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.Tool
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating) is True
    assert overlay.focusPolicy() == Qt.FocusPolicy.NoFocus
    for btn in (
        overlay.quieter_button,
        overlay.louder_button,
        overlay.remeasure_button,
        overlay.captions_button,
        overlay.close_button,
        overlay.enable_processing_button,
    ):
        assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus
    overlay.close()


def test_overlay_statuses_trim_tooltip_and_buttons(qapp) -> None:
    overlay = CallAutoLevelOverlay()
    adjusts: list[float] = []
    remeasures = 0
    captions = 0
    closes = 0
    enables = 0
    overlay.adjust_requested.connect(adjusts.append)
    overlay.remeasure_requested.connect(lambda: nonlocal_inc("r"))
    overlay.captions_requested.connect(lambda: nonlocal_inc("cap"))
    overlay.close_requested.connect(lambda: nonlocal_inc("c"))
    overlay.enable_processing_requested.connect(lambda: nonlocal_inc("e"))

    def nonlocal_inc(kind: str) -> None:
        nonlocal remeasures, captions, closes, enables
        if kind == "r":
            remeasures += 1
        elif kind == "cap":
            captions += 1
        elif kind == "c":
            closes += 1
        elif kind == "e":
            enables += 1

    overlay.apply_update(_make_update(phase="listening", active_sec=0.0, trim_db=0.0))
    assert "Жду голос собеседника" in overlay.status_label.text()

    overlay.apply_update(_make_update(phase="listening", active_sec=1.0, trim_db=0.0))
    assert "Слушаю собеседника" in overlay.status_label.text()
    assert overlay.trim_label.text() == "+0.0 дБ"
    assert overlay.lamp.is_lit is True

    overlay.apply_update(_make_update(phase="provisional", trim_db=3.5))
    assert "Подстраиваю громкость" in overlay.status_label.text()
    assert overlay.trim_label.text() == "+3.5 дБ"

    overlay.apply_update(
        _make_update(
            phase="locked",
            trim_db=-1.5,
            limit_reason="peak",
            user_override=True,
        ),
        base_volume_db=-2.0,
        detected_app="Zoom",
    )
    assert "Громкость подобрана" in overlay.status_label.text()
    assert overlay.trim_label.text() == "-1.5 дБ"
    tip = overlay.trim_label.toolTip()
    assert "Приложение: Zoom" in tip
    assert "ограничено по пику" in tip
    assert "Зафиксировано вручную" in tip
    assert "-3.5 дБ" in tip

    overlay.apply_update(_make_update(phase="locked", message_key="unrecognized"))
    assert "Речь не распознана" in overlay.status_label.text()

    overlay.quieter_button.click()
    overlay.louder_button.click()
    assert adjusts == [-1.5, 1.5]

    up = QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    down = QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    overlay.wheelEvent(up)
    overlay.wheelEvent(down)
    assert adjusts == [-1.5, 1.5, 1.5, -1.5]

    overlay.remeasure_button.click()
    overlay.captions_button.click()
    overlay.close_button.click()
    assert remeasures == 1
    assert captions == 1
    assert closes == 1

    overlay.set_processing_enabled(False)
    assert overlay.disabled_banner.isHidden() is False
    assert overlay.quieter_button.isEnabled() is False
    overlay.enable_processing_button.click()
    assert enables == 1
    overlay.close()


def test_overlay_auto_collapse_hover_and_drag(qapp) -> None:
    overlay = CallAutoLevelOverlay()
    overlay.show()
    positions: list[tuple[int, int]] = []
    overlay.position_changed.connect(lambda x, y: positions.append((x, y)))

    overlay.apply_update(_make_update(phase="locked", trim_db=2.0))
    assert overlay._collapse_timer.interval() == COLLAPSE_DELAY_MS
    assert overlay._collapse_timer.isActive() is True

    # Hover pauses auto-collapse
    overlay.enterEvent(QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
    assert overlay._collapse_timer.isActive() is False
    overlay._on_collapse_timeout()
    assert overlay.is_collapsed is False

    # Leaving restarts timer; timeout collapses to pill
    overlay.leaveEvent(QEvent(QEvent.Type.Leave))
    assert overlay._collapse_timer.isActive() is True
    overlay._on_collapse_timeout()
    assert overlay.is_collapsed is True
    assert overlay.pill_container.isHidden() is False
    assert overlay.full_container.isHidden() is True
    assert overlay.pill_trim_label.text() == "+2.0 дБ"

    # Returning to listening expands automatically
    overlay.apply_update(_make_update(phase="listening", trim_db=2.0))
    assert overlay.is_collapsed is False

    # Dragging emits position_changed
    start_global = QPointF(overlay.pos().x() + 10, overlay.pos().y() + 10)
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(10, 10),
        start_global,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(10, 10),
        start_global + QPointF(40, 30),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(10, 10),
        start_global + QPointF(40, 30),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    overlay.mousePressEvent(press)
    overlay.mouseMoveEvent(move)
    overlay.mouseReleaseEvent(release)
    assert len(positions) == 1

    # Restoring absurd offscreen coords clamps inside available screen geometry
    overlay.restore_position((-5000, -5000))
    assert overlay.pos().x() >= 0 or overlay.pos().y() >= 0
    overlay.close()
