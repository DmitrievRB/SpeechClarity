"""Log-frequency speech audiogram widget built on pyqtgraph."""

from __future__ import annotations

import math

import pyqtgraph as pg

from speechclarity.domain.models import HearingProfile

AUDIOGRAM_TICKS: tuple[tuple[int, str], ...] = (
    (250, "250"),
    (500, "500"),
    (1000, "1k"),
    (2000, "2k"),
    (3000, "3k"),
    (4000, "4k"),
    (6000, "6k"),
    (8000, "8k"),
)

CURVE_STYLES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("left", "combined"): ("Левое ухо", "#3b82f6", "o"),
    ("right", "combined"): ("Правое ухо", "#ef4444", "s"),
    ("left", "female"): ("Левое (жен.)", "#60a5fa", "o"),
    ("left", "male"): ("Левое (муж.)", "#1d4ed8", "t"),
    ("right", "female"): ("Правое (жен.)", "#f87171", "s"),
    ("right", "male"): ("Правое (муж.)", "#b91c1c", "d"),
}


class AudiogramWidget(pg.PlotWidget):
    """Speech audiogram chart (250 Hz - 8 kHz log X, threshold or recommended EQ dB)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.setMinimumHeight(230)
        self.setBackground("#18181b")
        self.showGrid(x=True, y=True, alpha=0.25)
        self.setLogMode(x=True, y=False)
        self.setLabel("bottom", "Частота", units="Гц")
        self.setLabel("left", "Порог различения", units="дБ")
        self.setXRange(math.log10(250.0), math.log10(8000.0), padding=0.04)
        self.getAxis("bottom").setTicks(
            [[(math.log10(freq), label) for freq, label in AUDIOGRAM_TICKS]]
        )
        self.addLegend(offset=(10, 10))

    def plot_profile(self, profile: HearingProfile | None, *, use_gain: bool = False) -> None:
        """Render HearingProfile bands as per-ear/voice curves."""
        self.clear()
        if profile is None or not profile.bands:
            return
        self.setLabel("left", "Рекомендуемый EQ" if use_gain else "Порог различения", units="дБ")

        grouped: dict[tuple[str, str], list[tuple[int, float]]] = {}
        for band in profile.bands:
            value = band.recommended_gain_db if use_gain else band.threshold_db
            grouped.setdefault((band.ear, band.voice_gender), []).append((band.band_hz, value))

        for (ear, voice), points in sorted(grouped.items()):
            points.sort(key=lambda item: item[0])
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            label, color, symbol = CURVE_STYLES.get(
                (ear, voice), (f"{ear}/{voice}", "#a1a1aa", "o")
            )
            self.plot(
                xs,
                ys,
                name=label,
                pen=pg.mkPen(color=color, width=2),
                symbol=symbol,
                symbolSize=8,
                symbolBrush=color,
            )
