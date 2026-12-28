# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building dist/SpeechClarity/SpeechClarity.exe."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve()

hiddenimports = [
    *collect_submodules("speechclarity"),
    "scipy.signal",
    "scipy.special._ufuncs",
]

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "sympy",
    "networkx",
    "pytest",
    "ruff",
    "edge_tts",
    "aiohttp",
    "imageio_ffmpeg",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
]

a = Analysis(
    [str(PROJECT_ROOT / "src" / "speechclarity" / "ui" / "main.py")],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=[],
    datas=[
        (str(PROJECT_ROOT / "dataset"), "dataset"),
        (str(PROJECT_ROOT / "src" / "speechclarity" / "ui" / "assets"), "speechclarity/ui/assets"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SpeechClarity",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SpeechClarity",
)
