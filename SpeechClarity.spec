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
    "pyqtgraph",
    "matplotlib",
    "PIL",
    "tkinter",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtPrintSupport",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDBus",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtLocation",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtRemoteObjects",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtStateMachine",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
]

_DROP_QT_PREFIXES = (
    "opengl32sw.dll",
    "qt6quick",
    "qt6qml",
    "qt6pdf",
    "qt6network",
    "qt6virtualkeyboard",
    "qt6test",
    "qt6opengl",
    "qtopengl",
    "qttest",
    "qtnetwork",
    "qpdf.dll",
    "qtiff.dll",
    "qwebp.dll",
    "qicns.dll",
    "qtga.dll",
    "qwbmp.dll",
    "qtvirtualkeyboardplugin.dll",
    "qtuiotouchplugin.dll",
    "qnetworklistmanager.dll",
    "qdirect2d.dll",
    "qminimal.dll",
)


def _keep_qt_entry(dest_name: str) -> bool:
    norm = dest_name.replace("\\", "/").lower()
    base = norm.rsplit("/", 1)[-1]
    if base.startswith(_DROP_QT_PREFIXES):
        return False
    if "pyside6/plugins/tls/" in norm:
        return False
    if "pyside6/translations/" in norm and base not in ("qtbase_ru.qm", "qt_ru.qm"):
        return False
    return True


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

a.binaries = [item for item in a.binaries if _keep_qt_entry(item[0])]
a.datas = [item for item in a.datas if _keep_qt_entry(item[0])]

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
