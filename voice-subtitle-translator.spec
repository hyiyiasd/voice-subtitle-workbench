from pathlib import Path

root = Path(SPECPATH)

a = Analysis(
    [str(root / "src" / "voice_subtitle_translator" / "gui" / "app.py")],
    pathex=[str(root / "src")],
    datas=[
        (str(root / "models" / "manifest.json"), "models"),
        (str(root / "assets" / "app_icon.ico"), "assets"),
        (str(root / "scripts" / "index_tts_bridge.py"), "scripts"),
        (str(root / "scripts" / "qwen3_asr_worker.py"), "scripts"),
        (str(root / "scripts" / "install_qwen3_asr.ps1"), "scripts"),
        (str(root / "src" / "voice_subtitle_translator" / "qwen3_alignment.py"), "scripts"),
        (str(root / "src" / "voice_subtitle_translator" / "qwen3_chunking.py"), "scripts"),
        (str(root / "src" / "voice_subtitle_translator" / "ipc.py"), "scripts"),
        (str(root / "THIRD_PARTY_NOTICES.md"), "."),
        (str(root / "LICENSE"), "."),
    ],
    hiddenimports=[
        "keyring.backends.Windows",
        "py7zr",
        "voice_subtitle_translator.worker",
    ],
)
# Qt 6 uses the Windows ICU compatibility DLLs. Some build environments put
# Poppler's ICU 78 directory on PATH; PyInstaller then collects its incompatible
# icuuc.dll beside the application and QtCore fails with WinError 127. Let
# Windows resolve its own ICU DLLs instead of bundling the accidental copies.
conflicting_icu_dlls = {"icuuc.dll", "icudt78.dll"}
a.binaries = [
    entry for entry in a.binaries if Path(entry[0]).name.casefold() not in conflicting_icu_dlls
]
pyz = PYZ(a.pure)
gui_exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Voice Subtitle Workbench",
    icon=str(root / "assets" / "app_icon.ico"),
    console=False,
)
cli_exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="vst-cli",
    console=True,
)
coll = COLLECT(
    gui_exe,
    cli_exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="voice-subtitle-translator",
)
