import ctypes
import sys
import wave
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from test_logging_gui import _paths

from voice_subtitle_translator.gui.main_window import MainWindow
from voice_subtitle_translator.gui.player import MpvPlayerWidget


def _audio(path):
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(b"\0\0" * 32000)


def _exclusive_access(path):
    if sys.platform != "win32":
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
        ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
    ]
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return False
    kernel.CloseHandle(handle)
    return True


@pytest.mark.parametrize("force", [False, True])
def test_player_releases_real_file_and_can_reload(qtbot, tmp_path, force):
    media = tmp_path / "试听.wav"
    _audio(media)
    player = MpvPlayerWidget()
    qtbot.addWidget(player)
    player.show()
    player.initialize(tmp_path / "absent.dll")
    player.load(media)
    qtbot.waitUntil(lambda: player._qt_player.duration() > 0)
    player._qt_player.play()
    player.unload(force=force)
    qtbot.waitUntil(lambda: _exclusive_access(media))
    renamed = media.rename(tmp_path / "已释放.wav")
    assert player.loaded_media is None
    player.load(renamed)
    qtbot.waitUntil(lambda: player._qt_player.duration() > 0)
    assert player.loaded_media == renamed.resolve()
    player.close()
    qtbot.waitUntil(lambda: _exclusive_access(renamed))


def test_task_load_is_lazy_and_finish_unloads_preview(qtbot, tmp_path):
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "节目.wav"
    _audio(media)
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    assert window._load_media_project(media)
    assert window.player.loaded_media is None
    window._open_task_media(window.task_items[media.resolve()], 0)
    qtbot.waitUntil(lambda: window.player._qt_player.duration() > 0)
    window.current_media_path = media.resolve()
    window._finish_current_media("识别完成")
    assert window.player.loaded_media is None
    qtbot.waitUntil(lambda: _exclusive_access(media))
    qtbot.mouseClick(window.load_preview_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.player._qt_player.duration() > 0)
    qtbot.mouseClick(window.force_release_button, Qt.MouseButton.LeftButton)
    assert window.player._qt_player is None
    qtbot.waitUntil(lambda: _exclusive_access(media))
    window.close()


def test_worker_exit_resumes_queue_after_success_race(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "下一项.wav"
    _audio(media)
    window = MainWindow(paths)
    qtbot.addWidget(window)

    class FinishingThread:
        def isRunning(self):  # noqa: N802
            return True

    thread = FinishingThread()
    window.transcription_thread = thread
    window.pending_media.append(media.resolve())
    calls = []
    monkeypatch.setattr(window, "_ingest_media", calls.append)
    window._start_next_queued_media()
    assert not calls
    window._processing_thread_finished("transcription_thread", thread)
    qtbot.waitUntil(lambda: bool(calls))
    assert calls == [media.resolve()]
    window.close()


def test_mpv_unload_stops_and_force_destroys(qtbot, tmp_path):
    class Mpv:
        def __init__(self):
            self.calls = []

        def mpv_command(self, handle, arguments):
            self.calls.append((handle, arguments[0]))

        def mpv_terminate_destroy(self, handle):
            self.calls.append((handle, "destroy"))

    player = MpvPlayerWidget()
    qtbot.addWidget(player)
    backend = Mpv()
    player._mpv = backend
    player._handle = 123
    player.loaded_media = Path(tmp_path / "media.wav")
    player.unload()
    player.unload(force=True)
    assert backend.calls == [(123, b"stop"), (123, "destroy")]
    assert player._handle is None
    assert player.loaded_media is None
    player.close()
