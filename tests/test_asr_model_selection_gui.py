from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QDialog, QMessageBox

from voice_subtitle_translator.domain import ProjectSettings, TaskKind, TaskStatus
from voice_subtitle_translator.gui import main_window as gui
from voice_subtitle_translator.paths import AppPaths
from voice_subtitle_translator.project import Project
from voice_subtitle_translator.settings import GlobalSettings, SettingsStore

ANIME = "anime-whisper-ct2-fp16"
QWEN = "qwen3-asr-ja-anime"
VAD = "silero-vad-v6"


@pytest.fixture
def prior_qwen_project(qtbot, tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    paths = AppPaths(
        root=tmp_path, data=data, config=data / "config", models=data / "models",
        cache=data / "cache", logs=data / "logs", temp=data / "temp",
        gpu_runtime=data / "gpu-runtime",
    )
    paths.ensure()
    SettingsStore(paths).save(GlobalSettings(asr_model=ANIME))
    media = tmp_path / "existing.wav"
    media.write_bytes(b"media fixture; the worker is not run")

    window = gui.MainWindow(paths)
    qtbot.addWidget(window)
    with Project.create_state(
        window._internal_state_path(media), ProjectSettings(asr_model=QWEN)
    ) as old_project:
        old_project.set_media(media)
        task = old_project.create_task(
            TaskKind.TRANSCRIBE, total_batches=1, payload={"model_id": QWEN}
        )
        old_project.set_task_status(task, TaskStatus.COMPLETED)
    monkeypatch.setattr(QMessageBox, "critical", Mock(side_effect=AssertionError))
    assert window._load_media_project(media)
    assert window.project.get_settings().asr_model == QWEN
    assert window.global_settings.asr_model == ANIME
    yield window
    window.close()


def _model_manager(monkeypatch, *, installed):
    manager = Mock()
    manager.models = {
        model: SimpleNamespace(descriptor=SimpleNamespace(id=model))
        for model in (QWEN, ANIME)
    }
    manager.is_runnable_asr.side_effect = manager.models.__contains__
    manager.is_installed.side_effect = installed.__contains__
    monkeypatch.setattr(gui, "ModelManager", Mock(return_value=manager))


def test_existing_media_uses_applied_global_model_without_rewriting_history(
    prior_qwen_project, monkeypatch
):
    window = prior_qwen_project
    _model_manager(monkeypatch, installed={QWEN, ANIME, VAD})
    thread = Mock()
    thread.isRunning.return_value = False
    factory = Mock(return_value=thread)
    qwen_runtime = Mock()
    monkeypatch.setattr(gui, "TranscriptionThread", factory)
    monkeypatch.setattr(gui, "Qwen3ASRRuntime", qwen_runtime)

    window.transcribe_media(automatic=True, prepare_emotion=False)

    assert factory.call_args.kwargs["model_id"] == ANIME
    assert factory.call_args.kwargs["compute_type"] == "int8"
    qwen_runtime.assert_not_called()
    thread.start.assert_called_once()
    assert window.project.get_settings().asr_model == ANIME
    assert window.project.latest_transcription_model() == QWEN


def test_missing_applied_model_does_not_fall_back_to_installed_qwen(
    prior_qwen_project, monkeypatch
):
    window = prior_qwen_project
    _model_manager(monkeypatch, installed={QWEN, VAD})
    manager_dialog = Mock()
    factory = Mock()
    info = Mock()
    monkeypatch.setattr(window, "show_model_manager", manager_dialog)
    monkeypatch.setattr(gui, "TranscriptionThread", factory)
    monkeypatch.setattr(QMessageBox, "information", info)

    window.transcribe_media(automatic=True, prepare_emotion=False)

    manager_dialog.assert_called_once()
    assert ANIME in info.call_args.args[2]
    factory.assert_not_called()
    assert window.global_settings.asr_model == ANIME
    assert window.project.get_settings().asr_model == QWEN
    assert window.project.latest_transcription_model() == QWEN


def test_model_manager_starts_from_global_selection_not_old_project(
    prior_qwen_project, monkeypatch
):
    window = prior_qwen_project
    dialog = Mock()
    dialog.DialogCode = QDialog.DialogCode
    dialog.exec.return_value = QDialog.DialogCode.Rejected
    factory = Mock(return_value=dialog)
    monkeypatch.setattr(gui, "ModelManagerDialog", factory)

    window.show_model_manager()

    assert factory.call_args.kwargs["selected_model_id"] == ANIME
    assert window.global_settings.asr_model == ANIME
    assert window.project.latest_transcription_model() == QWEN
