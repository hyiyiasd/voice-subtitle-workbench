from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox

from voice_subtitle_translator.domain import Segment
from voice_subtitle_translator.gpu_runtime import GPURuntimeManager
from voice_subtitle_translator.gui.batch_operation_dialog import BatchOperationDialog
from voice_subtitle_translator.gui.gpu_settings_dialog import GPUSettingsDialog
from voice_subtitle_translator.gui.main_window import MainWindow, TranscriptionThread
from voice_subtitle_translator.gui.model_manager_dialog import (
    ModelManagerDialog,
    _format_size,
)
from voice_subtitle_translator.gui.translation_settings_dialog import (
    TranslationSettingsDialog,
)
from voice_subtitle_translator.gui.voice_settings_dialog import VoiceSettingsDialog
from voice_subtitle_translator.logging_utils import redact
from voice_subtitle_translator.model_manager import ModelManager
from voice_subtitle_translator.paths import AppPaths
from voice_subtitle_translator.pipeline import TranslationRunResult
from voice_subtitle_translator.project import Project, quick_file_fingerprint
from voice_subtitle_translator.settings import SettingsStore
from voice_subtitle_translator.subtitles import ExportContent, parse_srt


def _paths(root: Path) -> AppPaths:
    data = root / "data"
    return AppPaths(
        root=root,
        data=data,
        config=data / "config",
        models=data / "models",
        cache=data / "cache",
        logs=data / "logs",
        temp=data / "temp",
        gpu_runtime=data / "gpu-runtime",
    )


def test_secrets_are_redacted() -> None:
    value = redact("Authorization: Bearer secret-value api_key=abcdef sk-abcdefghijklmnop")
    assert "secret-value" not in value
    assert "abcdef" not in value
    assert "sk-abcdefghijklmnop" not in value


def test_voice_settings_exposes_coherent_phrases_without_changing_strength(qtbot, tmp_path) -> None:
    from voice_subtitle_translator.domain import DubbingSettings

    paths = _paths(tmp_path)
    paths.ensure()
    dialog = VoiceSettingsDialog(paths, DubbingSettings(emotion_strength=0.8))
    qtbot.addWidget(dialog)
    assert dialog.coherent_check.isChecked()
    assert dialog.values().coherent_phrases is True
    assert dialog.values().emotion_strength == 0.8
    assert "重新生成" in dialog.coherent_check.toolTip()
    dialog.coherent_check.setChecked(False)
    assert dialog.values().coherent_phrases is False


def test_model_size_uses_every_binary_unit() -> None:
    assert _format_size(2_327_524) == "2.2 MB"
    assert _format_size(160_372_200) == "152.9 MB"
    assert _format_size(1_530_571_713) == "1.4 GB"


def test_translation_settings_discovers_reserved_local_gguf(qtbot, tmp_path: Path) -> None:
    model_directory = tmp_path / "data" / "models" / "translation" / "gguf"
    model_directory.mkdir(parents=True)
    model_path = model_directory / "Sakura-14B-Q4_K_M.gguf"
    model_path.write_bytes(b"placeholder")
    dialog = TranslationSettingsDialog(
        provider="local-gguf",
        base_url="",
        model="",
        has_saved_key=False,
        local_model_directory=model_directory,
        local_model_path=str(model_path),
    )
    qtbot.addWidget(dialog)

    values = dialog.values()

    assert values.provider == "local-gguf"
    assert values.base_url == "http://127.0.0.1:8080/v1"
    assert values.model == model_path.stem
    assert Path(values.local_model_path) == model_path.resolve()
    assert dialog.local_model_widget.isVisibleTo(dialog)


def test_model_manager_shows_detailed_introduction(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    manifest = Path(__file__).parents[1] / "models" / "manifest.json"
    dialog = ModelManagerDialog(ModelManager(paths, manifest), offline=False)
    qtbot.addWidget(dialog)
    assert dialog.table.rowCount() == 11
    assert dialog.selected_asr_model_id == "reazonspeech-k2-ja"
    assert not hasattr(dialog, "asr_model_combo")
    dialog.table.selectRow(0)
    assert "这不是转文字模型" in dialog.details.toPlainText()
    assert str(paths.models.resolve()) in dialog.status.text()
    assert str((paths.models / "silero-vad-v6").resolve()) in dialog.details.toPlainText()
    assert all(
        not dialog.table.item(row, column).toolTip()
        for row in range(dialog.table.rowCount())
        for column in range(dialog.table.columnCount())
    )
    visible_ids = {
        str(dialog.table.item(row, 0).data(256)) for row in range(dialog.table.rowCount())
    }
    assert "reazonspeech-nemo-v2" not in visible_ids
    assert "reazonspeech-k2-ja-en" not in visible_ids
    assert not any("asmr-qwen" in model_id for model_id in visible_ids)

    dialog.show_unavailable_checkbox.setChecked(True)
    assert dialog.table.rowCount() == 13
    assert all(
        dialog.manager.models[str(dialog.table.item(row, 0).data(256))].task_type == "asr"
        for row in range(dialog.table.rowCount())
    )
    nemo_row = next(
        row
        for row in range(dialog.table.rowCount())
        if dialog.table.item(row, 0).data(256) == "reazonspeech-nemo-v2"
    )
    dialog.table.selectRow(nemo_row)
    assert "尚未集成 NeMo/PyTorch" in dialog.details.toPlainText()
    assert dialog.table.item(nemo_row, 5).text() == "运行时未集成"
    assert not dialog.download_button.isEnabled()
    opened: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toString()) or True,
    )
    qtbot.mouseClick(dialog.source_button, Qt.MouseButton.LeftButton)
    assert opened == ["https://huggingface.co/reazon-research/reazonspeech-nemo-v2"]
    dialog.table.selectRow(5)
    assert "modelscope.cn → hf-mirror.com → huggingface.co" in dialog.details.toPlainText()


def test_translation_settings_lists_downloads_and_opens_only_text_models(
    qtbot, tmp_path, monkeypatch
):
    directory = tmp_path / "data/models/translation/gguf"
    directory.mkdir(parents=True)
    sakura = directory / "Sakura.gguf"
    sakura.write_bytes(b"existing model")
    dialog = TranslationSettingsDialog(
        provider="local-gguf", base_url="", model="", has_saved_key=False,
        local_model_directory=directory, local_model_path=str(sakura),
    )
    qtbot.addWidget(dialog)
    assert dialog.values().local_model_path == str(sakura.resolve())
    assert dialog.minimumSizeHint().width() < 1000
    for index in range(1, dialog.local_model_combo.count()):
        assert "ASMR-Qwen" in dialog.local_model_combo.itemText(index)
        assert "未下载" in dialog.local_model_combo.itemText(index)
        assert not dialog.local_model_combo.model().item(index).isEnabled()
    visited = []

    def apply_translation(manager_dialog):
        visited.append(manager_dialog.task_type)
        assert manager_dialog.table.rowCount() == 3
        assert all(
            str(manager_dialog.table.item(row, 0).data(256)).startswith("local-gguf:")
            or manager_dialog.manager.models[
                str(manager_dialog.table.item(row, 0).data(256))
            ].task_type == "translation"
            for row in range(manager_dialog.table.rowCount())
        )
        model_id = "asmr-qwen3.5-9b-zh-cn-q6"
        path = manager_dialog.manager.translation_model_path(model_id)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"download simulated")
        monkeypatch.setattr(manager_dialog.manager, "is_installed", lambda value: value == model_id)
        manager_dialog.table.selectRow(0)
        manager_dialog._primary_action()
        return manager_dialog.DialogCode.Accepted

    monkeypatch.setattr(ModelManagerDialog, "exec", apply_translation)
    dialog.download_models_button.click()
    assert visited == ["translation"]
    assert "asmr-qwen3.5" in dialog.values().local_model_path
    assert dialog.values().model == Path(dialog.values().local_model_path).stem
    assert sakura.read_bytes() == b"existing model"
    assert any("Q8_0" in dialog.local_model_combo.itemText(index)
               and "未下载" in dialog.local_model_combo.itemText(index)
               for index in range(dialog.local_model_combo.count()))


def test_installed_recognition_model_changes_download_button_to_apply(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    manifest = Path(__file__).parents[1] / "models" / "manifest.json"
    manager = ModelManager(paths, manifest)
    monkeypatch.setattr(
        manager,
        "is_installed",
        lambda model_id: model_id == "kotoba-whisper-v2-faster",
    )
    dialog = ModelManagerDialog(
        manager,
        offline=False,
        selected_model_id="reazonspeech-k2-ja",
    )
    qtbot.addWidget(dialog)
    row = next(
        row
        for row in range(dialog.table.rowCount())
        if dialog.table.item(row, 0).data(256) == "kotoba-whisper-v2-faster"
    )
    dialog.table.selectRow(row)
    assert dialog.download_button.text() == "应用所选"
    qtbot.mouseClick(dialog.download_button, Qt.MouseButton.LeftButton)
    assert dialog.selected_asr_model_id == "kotoba-whisper-v2-faster"
    assert dialog.result() == dialog.DialogCode.Accepted


def test_model_manager_progress_supports_packages_larger_than_two_gb(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    manifest = Path(__file__).parents[1] / "models" / "manifest.json"
    dialog = ModelManagerDialog(ModelManager(paths, manifest), offline=False)
    qtbot.addWidget(dialog)
    dialog._download_progress(1_545_417_851, 3_090_835_702)
    assert dialog.progress_bar.isVisibleTo(dialog)
    assert dialog.progress_bar.maximum() == 10_000
    assert dialog.progress_bar.value() == 5_000
    assert "GB" in dialog.progress_bar.format()
    assert dialog.progress_bar.minimumHeight() >= 24


def test_new_models_are_listed_without_downloading_or_switching(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    paths.ensure()
    manager = ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json")
    calls = []
    monkeypatch.setattr(manager, "download", lambda *args, **kwargs: calls.append(args))
    dialog = ModelManagerDialog(manager, offline=False)
    qtbot.addWidget(dialog)
    for model_id in (
        "anime-whisper-ct2-fp16", "qwen3-asr-ja-anime",
    ):
        row = next(i for i in range(dialog.table.rowCount())
                   if dialog.table.item(i, 0).data(256) == model_id)
        dialog.table.selectRow(row)
        assert dialog.download_button.text() == "下载所选"
        assert dialog.download_button.isEnabled()
    assert calls == []
    assert dialog.selected_asr_model_id == "reazonspeech-k2-ja"
    assert dialog.selected_translation_model_path == ""
    translation_dialog = ModelManagerDialog(manager, offline=False, task_type="translation")
    qtbot.addWidget(translation_dialog)
    assert translation_dialog.windowTitle() == "本地 GGUF 管理"
    assert translation_dialog.table.rowCount() == 2
    for row in range(translation_dialog.table.rowCount()):
        model_id = str(translation_dialog.table.item(row, 0).data(256))
        assert model_id in {"asmr-qwen3.5-9b-zh-cn-q6", "asmr-qwen3.5-9b-zh-cn-q8"}
        translation_dialog.table.selectRow(row)
        assert translation_dialog.download_button.text() == "下载所选"
    translation_dialog.show_unavailable_checkbox.setChecked(True)
    assert translation_dialog.table.rowCount() == 2
    assert calls == []


def test_downloaded_translation_applies_without_changing_asr(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    paths.ensure()
    manager = ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json")
    model_id = "asmr-qwen3.5-9b-zh-cn-q8"
    monkeypatch.setattr(manager, "is_installed", lambda value: value == model_id)
    dialog = ModelManagerDialog(manager, offline=False, task_type="translation")
    qtbot.addWidget(dialog)
    row = next(i for i in range(dialog.table.rowCount())
               if dialog.table.item(i, 0).data(256) == model_id)
    dialog.table.selectRow(row)
    assert dialog.download_button.text() == "应用所选"
    dialog.download_button.click()
    assert dialog.selected_asr_model_id == "reazonspeech-k2-ja"
    assert dialog.selected_translation_model_path == str(manager.translation_model_path(model_id))


def test_gguf_manager_discovers_local_sakura_refreshes_and_applies(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    paths.ensure()
    manager = ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json")
    directory = paths.models / "translation/gguf"
    sakura = directory / "Sakura-Galtransl-14B-v3.8-Q4_K_M.gguf"
    sakura.write_bytes(b"user model")
    partial = directory / "incomplete.gguf.part"
    partial.write_bytes(b"partial download")
    managed_path = manager.translation_model_path("asmr-qwen3.5-9b-zh-cn-q6")
    managed_path.parent.mkdir(parents=True)
    managed_path.write_bytes(b"catalog model")
    downloads = []
    monkeypatch.setattr(manager, "download", lambda *args, **kwargs: downloads.append(args))
    dialog = ModelManagerDialog(
        manager, offline=True, task_type="translation",
        selected_translation_model_path=str(sakura.resolve()),
    )
    qtbot.addWidget(dialog)
    assert dialog.windowTitle() == "本地 GGUF 管理"
    assert dialog.table.rowCount() == 3  # Q6/Q8 plus Sakura; Q6 is not duplicated.
    assert dialog.table.item(dialog.table.currentRow(), 0).text() == sakura.stem
    assert "当前使用" in dialog.table.item(dialog.table.currentRow(), 5).text()
    assert str(sakura.resolve()) in dialog.details.toPlainText()
    assert not dialog.verify_button.isEnabled()
    assert not dialog.source_button.isEnabled()
    assert dialog.download_button.text() == "应用所选"
    assert dialog.download_button.isEnabled()  # Imported models also apply offline.
    nested = directory / "other/another.gguf"
    nested.parent.mkdir()
    nested.write_bytes(b"another user model")
    dialog.refresh_button.click()
    dialog.refresh_button.click()
    assert dialog.table.rowCount() == 4
    assert dialog.table.item(dialog.table.currentRow(), 0).text() == sakura.stem
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    dialog.folder_button.click()
    assert Path(opened[0]) == directory.resolve()
    dialog.download_button.click()
    assert dialog.selected_translation_model_path == str(sakura.resolve())
    assert dialog.selected_asr_model_id == "reazonspeech-k2-ja"
    assert sakura.read_bytes() == b"user model"
    assert downloads == []
    recognition = ModelManagerDialog(manager, offline=True)
    qtbot.addWidget(recognition)
    assert not recognition._local_gguf_paths


def test_gguf_manager_includes_current_external_file_and_handles_missing_file(
    qtbot, tmp_path, monkeypatch
):
    paths = _paths(tmp_path)
    paths.ensure()
    external = tmp_path / "external.gguf"
    external.write_bytes(b"outside managed directory")
    dialog = ModelManagerDialog(
        ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json"),
        offline=False, task_type="translation",
        selected_translation_model_path=str(external),
    )
    qtbot.addWidget(dialog)
    assert dialog.table.rowCount() == 3
    assert dialog.table.item(dialog.table.currentRow(), 0).text() == external.stem
    external.unlink()
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args[2]))
    dialog.download_button.click()
    assert messages
    assert dialog.selected_translation_model_path == ""
    assert dialog.table.rowCount() == 2


def test_qwen_asr_download_is_not_mistaken_for_installed_runtime(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    paths.ensure()
    manager = ModelManager(paths, Path(__file__).parents[1] / "models/manifest.json")
    monkeypatch.setattr(manager, "is_installed", lambda value: value == "qwen3-asr-ja-anime")
    dialog = ModelManagerDialog(manager, offline=False)
    qtbot.addWidget(dialog)
    row = next(i for i in range(dialog.table.rowCount())
               if dialog.table.item(i, 0).data(256) == "qwen3-asr-ja-anime")
    dialog.table.selectRow(row)
    assert "运行环境未安装" in dialog.table.item(row, 5).text()
    assert not dialog.download_button.isEnabled()


def test_main_window_translation_manager_does_not_change_asr(qtbot, tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    paths.ensure()
    window = MainWindow(paths)
    qtbot.addWidget(window)
    original_asr = window.global_settings.asr_model
    opened = []

    def apply_text_model(dialog):
        opened.append(dialog.task_type)
        assert dialog.task_type == "translation"
        assert dialog.table.rowCount() == 2
        dialog._selected_translation_model_path = str(
            dialog.manager.translation_model_path("asmr-qwen3.5-9b-zh-cn-q6")
        )
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(ModelManagerDialog, "exec", apply_text_model)
    window.show_translation_model_manager()
    assert opened == ["translation"]
    assert window.global_settings.asr_model == original_asr
    assert window.global_settings.translation_provider == "local-gguf"
    assert "asmr-qwen3.5" in window.global_settings.translation_local_model_path
    saved = window.settings_store.load()
    assert saved.asr_model == original_asr
    assert saved.translation_model == window.global_settings.translation_model


def test_gpu_settings_explain_rtx50_and_green_runtime(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    dialog = GPUSettingsDialog(
        GPURuntimeManager(paths),
        profile_id="rtx50_int8_float16",
        offline=False,
    )
    qtbot.addWidget(dialog)
    assert dialog.profile_combo.count() == 5
    assert "RTX 50" in dialog.profile_combo.currentText()
    assert "Blackwell" in dialog.details.toPlainText()
    assert "1.27 GB" in dialog.runtime_status.text()


def test_main_window_starts_without_libmpv(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window.show()
    qtbot.wait(20)
    toolbar_labels = [action.text() for action in window.toolbar.actions() if action.text()]
    assert toolbar_labels == [
        "开始识别",
        "打开原文文件夹",
        "开始翻译",
        "暂停翻译",
        "打开译文文件夹",
        "检查本地译文",
        "核对翻译…",
        "开始配音",
        "合并配音",
    ]
    assert window.emotion_checkbox.text() == "缓存情绪参考"
    assert [window.preview_mode.itemText(index) for index in range(3)] == [
        "原媒体",
        "仅中文配音",
        "成片预览（背景声 + 中文配音）",
    ]
    menu_labels = [action.text() for action in window.menuBar().actions()]
    assert menu_labels == ["文件", "处理", "设置", "窗口", "帮助"]
    file_menu = window.menuBar().actions()[0].menu()
    process_menu = window.menuBar().actions()[1].menu()
    settings_menu = window.menuBar().actions()[2].menu()
    assert [action.text() for action in file_menu.actions() if not action.isSeparator()] == [
        "添加媒体",
        "导入文件夹",
        "打开字幕文件夹",
    ]
    assert [action.text() for action in process_menu.actions() if not action.isSeparator()] == [
        "批量操作…",
        "强制暂停",
        "检查字幕",
        "核对翻译…",
        "仅看问题字幕",
        "搜索替换",
    ]
    tabs = window.side_dock.widget()
    assert [tabs.tabText(index) for index in range(tabs.count())] == ["提示词", "术语", "核对翻译"]
    assert [action.text() for action in settings_menu.actions() if not action.isSeparator()] == [
        "语音识别模型管理",
        "GPU 推理设置",
        "翻译服务设置",
        "本地 GGUF 管理",
        "音色模型管理",
    ]
    assert window.task_tree.columnCount() == 1
    assert window.task_dock.toggleViewAction().text() == "任务队列"
    assert window.side_dock.toggleViewAction().text() == "翻译上下文"
    assert window.side_dock.minimumWidth() == 200
    assert window.side_dock.width() == 240
    assert not hasattr(window, "translation_toggle")
    assert not hasattr(window, "workflow_label")
    assert not hasattr(window, "export_dialog")
    assert not hasattr(window, "detail_log")
    assert window.task_detail.maximumHeight() == 100
    assert not window.detail_path_label.wordWrap()
    assert not window.detail_status_label.wordWrap()
    window.close()


def test_loading_media_creates_internal_state_without_starting_recognition(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path)
    paths.ensure()
    media = tmp_path / "节目.mp3"
    media.write_bytes(b"test-owned-media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    calls: list[bool] = []
    window.transcribe_media = lambda *, automatic=False: calls.append(automatic)  # type: ignore[method-assign]
    window._ingest_media(media)
    qtbot.wait(20)
    assert calls == []
    assert window.project is not None
    assert window.project.path.parent == paths.data / "state"
    assert window.project.path.suffix == ".sqlite3"
    assert window.project.resolve_media() == media.resolve()
    assert window.player.loaded_media is None
    assert window.player._qt_player.source().isEmpty()
    long_status = "配音失败 " + "很长的内部错误 " * 80
    window._set_media_status(media, long_status)
    window._show_task_details(media)
    assert window.detail_path_label.text() == f"文件：{media.name}"
    assert window.detail_path_label.toolTip() == str(media.resolve())
    assert len(window.detail_status_label.text()) < 150
    assert window.detail_status_label.toolTip() == long_status
    window.close()


def test_toolbar_operations_follow_checked_tree_order_and_skip_invalid_inputs(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    root = tmp_path / "节目"
    root.mkdir()
    first = root / "01.mp3"
    second = root / "02.wav"
    source = root / "已有字幕.srt"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n字幕\n", encoding="utf-8")
    generated = paths.data / "subtitles" / "原文" / "01.srt"
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text("1\n00:00:00,000 --> 00:00:01,000\n原文\n", encoding="utf-8")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([first, second, source], root)
    window.task_items[second.resolve()].setCheckState(0, Qt.CheckState.Unchecked)
    queued: list[tuple[list[Path], str]] = []
    window._queue_operations = lambda files, operation: queued.append(  # type: ignore[method-assign]
        (files, operation)
    )

    window.start_checked_transcription()
    assert queued == [([first.resolve()], "transcribe")]
    assert window.task_status[source.resolve()] == "SRT 无需识别"

    queued.clear()
    window.emotion_checkbox.setChecked(True)
    window.start_checked_transcription()
    assert queued == [([first.resolve()], "transcribe")]

    queued.clear()
    window.start_checked_translation()
    assert queued == [([first.resolve(), source.resolve()], "translate")]
    window.close()


def test_checked_translation_skips_media_without_source_srt(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "missing.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, message: messages.append(message),
    )
    queued: list[tuple[list[Path], str]] = []
    window._queue_operations = lambda files, operation: queued.append(  # type: ignore[method-assign]
        (files, operation)
    )
    window.start_checked_translation()
    assert queued == []
    assert messages == ["勾选的媒体尚未生成原文 SRT，请先执行识别。"]
    assert window.task_status[media.resolve()] == "缺少原文 SRT · 请先识别"
    window.close()


def test_toolbar_operations_do_nothing_when_no_files_are_checked(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "unchecked.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    window.task_items[media.resolve()].setCheckState(0, Qt.CheckState.Unchecked)
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, message: messages.append(message),
    )
    queued: list[tuple[list[Path], str]] = []
    window._queue_operations = lambda files, operation: queued.append(  # type: ignore[method-assign]
        (files, operation)
    )
    window.start_checked_transcription()
    window.start_checked_translation()
    assert queued == []
    assert messages == [
        "请先在任务队列中勾选音视频。",
        "请先在任务队列中勾选文件。",
    ]
    window.close()


def test_folder_media_wait_for_manual_operation_then_process_in_order(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media_root = tmp_path / "节目文件夹"
    media_root.mkdir()
    media_files = [media_root / "第一话.mp3", media_root / "第二话.wav"]
    for media in media_files:
        media.write_bytes(b"test-owned-media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    processed: list[Path] = []

    def finish_immediately(media: Path) -> None:
        processed.append(media)
        window._finish_current_media("已完成")

    window._ingest_media = finish_immediately  # type: ignore[method-assign]
    window._enqueue_media_files(media_files, media_root)
    qtbot.wait(20)
    assert processed == []
    group = window.task_tree.topLevelItem(0)
    assert [window.task_status[media.resolve()] for media in media_files] == [
        "等待选择操作",
        "等待选择操作",
    ]
    first_item = window.task_items[media_files[0].resolve()]
    assert first_item.icon(0).isNull()
    assert window.task_tree.columnCount() == 1
    window._set_media_status(media_files[0], "正在识别", progress=50)
    assert not first_item.icon(0).isNull()
    assert window.task_progress[media_files[0].resolve()] == 50
    window._set_media_status(
        media_files[0], "识别完成", progress=100, show_progress=False
    )
    assert first_item.icon(0).isNull()
    window._queue_operations(media_files, "transcribe")
    qtbot.waitUntil(lambda: len(processed) == 2)
    assert processed == [media.resolve() for media in media_files]
    assert window.task_tree.topLevelItemCount() == 1
    assert group.childCount() == 2
    assert [window.task_status[media.resolve()] for media in media_files] == [
        "已完成",
        "已完成",
    ]
    assert group.checkState(0) == Qt.CheckState.Checked
    for index in range(2):
        child = group.child(index)
        assert child.checkState(0) == Qt.CheckState.Checked
        assert child.icon(0).isNull()
    window.close()


def test_gui_writes_source_srt_without_exposing_project_file(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "节目.mp3"
    media.write_bytes(b"owned-media")
    state = paths.data / "state" / "internal.sqlite3"
    project = Project.create_state(state)
    project.set_media(media)
    project.add_segment(
        Segment(order_key=0, start_ms=1_000, end_ms=2_500, source_text="こんにちは")
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._set_project(project)
    output = window._write_current_srt(ExportContent.SOURCE)
    assert output == (paths.data / "subtitles" / "原文" / "节目.srt").resolve()
    assert parse_srt(output)[0].source_text == "こんにちは"
    assert project.path.suffix == ".sqlite3"
    window.close()


def test_translation_operation_explicitly_enables_project(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "节目.mp3"
    media.write_bytes(b"owned-media")
    source = paths.data / "subtitles" / "原文" / "节目.srt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nこんにちは\n", encoding="utf-8"
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    calls: list[bool] = []
    window.translate_pending = lambda: calls.append(True)  # type: ignore[method-assign]
    window.start_checked_translation()
    qtbot.waitUntil(lambda: bool(calls))
    assert calls == [True]
    assert window.project is not None
    assert window.project.get_settings().translation_enabled is True
    window.close()


def test_local_translation_folder_button_opens_exact_chinese_directory(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    opened: list[Path] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened.append(Path(url.toLocalFile()).resolve()) or True,
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)

    window.open_local_translation_folder()

    expected = (paths.data / "subtitles" / "中文").resolve()
    assert opened == [expected]
    assert expected.is_dir()
    window.close()


def test_source_subtitle_folder_button_opens_exact_original_directory(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    opened: list[Path] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened.append(Path(url.toLocalFile()).resolve()) or True,
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)

    window.open_source_subtitle_folder()

    expected = (paths.data / "subtitles" / "原文").resolve()
    assert opened == [expected]
    assert expected.is_dir()
    window.close()


def test_transcribe_only_forces_emotion_and_track_separation_off(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "only-asr.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window.emotion_checkbox.setChecked(True)
    window.current_action = "transcribe_only"
    window._load_input_state = lambda _path: True  # type: ignore[method-assign]
    calls: list[dict[str, object]] = []
    window.transcribe_media = lambda **kwargs: calls.append(kwargs)  # type: ignore[method-assign]

    window._ingest_media(media)
    qtbot.waitUntil(lambda: bool(calls))

    assert calls == [{"automatic": True, "prepare_emotion": False}]
    window.close()


@pytest.mark.parametrize("cache_emotion", [False, True])
def test_unified_recognition_dispatches_checkbox_value(qtbot, tmp_path, cache_emotion) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "asr.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window.emotion_checkbox.setChecked(cache_emotion)
    window.current_action = "transcribe"
    window._load_input_state = lambda _path: True
    calls = []
    window.transcribe_media = lambda **kwargs: calls.append(kwargs)
    window._ingest_media(media)
    qtbot.waitUntil(lambda: bool(calls))
    assert calls == [{"automatic": True, "prepare_emotion": cache_emotion}]
    window.close()


@pytest.mark.parametrize("cache_emotion", [False, True])
def test_unified_recognition_checks_emotion_environment_only_when_checked(
    qtbot, tmp_path, monkeypatch, cache_emotion,
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "asr.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    window.emotion_checkbox.setChecked(cache_emotion)
    checks = []
    window._ensure_emotion_environment = lambda: checks.append(True) or True
    monkeypatch.setattr(window, "_start_next_queued_media", lambda: None)
    window._queue_operations([media], "transcribe")
    assert checks == ([True] if cache_emotion else [])
    assert window.pending_actions[media.resolve()] == "transcribe"
    window.close()


@pytest.mark.parametrize("cache_emotion", [False, True])
def test_recognition_worker_only_prepares_audio_cache_when_enabled(
    qtbot, tmp_path, monkeypatch, cache_emotion,
) -> None:
    import voice_subtitle_translator.gui.main_window as main_window_module
    from voice_subtitle_translator.domain import DubbingSettings

    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "audio.wav"
    media.write_bytes(b"media")
    project_path = tmp_path / "sample.vstproj"
    with Project.create(project_path) as project:
        project.set_media(media)
        project.add_segment(Segment(0, 1000, "原文"))
    asr_calls, cache_calls, successes = [], [], []
    monkeypatch.setattr(main_window_module, "ModelManager", lambda *_args: object())
    monkeypatch.setattr(
        main_window_module, "TranscriptionService",
        lambda *_args, **_kwargs: SimpleNamespace(
            run=lambda **kwargs: asr_calls.append(kwargs) or "asr-task"
        ),
    )
    monkeypatch.setattr(
        main_window_module, "DubbingService",
        lambda *_args, **_kwargs: SimpleNamespace(
            prepare_cache=lambda *args, **kwargs: cache_calls.append((args, kwargs))
        ),
    )
    thread = TranscriptionThread(
        project_path=project_path, paths=paths, model_id="test-model", device="cpu",
        compute_type="int8", prepare_emotion=cache_emotion,
        dubbing_settings=DubbingSettings() if cache_emotion else None,
    )
    thread.succeeded.connect(lambda *args: successes.append(args))
    thread.run()
    assert len(asr_calls) == 1
    assert len(cache_calls) == int(cache_emotion)
    assert successes == [("asr-task", 1, "")]


def test_removing_file_or_folder_from_queue_never_deletes_disk_files(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media_root = tmp_path / "queue"
    media_root.mkdir()
    first = media_root / "first.mp3"
    second = media_root / "second.wav"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([first, second], media_root)
    window.pending_media.extend((first.resolve(), second.resolve()))
    window.pending_actions[first.resolve()] = "transcribe"
    window.pending_actions[second.resolve()] = "transcribe_only"
    window.queued_media.update((first.resolve(), second.resolve()))

    assert window._remove_task_paths([first]) == (1, 0)
    assert first.is_file()
    assert first.resolve() not in window.task_items
    assert list(window.pending_media) == [second.resolve()]
    assert window.task_tree.topLevelItem(0).childCount() == 1

    assert window._remove_task_paths([second]) == (1, 0)
    assert second.is_file()
    assert not window.task_items
    assert not window.task_groups
    assert window.task_tree.topLevelItemCount() == 0
    assert not window.pending_media
    window.close()


def test_local_translation_srt_is_checked_and_imported_without_provider(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "节目.mp3"
    media.write_bytes(b"owned-media")
    source = paths.data / "subtitles" / "原文" / "节目.srt"
    translated = paths.data / "subtitles" / "中文" / "节目.srt"
    source.parent.mkdir(parents=True, exist_ok=True)
    translated.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nこんにちは\n",
        encoding="utf-8",
    )
    translated.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\n你好\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *_args, **_kwargs: None)
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)

    window.start_checked_local_translation()
    qtbot.waitUntil(
        lambda: "本地译文已校验" in window.task_status.get(media.resolve(), "")
    )

    assert window.project is not None
    segments = window.project.list_segments()
    assert len(segments) == 1
    assert segments[0].translated_text == "你好"
    assert segments[0].has_valid_translation
    assert window.global_settings.translation_base_url == ""
    window.close()


def test_legacy_project_migration_keeps_backup_and_discards_duplicate_timeline(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "episode.mp3"
    media.write_bytes(b"owned-media")
    fingerprint = quick_file_fingerprint(media)
    legacy = paths.data / "projects" / f"episode-{fingerprint[:12]}.vstproj"
    with Project.create(legacy) as project:
        project.set_media(media)
        project.add_segment(
            Segment(order_key=0, start_ms=1_000, end_ms=2_000, source_text="first")
        )
        project.add_segment(
            Segment(order_key=1, start_ms=5_000, end_ms=6_000, source_text="end")
        )
        project.add_segment(
            Segment(order_key=2, start_ms=1_000, end_ms=2_000, source_text="duplicate")
        )
    window = MainWindow(paths)
    qtbot.addWidget(window)
    assert window._load_media_project(media)
    assert window.project is not None
    assert window.project.path.parent == paths.data / "state"
    assert window.project.list_segments() == []
    assert window.project.get_meta("source_srt_invalid") == "1"
    assert legacy.is_file()
    window.close()


def test_batch_dialog_supports_folder_and_individual_selection(qtbot, tmp_path: Path) -> None:
    root = tmp_path / "节目"
    media = [(root / "01.mp3", True), (root / "02.wav", True)]
    dialog = BatchOperationDialog([(root, media)])
    qtbot.addWidget(dialog)
    assert [dialog.operation_combo.itemText(index) for index in range(5)] == [
        "开始识别",
        "翻译已有字幕",
        "检查本地中文 SRT",
        "SoVITS 改配音",
        "批量合并配音",
    ]
    assert dialog.operation_combo.model().item(3).isEnabled()
    group = dialog.tree.topLevelItem(0)
    assert len(dialog.selected_paths()) == 2
    group.child(1).setCheckState(0, Qt.CheckState.Unchecked)
    assert dialog.selected_paths() == [media[0][0].resolve()]
    dialog._set_all(Qt.CheckState.Unchecked)
    assert dialog.selected_paths() == []


def test_recognition_success_automatically_writes_media_named_srt(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "节目.mp3"
    media.write_bytes(b"test-owned-media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    assert window._load_media_project(media)
    assert window.project is not None
    window.project.add_segment(Segment(start_ms=0, end_ms=1000, source_text="字幕"))
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, message: messages.append(message),
    )
    window.current_media_path = media.resolve()
    window._transcription_succeeded("task", 1)
    output = paths.data / "subtitles" / "原文" / "节目.srt"
    assert output.is_file()
    assert "字幕" in output.read_text(encoding="utf-8-sig")
    assert messages == []
    assert window.current_media_path is None
    assert window.task_progress[media.resolve()] == 100
    assert window.task_items[media.resolve()].text(0).startswith("✅ ")
    window.close()


def test_existing_source_srt_restores_recognized_queue_marker(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "already-recognized.mp3"
    media.write_bytes(b"media")
    source_srt = paths.data / "subtitles" / "原文" / "already-recognized.srt"
    source_srt.parent.mkdir(parents=True, exist_ok=True)
    source_srt.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n字幕\n",
        encoding="utf-8",
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)

    window._enqueue_media_files([media], tmp_path)

    assert window.task_items[media.resolve()].text(0) == "✅ already-recognized.mp3"
    window.close()


def test_translation_progress_is_numeric_in_queue_and_details(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "episode.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    window.current_media_path = media.resolve()
    window._show_task_details(media)

    window._translation_progress(35, 71, "正在翻译字幕")

    assert "35/71（49%）" in window.task_items[media.resolve()].text(0)
    assert window.detail_progress.value() == 49
    assert window.detail_progress.text() == "49%"
    window.current_media_path = None
    window.close()


def test_safe_pause_waits_for_request_and_requeues_current_media(qtbot, tmp_path: Path) -> None:
    class FakeTranslationThread:
        pause_requested = False

        @staticmethod
        def isRunning() -> bool:  # noqa: N802
            return True

        def request_pause(self) -> None:
            self.pause_requested = True

    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "episode.mp3"
    media.write_bytes(b"media")
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    window.current_media_path = media.resolve()
    window.queued_media.add(media.resolve())
    window.task_translation_counts[media.resolve()] = (5, 12)
    thread = FakeTranslationThread()
    window.translation_thread = thread  # type: ignore[assignment]

    window.pause_translation()

    assert thread.pause_requested
    assert window.translation_queue_paused
    assert window.translate_action.text() == "继续翻译"
    assert "当前批次完成后暂停" in window.task_status[media.resolve()]

    window._translation_succeeded(
        TranslationRunResult(
            task_id="task",
            completed=5,
            processed=5,
            total=12,
            safely_paused=True,
            pause_requested=True,
        )
    )
    assert window.current_media_path is None
    assert window.pending_media[0] == media.resolve()
    assert window.pending_actions[media.resolve()] == "translate"
    assert not (paths.data / "subtitles" / "中文" / "episode.srt").exists()
    window.translation_thread = None
    window.close()


def test_continue_translation_resumes_preserved_queue(qtbot, tmp_path: Path) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    window = MainWindow(paths)
    qtbot.addWidget(window)
    calls: list[bool] = []
    window.translation_queue_paused = True
    window.translate_action.setText("继续翻译")
    window._start_next_queued_media = lambda: calls.append(True)  # type: ignore[method-assign]

    window.start_checked_translation()
    qtbot.waitUntil(lambda: bool(calls))

    assert not window.translation_queue_paused
    assert window.translate_action.text() == "开始翻译"
    assert calls == [True]
    window.close()


def test_start_translation_keeps_prompt_typed_before_project_load(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    media = tmp_path / "episode.mp3"
    media.write_bytes(b"media")
    source = paths.data / "subtitles" / "原文" / "episode.srt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n",
        encoding="utf-8",
    )
    window = MainWindow(paths)
    qtbot.addWidget(window)
    window._enqueue_media_files([media], tmp_path)
    window.prompt_edit.setPlainText("保持人物语气自然")
    window.glossary_edit.setPlainText("先生=老师")
    translation_started: list[bool] = []
    window.translate_pending = lambda: translation_started.append(True)  # type: ignore[method-assign]

    window.start_checked_translation()
    qtbot.waitUntil(lambda: bool(translation_started))

    assert window.prompt_edit.toPlainText() == "保持人物语气自然"
    assert window.glossary_edit.toPlainText() == "先生=老师"
    assert window.project is not None
    window._save_side_context()
    assert window.project.active_prompt() == ""
    assert window.project.glossary() == [("先生", "老师")]
    window.current_media_path = None
    window.pending_media.clear()
    window.queued_media.clear()
    window.close()


def test_prompt_is_only_persisted_when_save_button_is_clicked(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    window = MainWindow(paths)
    qtbot.addWidget(window)

    window.prompt_edit.setPlainText("临时提示词")
    window.prompt_name_edit.setText("自然语气")
    assert SettingsStore(paths).load().translation_saved_prompt == ""
    assert window.prompt_save_status.text() == "有未保存修改"

    window.save_prompt_button.click()

    saved = SettingsStore(paths).load()
    assert saved.translation_saved_prompt == "临时提示词"
    assert saved.translation_prompt_library == [
        {"name": "自然语气", "text": "临时提示词"}
    ]
    assert window.prompt_save_status.text() == "已保存"
    window.close()

    restored = MainWindow(paths)
    qtbot.addWidget(restored)
    restored.prompt_edit.clear()
    restored.apply_prompt_button.click()
    assert restored.prompt_edit.toPlainText() == "临时提示词"
    assert restored.prompt_name_edit.text() == "自然语气"
    restored.close()


def test_saved_prompt_is_not_replaced_when_switching_projects(
    qtbot, tmp_path: Path
) -> None:
    paths = _paths(tmp_path / "portable")
    paths.ensure()
    settings = SettingsStore(paths).load()
    settings.translation_saved_prompt = "全局保存的提示词"
    SettingsStore(paths).save(settings)
    project_path = tmp_path / "demo.vstproj"
    with Project.create(project_path) as project:
        project.save_active_prompt("旧项目提示词")

    window = MainWindow(paths)
    qtbot.addWidget(window)
    project = Project.open(project_path)
    window._set_project(project)

    assert window.prompt_edit.toPlainText() == "全局保存的提示词"
    window.close()
