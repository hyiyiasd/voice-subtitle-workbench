from __future__ import annotations

from threading import Event

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from voice_subtitle_translator.domain import DubbingSettings, VoiceRenderRequest
from voice_subtitle_translator.dubbing import VoiceModelManager
from voice_subtitle_translator.index_tts_runtime import IndexTTSClient, VoiceRuntimeManager
from voice_subtitle_translator.paths import AppPaths


class VoiceTestThread(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, paths, settings, text, output_path, *, emotion_audio="", parent=None):
        super().__init__(parent)
        self.paths = paths
        self.settings = settings
        self.text = text
        self.output_path = output_path
        self.emotion_audio = emotion_audio
        self.client: IndexTTSClient | None = None
        self.stop_event = Event()

    def run(self) -> None:
        try:
            model = VoiceModelManager.inspect(
                self.settings.model_directory, reference_audio=self.settings.reference_audio_path,
            )
            self.client = IndexTTSClient(
                self.settings.runtime_directory, model_directory=self.settings.model_directory,
                logs_directory=self.paths.logs,
            )
            if self.stop_event.is_set():
                return
            self.client.render(VoiceRenderRequest(
                segment_id="settings-test", text=self.text, start_ms=0, end_ms=10_000,
                voice_id=model.id, model_directory=model.directory,
                reference_audio_path=model.reference_audio_path,
                emotion_reference_path=self.emotion_audio,
                emotion_strength=self.settings.emotion_strength,
                output_path=str(self.output_path),
            ))
            if not self.stop_event.is_set():
                self.succeeded.emit(str(self.output_path))
        except Exception as exc:
            if not self.stop_event.is_set():
                self.failed.emit(str(exc))
        finally:
            if self.client:
                self.client.close()

    def stop(self) -> None:
        self.stop_event.set()
        if self.client:
            self.client.close()


class VoiceSettingsDialog(QDialog):
    def __init__(self, paths: AppPaths, settings: DubbingSettings, *, parent=None) -> None:
        super().__init__(parent)
        self.paths = paths
        self.test_thread: VoiceTestThread | None = None
        self.setWindowTitle("IndexTTS-2.5 音色与情绪配音")
        self.resize(780, 440)
        self.runtime_edit = QLineEdit(settings.runtime_directory)
        self.model_edit = QLineEdit(settings.model_directory)
        self.reference_audio_edit = QLineEdit(settings.reference_audio_path)
        self.emotion_audio_edit = QLineEdit()
        self.emotion_audio_edit.setPlaceholderText("可选：选一段日语原声，单独测试情绪迁移")
        self.emotion_check = QCheckBox("配音时使用每句对应的原声情绪参考")
        self.emotion_check.setChecked(settings.use_emotion_references)
        self.coherent_check = QCheckBox("连贯短句配音（合并紧邻的未完句）")
        self.coherent_check.setChecked(settings.coherent_phrases)
        self.coherent_check.setToolTip(
            "最多合并 3 条、10 秒且不超过 60 字；保留原 SRT。组内不强行卡每条字幕时间，"
            "重新生成时处理所在小组。不会自动识别角色或细腻情绪。"
        )
        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(0, 1)
        self.strength_spin.setSingleStep(0.1)
        self.strength_spin.setValue(settings.emotion_strength)
        self.strength_spin.setToolTip(
            "原声参考影响程度，并非越高越自然；可用同一句比较 0.6、0.8、1.0"
        )
        self.output_combo = QComboBox()
        for label, value in (("跟随原格式", "follow"), ("MP4", "mp4"), ("MKV", "mkv")):
            self.output_combo.addItem(label, value)
        self.output_combo.setCurrentIndex(
            max(0, self.output_combo.findData(settings.output_format))
        )
        self.test_text_edit = QLineEdit("你好，这是一段自然语速的中文配音测试。")
        self.test_button = QPushButton("生成并试听")
        self.test_button.clicked.connect(self._test_voice)
        self.stop_button = QPushButton("停止试听")
        self.stop_button.clicked.connect(self._stop_test)
        refresh = QPushButton("重新检查")
        refresh.clicked.connect(self._refresh_status)
        form = QFormLayout()
        form.addRow("IndexTTS 运行目录：", self._path_row(self.runtime_edit))
        form.addRow("IndexTTS-2.5 基础模型：", self._path_row(self.model_edit))
        form.addRow("目标声音 WAV：", self._path_row(self.reference_audio_edit, file=True))
        form.addRow("原声情绪：", self.emotion_check)
        form.addRow("连贯语气：", self.coherent_check)
        form.addRow("情绪参考强度：", self.strength_spin)
        form.addRow("正式输出格式：", self.output_combo)
        form.addRow("试听用情绪 WAV：", self._path_row(self.emotion_audio_edit, file=True))
        form.addRow("试听中文：", self.test_text_edit)
        controls = QHBoxLayout()
        controls.addWidget(self.test_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(refresh)
        self.status = QLabel()
        self.status.setWordWrap(True)
        note = QLabel(
            "目标声音参考需要 3–15 秒清晰单人 WAV。原声情绪和目标音色独立输入，"
            "不需要参考文本或 GPT-SoVITS 权重。短参考不再混入相邻句补秒数。"
            "连贯模式按小组起点对齐，组内自然说话；重做会处理所在组，可关闭恢复逐条生成。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#666")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(controls)
        layout.addWidget(self.status)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self._audio_output = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        for edit in (self.runtime_edit, self.model_edit, self.reference_audio_edit):
            edit.editingFinished.connect(self._refresh_status)
        self._refresh_status()

    def _path_row(self, edit: QLineEdit, *, file: bool = False) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        button = QPushButton("选择文件" if file else "选择目录")

        def choose():
            if file:
                value, _ = QFileDialog.getOpenFileName(
                    self, "选择 WAV 参考音频", edit.text(), "WAV 音频 (*.wav)"
                )
            else:
                value = QFileDialog.getExistingDirectory(self, "选择目录", edit.text())
            if value:
                edit.setText(value)
                self._refresh_status()

        button.clicked.connect(choose)
        row.addWidget(button)
        return row

    def _refresh_status(self) -> None:
        runtime_ok, message = VoiceRuntimeManager.validate(self.runtime_edit.text().strip())
        try:
            model = VoiceModelManager.inspect(
                self.model_edit.text().strip(),
                reference_audio=self.reference_audio_edit.text().strip(),
            )
            model_message = model.display_name
            model_ok = True
        except Exception as exc:
            model_message = str(exc)
            model_ok = False
        self.status.setText(
            f"运行环境：{'已安装 IndexTTS-2.5 CUDA' if runtime_ok else message}\n"
            f"目标音色：{model_message}"
        )
        self.test_button.setEnabled(runtime_ok and model_ok)

    def _test_voice(self) -> None:
        if self.test_thread and self.test_thread.isRunning():
            return
        owner = self.parent()
        if owner and hasattr(owner, "_task_is_running") and owner._task_is_running():
            QMessageBox.information(self, "任务处理中", "请先完成或暂停当前任务，再生成配音试听。")
            return
        if not self.test_text_edit.text().strip():
            return
        self._player.stop()
        self._player.setSource(QUrl())
        self.test_button.setEnabled(False)
        self.status.setText("正在加载 IndexTTS 并生成试听，首次加载可能需要几十秒……")
        thread = VoiceTestThread(
            self.paths, self.values(), self.test_text_edit.text().strip(),
            self.paths.temp / "index-tts-voice-test.wav",
            emotion_audio=self.emotion_audio_edit.text().strip(), parent=self,
        )
        thread.succeeded.connect(self._test_succeeded)
        thread.failed.connect(self._test_failed)
        thread.finished.connect(self._test_finished)
        self.test_thread = thread
        thread.start()

    def _test_succeeded(self, path: str) -> None:
        self.status.setText("试听已生成；切换情绪 WAV 可以比较同一音色的不同表达")
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.play()

    def _test_failed(self, message: str) -> None:
        QMessageBox.critical(self, "IndexTTS 试听失败", message)

    def _test_finished(self) -> None:
        thread = self.test_thread
        self.test_thread = None
        self.test_button.setEnabled(True)
        if thread:
            thread.deleteLater()

    def _stop_test(self) -> None:
        self._player.stop()
        self._player.setSource(QUrl())
        if self.test_thread:
            self.test_thread.stop()

    def _accept_if_valid(self) -> None:
        try:
            VoiceModelManager.inspect(
                self.model_edit.text().strip(),
                reference_audio=self.reference_audio_edit.text().strip(),
            )
        except Exception as exc:
            QMessageBox.information(self, "音色设置不完整", str(exc))
            return
        self._stop_test()
        if self.test_thread and not self.test_thread.wait(6000):
            return
        self.accept()

    def values(self) -> DubbingSettings:
        return DubbingSettings(
            runtime_directory=self.runtime_edit.text().strip(),
            model_directory=self.model_edit.text().strip(),
            reference_audio_path=self.reference_audio_edit.text().strip(),
            use_emotion_references=self.emotion_check.isChecked(),
            emotion_strength=self.strength_spin.value(),
            output_format=str(self.output_combo.currentData()),
            max_speed_factor=1.2,
            coherent_phrases=self.coherent_check.isChecked(),
        )

    def reject(self) -> None:
        self._stop_test()
        if self.test_thread and not self.test_thread.wait(6000):
            return
        super().reject()
