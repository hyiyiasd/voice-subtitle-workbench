from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from voice_subtitle_translator.credentials import CredentialStore
from voice_subtitle_translator.local_translation import LocalLlamaServer
from voice_subtitle_translator.model_manager import ModelManager
from voice_subtitle_translator.paths import AppPaths, bundled_resource
from voice_subtitle_translator.providers.openai_compatible import (
    OpenAICompatibleProvider,
    ProviderConfig,
)


@dataclass(frozen=True, slots=True)
class TranslationServiceSettings:
    provider: str
    base_url: str
    model: str
    api_key: str
    structured_output: bool
    local_model_path: str = ""


PRESETS = [
    ("OpenAI", "openai", "https://api.openai.com/v1", "gpt-4.1-mini", True),
    ("DeepSeek", "deepseek", "https://api.deepseek.com", "deepseek-v4-flash", True),
    ("智谱 GLM", "zhipu", "https://open.bigmodel.cn/api/paas/v4", "glm-4-flash", False),
    ("Ollama（本地）", "ollama", "http://127.0.0.1:11434/v1", "", False),
    ("LM Studio（本地）", "lm-studio", "http://127.0.0.1:1234/v1", "", False),
    (
        "本地 GGUF 翻译模型",
        "local-gguf",
        "http://127.0.0.1:8080/v1",
        "local-gguf",
        False,
    ),
    ("自定义 OpenAI-compatible", "openai-compatible", "", "", False),
]


class InterfaceTestThread(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        config: ProviderConfig,
        *,
        model: str,
        text: str,
        local_model_path: str = "",
        local_runtime_directory: Path | None = None,
        log_directory: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.model = model
        self.text = text
        self.provider: OpenAICompatibleProvider | None = None
        self.local_model_path = local_model_path
        self.local_server = (
            LocalLlamaServer(local_runtime_directory, log_directory or local_runtime_directory)
            if local_runtime_directory is not None
            else None
        )

    def run(self) -> None:
        try:
            if self.config.id == "local-gguf":
                if self.local_server is None:
                    raise RuntimeError("没有配置本地 GGUF 运行目录。")
                self.local_server.start(
                    Path(self.local_model_path),
                    self.config.base_url,
                )
            self.provider = OpenAICompatibleProvider(self.config)
            result = self.provider.test_connection(text=self.text, model=self.model)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if self.provider:
                try:
                    self.provider.close()
                except Exception:
                    pass
                self.provider = None
            if self.local_server:
                self.local_server.stop()

    def cancel(self) -> None:
        if self.provider:
            try:
                self.provider.close()
            except Exception:
                pass
        if self.local_server:
            self.local_server.stop()


class TranslationSettingsDialog(QDialog):
    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        model: str,
        has_saved_key: bool,
        local_model_directory: Path,
        local_model_path: str = "",
        local_runtime_directory: Path | None = None,
        offline: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("翻译服务设置")
        self.resize(620, 350)
        self.test_thread: InterfaceTestThread | None = None
        self.offline = offline
        self.local_model_directory = local_model_directory.resolve()
        data_directory = self.local_model_directory.parents[2]
        self.local_runtime_directory = (
            local_runtime_directory.resolve()
            if local_runtime_directory is not None
            else (data_directory / "runtime" / "llama.cpp").resolve()
        )
        self.local_model_directory.mkdir(parents=True, exist_ok=True)
        self.saved_local_model_path = local_model_path

        self.provider_combo = QComboBox()
        for label, provider_id, preset_url, preset_model, structured in PRESETS:
            self.provider_combo.addItem(
                label,
                {
                    "id": provider_id,
                    "base_url": preset_url,
                    "model": preset_model,
                    "structured": structured,
                },
            )
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText("例如：https://api.example.com/v1")
        self.model_edit = QLineEdit()
        self.model_edit.setPlaceholderText(
            "例如：gpt-4.1-mini、deepseek-v4-flash、qwen2.5:7b"
        )
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText(
            "已保存；留空保持不变" if has_saved_key else "本地服务可留空"
        )
        self.local_model_combo = QComboBox()
        self.local_model_combo.setMinimumContentsLength(18)
        self.local_model_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.local_model_combo.currentIndexChanged.connect(self._local_model_changed)
        self.refresh_models_button = QPushButton("刷新")
        self.refresh_models_button.clicked.connect(self._refresh_local_models)
        self.open_models_button = QPushButton("打开模型文件夹")
        self.open_models_button.clicked.connect(self._open_local_model_directory)
        self.download_models_button = QPushButton("本地 GGUF 管理")
        self.download_models_button.clicked.connect(self._show_model_downloads)
        local_model_row = QHBoxLayout()
        local_model_row.addWidget(self.local_model_combo, 1)
        local_model_row.addWidget(self.refresh_models_button)
        local_model_row.addWidget(self.open_models_button)
        local_model_row.addWidget(self.download_models_button)
        self.local_model_widget = QWidget()
        self.local_model_widget.setLayout(local_model_row)
        self.local_model_label = QLabel("本地 GGUF：")
        self.test_text_edit = QLineEdit("请用简体中文回答：API 接口测试成功。")
        self.test_button = QPushButton("测试接口")
        self.test_button.clicked.connect(self._test_interface)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_text_edit, 1)
        test_row.addWidget(self.test_button)

        form = QFormLayout()
        form.addRow("服务类型：", self.provider_combo)
        form.addRow("Base URL：", self.base_url_edit)
        form.addRow("模型名称：", self.model_edit)
        form.addRow(self.local_model_label, self.local_model_widget)
        form.addRow("API Key：", self.key_edit)
        form.addRow("测试内容：", test_row)
        note = QLabel("API Key 只保存到 Windows 凭据管理器，不写入项目或配置文件。")
        note.setWordWrap(True)
        self.provider_note = QLabel()
        self.provider_note.setWordWrap(True)
        self.provider_note.setStyleSheet("color:#8a5a00")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.provider_note)
        layout.addWidget(note)
        layout.addWidget(buttons)

        index = next(
            (
                item_index
                for item_index, (_, provider_id, _, _, _) in enumerate(PRESETS)
                if provider_id == provider
            ),
            len(PRESETS) - 1,
        )
        self.provider_combo.setCurrentIndex(index)
        preset = self.provider_combo.currentData()
        if provider == "deepseek" and base_url.rstrip("/") == "https://api.deepseek.com/v1":
            self.base_url_edit.setText("https://api.deepseek.com")
        else:
            self.base_url_edit.setText(base_url or preset["base_url"])
        if provider == "deepseek" and model in ("", "deepseek-chat", "deepseek-reasoner"):
            self.model_edit.setText("deepseek-v4-flash")
        else:
            self.model_edit.setText(model or preset["model"])
        self.provider_combo.currentIndexChanged.connect(self._preset_changed)
        self._refresh_local_models()
        self._update_provider_note()

    def _preset_changed(self) -> None:
        preset = self.provider_combo.currentData()
        self.base_url_edit.setText(preset["base_url"])
        self.model_edit.setText(preset["model"])
        self._update_provider_note()
        self._local_model_changed()

    def _refresh_local_models(self) -> None:
        selected = str(self.local_model_combo.currentData() or self.saved_local_model_path)
        models = sorted(
            self.local_model_directory.rglob("*.gguf"),
            key=lambda path: str(path).casefold(),
        )
        self.local_model_combo.blockSignals(True)
        self.local_model_combo.clear()
        if not models:
            self.local_model_combo.addItem("尚未放入 GGUF 模型", "")
        else:
            for path in models:
                self.local_model_combo.addItem(
                    str(path.relative_to(self.local_model_directory)), str(path.resolve())
                )
            target = Path(selected).resolve() if selected else None
            if target:
                index = self.local_model_combo.findData(str(target))
                if index >= 0:
                    self.local_model_combo.setCurrentIndex(index)
        self.local_model_combo.blockSignals(False)
        # Keep downloadable text translators visible even before installation.
        # These entries cannot be applied until downloaded in the scoped manager.
        manager = self._translation_model_manager()
        for model_id, managed in manager.models.items():
            if managed.task_type != "translation":
                continue
            path = manager.translation_model_path(model_id)
            if path and path.is_file():
                continue
            self.local_model_combo.addItem(
                f"{managed.descriptor.display_name}（未下载，请点本地 GGUF 管理）", ""
            )
            item = self.local_model_combo.model().item(self.local_model_combo.count() - 1)
            item.setEnabled(False)
        self._local_model_changed()

    def _local_model_changed(self) -> None:
        if self.provider_combo.currentData()["id"] != "local-gguf":
            return
        if path := str(self.local_model_combo.currentData() or ""):
            self.model_edit.setText(Path(path).stem)

    def _open_local_model_directory(self) -> None:
        self.local_model_directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.local_model_directory)))

    def _translation_model_manager(self) -> ModelManager:
        data = self.local_model_directory.parents[2]
        paths = AppPaths(
            root=data.parent, data=data, config=data / "config", models=data / "models",
            cache=data / "cache", logs=data / "logs", temp=data / "temp",
            gpu_runtime=data / "gpu-runtime",
        )
        return ModelManager(paths, bundled_resource("models/manifest.json"))

    def _show_model_downloads(self) -> None:
        from .model_manager_dialog import ModelManagerDialog

        dialog = ModelManagerDialog(
            self._translation_model_manager(),
            offline=self.offline, task_type="translation",
            selected_translation_model_path=str(self.local_model_combo.currentData() or ""),
            parent=self,
        )
        dialog.exec()
        if dialog.selected_translation_model_path:
            self.saved_local_model_path = dialog.selected_translation_model_path
            self.local_model_combo.setCurrentIndex(-1)
        self._refresh_local_models()

    def _update_provider_note(self) -> None:
        provider_id = self.provider_combo.currentData()["id"]
        is_local_gguf = provider_id == "local-gguf"
        self.local_model_label.setVisible(is_local_gguf)
        self.local_model_widget.setVisible(is_local_gguf)
        self.model_edit.setReadOnly(is_local_gguf)
        self.base_url_edit.setReadOnly(is_local_gguf)
        self.key_edit.setEnabled(not is_local_gguf)
        if provider_id == "deepseek":
            self.provider_note.setText(
                "DeepSeek 当前官方入口为 https://api.deepseek.com；"
                "旧的 deepseek-chat / deepseek-reasoner 已停止使用，默认改为 deepseek-v4-flash。"
            )
        elif is_local_gguf:
            self.provider_note.setText(
                "把单个 .gguf 模型放进上面的固定目录后点击刷新。"
                "ASMR-Qwen 的“简中版”指将日语字幕翻译为简体中文，不是语音识别模型。"
                "Sakura 等已导入模型与 Q6/Q8 下载选项均可在“本地 GGUF 管理”中查看和应用。"
                "测试或翻译时会自动启动本机 llama.cpp CUDA 服务（127.0.0.1:8080），"
                "任务结束后自动释放；模型和运行组件均不会随更新删除。"
            )
        else:
            self.provider_note.clear()

    def _test_interface(self) -> None:
        values = self.values()
        if values.provider == "local-gguf" and not Path(values.local_model_path).is_file():
            QMessageBox.information(
                self,
                "尚未放入本地模型",
                f"请先把 .gguf 文件放入：\n{self.local_model_directory}",
            )
            return
        if not values.base_url or not values.model or not self.test_text_edit.text().strip():
            QMessageBox.information(self, "无法测试", "请填写 Base URL、模型名称和测试内容。")
            return
        is_local = values.base_url.startswith(("http://127.0.0.1", "http://localhost"))
        key = values.api_key or CredentialStore().get(values.provider) or ""
        if not is_local and not key:
            QMessageBox.information(self, "缺少 API Key", "请先输入或保存该服务的 API Key。")
            return
        self.test_button.setEnabled(False)
        self.test_button.setText(
            "正在加载模型…" if values.provider == "local-gguf" else "测试中…"
        )
        thread = InterfaceTestThread(
            ProviderConfig(
                id=values.provider,
                base_url=values.base_url,
                api_key=key,
                timeout_seconds=30,
            ),
            model=values.model,
            text=self.test_text_edit.text().strip(),
            local_model_path=values.local_model_path,
            local_runtime_directory=self.local_runtime_directory,
            log_directory=self.local_model_directory.parents[2] / "logs",
            parent=self,
        )
        thread.succeeded.connect(self._test_succeeded)
        thread.failed.connect(self._test_failed)
        thread.finished.connect(self._test_finished)
        self.test_thread = thread
        thread.start()

    def _test_succeeded(self, result: str) -> None:
        QMessageBox.information(self, "接口测试成功", result)

    def _test_failed(self, message: str) -> None:
        QMessageBox.critical(self, "接口测试失败", message)

    def _test_finished(self) -> None:
        thread = self.test_thread
        self.test_thread = None
        self.test_button.setEnabled(True)
        self.test_button.setText("测试接口")
        if thread:
            thread.deleteLater()

    def reject(self) -> None:
        if self.test_thread and self.test_thread.isRunning():
            self.test_thread.cancel()
            if not self.test_thread.wait(1500):
                self.test_thread.terminate()
                self.test_thread.wait(500)
        super().reject()

    def values(self) -> TranslationServiceSettings:
        preset = self.provider_combo.currentData()
        return TranslationServiceSettings(
            provider=preset["id"],
            base_url=self.base_url_edit.text().strip(),
            model=self.model_edit.text().strip(),
            api_key=self.key_edit.text(),
            structured_output=bool(preset["structured"]),
            local_model_path=(
                str(self.local_model_combo.currentData() or "")
                if preset["id"] == "local-gguf"
                else self.saved_local_model_path
            ),
        )
