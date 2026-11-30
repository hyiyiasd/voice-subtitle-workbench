from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from voice_subtitle_translator.model_manager import ModelManager
from voice_subtitle_translator.qwen3_runtime import Qwen3ASRRuntime


class ModelDownloadThread(QThread):
    # Model packages can exceed Qt's signed 32-bit integer range.
    progress = Signal(object, object)
    status = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, manager: ModelManager, model_id: str, *, offline: bool, parent=None) -> None:
        super().__init__(parent)
        self.manager = manager
        self.model_id = model_id
        self.offline = offline

    def run(self) -> None:
        try:
            self.manager.download(
                self.model_id,
                offline=self.offline,
                on_progress=lambda done, total: self.progress.emit(done, total),
                on_status=self.status.emit,
            )
            self.succeeded.emit(self.model_id)
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelManagerDialog(QDialog):
    def __init__(
        self,
        manager: ModelManager,
        *,
        offline: bool,
        selected_model_id: str = "reazonspeech-k2-ja",
        task_type: str = "asr",
        selected_translation_model_path: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.manager = manager
        self.offline = offline
        if task_type not in {"asr", "translation"}:
            raise ValueError(f"未知模型用途：{task_type}")
        self.task_type = task_type
        self._selected_asr_model_id = selected_model_id
        self._selected_translation_model_path = ""
        self._current_translation_model_path = selected_translation_model_path
        self._local_gguf_paths: dict[str, Path] = {}
        self.download_thread: ModelDownloadThread | None = None
        self.setWindowTitle("本地 GGUF 管理" if task_type == "translation" else "语音识别模型管理")
        self.resize(1080, 700)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["模型", "语言", "大小", "许可证", "预计显存", "状态", "推荐场景"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.currentCellChanged.connect(self._show_details)

        self.show_unavailable_checkbox = QCheckBox("显示尚未集成或无公开权重的模型")
        self.show_unavailable_checkbox.setToolTip(
            "这些模型不能直接用于本软件，仅保留官方信息和未来兼容说明"
        )
        self.show_unavailable_checkbox.toggled.connect(self._refresh)
        self.show_unavailable_checkbox.setVisible(task_type == "asr")

        details_title = QLabel("模型介绍")
        details_title.setStyleSheet("font-size: 15px; font-weight: 600")
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        self.details.setMinimumHeight(150)

        mode = "离线模式：禁止下载\n" if offline else ""
        self.status = QLabel(f"{mode}模型总目录：{manager.paths.models.resolve()}")
        self.status.setWordWrap(True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumHeight(24)
        self.progress_bar.setVisible(False)
        self.download_button = QPushButton("下载所选")
        self.download_button.clicked.connect(self._primary_action)
        self.source_button = QPushButton("打开官方页面")
        self.source_button.clicked.connect(self._open_selected_source)
        self.verify_button = QPushButton("校验所选")
        self.verify_button.clicked.connect(self._verify_selected)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.accept)
        self.refresh_button = QPushButton("刷新本地模型")
        self.refresh_button.clicked.connect(self._refresh)
        self.refresh_button.setVisible(task_type == "translation")
        self.folder_button = QPushButton("打开 GGUF 文件夹")
        self.folder_button.clicked.connect(self._open_gguf_directory)
        self.folder_button.setVisible(task_type == "translation")

        buttons = QHBoxLayout()
        buttons.addWidget(self.folder_button)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        buttons.addWidget(self.source_button)
        buttons.addWidget(self.download_button)
        buttons.addWidget(self.verify_button)
        buttons.addWidget(self.close_button)
        layout = QVBoxLayout(self)
        purpose = QLabel(
            "管理本地 GGUF 翻译模型：已放入的 Sakura 等模型与可下载的模型一起显示。"
            "不会自动下载或切换；放入文件后点击“刷新本地模型”。"
            if task_type == "translation"
            else "音频 → 原文字幕。Anime Whisper、Qwen3-ASR 属于识别模型，不负责翻译。"
        )
        purpose.setWordWrap(True)
        layout.addWidget(purpose)
        layout.addWidget(self.table)
        layout.addWidget(self.show_unavailable_checkbox)
        layout.addWidget(details_title)
        layout.addWidget(self.details)
        layout.addWidget(self.status)
        layout.addWidget(self.progress_bar)
        layout.addLayout(buttons)
        self._refresh()
        if task_type == "asr":
            self._select_asr_model_row()
        elif selected_translation_model_path:
            for row in range(self.table.rowCount()):
                model_id = str(self.table.item(row, 0).data(256))
                path = self._translation_path(model_id)
                if path and path.resolve() == Path(selected_translation_model_path).resolve():
                    self.table.selectRow(row)
                    break

    @property
    def selected_translation_model_path(self) -> str:
        return self._selected_translation_model_path

    @property
    def selected_asr_model_id(self) -> str:
        return self._selected_asr_model_id

    def _select_asr_model_row(self, _index: int = -1) -> None:
        model_id = self.selected_asr_model_id
        for row in range(self.table.rowCount()):
            if str(self.table.item(row, 0).data(256)) == model_id:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                return

    def _can_apply(self, model) -> bool:
        descriptor = model.descriptor
        return (
            descriptor.id != "silero-vad-v6"
            and model.task_type == "asr"
            and bool(model.artifacts)
            and descriptor.runtime in {"sherpa-onnx", "ctranslate2", "transformers-qwen3-asr"}
            and (descriptor.runtime != "transformers-qwen3-asr"
                 or Qwen3ASRRuntime(self.manager.paths).is_ready())
        )

    def _refresh(self) -> None:
        previous = self.table.item(self.table.currentRow(), 0)
        previous_id = str(previous.data(256)) if previous else ""
        self.table.setRowCount(0)
        self._local_gguf_paths.clear()
        for model in self.manager.models.values():
            if model.task_type != self.task_type:
                continue
            descriptor = model.descriptor
            supported = descriptor.id == "silero-vad-v6" or self._can_apply(model)
            translation = model.task_type == "translation"
            if (
                not supported and not model.downloadable
                and not self.show_unavailable_checkbox.isChecked()
            ):
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            installed = self.manager.is_installed(descriptor.id)
            if translation:
                path = self.manager.translation_model_path(descriptor.id)
                current = path and str(path.resolve()) == self._current_translation_model_path
                status = (
                    "已安装 · 当前使用" if installed and current
                    else ("已安装 · 可选为翻译模型" if installed else "未安装 · 翻译模型")
                )
            elif descriptor.runtime == "transformers-qwen3-asr" and not supported:
                status = "权重已下载 · 运行环境未安装" if installed else "未下载 · 需独立运行环境"
            elif not supported and model.downloadable:
                status = "权重已下载 · 运行待接入" if installed else "未下载 · 运行待接入"
            elif not supported:
                status = (
                    "运行时未集成"
                    if descriptor.runtime not in {"sherpa-onnx", "ctranslate2"}
                    else "无可用公开权重"
                )
            else:
                status = (
                    "已安装 · 当前使用"
                    if installed and descriptor.id == self._selected_asr_model_id
                    else ("已安装" if installed else "未安装")
                )
            values = [
                descriptor.display_name,
                _format_languages(descriptor.languages),
                _format_size(descriptor.size_bytes) if descriptor.size_bytes else "暂未公布",
                descriptor.license,
                (
                    f"约 {descriptor.recommended_vram_mb} MB"
                    if descriptor.recommended_vram_mb
                    else "无需独显"
                ),
                status,
                model.recommendation or model.note,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(256, descriptor.id)
                self.table.setItem(row, column, item)
        if self.task_type == "translation":
            self._append_local_gguf_models()
        self.table.resizeColumnsToContents()
        if self.table.rowCount():
            selected_row = next(
                (row for row in range(self.table.rowCount())
                 if str(self.table.item(row, 0).data(256)) == previous_id), 0
            )
            self.table.selectRow(selected_row)
            self._show_details(selected_row, 0, -1, -1)

    def _translation_path(self, model_id: str) -> Path | None:
        if model_id in self._local_gguf_paths:
            return self._local_gguf_paths[model_id]
        return self.manager.translation_model_path(model_id)

    def _open_gguf_directory(self) -> None:
        directory = self.manager.paths.models / "translation" / "gguf"
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve())))

    def _append_local_gguf_models(self) -> None:
        directory = self.manager.paths.models / "translation" / "gguf"
        known_paths = {
            path.resolve()
            for model_id, model in self.manager.models.items()
            if model.task_type == "translation"
            and (path := self.manager.translation_model_path(model_id)) is not None
        }
        candidates = set(directory.rglob("*.gguf"))
        if self._current_translation_model_path:
            candidates.add(Path(self._current_translation_model_path))
        for candidate in sorted(candidates, key=lambda item: str(item).casefold()):
            path = candidate.resolve()
            if path in known_paths or not path.is_file() or path.suffix.lower() != ".gguf":
                continue
            known_paths.add(path)
            model_id = f"local-gguf:{path}"
            self._local_gguf_paths[model_id] = path
            current = (
                bool(self._current_translation_model_path)
                and path == Path(self._current_translation_model_path).resolve()
            )
            row = self.table.rowCount()
            self.table.insertRow(row)
            values = [
                path.stem, "依模型而定", _format_size(path.stat().st_size),
                "见模型说明", "依模型而定",
                "已导入 · 当前使用" if current else "已导入 · 可应用",
                "本地 GGUF 文件（未做清单哈希校验）",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(256, model_id)
                self.table.setItem(row, column, item)

    def _show_local_gguf_details(self, path: Path) -> None:
        running = bool(self.download_thread and self.download_thread.isRunning())
        self.download_button.setText("应用所选")
        self.download_button.setEnabled(path.is_file() and not running)
        self.source_button.setEnabled(False)
        self.verify_button.setEnabled(False)
        self.details.setHtml(
            f"<h3>{escape(path.stem)}</h3>"
            f"<p><b>类型：</b>已导入的本地 GGUF 翻译模型<br>"
            f"<b>文件：</b><code>{escape(str(path))}</code><br>"
            "<b>运行时：</b>llama.cpp</p>"
            "<p>点击“应用所选”即可使用，不会重新下载、移动或修改该模型文件。</p>"
            "<p>此文件不在内置下载清单中，无法验证官方 SHA-256；"
            "文件存在不代表已通过完整性或运行兼容性测试。"
            "实际语言、许可证、显存需求和用途以模型作者说明为准。</p>"
        )

    def _show_details(
        self, current_row: int, _current_column: int, _previous_row: int, _previous_column: int
    ) -> None:
        if current_row < 0 or not self.table.item(current_row, 0):
            self.details.clear()
            return
        model_id = str(self.table.item(current_row, 0).data(256))
        if model_id in self._local_gguf_paths:
            self._show_local_gguf_details(self._local_gguf_paths[model_id])
            return
        model = self.manager.models[model_id]
        self.source_button.setEnabled(bool(model.descriptor.source))
        descriptor = model.descriptor
        download_running = bool(self.download_thread and self.download_thread.isRunning())
        installed = self.manager.is_installed(model_id)
        can_apply = installed and (
            self._can_apply(model) or self.manager.translation_model_path(model_id) is not None
        )
        if can_apply:
            self.download_button.setText("应用所选")
            self.download_button.setEnabled(not download_running)
        elif installed:
            self.download_button.setText(
                "已安装" if model_id == "silero-vad-v6"
                else "权重已下载（运行环境未安装）"
                if descriptor.runtime == "transformers-qwen3-asr"
                else "权重已下载（运行待接入）"
            )
            self.download_button.setEnabled(False)
        elif model.downloadable:
            self.download_button.setText("下载所选")
            self.download_button.setEnabled(not download_running and not self.offline)
        else:
            self.download_button.setText("暂不可用")
            self.download_button.setEnabled(False)
        self.verify_button.setEnabled(bool(model.artifacts) and not download_running)
        availability = "可自动下载" if model.downloadable else "暂不提供自动下载"
        if model.download_mirrors:
            mirror_hosts = " → ".join(_host(url) for url in model.download_mirrors)
            download_channel = f"{mirror_hosts} → huggingface.co（自动回退）"
        else:
            download_channel = "官方源"
        note = f"<p><b>注意：</b>{escape(model.note)}</p>" if model.note else ""
        source = escape(descriptor.source)
        install_path = escape(str(self.manager.model_path(model_id).resolve()))
        self.details.setHtml(
            f"<h3>{escape(descriptor.display_name)}</h3>"
            f"<p>{escape(model.description or '暂无详细介绍。')}</p>"
            f"<p><b>推荐场景：</b>{escape(model.recommendation or '未指定')}<br>"
            f"<b>用途：</b>{'字幕文字翻译' if model.task_type == 'translation' else '语音识别'}<br>"
            f"<b>语言：</b>{escape(_format_languages(descriptor.languages))}　"
            f"<b>运行时：</b>{escape(descriptor.runtime)}　"
            f"<b>下载：</b>{availability}<br>"
            f"<b>下载通道：</b>{download_channel}<br>"
            f"<b>安装目录：</b><code>{install_path}</code><br>"
            f'<b>来源：</b><a href="{source}">{source}</a></p>'
            f"<p>自动下载失败时，可按模型清单中的文件结构手动放入上述目录，然后点击“校验所选”。</p>"
            f"<p>仅点击“下载所选”后才会下载；不会自动切换当前使用的模型。</p>"
            f"{note}"
        )

    def _selected_model_id(self) -> str | None:
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "未选择模型", "请先选择一个模型。")
            return None
        return str(self.table.item(row, 0).data(256))

    def _open_selected_source(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            return
        if model_id in self._local_gguf_paths:
            return
        QDesktopServices.openUrl(QUrl(self.manager.models[model_id].descriptor.source))

    def _primary_action(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            return
        if model_id in self._local_gguf_paths:
            path = self._local_gguf_paths[model_id]
            if not path.is_file():
                QMessageBox.information(self, "文件不存在", "模型文件已移走，请刷新本地模型。")
                self._refresh()
                return
            self._selected_translation_model_path = str(path)
            self.accept()
            return
        model = self.manager.models[model_id]
        translation_path = self.manager.translation_model_path(model_id)
        if self.manager.is_installed(model_id) and translation_path is not None:
            self._selected_translation_model_path = str(translation_path)
            self.accept()
            return
        if self.manager.is_installed(model_id) and self._can_apply(model):
            self._selected_asr_model_id = model_id
            self.status.setText(
                f"已应用识别模型：{model.descriptor.display_name}\n"
                f"模型目录：{self.manager.model_path(model_id).resolve()}"
            )
            self.accept()
            return
        self._download_selected(model_id)

    def _download_selected(self, model_id: str) -> None:
        if self.download_thread and self.download_thread.isRunning():
            return
        model = self.manager.models[model_id]
        size = _format_size(model.descriptor.size_bytes)
        if QMessageBox.question(
            self,
            "确认下载模型",
            f"下载：{model.descriptor.display_name}\n大小：{size}\n"
            f"保存目录：{self.manager.model_path(model_id).resolve()}\n\n"
            "只下载权重，不自动切换模型或安装推理依赖。\n"
            f"{model.note}\n\n现在开始下载吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self.download_button.setEnabled(False)
        self.close_button.setEnabled(False)
        self.status.setText(
            f"正在下载并校验：{model_id}\n保存目录：{self.manager.model_path(model_id).resolve()}"
        )
        thread = ModelDownloadThread(self.manager, model_id, offline=self.offline, parent=self)
        thread.succeeded.connect(self._download_succeeded)
        thread.failed.connect(self._download_failed)
        thread.progress.connect(self._download_progress)
        thread.status.connect(self.status.setText)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._download_finished)
        self.download_thread = thread
        thread.start()

    def _download_finished(self) -> None:
        self.download_thread = None
        self.close_button.setEnabled(True)
        self._show_details(self.table.currentRow(), 0, -1, -1)

    def done(self, result: int) -> None:
        if self.download_thread and self.download_thread.isRunning():
            QMessageBox.information(self, "下载尚未完成", "请等待下载结束后关闭窗口。")
            return
        super().done(result)

    def _download_succeeded(self, model_id: str) -> None:
        self.download_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status.setText(
            f"下载和校验完成：{model_id}\n保存目录：{self.manager.model_path(model_id).resolve()}"
        )
        self._refresh()
        for row in range(self.table.rowCount()):
            if str(self.table.item(row, 0).data(256)) == model_id:
                self.table.selectRow(row)
                break

    def _download_failed(self, message: str) -> None:
        self.download_button.setEnabled(True)
        self.progress_bar.setVisible(False)
        model_id = (
            self.download_thread.model_id if self.download_thread else self._selected_model_id()
        )
        target = (
            self._local_gguf_paths[model_id].parent
            if model_id in self._local_gguf_paths
            else self.manager.model_path(model_id).resolve()
            if model_id
            else self.manager.paths.models.resolve()
        )
        self.status.setText(f"下载失败\n手动放置目录：{target}")
        QMessageBox.critical(
            self,
            "模型下载失败",
            f"{message}\n\n你可以自行下载模型文件并放到：\n{target}\n\n放置完成后点击“校验所选”。",
        )

    def _download_progress(self, completed: int, total: int) -> None:
        self.progress_bar.setVisible(True)
        scale = 10_000
        self.progress_bar.setRange(0, scale)
        self.progress_bar.setValue(min(scale, round(completed / max(total, 1) * scale)))
        self.progress_bar.setFormat(f"{_format_size(completed)} / {_format_size(total)}")

    def _verify_selected(self) -> None:
        model_id = self._selected_model_id()
        if not model_id or model_id in self._local_gguf_paths:
            return
        try:
            self.manager.verify(model_id)
            model_path = self.manager.model_path(model_id).resolve()
            QMessageBox.information(
                self,
                "校验完成",
                f"{model_id} 校验通过。\n\n模型目录：\n{model_path}",
            )
            self._refresh()
            for row in range(self.table.rowCount()):
                if str(self.table.item(row, 0).data(256)) == model_id:
                    self.table.selectRow(row)
                    break
        except Exception as exc:
            QMessageBox.critical(
                self,
                "校验失败",
                f"{exc}\n\n请检查模型目录：\n{self.manager.model_path(model_id).resolve()}",
            )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.download_thread and self.download_thread.isRunning():
            QMessageBox.information(self, "下载尚未完成", "请等待当前文件下载并校验完成。")
            event.ignore()
            return
        super().closeEvent(event)


def _format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for suffix in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or suffix == "TB":
            return f"{value:.1f} {suffix}"
        value /= 1024
    return f"{size_bytes} B"


def _format_languages(languages: tuple[str, ...]) -> str:
    names = {"multilingual": "多语言", "ja": "日语", "en": "英语", "zh-Hans": "简体中文"}
    return "/".join(names.get(language, language) for language in languages)


def _host(url: str) -> str:
    return url.split("/", 3)[2] if "://" in url else url
