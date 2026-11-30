from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from ..domain import ModelDescriptor, Segment
from ..local_translation import LocalLlamaServer
from ..providers.openai_compatible import OpenAICompatibleProvider, ProviderConfig
from ..review_audio import AudioReviewService
from ..semantic_review import ReviewCandidate, ReviewComparison, ReviewIssue, SemanticReviewer

_REASONS = {
    "possible_asr": "疑似听错",
    "possible_translation": "疑似翻错",
    "uncertain": "待确认",
}


class _ReviewThread(QThread):
    progress = Signal(int, int, str)

    def __init__(self, operation: Callable, parent=None) -> None:
        super().__init__(parent)
        self.operation = operation
        self.cancel = Event()
        self.result = None
        self.error = ""

    def run(self) -> None:
        try:
            self.result = self.operation(self.cancel, self.progress.emit)
        except Exception as exc:
            if not self.cancel.is_set():
                self.error = str(exc)


class SemanticReviewDialog(QDialog):
    def __init__(
        self,
        *,
        segments: list[Segment],
        media: Path | None,
        config: ProviderConfig,
        model: str,
        target_language: str,
        glossary: list[tuple[str, str]],
        local_server: LocalLlamaServer | None,
        local_model_path: str,
        audio_service: AudioReviewService,
        alternate_models: list[ModelDescriptor],
        device: str,
        compute_type: str,
        apply_choice: Callable[[Segment, ReviewCandidate], list[Segment]],
        initial_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("核对翻译 · 语义复核")
        self.resize(800, 590)
        self.segments = segments
        self.media = media
        self.config = config
        self.model = model
        self.target_language = target_language
        self.glossary = glossary
        self.local_server = local_server
        self.local_model_path = local_model_path
        self.audio_service = audio_service
        self.device = device
        self.compute_type = compute_type
        self.apply_choice = apply_choice
        self.thread: _ReviewThread | None = None
        self._receive: Callable | None = None
        self.comparison: ReviewComparison | None = None
        self.issues: list[ReviewIssue] = []
        self.manual_ids = {initial_id} if initial_id else set()
        self._play_range: tuple[int, int] | None = None

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.mediaStatusChanged.connect(self._on_media_status)
        self.player.positionChanged.connect(self._on_media_position)
        self.player.errorOccurred.connect(self._on_media_error)
        self.finished.connect(self._stop_playback)

        layout = QVBoxLayout(self)
        info = QLabel(
            "先扫描上下文找出可疑句；按需重听原声，再用中文对比。只在你点击采用后保存，不改时间轴。"
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        if urlsplit(config.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            warning = QLabel(
                "当前使用远程翻译服务；点击扫描或对比会发送相关字幕文本，不会上传录音。"
            )
            warning.setWordWrap(True)
            layout.addWidget(warning)
        scan_row = QHBoxLayout()
        self.scan_button = QPushButton("扫描当前字幕")
        self.scan_button.clicked.connect(self._scan)
        scan_row.addWidget(self.scan_button)
        self.all_rows = QComboBox()
        self.all_rows.addItem("切换到任意字幕…", None)
        for index, segment in enumerate(segments, 1):
            text = " ".join((segment.translated_text or "").split())[:65]
            self.all_rows.addItem(f"第 {index} 条 · {text}", segment.id)
        self.all_rows.activated.connect(self._add_manual)
        scan_row.addWidget(self.all_rows, 1)
        layout.addLayout(scan_row)

        self.issues_list = QListWidget()
        self.issues_list.currentItemChanged.connect(self._selection_changed)
        layout.addWidget(self.issues_list, 2)
        review_row = QHBoxLayout()
        self.play_button = QPushButton("播放这句原声")
        self.play_button.clicked.connect(self._play)
        review_row.addWidget(self.play_button)
        self.model_box = QComboBox()
        self.model_box.setAccessibleName("复听识别模型")
        for descriptor in alternate_models:
            self.model_box.addItem(descriptor.display_name, descriptor.id)
        if not alternate_models:
            self.model_box.addItem("无可用的其他识别模型", None)
        review_row.addWidget(self.model_box, 1)
        self.audio_button = QPushButton("复识别并对比")
        self.audio_button.clicked.connect(lambda: self._compare(use_audio=True))
        review_row.addWidget(self.audio_button)
        self.translate_button = QPushButton("仅重译这句")
        self.translate_button.clicked.connect(lambda: self._compare(use_audio=False))
        review_row.addWidget(self.translate_button)
        layout.addLayout(review_row)
        self.detail = QPlainTextEdit(readOnly=True)
        self.detail.setPlaceholderText("选中字幕后，这里显示原译文、复核原因和中文候选。")
        layout.addWidget(self.detail, 3)
        choice_row = QHBoxLayout()
        self.candidates = QComboBox()
        self.candidates.setAccessibleName("中文候选")
        self.candidates.currentIndexChanged.connect(self._update_controls)
        choice_row.addWidget(self.candidates, 1)
        self.apply_button = QPushButton("采用选中结果")
        self.apply_button.clicked.connect(self._apply)
        choice_row.addWidget(self.apply_button)
        layout.addLayout(choice_row)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        footer = QHBoxLayout()
        self.status = QLabel("尚未扫描；也可选择任意一句单独复核。")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.cancel_button = QPushButton("停止复核")
        self.cancel_button.clicked.connect(self._cancel)
        footer.addWidget(self.cancel_button)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)
        footer.addWidget(self.close_button)
        layout.addLayout(footer)
        self._fill_results(initial_id)

    def _fill_results(self, selected_id: str | None = None) -> None:
        self.issues_list.clear()
        issues = {item.segment_id: item for item in self.issues}
        selected_item = None
        for index, segment in enumerate(self.segments, 1):
            issue = issues.get(segment.id)
            if not issue and segment.id not in self.manual_ids:
                continue
            kind = _REASONS[issue.kind] if issue else "手动复核"
            text = " ".join((segment.translated_text or "").split())[:90]
            item = QListWidgetItem(f"第 {index} 条 · {kind} · {text}")
            item.setData(Qt.ItemDataRole.UserRole, segment.id)
            if issue:
                item.setToolTip(issue.reason)
            self.issues_list.addItem(item)
            if selected_id == segment.id:
                selected_item = item
        if selected_item:
            self.issues_list.setCurrentItem(selected_item)
        elif self.issues_list.count():
            self.issues_list.setCurrentRow(0)
        else:
            self._selection_changed()

    def _selected(self) -> Segment | None:
        item = self.issues_list.currentItem()
        key = item.data(Qt.ItemDataRole.UserRole) if item else None
        return next((segment for segment in self.segments if segment.id == key), None)

    def _add_manual(self, index: int) -> None:
        key = self.all_rows.itemData(index)
        if key:
            self.manual_ids.add(key)
            self._fill_results(key)
            self.all_rows.setCurrentIndex(0)

    def _selection_changed(self, *_args) -> None:
        self._stop_playback()
        self.comparison = None
        self.candidates.clear()
        row = self._selected()
        if row:
            issue = next((item for item in self.issues if item.segment_id == row.id), None)
            self.detail.setPlainText(
                f"当前中文：{row.translated_text}\n日文原稿：{row.source_text}\n"
                f"\n复核原因：{issue.reason if issue else '手动选择'}"
            )
        else:
            self.detail.clear()
        self._update_controls()

    def _update_controls(self, *_args) -> None:
        idle = self.thread is None
        selected = self._selected() is not None
        self.scan_button.setEnabled(idle)
        self.all_rows.setEnabled(idle)
        self.issues_list.setEnabled(idle)
        self.model_box.setEnabled(idle and bool(self.media and self.model_box.currentData()))
        self.play_button.setEnabled(idle and selected and bool(self.media))
        self.audio_button.setEnabled(
            idle and selected and bool(self.media and self.model_box.currentData())
        )
        self.translate_button.setEnabled(idle and selected)
        self.candidates.setEnabled(idle and self.candidates.count() > 1)
        self.apply_button.setEnabled(idle and self.candidates.currentData() is not None)
        self.close_button.setEnabled(idle)
        self.cancel_button.setEnabled(not idle and not self.thread.cancel.is_set())

    def _with_reviewer(self, cancelled: Event, progress: Callable, action: Callable):
        if cancelled.is_set():
            return None
        if self.local_server:
            progress(0, 0, "正在启动本地复核模型…")
            self.local_server.start(
                Path(self.local_model_path), self.config.base_url, cancel_event=cancelled
            )
        if cancelled.is_set():
            return None
        provider = OpenAICompatibleProvider(self.config)
        try:
            reviewer = SemanticReviewer(
                provider,
                model=self.model,
                target_language=self.target_language,
                glossary=self.glossary,
            )
            return action(reviewer)
        finally:
            provider.close()

    def _start(self, operation: Callable, receive: Callable) -> None:
        if self.thread is not None:
            return
        self._stop_playback()
        thread = _ReviewThread(operation, self)
        self.thread = thread
        self._receive = receive
        self._show_progress(0, 0, "准备复核…")
        thread.progress.connect(self._show_progress)
        thread.finished.connect(self._finished)
        thread.finished.connect(thread.deleteLater)
        self._update_controls()
        thread.start()

    def _show_progress(self, done: int, total: int, stage: str) -> None:
        if self.thread and self.thread.cancel.is_set():
            return
        self.progress.setRange(0, total)
        if total:
            self.progress.setValue(done)
            stage = f"{stage} {done}/{total}"
        self.progress.show()
        self.status.setText(stage)

    def _finished(self) -> None:
        thread, receive = self.thread, self._receive
        self.thread = None
        self._receive = None
        if thread is None or receive is None:
            return
        self.progress.hide()
        if thread.cancel.is_set():
            self.status.setText("已停止复核。没有自动修改字幕。")
        elif thread.error:
            self.status.setText(f"复核未完成：{thread.error}")
        else:
            receive(thread.result)
        self._update_controls()

    def _scan(self) -> None:
        def operation(cancelled, progress):
            return self._with_reviewer(
                cancelled,
                progress,
                lambda reviewer: reviewer.scan(
                    self.segments,
                    cancelled=cancelled.is_set,
                    progress=lambda done, total: progress(done, total, "正在检查字幕上下文"),
                ),
            )

        def receive(result):
            self.issues = result
            self._fill_results()
            self.status.setText(
                f"发现 {len(result)} 条可疑字幕。"
                if result
                else "未发现明显异常；这不代表每句都正确，也可以手动复核。"
            )

        self._start(operation, receive)

    def _compare(self, *, use_audio: bool) -> None:
        row = self._selected()
        model_id = self.model_box.currentData()
        if not row or (use_audio and not (self.media and model_id)):
            return
        self._selection_changed()

        def operation(cancelled, progress):
            candidate_texts = []
            if use_audio:
                progress(0, 0, "正在局部复识别原声…")
                # Do not keep two large local models resident on this GPU.
                if self.local_server:
                    self.local_server.stop()
                candidate = self.audio_service.run(
                    self.media,
                    row.start_ms,
                    row.end_ms,
                    model_id=model_id,
                    device=self.device,
                    compute_type=self.compute_type,
                    should_stop=cancelled.is_set,
                )
                if candidate:
                    candidate_texts.append(candidate.text)
            progress(0, 0, "正在生成中文对比…")
            return self._with_reviewer(
                cancelled,
                progress,
                lambda reviewer: reviewer.compare(
                    self.segments,
                    segment_id=row.id,
                    candidate_texts=candidate_texts,
                    cancelled=cancelled.is_set,
                ),
            )

        def receive(comparison: ReviewComparison):
            self.comparison = comparison
            lines = [f"当前中文：{row.translated_text}", f"日文原稿：{row.source_text}", ""]
            lines.append(comparison.reason)
            if use_audio and all(candidate.is_original for candidate in comparison.candidates):
                lines.append("复识别没有提供更明确的不同日文候选；以下仅供重译对比。")
            self.candidates.addItem("保留当前字幕", None)
            for index, candidate in enumerate(comparison.candidates):
                kind = "仅重译" if candidate.is_original else "复识别候选"
                if index == comparison.recommended_index:
                    kind += "（建议）"
                lines.append(f"\n{kind}：{candidate.translated_text}")
                if not candidate.is_original:
                    lines.append(f"候选日文：{candidate.source_text}")
                if (candidate.source_text, candidate.translated_text) != (
                    row.source_text,
                    row.translated_text,
                ):
                    text = " ".join(candidate.translated_text.split())[:85]
                    self.candidates.addItem(f"{kind} · {text}", index)
            self.detail.setPlainText("\n".join(lines))
            self.status.setText("请对比后选择；默认保留当前字幕。")

        self._start(operation, receive)

    def _apply(self) -> None:
        row = self._selected()
        index = self.candidates.currentData()
        if row is None or self.comparison is None or index is None:
            return
        candidate = self.comparison.candidates[index]
        try:
            self.segments = self.apply_choice(row, candidate)
        except Exception as exc:
            QMessageBox.warning(self, "未保存复核结果", str(exc))
            return
        self.issues = [issue for issue in self.issues if issue.segment_id != row.id]
        self.manual_ids.add(row.id)
        combo_index = self.all_rows.findData(row.id)
        if combo_index > 0:
            self.all_rows.setItemText(
                combo_index,
                f"第 {combo_index} 条 · {' '.join(candidate.translated_text.split())[:65]}",
            )
        self._fill_results(row.id)
        self.status.setText("已更新这一条中文 SRT，原始字幕和时间戳未变。")

    def _cancel(self) -> None:
        if self.thread:
            self.thread.cancel.set()
            self.status.setText("已请求停止；等待当前短音频或接口请求结束。")
            self._update_controls()

    def reject(self) -> None:
        if self.thread:
            self._cancel()
            return
        super().reject()

    def _play(self) -> None:
        row = self._selected()
        if row and self.media:
            self._stop_playback()
            self._play_range = (row.start_ms, row.end_ms)
            self.player.setSource(QUrl.fromLocalFile(str(self.media)))

    def _on_media_status(self, status) -> None:
        if self._play_range and status == QMediaPlayer.MediaStatus.LoadedMedia:
            self.player.setPosition(self._play_range[0])
            self.player.play()
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._stop_playback()

    def _on_media_position(self, position: int) -> None:
        if self._play_range and position >= self._play_range[1]:
            self._stop_playback()

    def _on_media_error(self, _error, _message) -> None:
        self._stop_playback()
        self.status.setText("无法在复核窗口播放此媒体格式，仍可使用局部复识别。")

    def _stop_playback(self, *_args) -> None:
        self._play_range = None
        self.player.stop()
        if not self.player.source().isEmpty():
            self.player.setSource(QUrl())
