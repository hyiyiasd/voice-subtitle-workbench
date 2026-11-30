from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import deque
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlsplit

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableView,
    QTabWidget,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from voice_subtitle_translator import APP_NAME, AUTHOR, BILIBILI_URL, GITHUB_URL, __version__
from voice_subtitle_translator.credentials import CredentialStore
from voice_subtitle_translator.domain import (
    DubbingResult,
    DubbingSettings,
    ProjectSettings,
    Segment,
    TaskKind,
    TaskStatus,
)
from voice_subtitle_translator.dubbing import (
    DubbingCancelledError,
    DubbingService,
    VoiceModelManager,
)
from voice_subtitle_translator.gpu_runtime import GPURuntimeManager, selected_profile
from voice_subtitle_translator.index_tts_runtime import IndexTTSClient, VoiceRuntimeManager
from voice_subtitle_translator.local_translation import LocalLlamaServer
from voice_subtitle_translator.model_manager import ModelManager
from voice_subtitle_translator.paths import AppPaths, bundled_resource
from voice_subtitle_translator.pipeline import (
    PipelineCoordinator,
    TranslationCancelledError,
    TranslationRunResult,
)
from voice_subtitle_translator.project import Project, quick_file_fingerprint
from voice_subtitle_translator.providers.openai_compatible import (
    OpenAICompatibleProvider,
    ProviderConfig,
)
from voice_subtitle_translator.quality import apply_quality_flags
from voice_subtitle_translator.qwen3_runtime import Qwen3ASRRuntime
from voice_subtitle_translator.review_audio import AudioReviewService, available_review_models
from voice_subtitle_translator.review_changes import apply_review_choice
from voice_subtitle_translator.settings import SettingsStore
from voice_subtitle_translator.subtitles import (
    ExportContent,
    ExportFormat,
    InvalidSubtitleError,
    LocalTranslationMismatchError,
    export_subtitles,
    parse_srt,
    validate_local_translation,
)
from voice_subtitle_translator.transcription import (
    TranscriptionCancelledError,
    TranscriptionService,
)
from voice_subtitle_translator.worker_client import WorkerClient

from .batch_operation_dialog import BatchOperationDialog
from .gpu_settings_dialog import GPUSettingsDialog
from .model_manager_dialog import ModelManagerDialog
from .player import MpvPlayerWidget
from .semantic_review_dialog import SemanticReviewDialog
from .translation_settings_dialog import TranslationSettingsDialog
from .voice_settings_dialog import VoiceSettingsDialog
from .waveform import WaveformWidget

MEDIA_SUFFIXES = {
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
}
SOURCE_SUBTITLE_SUFFIXES = {".srt"}
SUPPORTED_INPUT_SUFFIXES = MEDIA_SUFFIXES | SOURCE_SUBTITLE_SUFFIXES
TASK_PATH_ROLE = int(Qt.ItemDataRole.UserRole)
TASK_LABEL_ROLE = TASK_PATH_ROLE + 1


class SegmentTableModel(QAbstractTableModel):
    HEADERS = ["锁定", "开始", "结束", "原文", "译文", "问题"]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        self.segments: list[Segment] = []

    def set_project(self, project: Project | None) -> None:
        self.beginResetModel()
        self.project = project
        self.segments = [] if project is None else project.list_segments()
        self.endResetModel()

    def refresh(self) -> None:
        self.set_project(self.project)

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self.segments)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802, B008
        return len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        segment = self.segments[index.row()]
        column = index.column()
        if column == 0 and role == Qt.ItemDataRole.CheckStateRole:
            return Qt.CheckState.Checked if segment.human_locked else Qt.CheckState.Unchecked
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            values = [
                "",
                _format_milliseconds(segment.start_ms),
                _format_milliseconds(segment.end_ms),
                segment.source_text,
                segment.translated_text or "",
                "、".join(sorted(segment.quality_flags)),
            ]
            return values[column]
        if role == Qt.ItemDataRole.ToolTipRole and column == 4 and segment.translated_text:
            if not segment.has_valid_translation:
                return "原文已修改，此译文已过期。"
        return None

    def flags(self, index):
        value = super().flags(index)
        if not index.isValid():
            return value
        if index.column() == 0:
            return value | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
        if index.column() in (1, 2, 3, 4):
            return value | Qt.ItemFlag.ItemIsEditable
        return value

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):  # noqa: N802
        if not self.project or not index.isValid():
            return False
        segment = self.segments[index.row()]
        try:
            if index.column() == 0 and role == Qt.ItemDataRole.CheckStateRole:
                locked = value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked
                self.project.set_human_locked(segment.id, locked)
            elif index.column() == 3 and role == Qt.ItemDataRole.EditRole:
                self.project.update_source_text(segment.id, str(value), lock=True)
            elif index.column() == 4 and role == Qt.ItemDataRole.EditRole:
                self.project.save_translation(segment.id, str(value))
            elif index.column() in (1, 2) and role == Qt.ItemDataRole.EditRole:
                milliseconds = _parse_timestamp(str(value))
                start = milliseconds if index.column() == 1 else segment.start_ms
                end = milliseconds if index.column() == 2 else segment.end_ms
                if start < 0 or end <= start:
                    return False
                with self.project.connection:
                    self.project.connection.execute(
                        "UPDATE segments SET start_ms=?, end_ms=?, "
                        "updated_at=CURRENT_TIMESTAMP WHERE id=?",
                        (start, end, segment.id),
                    )
            else:
                return False
        except (ValueError, TypeError):
            return False
        self.refresh()
        return True


class TranslationThread(QThread):
    progress = Signal(int, int, str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        project_path: Path,
        config: ProviderConfig,
        prompt: str,
        glossary: list[tuple[str, str]],
        source_fingerprint: str,
        translation_fingerprint: str,
        local_server: LocalLlamaServer | None = None,
        local_model_path: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.project_path = project_path
        self.config = config
        self.prompt = prompt
        self.glossary = glossary
        self.source_fingerprint = source_fingerprint
        self.translation_fingerprint = translation_fingerprint
        self.local_server = local_server
        self.local_model_path = local_model_path
        self._stop_requested = Event()
        self._pause_requested = Event()
        self._provider_lock = Lock()
        self._provider: OpenAICompatibleProvider | None = None

    def run(self) -> None:
        provider: OpenAICompatibleProvider | None = None
        try:
            if self.config.id == "local-gguf":
                if self.local_server is None:
                    raise RuntimeError("没有配置本地 GGUF 推理服务。")
                self.progress.emit(0, 0, "正在加载本地模型（首次可能需要几十秒）")
                self.local_server.start(
                    Path(self.local_model_path),
                    self.config.base_url,
                    cancel_event=self._stop_requested,
                )
            if self._stop_requested.is_set():
                raise TranslationCancelledError
            provider = OpenAICompatibleProvider(self.config)
            with self._provider_lock:
                self._provider = provider
            with Project.open(self.project_path) as project:
                result = PipelineCoordinator(project).translate_pending(
                    provider,
                    prompt=self.prompt,
                    glossary=self.glossary,
                    provider_parameters={
                        "provider": self.config.id,
                        "base_url": self.config.base_url.rstrip("/"),
                        "structured_output": self.config.structured_output,
                    },
                    on_progress=lambda done, total, stage: self.progress.emit(
                        done, total, stage
                    ),
                    should_pause=self._pause_requested.is_set,
                    should_stop=self._stop_requested.is_set,
                    source_fingerprint=self.source_fingerprint,
                    translation_fingerprint=self.translation_fingerprint,
                )
            self.succeeded.emit(result)
        except TranslationCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._stop_requested.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        finally:
            if provider:
                try:
                    provider.close()
                except Exception:
                    pass
            with self._provider_lock:
                self._provider = None

    def force_stop(self) -> None:
        self._stop_requested.set()
        with self._provider_lock:
            provider = self._provider
        if provider:
            try:
                provider.close()
            except Exception:
                pass
        if self.local_server and self.config.id == "local-gguf":
            self.local_server.stop()

    def request_pause(self) -> None:
        """Finish the active request, then stop before starting another one."""
        self._pause_requested.set()


class TranscriptionThread(QThread):
    progress = Signal(str, int, int)
    succeeded = Signal(str, int, str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        project_path: Path,
        paths: AppPaths,
        model_id: str,
        device: str,
        compute_type: str,
        prepare_emotion: bool = False,
        dubbing_settings: DubbingSettings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.project_path = project_path
        self.paths = paths
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self.prepare_emotion = prepare_emotion
        self.dubbing_settings = dubbing_settings
        self._stop_requested = Event()
        self._worker_lock = Lock()
        self._active_worker: WorkerClient | None = None

    def _worker_changed(self, worker: WorkerClient | None) -> None:
        with self._worker_lock:
            self._active_worker = worker

    def force_stop(self) -> None:
        self._stop_requested.set()
        with self._worker_lock:
            worker = self._active_worker
        if worker:
            worker.terminate()

    def run(self) -> None:
        emotion_warning = ""
        try:
            manager = ModelManager(self.paths, bundled_resource("models/manifest.json"))
            with Project.open(self.project_path) as project:
                task_id = TranscriptionService(
                    project,
                    paths=self.paths,
                    model_manager=manager,
                    ffmpeg_path=self.paths.root / "runtime" / "ffmpeg.exe",
                ).run(
                    model_id=self.model_id,
                    device=self.device,
                    compute_type=self.compute_type,
                    on_progress=lambda stage, done, total: self.progress.emit(stage, done, total),
                    should_stop=self._stop_requested.is_set,
                    on_worker_change=self._worker_changed,
                )
                count = len(project.list_segments())
                if self.prepare_emotion and self.dubbing_settings and count:
                    prepare_task = project.create_task(
                        TaskKind.PREPARE_DUBBING,
                        total_batches=count,
                        payload={"media": str(project.resolve_media() or "")},
                    )
                    project.set_task_status(prepare_task, TaskStatus.RUNNING)
                    try:
                        DubbingService(self.paths, self.dubbing_settings).prepare_cache(
                            project.resolve_media(),
                            project.list_segments(),
                            on_progress=lambda stage, done, total: self.progress.emit(
                                stage, done, total
                            ),
                            should_stop=self._stop_requested.is_set,
                        )
                        project.set_task_status(prepare_task, TaskStatus.COMPLETED)
                    except DubbingCancelledError:
                        project.set_task_status(
                            prepare_task, TaskStatus.INTERRUPTED, "用户强制暂停"
                        )
                        emotion_warning = "字幕已保存；情绪参考准备已暂停，可在配音时继续。"
                    except Exception as exc:
                        project.set_task_status(prepare_task, TaskStatus.FAILED, str(exc))
                        emotion_warning = f"字幕已保存，但情绪参考准备失败：{exc}"
            self.succeeded.emit(task_id, count, emotion_warning)
        except TranscriptionCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._stop_requested.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class DubbingThread(QThread):
    progress = Signal(str, int, int)
    succeeded = Signal(str, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        *,
        paths: AppPaths,
        settings: DubbingSettings,
        media: Path,
        chinese_srt: Path,
        operation: str,
        segment_id: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.paths = paths
        self.settings = settings
        self.media = media
        self.chinese_srt = chinese_srt
        self.operation = operation
        self.segment_id = segment_id
        self._stop_requested = Event()
        self._client_lock = Lock()
        self._active_client: IndexTTSClient | None = None

    def _renderer(self) -> IndexTTSClient:
        client = IndexTTSClient(
            self.settings.runtime_directory, model_directory=self.settings.model_directory,
            logs_directory=self.paths.logs,
        )
        with self._client_lock:
            self._active_client = client
        if self._stop_requested.is_set():
            client.close()
        return client

    def run(self) -> None:
        try:
            service = DubbingService(
                self.paths,
                self.settings,
                renderer_factory=self._renderer,
            )

            def callback(stage: str, done: int, total: int) -> None:
                self.progress.emit(stage, done, total)

            if self.operation == "dub":
                result = service.generate_draft(
                    self.media,
                    self.chinese_srt,
                    on_progress=callback,
                    should_stop=self._stop_requested.is_set,
                )
            elif self.operation == "rerender":
                result = service.rerender_segment(
                    self.media,
                    self.chinese_srt,
                    self.segment_id,
                    on_progress=callback,
                    should_stop=self._stop_requested.is_set,
                )
            elif self.operation == "merge_dub":
                result = str(service.merge(self.media, self.chinese_srt))
            else:
                raise ValueError(f"未知配音操作：{self.operation}")
            self.succeeded.emit(self.operation, result)
        except DubbingCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._stop_requested.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        finally:
            with self._client_lock:
                self._active_client = None

    def force_stop(self) -> None:
        self._stop_requested.set()
        with self._client_lock:
            client = self._active_client
        if client:
            client.close()


class MainWindow(QMainWindow):
    def __init__(self, paths: AppPaths) -> None:
        super().__init__()
        self.paths = paths
        self.settings_store = SettingsStore(paths)
        self.global_settings = self.settings_store.load()
        self.project: Project | None = None
        self.translation_thread: TranslationThread | None = None
        self.local_translation_server = LocalLlamaServer(
            self.paths.data / "runtime" / "llama.cpp",
            self.paths.logs,
        )
        self.transcription_thread: TranscriptionThread | None = None
        self.dubbing_thread: DubbingThread | None = None
        if not self.global_settings.index_tts_runtime_directory:
            self.global_settings.index_tts_runtime_directory = str(
                self.paths.data / "runtime" / "index-tts"
            )
        if not self.global_settings.index_tts_model_directory:
            self.global_settings.index_tts_model_directory = str(
                self.paths.models / "tts" / "IndexTTS-2.5"
            )
        self.pending_media: deque[Path] = deque()
        self.pending_actions: dict[Path, str] = {}
        self.queued_media: set[Path] = set()
        self.queued_translation_context: tuple[str, str] | None = None
        self.current_media_path: Path | None = None
        self.current_action = "auto"
        self.task_groups: dict[Path, QTreeWidgetItem] = {}
        self.task_items: dict[Path, QTreeWidgetItem] = {}
        self.task_progress: dict[Path, int] = {}
        self.task_status: dict[Path, str] = {}
        self.task_translation_counts: dict[Path, tuple[int, int]] = {}
        self.dubbing_batch_results: list[tuple[Path, str, bool]] = []
        self.active_dubbing_task_id = ""
        self.translation_queue_paused = False
        self.detail_media_path: Path | None = None
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_actions()
        self._set_project(None)

    def _build_ui(self) -> None:
        self.toolbar = QToolBar("主工具栏")
        self.toolbar.setMovable(False)
        self.addToolBar(self.toolbar)

        self.player = MpvPlayerWidget()
        self.player.initialize(self.paths.root / "runtime" / "libmpv-2.dll")
        self.waveform = WaveformWidget()
        media_panel = QWidget()
        media_layout = QVBoxLayout(media_panel)
        media_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_mode = QComboBox()
        self.preview_mode.addItem("原媒体", "original")
        self.preview_mode.addItem("仅中文配音", "voice")
        self.preview_mode.addItem("成片预览（背景声 + 中文配音）", "preview")
        self.preview_mode.setToolTip("配音完成后可在纯中文人声与背景混音效果之间切换")
        self.preview_mode.currentIndexChanged.connect(self._preview_mode_changed)
        media_layout.addWidget(self.preview_mode)
        preview_controls = QHBoxLayout()
        self.load_preview_button = QPushButton("加载预览")
        self.load_preview_button.clicked.connect(lambda: self._preview_mode_changed(0))
        self.release_media_button = QPushButton("释放文件")
        self.release_media_button.setToolTip("停止播放并卸载媒体；后台任务若仍在运行，请先强制暂停")
        self.release_media_button.clicked.connect(lambda: self.release_media())
        self.force_release_button = QPushButton("强制释放")
        self.force_release_button.setToolTip("销毁播放器以释放文件，下次预览时重新初始化")
        self.force_release_button.clicked.connect(lambda: self.release_media(force=True))
        preview_controls.addWidget(self.load_preview_button)
        preview_controls.addWidget(self.release_media_button)
        preview_controls.addWidget(self.force_release_button)
        preview_controls.addStretch(1)
        media_layout.addLayout(preview_controls)
        media_layout.addWidget(self.player)
        media_layout.addWidget(self.waveform)

        self.table_model = SegmentTableModel(self)
        self.table = QTableView()
        self.table.setModel(self.table_model)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.doubleClicked.connect(self._seek_selected)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_subtitle_context_menu)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 54)
        self.table.setColumnWidth(1, 95)
        self.table.setColumnWidth(2, 95)
        self.table.setColumnWidth(3, 360)
        self.table.setColumnWidth(4, 360)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(media_panel)
        splitter.addWidget(self.table)
        splitter.setStretchFactor(1, 2)

        footer = QLabel(
            f'作者：{AUTHOR}｜<a href="{BILIBILI_URL}">B站主页</a>｜'
            f'<a href="{GITHUB_URL}/releases">官方版本：GitHub Releases</a>'
        )
        footer.setOpenExternalLinks(False)
        footer.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet("padding:6px;color:#666")

        central = QWidget()
        layout = QVBoxLayout(central)
        self.drop_hint = QLabel("加入音视频或原文 SRT，勾选任务后点击“开始识别”或“开始翻译”")
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_hint.setStyleSheet(
            "padding:12px;border:2px dashed #7a8aa0;border-radius:6px;font-size:15px;color:#405060"
        )
        layout.addWidget(self.drop_hint)
        self.task_detail = QGroupBox("文件任务详情")
        self.task_detail.setVisible(False)
        self.task_detail.setMaximumHeight(100)
        detail_layout = QVBoxLayout(self.task_detail)
        detail_layout.setContentsMargins(8, 4, 8, 6)
        detail_layout.setSpacing(3)
        self.detail_path_label = QLabel()
        self.detail_path_label.setWordWrap(False)
        self.detail_path_label.setMinimumWidth(0)
        self.detail_path_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.detail_status_label = QLabel()
        self.detail_status_label.setWordWrap(False)
        self.detail_status_label.setMinimumWidth(0)
        self.detail_status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.detail_progress = QProgressBar()
        self.detail_progress.setMaximumHeight(16)
        detail_layout.addWidget(self.detail_path_label)
        detail_layout.addWidget(self.detail_status_label)
        detail_layout.addWidget(self.detail_progress)
        layout.addWidget(self.task_detail)
        layout.addWidget(splitter)
        layout.addWidget(footer)
        self.setCentralWidget(central)

        self.task_dock = QDockWidget("任务队列", self)
        self.task_dock.setObjectName("task_queue_dock")
        self.task_tree = QTreeWidget()
        self.task_tree.setHeaderLabels(["文件夹 / 媒体"])
        self.task_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.task_tree.setIconSize(QSize(42, 10))
        self.task_tree.itemDoubleClicked.connect(self._open_task_media)
        self.task_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.task_tree.customContextMenuRequested.connect(self._show_task_context_menu)
        self.task_dock.setWidget(self.task_tree)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.task_dock)

        side = QTabWidget()
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText("标题、背景、人物关系、语气和自由翻译指令")
        self.prompt_edit.setPlainText(self.global_settings.translation_saved_prompt)
        self.saved_prompt_text = self.global_settings.translation_saved_prompt
        self.prompt_name_edit = QLineEdit()
        self.prompt_name_edit.setPlaceholderText("提示词名称；留空时使用第一行")
        self.prompt_name_edit.setMinimumWidth(0)
        self.prompt_name_edit.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.prompt_library_combo = QComboBox()
        self.prompt_library_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.prompt_library_combo.setMinimumContentsLength(4)
        self.prompt_library_combo.setMinimumWidth(0)
        self.prompt_library_combo.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.apply_prompt_button = QPushButton("导入")
        self.apply_prompt_button.setMaximumWidth(52)
        self.apply_prompt_button.setToolTip("把列表中的提示词载入编辑框")
        self.apply_prompt_button.clicked.connect(self.apply_saved_prompt)
        self.save_prompt_button = QPushButton("保存")
        self.save_prompt_button.setMaximumWidth(52)
        self.save_prompt_button.setToolTip("只有点击此按钮才会把当前提示词保存到列表")
        self.save_prompt_button.clicked.connect(self.save_translation_prompt)
        self.prompt_save_status = QLabel("已保存")
        self.prompt_save_status.setStyleSheet("color:#667085")
        library_row = QHBoxLayout()
        library_row.addWidget(self.prompt_library_combo, 1)
        library_row.addWidget(self.apply_prompt_button)
        prompt_buttons = QHBoxLayout()
        prompt_buttons.addWidget(self.prompt_name_edit, 1)
        prompt_buttons.addWidget(self.save_prompt_button)
        prompt_page = QWidget()
        prompt_layout = QVBoxLayout(prompt_page)
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_layout.addLayout(library_row)
        prompt_layout.addWidget(self.prompt_edit)
        prompt_layout.addLayout(prompt_buttons)
        prompt_layout.addWidget(self.prompt_save_status)
        self._refresh_prompt_library()
        self.prompt_edit.textChanged.connect(self._prompt_text_changed)
        self.glossary_edit = QPlainTextEdit()
        self.glossary_edit.setPlaceholderText("每行：原词=译词")
        side.addTab(prompt_page, "提示词")
        side.addTab(self.glossary_edit, "术语")
        review_page = QWidget()
        review_layout = QVBoxLayout(review_page)
        review_help = QLabel("根据前后文找出不搭的译文；只对可疑句重听原声，中文对比。")
        review_help.setWordWrap(True)
        review_layout.addWidget(review_help)
        review_button = QPushButton("打开语义复核…")
        review_button.clicked.connect(self.show_semantic_review)
        review_layout.addWidget(review_button)
        review_layout.addStretch(1)
        side.addTab(review_page, "核对翻译")
        self.side_dock = QDockWidget("翻译上下文", self)
        self.side_dock.setObjectName("translation_context_dock")
        self.side_dock.setMinimumWidth(200)
        self.side_dock.setWidget(side)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.side_dock)
        self.resizeDocks([self.side_dock], [240], Qt.Orientation.Horizontal)

    def _build_actions(self) -> None:
        media_action = QAction("添加媒体", self)
        media_action.triggered.connect(self.add_media)
        folder_action = QAction("导入文件夹", self)
        folder_action.triggered.connect(self.add_media_folder)
        batch_action = QAction("批量操作…", self)
        batch_action.triggered.connect(self.show_batch_operations)
        models_action = QAction("语音识别模型管理", self)
        models_action.triggered.connect(self.show_model_manager)
        translation_models_action = QAction("本地 GGUF 管理", self)
        translation_models_action.triggered.connect(self.show_translation_model_manager)
        gpu_action = QAction("GPU 推理设置", self)
        gpu_action.triggered.connect(self.show_gpu_settings)
        transcribe_action = QAction("开始识别", self)
        transcribe_action.setToolTip(
            "未勾选“缓存情绪参考”时只输出原文 SRT；勾选后额外缓存配音用的原声情绪参考"
        )
        transcribe_action.triggered.connect(self.start_checked_transcription)
        open_source_subtitles_action = QAction("打开原文文件夹", self)
        open_source_subtitles_action.setToolTip(
            "打开 data/subtitles/原文；这里保存识别完成、尚未翻译的 SRT"
        )
        open_source_subtitles_action.triggered.connect(self.open_source_subtitle_folder)
        self.translate_action = QAction("开始翻译", self)
        self.translate_action.triggered.connect(self.start_checked_translation)
        self.pause_translation_action = QAction("暂停翻译", self)
        self.pause_translation_action.setToolTip(
            "让当前 API 请求完成并保存，在下一批开始前安全暂停"
        )
        self.pause_translation_action.setEnabled(False)
        self.pause_translation_action.triggered.connect(self.pause_translation)
        local_translation_action = QAction("检查本地译文", self)
        local_translation_action.setToolTip(
            "检查 data/subtitles/中文 中与媒体同名的中文 SRT，通过后可直接配音"
        )
        local_translation_action.triggered.connect(self.start_checked_local_translation)
        semantic_review_action = QAction("核对翻译…", self)
        semantic_review_action.setToolTip("扫描当前中文字幕的语义，逐句复识别或重译")
        semantic_review_action.triggered.connect(self.show_semantic_review)
        open_local_translation_action = QAction("打开译文文件夹", self)
        open_local_translation_action.setToolTip(
            "直接打开 data/subtitles/中文，放入与媒体同名的中文 SRT"
        )
        open_local_translation_action.triggered.connect(self.open_local_translation_folder)
        dub_action = QAction("开始配音", self)
        dub_action.setToolTip("使用中文 SRT 生成可试听、可逐句重做的配音草稿")
        dub_action.triggered.connect(self.start_checked_dubbing)
        merge_dub_action = QAction("合并配音", self)
        merge_dub_action.setToolTip("把已确认的配音草稿封装到正式成品，不再运行模型")
        merge_dub_action.triggered.connect(self.start_checked_merge_dubbing)
        force_pause_action = QAction("强制暂停", self)
        force_pause_action.setToolTip("立即停止当前模型/API 请求并清空尚未开始的队列")
        force_pause_action.triggered.connect(self.force_pause_tasks)
        check_action = QAction("检查字幕", self)
        check_action.triggered.connect(self.check_quality)
        self.problems_action = QAction("仅看问题字幕", self)
        self.problems_action.setCheckable(True)
        self.problems_action.toggled.connect(self._filter_problem_rows)
        replace_action = QAction("搜索替换", self)
        replace_action.setShortcut(QKeySequence.StandardKey.Find)
        replace_action.triggered.connect(self.search_replace)
        translation_settings_action = QAction("翻译服务设置", self)
        translation_settings_action.triggered.connect(self.show_translation_settings)
        voice_models_action = QAction("音色模型管理", self)
        voice_models_action.triggered.connect(self.show_voice_settings)
        open_subtitles_action = QAction("打开字幕文件夹", self)
        open_subtitles_action.triggered.connect(self.open_subtitle_folder)
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        self.toolbar.addAction(transcribe_action)
        self.emotion_checkbox = QCheckBox("缓存情绪参考")
        self.emotion_checkbox.setToolTip(
            "勾选：输出原文 SRT，并分离人声/背景、缓存原声情绪参考。"
            "不勾选：只输出原文 SRT，不分离音轨。批量和右键识别也使用此开关。"
        )
        self.emotion_checkbox.setChecked(self.global_settings.emotion_recognition_enabled)
        self.emotion_checkbox.toggled.connect(self._emotion_setting_changed)
        self.toolbar.addWidget(self.emotion_checkbox)
        self.toolbar.addAction(open_source_subtitles_action)
        self.toolbar.addActions(
            (
                self.translate_action,
                self.pause_translation_action,
                open_local_translation_action,
                local_translation_action,
                semantic_review_action,
                dub_action,
                merge_dub_action,
            )
        )
        project_menu = self.menuBar().addMenu("文件")
        project_menu.addActions((media_action, folder_action, open_subtitles_action))

        process_menu = self.menuBar().addMenu("处理")
        process_menu.addActions(
            (
                batch_action,
                force_pause_action,
            )
        )
        process_menu.addSeparator()
        process_menu.addActions(
            (check_action, semantic_review_action, self.problems_action, replace_action)
        )

        settings_menu = self.menuBar().addMenu("设置")
        settings_menu.addActions(
            (models_action, gpu_action, translation_settings_action,
             translation_models_action, voice_models_action)
        )

        window_menu = self.menuBar().addMenu("窗口")
        task_dock_action = self.task_dock.toggleViewAction()
        task_dock_action.setText("任务队列")
        context_dock_action = self.side_dock.toggleViewAction()
        context_dock_action.setText("翻译上下文")
        window_menu.addActions((task_dock_action, context_dock_action))
        window_menu.addSeparator()
        reset_layout_action = QAction("恢复默认布局", self)
        reset_layout_action.triggered.connect(self.reset_window_layout)
        window_menu.addAction(reset_layout_action)

        help_menu = self.menuBar().addMenu("帮助")
        help_menu.addAction(about_action)

    def reset_window_layout(self) -> None:
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.task_dock)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.side_dock)
        self.task_dock.show()
        self.side_dock.show()
        self.resizeDocks([self.side_dock], [240], Qt.Orientation.Horizontal)

    def _checked_task_paths(self) -> list[Path]:
        checked: list[Path] = []
        for group_index in range(self.task_tree.topLevelItemCount()):
            group = self.task_tree.topLevelItem(group_index)
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                value = child.data(0, TASK_PATH_ROLE)
                if value and child.checkState(0) == Qt.CheckState.Checked:
                    checked.append(Path(str(value)).resolve())
        return checked

    def start_checked_transcription(self) -> None:
        checked = self._checked_task_paths()
        if not checked:
            QMessageBox.information(self, "没有勾选文件", "请先在任务队列中勾选音视频。")
            return
        media_files: list[Path] = []
        for path in checked:
            if path.suffix.lower() == ".srt":
                self._set_media_status(path, "SRT 无需识别")
            elif path.suffix.lower() in MEDIA_SUFFIXES:
                media_files.append(path)
        if not media_files:
            QMessageBox.information(self, "没有可识别媒体", "勾选内容中没有音视频文件。")
            return
        self._queue_operations(media_files, "transcribe")

    def start_checked_translation(self) -> None:
        if self.translation_queue_paused:
            self.translation_queue_paused = False
            self.translate_action.setText("开始翻译")
            self.pause_translation_action.setEnabled(False)
            self.statusBar().showMessage("继续翻译：将从未完成字幕处恢复", 5000)
            QTimer.singleShot(0, self._start_next_queued_media)
            return
        checked = self._checked_task_paths()
        if not checked:
            QMessageBox.information(self, "没有勾选文件", "请先在任务队列中勾选文件。")
            return
        translatable: list[Path] = []
        missing_source: list[Path] = []
        for path in checked:
            if path.suffix.lower() == ".srt":
                translatable.append(path)
                continue
            source_srt = self.paths.data / "subtitles" / "原文" / f"{path.stem}.srt"
            if source_srt.is_file():
                translatable.append(path)
            else:
                missing_source.append(path)
                self._set_media_status(path, "缺少原文 SRT · 请先识别")
        if not translatable:
            QMessageBox.information(
                self,
                "没有可翻译字幕",
                "勾选的媒体尚未生成原文 SRT，请先执行识别。",
            )
            return
        if missing_source:
            self.statusBar().showMessage(
                f"已跳过 {len(missing_source)} 个缺少原文 SRT 的媒体", 8000
            )
        self._queue_operations(translatable, "translate")

    def start_checked_local_translation(self) -> None:
        checked = self._checked_task_paths()
        if not checked:
            QMessageBox.information(self, "没有勾选文件", "请先在任务队列中勾选文件。")
            return
        chinese_directory = self.paths.data / "subtitles" / "中文"
        chinese_directory.mkdir(parents=True, exist_ok=True)
        ready: list[Path] = []
        missing_source: list[Path] = []
        missing_translation: list[Path] = []
        for path in checked:
            source_srt = (
                path
                if path.suffix.lower() == ".srt"
                else self.paths.data / "subtitles" / "原文" / f"{path.stem}.srt"
            )
            translated_srt = chinese_directory / f"{path.stem}.srt"
            if not source_srt.is_file():
                missing_source.append(path)
                self._set_media_status(path, "缺少原文 SRT · 请先识别")
            elif not translated_srt.is_file():
                missing_translation.append(path)
                self._set_media_status(path, f"等待本地译文 · {translated_srt.name}")
            else:
                ready.append(path)
        if not ready:
            details = []
            if missing_source:
                details.append(f"缺少原文 SRT：{len(missing_source)} 个")
            if missing_translation:
                names = "、".join(f"{path.stem}.srt" for path in missing_translation[:5])
                details.append(f"请放入：{names}")
            QMessageBox.information(
                self,
                "没有可检查的本地译文",
                "请把翻译好的 SRT 放入：\n"
                f"{chinese_directory.resolve()}\n\n"
                "文件名必须与原文 SRT 或媒体同名。"
                + ("\n\n" + "\n".join(details) if details else ""),
            )
            return
        skipped = len(missing_source) + len(missing_translation)
        if skipped:
            self.statusBar().showMessage(f"已跳过 {skipped} 个缺少字幕文件的任务", 8000)
        self._queue_operations(ready, "import_local_translation")

    def start_checked_dubbing(self) -> None:
        media_files = [
            path for path in self._checked_task_paths() if path.suffix.lower() in MEDIA_SUFFIXES
        ]
        if not media_files:
            QMessageBox.information(self, "没有可配音媒体", "请先勾选音视频文件。")
            return
        if not self._ensure_dubbing_settings():
            return
        self._queue_operations(media_files, "dub")

    def start_checked_merge_dubbing(self) -> None:
        media_files = [
            path for path in self._checked_task_paths() if path.suffix.lower() in MEDIA_SUFFIXES
        ]
        if not media_files:
            QMessageBox.information(self, "没有可合并媒体", "请先勾选音视频文件。")
            return
        if not self._ensure_dubbing_settings():
            return
        self._queue_operations(media_files, "merge_dub")

    def _emotion_setting_changed(self, enabled: bool) -> None:
        self.global_settings.emotion_recognition_enabled = enabled
        self.settings_store.save(self.global_settings)

    def _dubbing_settings(self) -> DubbingSettings:
        return DubbingSettings(
            runtime_directory=self.global_settings.index_tts_runtime_directory,
            model_directory=self.global_settings.index_tts_model_directory,
            reference_audio_path=self.global_settings.voice_reference_audio,
            use_emotion_references=self.global_settings.voice_use_emotion_references,
            emotion_strength=self.global_settings.voice_emotion_strength,
            output_format=self.global_settings.voice_output_format,
            max_speed_factor=self.global_settings.voice_max_speed_factor,
            coherent_phrases=self.global_settings.voice_coherent_phrases,
        )

    def _ensure_dubbing_settings(self) -> bool:
        settings = self._dubbing_settings()
        runtime_ok, _ = VoiceRuntimeManager.validate(settings.runtime_directory)
        try:
            VoiceModelManager.inspect(
                settings.model_directory,
                reference_audio=settings.reference_audio_path,
            )
            model_ok = True
        except Exception:
            model_ok = False
        if runtime_ok and model_ok:
            return True
        if not self.show_voice_settings():
            return False
        runtime_ok, _ = VoiceRuntimeManager.validate(
            self.global_settings.index_tts_runtime_directory
        )
        return runtime_ok

    def _ensure_emotion_environment(self) -> bool:
        runtime_ok, message = VoiceRuntimeManager.validate(
            self._dubbing_settings().runtime_directory
        )
        if runtime_ok:
            return True
        QMessageBox.information(
            self, "原声参考缓存尚未就绪",
            f"{message}\n\n本次仍会保存原文字幕；安装好配音环境后可在配音时准备原声参考。",
        )
        self.emotion_checkbox.setChecked(False)
        return True

    def _set_project(self, project: Project | None) -> None:
        self.player.unload()
        if self.project and self.project is not project:
            self._save_side_context()
            self.project.close()
        self.project = project
        self.table_model.set_project(project)
        if project:
            self.glossary_edit.setPlainText(
                "\n".join(f"{source}={target}" for source, target in project.glossary())
            )
            media = project.resolve_media()
            if media:
                self.preview_mode.blockSignals(True)
                self.preview_mode.setCurrentIndex(0)
                self.preview_mode.blockSignals(False)
                self.setWindowTitle(f"{APP_NAME} {__version__} — {media.name}")
            elif source_srt := project.get_meta("source_srt"):
                self.setWindowTitle(f"{APP_NAME} {__version__} — {Path(source_srt).name}")
            else:
                self.setWindowTitle(f"{APP_NAME} {__version__}")
        else:
            self.glossary_edit.clear()
            self.setWindowTitle(f"{APP_NAME} {__version__}")

    def add_media(self) -> None:
        filters = (
            "音视频文件 (*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.opus "
            "*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*)"
        )
        path, _ = QFileDialog.getOpenFileName(self, "选择要转文字的音视频", "", filters)
        if path:
            media = Path(path).resolve()
            self._enqueue_media_files([media], media.parent)

    def add_source_srt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要翻译的原文 SRT",
            str((self.paths.data / "subtitles" / "原文").resolve()),
            "SRT 字幕 (*.srt)",
        )
        if not path:
            return
        source = Path(path).resolve()
        self._enqueue_media_files([source], source.parent)
        self._queue_operations([source], "translate")

    def add_media_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "选择包含音视频的文件夹")
        if not selected:
            return
        root = Path(selected).resolve()
        media_files = sorted(
            (
                path.resolve()
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES
            ),
            key=lambda path: str(path).casefold(),
        )
        if not media_files:
            QMessageBox.information(self, "没有媒体", "该文件夹及其子文件夹中没有支持的音视频。")
            return
        self._enqueue_media_files(media_files, root)

    def _enqueue_media_files(self, media_files: list[Path], root: Path) -> None:
        root = root.resolve()
        group = self.task_groups.get(root)
        if group is None:
            group = QTreeWidgetItem([f"📁 {root.name or root}"])
            group.setToolTip(0, str(root))
            group.setFlags(
                group.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate
            )
            self.task_tree.addTopLevelItem(group)
            self.task_groups[root] = group
        added = 0
        for media in media_files:
            media = media.resolve()
            if media.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES or not media.is_file():
                continue
            item = self.task_items.get(media)
            if item is None:
                try:
                    label = str(media.relative_to(root))
                except ValueError:
                    label = media.name
                item = QTreeWidgetItem([label])
                item.setData(0, TASK_PATH_ROLE, str(media))
                item.setData(0, TASK_LABEL_ROLE, label)
                item.setToolTip(0, str(media))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, Qt.CheckState.Checked)
                group.addChild(item)
                self.task_items[media] = item
                self.task_progress[media] = 0
                self._set_media_status(media, "等待选择操作", progress=0)
                added += 1
        group.setText(0, f"📁 {root.name or root}（{group.childCount()} 个文件）")
        group.setExpanded(True)
        if added:
            self.statusBar().showMessage(
                f"已加入 {added} 个文件；勾选后点击开始识别或开始翻译",
                8000,
            )

    def _start_next_queued_media(self) -> None:
        if self.translation_queue_paused:
            return
        if self.current_media_path is not None:
            return
        if self.transcription_thread and self.transcription_thread.isRunning():
            return
        if self.translation_thread and self.translation_thread.isRunning():
            return
        if self.dubbing_thread and self.dubbing_thread.isRunning():
            return
        while self.pending_media:
            media = self.pending_media.popleft()
            self.current_action = self.pending_actions.pop(media, "auto")
            if self.current_action != "translate":
                self.local_translation_server.stop()
            if not media.is_file():
                self.queued_media.discard(media)
                self._set_media_status(media, "文件不存在")
                continue
            self.current_media_path = media
            self._set_media_status(media, "正在导入", progress=3)
            self._ingest_media(media)
            return
        self.queued_translation_context = None
        self.local_translation_server.stop()
        if self.dubbing_batch_results:
            self._show_dubbing_batch_summary()
        self.statusBar().showMessage("任务队列已完成", 5000)

    def _set_media_status(
        self,
        media: Path,
        status: str,
        *,
        progress: int | None = None,
        show_progress: bool | None = None,
    ) -> None:
        media = media.resolve()
        self.task_status[media] = status
        if progress is not None:
            self.task_progress[media] = max(0, min(progress, 100))
        if show_progress is None:
            show_progress = progress is not None and 0 < progress < 100
        if item := self.task_items.get(media):
            icon = (
                self._progress_icon(self.task_progress.get(media, 0)) if show_progress else QIcon()
            )
            item.setIcon(0, icon)
            self._refresh_task_item_label(media)
        if self.detail_media_path == media:
            self._refresh_task_details(media)

    @staticmethod
    def _progress_icon(value: int) -> QIcon:
        width, height = 40, 8
        pixmap = QPixmap(width, height)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setPen(QColor("#8fa4b8"))
        painter.setBrush(QColor("#e4ebf1"))
        painter.drawRoundedRect(0, 0, width - 1, height - 1, 3, 3)
        fill_width = max(2, round((width - 2) * max(0, min(value, 100)) / 100))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1683df"))
        painter.drawRoundedRect(1, 1, fill_width, height - 2, 2, 2)
        painter.end()
        return QIcon(pixmap)

    def _refresh_task_item_label(self, media: Path) -> None:
        media = media.resolve()
        item = self.task_items.get(media)
        if item is None:
            return
        base_label = str(item.data(0, TASK_LABEL_ROLE) or media.name)
        source_srt = self.paths.data / "subtitles" / "原文" / f"{media.stem}.srt"
        recognized = media.suffix.lower() in MEDIA_SUFFIXES and source_srt.is_file()
        label = f"✅ {base_label}" if recognized else base_label
        status = self.task_status.get(media, "")
        if status.startswith("翻译 "):
            label += f" · {_compact_task_text(status, 80)}"
        item.setText(0, label)

    def _finish_current_media(self, status: str, *, schedule_next: bool = True) -> None:
        self.player.unload()
        media = self.current_media_path
        if media is None:
            return
        completed = any(
            marker in status
            for marker in (
                "已完成",
                "识别完成",
                "原文 SRT 已生成",
                "翻译完成",
                "草稿已生成",
                "合并已完成",
            )
        )
        self._set_media_status(
            media,
            status,
            progress=100 if completed else None,
            show_progress=False,
        )
        self.queued_media.discard(media)
        self.current_media_path = None
        self.current_action = "auto"
        if schedule_next:
            QTimer.singleShot(0, self._start_next_queued_media)

    def _open_task_media(self, item: QTreeWidgetItem, _column: int) -> None:
        value = item.data(0, TASK_PATH_ROLE)
        if not value:
            item.setExpanded(not item.isExpanded())
            return
        media = Path(str(value)).resolve()
        self._show_task_details(media)
        if (
            (self.transcription_thread and self.transcription_thread.isRunning())
            or (self.translation_thread and self.translation_thread.isRunning())
            or (self.dubbing_thread and self.dubbing_thread.isRunning())
        ):
            return
        if self._load_input_state(media):
            self._preview_mode_changed(0)

    def _show_task_context_menu(self, position) -> None:
        item = self.task_tree.itemAt(position)
        if item is None:
            return
        value = item.data(0, TASK_PATH_ROLE)
        if not value:
            root = next(
                (root for root, group in self.task_groups.items() if group is item),
                None,
            )
            if root is None:
                return
            media_files = [
                Path(str(item.child(index).data(0, TASK_PATH_ROLE))).resolve()
                for index in range(item.childCount())
                if item.child(index).data(0, TASK_PATH_ROLE)
            ]
            menu = QMenu(self)
            remove_group = menu.addAction("从任务队列删除整个文件夹（不删文件）")
            remove_group.setEnabled(any(path != self.current_media_path for path in media_files))
            selected = menu.exec(self.task_tree.viewport().mapToGlobal(position))
            if selected == remove_group:
                self._remove_task_paths(media_files)
            return
        media = Path(str(value)).resolve()
        menu = QMenu(self)
        transcribe = menu.addAction("开始识别")
        transcribe.setToolTip("是否缓存情绪参考跟随顶部复选框；已有字幕时会重新识别")
        translate = menu.addAction("翻译原文 SRT")
        transcribe.setEnabled(media.suffix.lower() in MEDIA_SUFFIXES)
        menu.addSeparator()
        dub = menu.addAction("生成 / 更新配音草稿")
        merge_dub = menu.addAction("合并已生成配音")
        dub.setEnabled(media.suffix.lower() in MEDIA_SUFFIXES)
        merge_dub.setEnabled(media.suffix.lower() in MEDIA_SUFFIXES)
        menu.addSeparator()
        details = menu.addAction("查看任务详情")
        remove = menu.addAction("从任务队列删除（不删文件）")
        remove.setEnabled(media != self.current_media_path)
        selected = menu.exec(self.task_tree.viewport().mapToGlobal(position))
        if selected == transcribe:
            self._queue_operations([media], "transcribe")
        elif selected == translate:
            self._queue_operations([media], "translate")
        elif selected == dub:
            if self._ensure_dubbing_settings():
                self._queue_operations([media], "dub")
        elif selected == merge_dub:
            if self._ensure_dubbing_settings():
                self._queue_operations([media], "merge_dub")
        elif selected == details:
            self._show_task_details(media)
            if not self._task_is_running():
                self._load_input_state(media)
        elif selected == remove:
            self._remove_task_paths([media])

    def _remove_task_paths(self, media_files: list[Path]) -> tuple[int, int]:
        requested = {path.resolve() for path in media_files}
        active = self.current_media_path.resolve() if self.current_media_path else None
        removable = requested - ({active} if active else set())
        skipped = len(requested - removable)
        if not removable:
            self.statusBar().showMessage("当前文件正在处理，请先强制暂停后再删除任务", 6000)
            return 0, skipped

        if self.project and self.project.resolve_media() in removable:
            self.player.unload()

        self.pending_media = deque(path for path in self.pending_media if path not in removable)
        for media in removable:
            self.pending_actions.pop(media, None)
            self.queued_media.discard(media)
            self.task_progress.pop(media, None)
            self.task_status.pop(media, None)
            task_item = self.task_items.pop(media, None)
            if task_item is not None and task_item.parent() is not None:
                task_item.parent().removeChild(task_item)

        for root, group in tuple(self.task_groups.items()):
            if group.childCount() == 0:
                index = self.task_tree.indexOfTopLevelItem(group)
                if index >= 0:
                    self.task_tree.takeTopLevelItem(index)
                self.task_groups.pop(root, None)
            else:
                group.setText(0, f"📁 {root.name or root}（{group.childCount()} 个文件）")

        if self.detail_media_path in removable:
            self.detail_media_path = None
            self.task_detail.setVisible(False)

        removed = len(removable)
        message = f"已从任务队列删除 {removed} 个项目；硬盘文件未删除"
        if skipped:
            message += f"；{skipped} 个正在处理的项目已保留"
        self.statusBar().showMessage(message, 7000)
        return removed, skipped

    def show_batch_operations(self) -> None:
        if not self.task_items:
            QMessageBox.information(self, "没有媒体", "请先添加音视频文件或文件夹。")
            return
        groups: list[tuple[Path, list[tuple[Path, bool]]]] = []
        for root, group in self.task_groups.items():
            media_items: list[tuple[Path, bool]] = []
            for index in range(group.childCount()):
                child = group.child(index)
                value = child.data(0, TASK_PATH_ROLE)
                if value:
                    media_items.append(
                        (
                            Path(str(value)).resolve(),
                            child.checkState(0) == Qt.CheckState.Checked,
                        )
                    )
            groups.append((root, media_items))
        dialog = BatchOperationDialog(groups, parent=self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        selected = set(dialog.selected_paths())
        for media, item in self.task_items.items():
            item.setCheckState(
                0,
                Qt.CheckState.Checked if media in selected else Qt.CheckState.Unchecked,
            )
        ordered = sorted(selected, key=lambda path: str(path).casefold())
        self._queue_operations(ordered, dialog.selected_operation)

    def _queue_operations(self, media_files: list[Path], operation: str) -> None:
        # All three entry points share the same checkbox and environment check.
        if (
            operation == "transcribe" and self.emotion_checkbox.isChecked()
            and not self._ensure_emotion_environment()
        ):
            return
        if operation == "translate":
            # Capture what the user sees before loading the first queued
            # project. Loading a project refreshes the side panel and used to
            # replace a newly typed prompt with that project's empty value.
            self.queued_translation_context = (
                self.prompt_edit.toPlainText(),
                self.glossary_edit.toPlainText(),
            )
        added = 0
        for media in media_files:
            media = media.resolve()
            if media not in self.task_items or media in self.queued_media:
                continue
            if operation in {"transcribe", "transcribe_only"} and media.suffix.lower() == ".srt":
                self._set_media_status(media, "SRT 只能翻译")
                continue
            if media == self.current_media_path:
                continue
            self.pending_media.append(media)
            self.pending_actions[media] = operation
            self.queued_media.add(media)
            labels = {
                "transcribe": "等待转文字",
                "transcribe_only": "等待仅识别",
                "translate": "等待翻译",
                "import_local_translation": "等待检查本地译文",
                "dub": "等待生成配音草稿",
                "merge_dub": "等待合并配音",
            }
            label = labels.get(operation, "等待处理")
            self._set_media_status(media, label, progress=0)
            added += 1
        if not added:
            QMessageBox.information(self, "没有加入任务", "所选文件已在处理队列中。")
            return
        self.statusBar().showMessage(f"已加入 {added} 个批量任务", 5000)
        QTimer.singleShot(0, self._start_next_queued_media)

    def show_voice_settings(self) -> bool:
        if not self._task_is_running():
            self.local_translation_server.stop()
        dialog = VoiceSettingsDialog(self.paths, self._dubbing_settings(), parent=self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return False
        values = dialog.values()
        self.global_settings.index_tts_runtime_directory = values.runtime_directory
        self.global_settings.index_tts_model_directory = values.model_directory
        self.global_settings.voice_reference_audio = values.reference_audio_path
        self.global_settings.voice_use_emotion_references = values.use_emotion_references
        self.global_settings.voice_emotion_strength = values.emotion_strength
        self.global_settings.voice_output_format = values.output_format
        self.global_settings.voice_max_speed_factor = values.max_speed_factor
        self.global_settings.voice_coherent_phrases = values.coherent_phrases
        self.settings_store.save(self.global_settings)
        self.statusBar().showMessage("音色模型与配音设置已保存", 6000)
        return True

    def _task_is_running(self) -> bool:
        return bool(
            (self.transcription_thread and self.transcription_thread.isRunning())
            or (self.translation_thread and self.translation_thread.isRunning())
            or (self.dubbing_thread and self.dubbing_thread.isRunning())
        )

    def force_pause_tasks(self) -> None:
        if not self._task_is_running() and not self.pending_media:
            QMessageBox.information(self, "没有运行中的任务", "当前没有需要暂停的识别或翻译任务。")
            return
        self._request_force_pause(wait=False)
        self.statusBar().showMessage("正在强制暂停并释放模型/API 请求……")
        QTimer.singleShot(2500, self._finish_force_pause)

    def _request_force_pause(self, *, wait: bool) -> None:
        self.translation_queue_paused = False
        self.queued_translation_context = None
        self.translate_action.setText("开始翻译")
        self.pause_translation_action.setEnabled(False)
        self.player.unload(force=True)
        for media in tuple(self.pending_media):
            self._set_media_status(media, "已取消排队", show_progress=False)
            self.queued_media.discard(media)
        self.pending_media.clear()
        self.pending_actions.clear()
        if self.transcription_thread and self.transcription_thread.isRunning():
            self.transcription_thread.force_stop()
        if self.translation_thread and self.translation_thread.isRunning():
            self.translation_thread.force_stop()
        if self.dubbing_thread and self.dubbing_thread.isRunning():
            self.dubbing_thread.force_stop()
        self.local_translation_server.stop()
        if wait:
            for thread in (
                self.transcription_thread,
                self.translation_thread,
                self.dubbing_thread,
            ):
                if thread and thread.isRunning() and not thread.wait(2000):
                    thread.terminate()
                    thread.wait(500)

    def pause_translation(self) -> None:
        thread = self.translation_thread
        if thread is None or not thread.isRunning():
            self.pause_translation_action.setEnabled(False)
            self.statusBar().showMessage("当前没有正在运行的翻译请求", 5000)
            return
        self.translation_queue_paused = True
        thread.request_pause()
        self.translate_action.setText("继续翻译")
        self.pause_translation_action.setEnabled(False)
        if self.current_media_path:
            completed, total = self.task_translation_counts.get(
                self.current_media_path, (0, 0)
            )
            percent = round(completed / max(total, 1) * 100)
            self._set_media_status(
                self.current_media_path,
                f"翻译 {completed}/{total}（{percent}%） · 将在当前批次完成后暂停",
                progress=percent,
                show_progress=True,
            )
        self.statusBar().showMessage("已请求安全暂停；当前批次完成并保存后停止", 8000)

    def _finish_force_pause(self) -> None:
        for thread in (
            self.transcription_thread,
            self.translation_thread,
            self.dubbing_thread,
        ):
            if thread and thread.isRunning():
                thread.terminate()
                thread.wait(300)
        if self.current_media_path:
            self._finish_current_media("已强制暂停")
        self.statusBar().showMessage(
            "任务已强制暂停；已保存的字幕、情绪缓存和逐句配音草稿不会丢失", 8000
        )

    def _show_task_details(self, media: Path) -> None:
        self.detail_media_path = media.resolve()
        self.task_detail.setVisible(True)
        self._refresh_task_details(self.detail_media_path)

    def _refresh_task_details(self, media: Path) -> None:
        media = media.resolve()
        self.detail_path_label.setText(f"文件：{media.name}")
        self.detail_path_label.setToolTip(str(media))
        status = self.task_status.get(media, "未加入任务队列")
        compact_status = _compact_task_text(status)
        self.detail_status_label.setText(f"当前阶段：{compact_status}")
        self.detail_status_label.setToolTip(status if compact_status != status else "")
        self.detail_progress.setRange(0, 100)
        self.detail_progress.setValue(self.task_progress.get(media, 0))
        self.detail_progress.setFormat("%p%")

    def _ingest_media(self, media_path: Path) -> None:
        media_path = media_path.resolve()
        if media_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
            QMessageBox.information(
                self,
                "不支持的文件",
                "请拖入支持的音视频或原文 SRT 文件。",
            )
            self._finish_current_media("不支持的格式")
            return
        if self.transcription_thread and self.transcription_thread.isRunning():
            QMessageBox.information(self, "识别正在运行", "请等待当前媒体识别完成。")
            return
        if self.translation_thread and self.translation_thread.isRunning():
            QMessageBox.information(self, "翻译正在运行", "请等待当前媒体翻译完成。")
            return
        if self.dubbing_thread and self.dubbing_thread.isRunning():
            QMessageBox.information(self, "配音正在运行", "请等待当前配音任务完成。")
            return
        if not self._load_input_state(media_path):
            self._finish_current_media("导入失败")
            return
        if self.current_action in {"transcribe", "transcribe_only"}:
            self._set_media_status(media_path, "等待转文字", progress=0)
            # Keep the legacy internal operation readable, but expose only one
            # recognition action. Capture the option before the queued callback.
            prepare_emotion = (
                self.current_action != "transcribe_only" and self.emotion_checkbox.isChecked()
            )
            QTimer.singleShot(
                0,
                lambda enabled=prepare_emotion: self.transcribe_media(
                    automatic=True, prepare_emotion=enabled
                ),
            )
            return
        if self.current_action == "translate":
            source_srt = self._source_srt_path()
            if source_srt is None or not source_srt.is_file():
                self._finish_current_media("无法翻译 · 缺少原文 SRT")
                return
            if self.queued_translation_context is not None:
                prompt, glossary = self.queued_translation_context
                self.prompt_edit.setPlainText(prompt)
                self.glossary_edit.setPlainText(glossary)
            settings = self.project.get_settings()
            settings.translation_enabled = True
            self.project.save_settings(settings)
            self._set_media_status(media_path, "等待翻译", progress=0)
            QTimer.singleShot(0, self.translate_pending)
            return
        if self.current_action == "import_local_translation":
            self._set_media_status(media_path, "正在检查本地中文 SRT", progress=20)
            QTimer.singleShot(0, self.import_local_translation)
            return
        if self.current_action in {"dub", "merge_dub"}:
            QTimer.singleShot(0, lambda: self._start_dubbing(self.current_action))
            return
        existing = self.project.list_segments()
        if existing:
            self._set_media_status(media_path, f"已恢复 {len(existing)} 条字幕")
            self.statusBar().showMessage(
                f"已恢复该媒体的 {len(existing)} 条字幕；可继续校对或重新识别", 8000
            )
            self._finish_current_media("已加载")
        else:
            self._finish_current_media("等待选择操作")

    def _load_input_state(self, path: Path) -> bool:
        if path.suffix.lower() == ".srt":
            return self._load_source_srt(path)
        return self._load_media_project(path)

    def _internal_state_path(self, source: Path) -> Path:
        fingerprint = quick_file_fingerprint(source)
        safe_stem = re.sub(r"[^\w\-]+", "_", source.stem, flags=re.UNICODE).strip("_")
        safe_stem = safe_stem[:60] or "subtitle"
        state_dir = self.paths.data / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        return state_dir / f"{safe_stem}-{fingerprint[:12]}.sqlite3"

    def _load_media_project(self, media_path: Path) -> bool:
        media_path = media_path.resolve()
        if not media_path.is_file() or media_path.suffix.lower() not in MEDIA_SUFFIXES:
            QMessageBox.information(self, "媒体不可用", f"找不到或不支持该文件：\n{media_path}")
            return False
        migration_removed = 0
        try:
            fingerprint = quick_file_fingerprint(media_path)
            safe_stem = re.sub(r"[^\w\-]+", "_", media_path.stem, flags=re.UNICODE).strip("_")
            safe_stem = safe_stem[:60] or "media"
            state_path = self._internal_state_path(media_path)
            legacy_path = self.paths.data / "projects" / f"{safe_stem}-{fingerprint[:12]}.vstproj"
            migrated_legacy = not state_path.exists() and legacy_path.exists()
            if migrated_legacy:
                shutil.copy2(legacy_path, state_path)
            if state_path.exists():
                project = Project.open(state_path)
            else:
                project = Project.create_state(
                    state_path,
                    ProjectSettings(
                        translation_enabled=False,
                        asr_model=self.global_settings.asr_model,
                    ),
                )
            if migrated_legacy and project.has_timeline_regressions():
                migration_removed = project.discard_unlocked_segments()
                project.set_meta(
                    "migration_note",
                    f"discarded_duplicate_segments:{migration_removed}",
                )
                project.set_meta("source_srt_invalid", "1")
            project.set_media(media_path)
            project.set_meta("state_kind", "media")
            self._set_project(project)
            self.global_settings.last_project = str(state_path)
            self.settings_store.save(self.global_settings)
            self._show_task_details(media_path)
            if migration_removed:
                self.statusBar().showMessage(
                    f"检测到旧时间轴重复，已在内部新状态中隔离 {migration_removed} 条；"
                    "请重新执行第一步识别",
                    12000,
                )
            return True
        except Exception as exc:
            QMessageBox.critical(self, "无法导入媒体", str(exc))
            return False

    def _load_source_srt(self, source_path: Path) -> bool:
        source_path = source_path.resolve()
        if not source_path.is_file() or source_path.suffix.lower() != ".srt":
            QMessageBox.information(self, "字幕不可用", f"找不到 SRT 文件：\n{source_path}")
            return False
        try:
            state_path = self._internal_state_path(source_path)
            if state_path.exists():
                project = Project.open(state_path)
            else:
                project = Project.create_state(
                    state_path,
                    ProjectSettings(translation_enabled=True),
                )
                project.replace_all_segments(
                    parse_srt(source_path),
                    reason="srt_import",
                )
            project.set_meta("state_kind", "source_srt")
            project.set_meta("source_srt", str(source_path))
            settings = project.get_settings()
            settings.translation_enabled = True
            project.save_settings(settings)
            self._set_project(project)
            self.global_settings.last_project = str(state_path)
            self.settings_store.save(self.global_settings)
            self._show_task_details(source_path)
            return True
        except (InvalidSubtitleError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "无法读取原文 SRT", str(exc))
            return False

    def show_model_manager(self) -> None:
        self._show_model_manager("asr")

    def show_translation_model_manager(self) -> None:
        self._show_model_manager("translation")

    def _show_model_manager(self, task_type: str) -> None:
        offline = self.project.get_settings().offline if self.project else False
        dialog = ModelManagerDialog(
            ModelManager(self.paths, bundled_resource("models/manifest.json")),
            offline=offline,
            selected_model_id=self.global_settings.asr_model,
            task_type=task_type,
            selected_translation_model_path=self.global_settings.translation_local_model_path,
            parent=self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        if path := dialog.selected_translation_model_path:
            model_name = Path(path).stem
            self.global_settings.translation_provider = "local-gguf"
            self.global_settings.translation_base_url = "http://127.0.0.1:8080/v1"
            self.global_settings.translation_model = model_name
            self.global_settings.translation_structured_output = False
            self.global_settings.translation_local_model_path = path
            self.settings_store.save(self.global_settings)
            if self.project:
                settings = self.project.get_settings()
                settings.translation_provider = "local-gguf"
                settings.translation_model = model_name
                self.project.save_settings(settings)
            self.statusBar().showMessage(f"已应用本地翻译模型：{model_name}", 6000)
            return
        if task_type == "translation":
            return
        selected_model = dialog.selected_asr_model_id
        self.global_settings.asr_model = selected_model
        self.settings_store.save(self.global_settings)
        self.statusBar().showMessage(f"识别模型已选择：{selected_model}（下一次识别生效）", 6000)

    def show_gpu_settings(self) -> bool:
        offline = self.project.get_settings().offline if self.project else False
        dialog = GPUSettingsDialog(
            GPURuntimeManager(self.paths),
            profile_id=self.global_settings.asr_profile,
            offline=offline,
            parent=self,
        )
        if not dialog.exec():
            return False
        profile = selected_profile(dialog.selected_profile_id)
        self.global_settings.asr_profile = profile.id
        self.global_settings.asr_device = profile.device
        self.global_settings.asr_compute_type = profile.compute_type
        self.settings_store.save(self.global_settings)
        self.statusBar().showMessage(f"已选择 GPU 推理档位：{profile.name}", 6000)
        return True

    def transcribe_media(
        self, *, automatic: bool = False, prepare_emotion: bool | None = None
    ) -> None:
        if not self._require_project():
            return
        project_media = self.project.resolve_media()
        if project_media is None:
            QMessageBox.information(self, "没有媒体", "请先添加或重新定位音视频文件。")
            return
        if self.current_media_path is None and project_media.resolve() in self.task_items:
            self.current_media_path = project_media.resolve()
            self.current_action = "auto"
            self.queued_media.add(self.current_media_path)
        if self.transcription_thread and self.transcription_thread.isRunning():
            QMessageBox.information(self, "识别正在运行", "请等待当前识别任务完成。")
            return
        manager = ModelManager(self.paths, bundled_resource("models/manifest.json"))
        installed = [
            model.descriptor.id
            for model in manager.models.values()
            if manager.is_runnable_asr(model.descriptor.id)
            and manager.is_installed(model.descriptor.id)
        ]
        if not manager.is_installed("silero-vad-v6") or not installed:
            QMessageBox.information(
                self,
                "模型尚未安装",
                "首次转换需要 Silero VAD 和至少一个语音识别模型。"
                "请在模型管理器中下载后关闭窗口，程序会继续检查。",
            )
            self.show_model_manager()
            manager = ModelManager(self.paths, bundled_resource("models/manifest.json"))
            installed = [
                model.descriptor.id
                for model in manager.models.values()
                if manager.is_runnable_asr(model.descriptor.id)
                and manager.is_installed(model.descriptor.id)
            ]
            if not manager.is_installed("silero-vad-v6") or not installed:
                self.statusBar().showMessage("尚未安装完整识别模型，媒体项目已保存", 8000)
                if self.current_media_path:
                    self._set_media_status(self.current_media_path, "等待安装模型")
                return
        # A media project records the model previously used for that file. It
        # must not override the model explicitly applied in the GUI, including
        # when the task queue opens another project's saved state.
        model_id = self.global_settings.asr_model
        if model_id not in installed:
            QMessageBox.information(
                self,
                "所选识别模型尚未安装",
                f"当前选择：{model_id}\n\n请下载该模型，或手动应用已安装的识别模型。"
                "程序不会自动切换。",
            )
            self.show_model_manager()
            manager = ModelManager(self.paths, bundled_resource("models/manifest.json"))
            installed = [
                model.descriptor.id
                for model in manager.models.values()
                if manager.is_runnable_asr(model.descriptor.id)
                and manager.is_installed(model.descriptor.id)
            ]
            model_id = self.global_settings.asr_model
            if model_id not in installed:
                if self.current_media_path:
                    self._set_media_status(
                        self.current_media_path, "等待安装所选识别模型"
                    )
                return
        is_qwen = model_id == "qwen3-asr-ja-anime"
        if is_qwen and not Qwen3ASRRuntime(self.paths).is_ready():
            QMessageBox.information(
                self, "Qwen3-ASR 运行环境未安装",
                "模型权重不用重新下载。请运行 scripts/install_qwen3_asr.ps1 "
                "安装独立 PyTorch / Transformers 环境后重试。",
            )
            return
        if not automatic:
            if not self.show_gpu_settings():
                return
        profile = selected_profile(self.global_settings.asr_profile)
        device = profile.device
        compute_type = profile.compute_type
        if device == "cuda" and not is_qwen and not GPURuntimeManager(self.paths).is_installed():
            QMessageBox.information(
                self,
                "GPU 运行库未安装",
                "当前档位需要 CUDA 12.x、cuBLAS 和 cuDNN 9。\n"
                "请在“GPU 推理设置”中下载绿色运行库；"
                "程序不会自动改用 CPU。",
            )
            if not self.show_gpu_settings():
                return
            profile = selected_profile(self.global_settings.asr_profile)
            device = profile.device
            compute_type = profile.compute_type
            if device == "cuda" and not GPURuntimeManager(self.paths).is_installed():
                if self.current_media_path:
                    self._set_media_status(self.current_media_path, "等待安装 GPU 运行库")
                return
        if is_qwen:
            compute_type = "bfloat16" if device == "cuda" else "float32"
        settings = self.project.get_settings()
        settings.asr_model = model_id
        self.project.save_settings(settings)
        emotion_enabled = (
            self.emotion_checkbox.isChecked() if prepare_emotion is None else prepare_emotion
        )
        thread = TranscriptionThread(
            project_path=self.project.path,
            paths=self.paths,
            model_id=model_id,
            device=device,
            compute_type=compute_type,
            prepare_emotion=emotion_enabled,
            dubbing_settings=self._dubbing_settings() if emotion_enabled else None,
            parent=self,
        )
        if self.current_media_path:
            self._set_media_status(
                self.current_media_path,
                f"识别中 · {model_id} / {device} / {compute_type}",
                progress=1,
            )
        self.statusBar().showMessage("正在执行音频标准化、VAD 和识别……")
        thread.succeeded.connect(self._transcription_succeeded)
        thread.failed.connect(self._transcription_failed)
        thread.cancelled.connect(self._task_cancelled)
        thread.progress.connect(self._transcription_progress)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(
            lambda: self._processing_thread_finished("transcription_thread", thread)
        )
        self.transcription_thread = thread
        self.player.unload()
        thread.start()

    def _transcription_progress(self, stage: str, completed: int, total: int) -> None:
        if not self.current_media_path:
            return
        percent = round(completed / max(total, 1) * 100)
        self._set_media_status(self.current_media_path, stage, progress=percent)
        self.statusBar().showMessage(stage)

    def _transcription_succeeded(
        self, task_id: str, segment_count: int, emotion_warning: str = ""
    ) -> None:
        if self.project:
            self.table_model.refresh()
            self._filter_problem_rows(self.problems_action.isChecked())
        if segment_count:
            target = self._srt_output_path(ExportContent.SOURCE)
            try:
                path = self._write_current_srt(ExportContent.SOURCE)
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "原文 SRT 保存失败",
                    f"目标路径：\n{target}\n\n错误：{exc}",
                )
                self._finish_current_media("识别完成 · SRT 保存失败")
                return
            self.statusBar().showMessage(
                f"第一步完成：{segment_count} 条字幕，原文 SRT 已保存到 {path}"
                + (f"；{_compact_task_text(emotion_warning)}" if emotion_warning else ""),
                10000,
            )
            completed_status = f"原文 SRT 已生成 · {segment_count} 条"
            if emotion_warning:
                completed_status += f" · 情绪参考提示：{emotion_warning}"
            self._finish_current_media(completed_status)
        else:
            self._finish_current_media("未检测到语音")

    def _transcription_failed(self, message: str) -> None:
        if any(
            marker in message.lower()
            for marker in ("cublas64_12.dll", "cudnn", "cuda driver", "cuda_error")
        ):
            message = (
                "GPU 运行库未安装完整或与当前显卡不兼容。\n\n"
                f"原始错误：{message}\n\n"
                "请打开“GPU 推理设置”，为 RTX 50 系选择推荐档位并"
                "安装 CUDA 12.9 绿色运行库。程序不会自动切换到 CPU。"
            )
        QMessageBox.critical(self, "识别失败", message)
        self._finish_current_media("识别失败")
        if self.project:
            self.table_model.refresh()

    def _task_cancelled(self) -> None:
        if self.project:
            if self.active_dubbing_task_id:
                self.project.set_task_status(
                    self.active_dubbing_task_id,
                    TaskStatus.INTERRUPTED,
                    "用户强制暂停",
                )
            self.table_model.refresh()
        self.active_dubbing_task_id = ""
        self._finish_current_media("已强制暂停")
        self.statusBar().showMessage("任务已强制暂停；已完成批次已经保存", 8000)

    def check_quality(self) -> None:
        if not self._require_project():
            return
        segments = self.project.list_segments()
        apply_quality_flags(segments, self.project.get_settings().subtitle)
        with self.project.connection:
            for segment in segments:
                import json

                self.project.connection.execute(
                    "UPDATE segments SET quality_flags_json=? WHERE id=?",
                    (json.dumps(sorted(segment.quality_flags), ensure_ascii=False), segment.id),
                )
        self.table_model.refresh()
        self._filter_problem_rows(self.problems_action.isChecked())
        problem_count = sum(bool(item.quality_flags) for item in segments)
        self.statusBar().showMessage(f"检查完成：{problem_count} 条字幕需要注意", 5000)

    def show_translation_settings(self) -> bool:
        provider = self.global_settings.translation_provider or "openai"
        credential_store = CredentialStore()
        has_saved_key = bool(credential_store.get(provider))
        dialog = TranslationSettingsDialog(
            provider=provider,
            base_url=self.global_settings.translation_base_url,
            model=self.global_settings.translation_model,
            has_saved_key=has_saved_key,
            local_model_directory=self.paths.models / "translation" / "gguf",
            local_model_path=self.global_settings.translation_local_model_path,
            local_runtime_directory=self.paths.data / "runtime" / "llama.cpp",
            offline=self.project.get_settings().offline if self.project else False,
            parent=self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return False
        values = dialog.values()
        if not values.base_url or not values.model:
            QMessageBox.information(self, "配置不完整", "请填写 Base URL 和模型名称。")
            return False
        is_local = values.base_url.startswith(("http://127.0.0.1", "http://localhost"))
        if values.api_key:
            credential_store.set(values.provider, values.api_key)
        elif not is_local and not credential_store.get(values.provider):
            QMessageBox.information(self, "缺少 API Key", "远程翻译服务需要 API Key。")
            return False
        self.global_settings.translation_provider = values.provider
        self.global_settings.translation_base_url = values.base_url
        self.global_settings.translation_model = values.model
        self.global_settings.translation_structured_output = values.structured_output
        self.global_settings.translation_local_model_path = values.local_model_path
        self.settings_store.save(self.global_settings)
        if self.project:
            settings = self.project.get_settings()
            settings.translation_provider = values.provider
            settings.translation_model = values.model
            self.project.save_settings(settings)
        self.statusBar().showMessage(f"已保存翻译服务：{values.provider} / {values.model}", 6000)
        return True

    def translate_pending(self) -> None:
        if not self._require_project():
            return
        if not self.project.get_settings().translation_enabled:
            QMessageBox.information(self, "未启用翻译", "请先开启顶部“启用翻译”开关。")
            return
        if self.translation_thread and self.translation_thread.isRunning():
            QMessageBox.information(self, "翻译正在运行", "请等待当前翻译批次完成。")
            return
        try:
            source_srt = self._source_srt_path()
            if source_srt is None or not source_srt.is_file():
                QMessageBox.information(
                    self,
                    "没有原文 SRT",
                    "请先完成语音识别生成原文 SRT，或点击“翻译原文 SRT”选择文件。",
                )
                return
            source_segments = parse_srt(
                source_srt, language=self.project.get_settings().source_language
            )
            source_fingerprint = _file_sha256(source_srt)
            if not self.project.get_meta("review_source_srt"):
                self.project.set_meta("source_srt", str(source_srt))
        except (InvalidSubtitleError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "原文 SRT 无法读取", str(exc))
            return
        if (
            not self.global_settings.translation_base_url
            or not self.global_settings.translation_model
        ) and not self.show_translation_settings():
            self.statusBar().showMessage("识别已完成；尚未配置翻译服务", 8000)
            if self.current_media_path:
                self._finish_current_media("等待配置翻译服务")
            return
        settings = self.project.get_settings()
        provider_id = self.global_settings.translation_provider or "openai-compatible"
        base_url = self.global_settings.translation_base_url
        model = self.global_settings.translation_model
        is_local = base_url.startswith(("http://127.0.0.1", "http://localhost"))
        key = "" if is_local else (CredentialStore().get(provider_id) or "")
        if not is_local and not key:
            if not self.show_translation_settings():
                if self.current_media_path:
                    self._finish_current_media("等待配置翻译服务")
                return
            provider_id = self.global_settings.translation_provider
            base_url = self.global_settings.translation_base_url
            model = self.global_settings.translation_model
            is_local = base_url.startswith(("http://127.0.0.1", "http://localhost"))
            key = "" if is_local else (CredentialStore().get(provider_id) or "")
            if not is_local and not key:
                return
        if provider_id == "local-gguf":
            local_model = Path(self.global_settings.translation_local_model_path)
            if not local_model.is_file() or local_model.suffix.lower() != ".gguf":
                QMessageBox.information(
                    self,
                    "尚未放入本地模型",
                    "请把 GGUF 模型放入本地翻译模型文件夹，并在“翻译服务设置”中选择。\n\n"
                    f"{self.paths.models / 'translation' / 'gguf'}",
                )
                if self.current_media_path:
                    self._finish_current_media("等待本地翻译模型")
                return
        settings.translation_provider = provider_id
        settings.translation_model = model
        self.project.save_settings(settings)
        prompt = self.prompt_edit.toPlainText()
        glossary = _parse_glossary(self.glossary_edit.toPlainText())
        self.project.save_glossary(glossary)
        translation_fingerprint = _translation_fingerprint(
            source_fingerprint=source_fingerprint,
            provider=provider_id,
            base_url=base_url,
            model=model,
            target_language=settings.target_language,
            structured_output=self.global_settings.translation_structured_output,
            prompt=prompt,
            glossary=glossary,
        )
        can_resume = (
            self.project.get_meta("translation_source_fingerprint") == source_fingerprint
            and self.project.get_meta("translation_fingerprint") == translation_fingerprint
            and _same_source_timeline(self.project.list_segments(), source_segments)
        )
        if not can_resume:
            self.project.replace_all_segments(
                source_segments,
                reason="srt_translation_source",
            )
            self.project.set_meta("translation_source_fingerprint", source_fingerprint)
            self.project.set_meta("translation_fingerprint", translation_fingerprint)
            self.table_model.refresh()
        resume_count = sum(
            segment.has_valid_translation for segment in self.project.list_segments()
        )
        thread = TranslationThread(
            project_path=self.project.path,
            config=ProviderConfig(
                id=provider_id,
                base_url=base_url,
                api_key=key,
                structured_output=self.global_settings.translation_structured_output,
                offline=settings.offline,
            ),
            prompt=prompt,
            glossary=glossary,
            source_fingerprint=source_fingerprint,
            translation_fingerprint=translation_fingerprint,
            local_server=(
                self.local_translation_server if provider_id == "local-gguf" else None
            ),
            local_model_path=self.global_settings.translation_local_model_path,
            parent=self,
        )
        if self.current_media_path:
            percent = round(resume_count / max(len(source_segments), 1) * 100)
            self._set_media_status(
                self.current_media_path,
                f"翻译 {resume_count}/{len(source_segments)}（{percent}%）"
                f" · {provider_id} / {model}",
                progress=percent,
                show_progress=True,
            )
        self.translation_queue_paused = False
        self.translate_action.setText("开始翻译")
        self.pause_translation_action.setEnabled(True)
        thread.progress.connect(self._translation_progress)
        thread.succeeded.connect(self._translation_succeeded)
        thread.failed.connect(self._translation_failed)
        thread.cancelled.connect(self._task_cancelled)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(
            lambda: self._processing_thread_finished("translation_thread", thread)
        )
        self.translation_thread = thread
        self.player.unload()
        thread.start()

    def import_local_translation(self) -> None:
        if not self._require_project():
            return
        source_srt = self._source_srt_path()
        target_srt = self._srt_output_path(ExportContent.TRANSLATION)
        try:
            if source_srt is None or not source_srt.is_file():
                raise FileNotFoundError("缺少原文 SRT，请先完成识别。")
            if not target_srt.is_file():
                raise FileNotFoundError(
                    "没有找到本地中文 SRT。请将翻译文件放入：\n"
                    f"{target_srt.parent}\n\n文件名：{target_srt.name}"
                )
            source_segments = parse_srt(
                source_srt, language=self.project.get_settings().source_language
            )
            translated_segments = parse_srt(target_srt, language="zh")
            translations = validate_local_translation(source_segments, translated_segments)
            self.project.replace_all_segments(
                source_segments,
                reason="local_translation_source",
            )
            for segment, text in zip(
                self.project.list_segments(), translations, strict=True
            ):
                self.project.save_translation(segment.id, text)
            settings = self.project.get_settings()
            settings.translation_enabled = True
            self.project.save_settings(settings)
            canonical_path = self._write_current_srt(ExportContent.TRANSLATION)
        except (
            FileNotFoundError,
            InvalidSubtitleError,
            LocalTranslationMismatchError,
            OSError,
            ValueError,
        ) as exc:
            QMessageBox.critical(self, "本地译文检查失败", str(exc))
            self._finish_current_media("本地译文校验失败")
            return
        self.table_model.refresh()
        self._filter_problem_rows(self.problems_action.isChecked())
        QMessageBox.information(
            self,
            "本地译文检查通过",
            f"已导入 {len(translations)} 条中文译文：\n{canonical_path}\n\n"
            "时间轴与原文一致，现在可以点击“开始配音”。",
        )
        self.statusBar().showMessage(
            f"本地中文 SRT 已检查：{len(translations)} 条，可开始配音", 10000
        )
        self._finish_current_media(f"翻译完成 · 本地译文已校验 {len(translations)} 条")

    def _translation_progress(self, completed: int, total: int, stage: str) -> None:
        if not self.current_media_path:
            return
        percent = round(completed / max(total, 1) * 100)
        self.task_translation_counts[self.current_media_path] = (completed, total)
        detail = "" if stage == "正在翻译字幕" else f" · {stage}"
        self._set_media_status(
            self.current_media_path,
            f"翻译 {completed}/{total}（{percent}%）{detail}",
            progress=percent,
            show_progress=True,
        )
        self.statusBar().showMessage(
            f"翻译 {completed}/{total}（{percent}%）{detail}"
        )

    def _translation_succeeded(self, result: TranslationRunResult) -> None:
        if self.project:
            self.table_model.refresh()
            self._filter_problem_rows(self.problems_action.isChecked())
        self.pause_translation_action.setEnabled(False)
        if result.safely_paused:
            self.local_translation_server.stop()
            self.statusBar().showMessage(
                f"翻译已安全暂停：已完成 {result.processed}/{result.total} 条", 7000
            )
            media = self.current_media_path
            if media:
                percent = round(result.processed / max(result.total, 1) * 100)
                self.task_translation_counts[media] = (result.processed, result.total)
                self._set_media_status(
                    media,
                    f"翻译 {result.processed}/{result.total}（{percent}%） · 已安全暂停",
                    progress=percent,
                    show_progress=True,
                )
                if media not in self.pending_media:
                    self.pending_media.appendleft(media)
                self.pending_actions[media] = "translate"
                self.queued_media.add(media)
            self.player.unload()
            self.current_media_path = None
            self.current_action = "auto"
            self.translation_queue_paused = True
            self.translate_action.setText("继续翻译")
        else:
            target = self._srt_output_path(ExportContent.TRANSLATION)
            try:
                path = self._write_current_srt(ExportContent.TRANSLATION)
            except Exception as exc:
                QMessageBox.critical(
                    self,
                    "中文 SRT 保存失败",
                    f"目标路径：\n{target}\n\n错误：{exc}",
                )
                self._finish_current_media("翻译完成 · SRT 保存失败")
                return
            self.statusBar().showMessage(
                f"第二步完成：中文 SRT 已保存到 {path}"
                f"（新翻译 {result.completed}，缓存 {result.cached}）",
                10000,
            )
            pause_queue = result.pause_requested or self.translation_queue_paused
            if pause_queue:
                self.translation_queue_paused = True
                self.translate_action.setText("继续翻译")
            else:
                self.translate_action.setText("开始翻译")
            self._finish_current_media(
                f"中文 SRT 已生成 · {result.total} 条",
                schedule_next=not pause_queue,
            )

    def _translation_failed(self, message: str) -> None:
        self.pause_translation_action.setEnabled(False)
        if not self.translation_queue_paused:
            self.translate_action.setText("开始翻译")
        QMessageBox.critical(self, "翻译失败", message)
        if self.project:
            self.table_model.refresh()
        media = self.current_media_path
        if self.translation_queue_paused and media:
            self.local_translation_server.stop()
            completed, total = self.task_translation_counts.get(media, (0, 0))
            percent = round(completed / max(total, 1) * 100)
            self._set_media_status(
                media,
                f"翻译 {completed}/{total}（{percent}%） · 失败后已暂停",
                progress=percent,
                show_progress=True,
            )
            if media not in self.pending_media:
                self.pending_media.appendleft(media)
            self.pending_actions[media] = "translate"
            self.queued_media.add(media)
            self.player.unload()
            self.current_media_path = None
            self.current_action = "auto"
            return
        self._finish_current_media("翻译失败")

    def _chinese_srt_for_media(self, media: Path) -> Path:
        return (self.paths.data / "subtitles" / "中文" / f"{media.stem}.srt").resolve()

    def _start_dubbing(self, operation: str, *, segment_id: str = "") -> None:
        if not self.project:
            return
        media = self.project.resolve_media()
        if media is None:
            self._dubbing_failed("当前项目没有可用媒体。")
            return
        segments = self.project.list_segments()
        if segments and all(segment.has_valid_translation for segment in segments):
            try:
                self._write_current_srt(ExportContent.TRANSLATION)
            except Exception as exc:
                self._dubbing_failed(f"无法同步当前中文字幕：{exc}")
                return
        chinese_srt = self._chinese_srt_for_media(media)
        if not chinese_srt.is_file():
            self._dubbing_failed(f"缺少中文 SRT：{chinese_srt}")
            return
        if self.dubbing_thread and self.dubbing_thread.isRunning():
            QMessageBox.information(self, "配音正在运行", "请等待当前配音任务完成。")
            return
        self.player.unload()
        if not self._ensure_dubbing_settings():
            if self.current_media_path:
                self._finish_current_media("等待配置配音环境")
            return
        thread = DubbingThread(
            paths=self.paths,
            settings=self._dubbing_settings(),
            media=media,
            chinese_srt=chinese_srt,
            operation=operation,
            segment_id=segment_id,
            parent=self,
        )
        kind = TaskKind.MERGE_DUBBING if operation == "merge_dub" else TaskKind.DUB
        self.active_dubbing_task_id = self.project.create_task(
            kind,
            total_batches=max(1, len(self.project.list_segments())),
            payload={
                "media": str(media),
                "chinese_srt": str(chinese_srt),
                "operation": operation,
                "segment_id": segment_id,
            },
        )
        self.project.set_task_status(self.active_dubbing_task_id, TaskStatus.RUNNING)
        if self.current_media_path is None and media.resolve() in self.task_items:
            self.current_media_path = media.resolve()
            self.queued_media.add(media.resolve())
        labels = {
            "dub": "正在生成配音草稿",
            "rerender": "正在重新生成选中配音",
            "merge_dub": "正在合并已确认配音",
        }
        self._set_media_status(media, labels.get(operation, "正在处理配音"), progress=1)
        thread.progress.connect(self._dubbing_progress)
        thread.succeeded.connect(self._dubbing_succeeded)
        thread.failed.connect(self._dubbing_failed)
        thread.cancelled.connect(self._task_cancelled)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._processing_thread_finished("dubbing_thread", thread))
        self.dubbing_thread = thread
        thread.start()

    def _dubbing_progress(self, stage: str, completed: int, total: int) -> None:
        percent = round(completed / max(total, 1) * 100) if total else 5
        if self.current_media_path:
            self._set_media_status(self.current_media_path, stage, progress=max(1, percent))
        self.statusBar().showMessage(stage)

    def _dubbing_succeeded(self, operation: str, result: object) -> None:
        media = self.current_media_path
        if self.project and self.active_dubbing_task_id:
            self.project.set_task_status(self.active_dubbing_task_id, TaskStatus.COMPLETED)
        self.active_dubbing_task_id = ""
        if operation in {"dub", "rerender"} and isinstance(result, DubbingResult):
            overflow = len(result.overflow_segment_ids)
            if media:
                self.dubbing_batch_results.append(
                    (
                        media,
                        (
                            f"草稿已生成，但有 {overflow} 条译文过长"
                            if overflow
                            else "草稿已生成；已自动播放中文配音，可切换成片预览"
                        ),
                        not overflow,
                    )
                )
            self.preview_mode.blockSignals(True)
            self.preview_mode.setCurrentIndex(1)
            self.preview_mode.blockSignals(False)
            status = (
                f"配音草稿已生成 · {overflow} 条译文过长"
                if overflow
                else "配音草稿已生成 · 可试听并手动合并"
            )
            if result.reference_warning_count:
                status += f" · {result.reference_warning_count} 个短句原声参考不足，已回退音色参考"
            self._finish_current_media(status)
            return
        if operation == "merge_dub":
            output = Path(str(result))
            if media:
                self.dubbing_batch_results.append((media, f"正式成品：{output}", True))
            self._finish_current_media(f"配音合并已完成 · {output.name}")

    def _dubbing_failed(self, message: str) -> None:
        media = self.current_media_path
        summary = _summarize_dubbing_error(message)
        if self.project and self.active_dubbing_task_id:
            self.project.set_task_status(
                self.active_dubbing_task_id, TaskStatus.FAILED, str(message)
            )
        self.active_dubbing_task_id = ""
        if media:
            self.dubbing_batch_results.append((media, summary, False))
        self.statusBar().showMessage(f"配音失败：{summary}", 10000)
        self._finish_current_media(f"配音失败 · {summary}")

    def _show_dubbing_batch_summary(self) -> None:
        results = self.dubbing_batch_results
        self.dubbing_batch_results = []
        succeeded = sum(ok for _, _, ok in results)
        lines = [f"完成 {succeeded} 个，跳过或需处理 {len(results) - succeeded} 个。"]
        lines.extend(f"{media.name}：{message}" for media, message, _ok in results)
        QMessageBox.information(self, "配音批量操作汇总", "\n".join(lines))

    def _show_subtitle_context_menu(self, position) -> None:
        index = self.table.indexAt(position)
        if not index.isValid() or not self.project:
            return
        segment = self.table_model.segments[index.row()]
        menu = QMenu(self)
        label = (
            "重新生成选中配音（连贯模式：所在短句组）"
            if self.global_settings.voice_coherent_phrases else "重新生成选中配音"
        )
        rerender = menu.addAction(label) if self.project.resolve_media() else None
        review = menu.addAction("核对这句翻译…")
        review.setEnabled(segment.has_valid_translation)
        selected = menu.exec(self.table.viewport().mapToGlobal(position))
        if selected == review:
            self.show_semantic_review(initial_id=segment.id)
            return
        if rerender is None or selected != rerender:
            return
        stable_id = f"{index.row():06d}-{segment.start_ms}-{segment.end_ms}"
        self.table.selectRow(index.row())
        self._start_dubbing("rerender", segment_id=stable_id)

    def show_semantic_review(self, *, initial_id: str | None = None) -> None:
        if self._task_is_running() or self.current_media_path or (
            self.pending_media and not self.translation_queue_paused
        ):
            QMessageBox.information(self, "任务仍在运行", "请先完成或暂停当前任务，再核对翻译。")
            return
        if not self._require_project():
            return
        project = self.project
        settings = project.get_settings()
        segments = project.list_segments()
        if settings.source_language not in {"ja", "ja-en", "auto"}:
            QMessageBox.information(self, "不支持的语言", "当前语义复核用于日语原声与中文字幕。")
            return
        if not segments or not all(segment.has_valid_translation for segment in segments):
            QMessageBox.information(
                self, "没有完整译文", "请先完成翻译，或通过“检查本地译文”导入中文 SRT。"
            )
            return
        original_srt = self._original_source_srt_path()
        if original_srt is None or not original_srt.is_file():
            QMessageBox.information(self, "缺少原文 SRT", "请先加载对应的日文 SRT。")
            return
        if settings.offline:
            QMessageBox.information(
                self, "项目处于离线模式", "此项目禁止 HTTP 请求，不能调用复核文本模型。"
            )
            return
        global_settings = self.global_settings
        provider_id = global_settings.translation_provider or "openai-compatible"
        base_url = global_settings.translation_base_url.strip()
        model = global_settings.translation_model.strip()
        local = urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        if not base_url or not model:
            QMessageBox.information(
                self, "缺少复核文本模型",
                "请先在“翻译服务设置”中配置支持结构化输出的文本模型。",
            )
            return
        key = "" if local else (CredentialStore().get(provider_id) or "")
        if not local and not key:
            QMessageBox.information(
                self, "缺少翻译服务密钥", "请检查“翻译服务设置”，或使用本地文本模型。"
            )
            return
        manager = ModelManager(self.paths, bundled_resource("models/manifest.json"))
        media = project.resolve_media()
        descriptor_list = available_review_models(
            self.paths, manager,
            exclude_model_id=project.latest_transcription_model() or settings.asr_model,
        ) if media else []
        profile = selected_profile(global_settings.asr_profile)

        def apply_choice(row, candidate):
            if self.project is not project or self._task_is_running():
                raise ValueError("当前项目或任务状态已变化，未采用复核结果。")
            chinese_path = self._srt_output_path(ExportContent.TRANSLATION)
            apply_review_choice(
                project, row, source_text=candidate.source_text,
                translated_text=candidate.translated_text, original_srt=original_srt,
                chinese_srt=chinese_path, corrected_root=self.paths.data / "subtitles" / "校对原文",
            )
            self.table_model.refresh()
            self._filter_problem_rows(self.problems_action.isChecked())
            return project.list_segments()

        self.player.unload()
        dialog = SemanticReviewDialog(
            segments=segments, media=media, model=model, target_language=settings.target_language,
            config=ProviderConfig(
                id=provider_id, base_url=base_url, api_key=key,
                offline=settings.offline,
                structured_output=global_settings.translation_structured_output,
            ),
            glossary=_parse_glossary(self.glossary_edit.toPlainText()),
            local_server=self.local_translation_server if provider_id == "local-gguf" else None,
            local_model_path=global_settings.translation_local_model_path,
            audio_service=AudioReviewService(
                paths=self.paths, model_manager=manager,
                ffmpeg_path=self.paths.root / "runtime" / "ffmpeg.exe",
            ),
            alternate_models=descriptor_list, device=profile.device,
            compute_type=profile.compute_type,
            apply_choice=apply_choice, initial_id=initial_id, parent=self,
        )
        dialog.exec()
        dialog.deleteLater()

    def release_media(self, *, force: bool = False) -> None:
        self.player.unload(force=force)
        self.waveform.set_samples([])
        if self._task_is_running() or self.current_media_path is not None:
            self.statusBar().showMessage(
                "播放器已卸载；后台任务仍可能读写文件，需要全部停止时请使用“处理 → 强制暂停”", 10000
            )
        else:
            self.statusBar().showMessage("已卸载媒体；点击“加载预览”可重新打开", 6000)

    def _processing_thread_finished(self, attribute: str, thread: QThread) -> None:
        if getattr(self, attribute) is thread:
            setattr(self, attribute, None)
        if attribute == "translation_thread":
            self.pause_translation_action.setEnabled(False)
            if not self.translation_queue_paused:
                self.translate_action.setText("开始翻译")
        # A success signal can arrive before the worker actually exits.
        QTimer.singleShot(0, self._start_next_queued_media)

    def _preview_mode_changed(self, _index: int) -> None:
        if self._task_is_running() or self.current_media_path is not None:
            self.statusBar().showMessage("任务处理中，完成后可加载预览", 5000)
            return
        if not self.project:
            return
        media = self.project.resolve_media()
        if media is None:
            return
        mode = str(self.preview_mode.currentData())
        self.player.unload()
        if mode == "original":
            self.player.load(media)
            return
        chinese_srt = self._chinese_srt_for_media(media)
        try:
            service = DubbingService(self.paths, self._dubbing_settings())
            manifest = service.require_current_draft(media, chinese_srt, allow_overflow=True)
            if mode == "voice":
                self.player.load(Path(manifest.voice_timeline_path))
            else:
                self.statusBar().showMessage("正在准备成片预览……")
                self.player.load(service.create_preview(media, chinese_srt))
                self.statusBar().showMessage("成片预览已准备，可直接试听", 5000)
        except Exception as exc:
            self.preview_mode.blockSignals(True)
            self.preview_mode.setCurrentIndex(0)
            self.preview_mode.blockSignals(False)
            QMessageBox.information(self, "暂时无法预览配音", str(exc))

    def search_replace(self) -> None:
        if not self._require_project():
            return
        source, ok = QInputDialog.getText(self, "搜索替换", "查找原文：")
        if not ok or not source:
            return
        replacement, ok = QInputDialog.getText(self, "搜索替换", "替换为：")
        if not ok:
            return
        changed = 0
        for segment in self.project.list_segments():
            if source in segment.source_text:
                self.project.update_source_text(
                    segment.id, segment.source_text.replace(source, replacement), lock=True
                )
                changed += 1
        self.table_model.refresh()
        self._filter_problem_rows(self.problems_action.isChecked())
        self.statusBar().showMessage(f"已替换 {changed} 条字幕", 5000)

    def _filter_problem_rows(self, enabled: bool) -> None:
        for row, segment in enumerate(self.table_model.segments):
            self.table.setRowHidden(row, enabled and not bool(segment.quality_flags))

    def _source_srt_path(self) -> Path | None:
        if self.project and self.project.get_meta("source_srt_invalid") != "1":
            if corrected := self.project.get_meta("review_source_srt"):
                path = Path(corrected).resolve()
                root = (self.paths.data / "subtitles" / "校对原文").resolve()
                if path.is_relative_to(root) and path.is_file():
                    return path
        return self._original_source_srt_path()

    def _original_source_srt_path(self) -> Path | None:
        if not self.project:
            return None
        if self.project.get_meta("source_srt_invalid") == "1":
            return None
        if value := self.project.get_meta("source_srt"):
            return Path(value).resolve()
        media = self.project.resolve_media()
        if media:
            return (self.paths.data / "subtitles" / "原文" / f"{media.stem}.srt").resolve()
        return None

    def _srt_output_path(self, content: ExportContent) -> Path:
        if not self.project:
            raise RuntimeError("当前没有可用字幕。")
        source_srt = self._source_srt_path()
        media = self.project.resolve_media()
        if source_srt:
            stem = source_srt.stem
        elif media:
            stem = media.stem
        else:
            raise RuntimeError("无法确定字幕文件名。")
        directory = {
            ExportContent.SOURCE: "原文",
            ExportContent.TRANSLATION: "中文",
            ExportContent.BILINGUAL: "双语",
        }[content]
        return (self.paths.data / "subtitles" / directory / f"{stem}.srt").resolve()

    def _write_current_srt(self, content: ExportContent) -> Path:
        if not self.project:
            raise RuntimeError("当前没有可用字幕。")
        path = self._srt_output_path(content)
        export_subtitles(
            self.project.list_segments(),
            path,
            output_format=ExportFormat.SRT,
            content=content,
        )
        if content is ExportContent.SOURCE:
            self.project.set_meta("source_srt", str(path.resolve()))
            self.project.set_meta("review_source_srt", "")
            self.project.set_meta("source_srt_invalid", "0")
        return path.resolve()

    def open_subtitle_folder(self) -> None:
        root = self.paths.data / "subtitles"
        for name in ("原文", "中文", "双语"):
            (root / name).mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root.resolve())))

    def open_local_translation_folder(self) -> None:
        directory = self.paths.data / "subtitles" / "中文"
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve())))
        self.statusBar().showMessage(
            "请放入与媒体同名的中文 SRT，然后点击“检查本地译文”", 8000
        )

    def open_source_subtitle_folder(self) -> None:
        directory = self.paths.data / "subtitles" / "原文"
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve())))
        self.statusBar().showMessage("这里保存识别生成、尚未翻译的原文 SRT", 8000)

    def _seek_selected(self, index: QModelIndex) -> None:
        if index.isValid() and index.row() < len(self.table_model.segments):
            if self._task_is_running() or self.current_media_path is not None:
                return
            if self.player.loaded_media is None:
                self._preview_mode_changed(0)
            self.player.seek_ms(self.table_model.segments[index.row()].start_ms)

    def _require_project(self) -> bool:
        if self.project:
            return True
        QMessageBox.information(self, "没有字幕", "请先加入音视频，或选择一份原文 SRT。")
        return False

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            f"关于{APP_NAME}",
            f"{APP_NAME} {__version__}\n\n作者：{AUTHOR}\nB站：{BILIBILI_URL}\n"
            f"GitHub：{GITHUB_URL}\n官方版本：GitHub Releases\n许可证：MIT\n\n"
            "第三方组件许可详见 THIRD_PARTY_NOTICES.md。",
        )

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = [Path(item.toLocalFile()) for item in event.mimeData().urls() if item.isLocalFile()]
        if not paths:
            return
        for path in paths:
            resolved = path.resolve()
            if resolved.is_dir():
                media_files = sorted(
                    (
                        item.resolve()
                        for item in resolved.rglob("*")
                        if item.is_file() and item.suffix.lower() in MEDIA_SUFFIXES
                    ),
                    key=lambda item: str(item).casefold(),
                )
                self._enqueue_media_files(media_files, resolved)
            elif resolved.suffix.lower() in SUPPORTED_INPUT_SUFFIXES:
                self._enqueue_media_files([resolved], resolved.parent)
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._task_is_running():
            answer = QMessageBox.question(
                self,
                "任务仍在运行",
                "识别或翻译仍在运行。是否强制暂停任务并退出？\n\n"
                "已经完成并写入项目的批次会保留，当前未完成批次将中断。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._request_force_pause(wait=True)
            if self.current_media_path:
                media = self.current_media_path
                self._set_media_status(media, "已强制暂停", show_progress=False)
                self.queued_media.discard(media)
                self.current_media_path = None
        if self.project:
            self._save_side_context()
            self.project.close()
            self.project = None
        self.player.unload(force=True)
        self.local_translation_server.stop()
        super().closeEvent(event)

    def _save_side_context(self) -> None:
        if not self.project:
            return
        self.project.save_glossary(_parse_glossary(self.glossary_edit.toPlainText()))

    def _prompt_text_changed(self) -> None:
        saved = self.prompt_edit.toPlainText() == self.saved_prompt_text
        self.prompt_save_status.setText("已保存" if saved else "有未保存修改")
        self.prompt_save_status.setStyleSheet(
            "color:#667085" if saved else "color:#b54708"
        )

    def save_translation_prompt(self) -> None:
        text = self.prompt_edit.toPlainText()
        if not text.strip():
            QMessageBox.information(self, "提示词为空", "请输入提示词内容后再保存。")
            return
        requested_name = self.prompt_name_edit.text().strip()
        name = requested_name or next(
            (line.strip()[:30] for line in text.splitlines() if line.strip()),
            "未命名提示词",
        )
        library = self._prompt_library()
        match = next(
            (
                index
                for index, item in enumerate(library)
                if item["name"].casefold() == name.casefold()
            ),
            -1,
        )
        entry = {"name": name, "text": text}
        updated = match >= 0
        if updated:
            library[match] = entry
        else:
            library.append(entry)
        self.global_settings.translation_prompt_library = library
        self.saved_prompt_text = text
        self.global_settings.translation_saved_prompt = self.saved_prompt_text
        self.settings_store.save(self.global_settings)
        self._refresh_prompt_library(selected_name=name)
        self.prompt_name_edit.setText(name)
        self._prompt_text_changed()
        action = "更新" if updated else "保存"
        self.statusBar().showMessage(
            f"提示词“{name}”已{action}到列表，之后启动软件仍可一键导入",
            7000,
        )

    def apply_saved_prompt(self) -> None:
        entry = self.prompt_library_combo.currentData()
        if not isinstance(entry, dict):
            QMessageBox.information(self, "提示词列表为空", "请先保存一条提示词。")
            return
        name = str(entry.get("name", "")).strip()
        text = str(entry.get("text", ""))
        if not name or not text.strip():
            QMessageBox.information(self, "提示词无效", "所选提示词没有可用内容。")
            return
        self.prompt_edit.setPlainText(text)
        self.prompt_name_edit.setText(name)
        self.saved_prompt_text = text
        self._prompt_text_changed()
        self.statusBar().showMessage(f"已从列表导入提示词“{name}”", 5000)

    def _prompt_library(self) -> list[dict[str, str]]:
        result: list[dict[str, str]] = []
        for item in self.global_settings.translation_prompt_library:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            text = str(item.get("text", ""))
            if name and text.strip():
                result.append({"name": name, "text": text})
        return result

    def _refresh_prompt_library(self, *, selected_name: str = "") -> None:
        previous_name = selected_name or str(
            (self.prompt_library_combo.currentData() or {}).get("name", "")
            if isinstance(self.prompt_library_combo.currentData(), dict)
            else ""
        )
        library = self._prompt_library()
        self.prompt_library_combo.blockSignals(True)
        self.prompt_library_combo.clear()
        if not library:
            self.prompt_library_combo.addItem("尚未保存提示词", None)
        else:
            for item in library:
                self.prompt_library_combo.addItem(item["name"], item)
            if previous_name:
                for index in range(self.prompt_library_combo.count()):
                    item = self.prompt_library_combo.itemData(index)
                    if isinstance(item, dict) and item.get("name") == previous_name:
                        self.prompt_library_combo.setCurrentIndex(index)
                        break
        self.prompt_library_combo.blockSignals(False)
        self.apply_prompt_button.setEnabled(bool(library))


def _format_milliseconds(value: int) -> str:
    hours, remainder = divmod(value, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def _compact_task_text(value: str, limit: int = 120) -> str:
    compact = " ".join(str(value).split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _translation_fingerprint(
    *,
    source_fingerprint: str,
    provider: str,
    base_url: str,
    model: str,
    target_language: str,
    structured_output: bool,
    prompt: str,
    glossary: list[tuple[str, str]],
) -> str:
    value = json.dumps(
        {
            "source_fingerprint": source_fingerprint,
            "provider": provider,
            "base_url": base_url.rstrip("/"),
            "model": model,
            "target_language": target_language,
            "structured_output": structured_output,
            "prompt": prompt,
            "glossary": glossary,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _same_source_timeline(existing: list[Segment], incoming: list[Segment]) -> bool:
    return len(existing) == len(incoming) and all(
        (
            old.start_ms,
            old.end_ms,
            old.source_text,
            old.language,
        )
        == (
            new.start_ms,
            new.end_ms,
            new.source_text,
            new.language,
        )
        for old, new in zip(existing, incoming, strict=True)
    )


def _summarize_dubbing_error(value: str) -> str:
    lowered = value.lower()
    if "mixed.wav" in lowered and "returned non-zero exit status" in lowered:
        return "背景声与中文配音混音失败；逐句配音已经保留"
    if "尚未生成完整配音草稿" in value:
        return "尚未生成完整配音草稿，请先点击“开始配音”"
    return _compact_task_text(value)


def _parse_timestamp(value: str) -> int:
    parts = value.replace(",", ".").split(":")
    if len(parts) != 3:
        raise ValueError(value)
    hours, minutes = int(parts[0]), int(parts[1])
    seconds = float(parts[2])
    return round((hours * 3600 + minutes * 60 + seconds) * 1000)


def _parse_glossary(value: str) -> list[tuple[str, str]]:
    result = []
    for line in value.splitlines():
        if "=" in line:
            source, target = line.split("=", 1)
            if source.strip() and target.strip():
                result.append((source.strip(), target.strip()))
    return result
