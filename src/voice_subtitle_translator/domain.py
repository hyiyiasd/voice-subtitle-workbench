from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class PipelineMode(StrEnum):
    TRANSCRIBE_ONLY = "transcribe_only"
    TRANSCRIBE_AND_TRANSLATE = "transcribe_and_translate"


class TaskStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELED = "canceled"
    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class TaskKind(StrEnum):
    PREPARE_MEDIA = "prepare_media"
    PREPARE_DUBBING = "prepare_dubbing"
    TRANSCRIBE = "transcribe"
    TRANSLATE = "translate"
    DUB = "dub"
    MERGE_DUBBING = "merge_dubbing"


@dataclass(slots=True)
class SubtitleFormatSettings:
    min_duration_ms: int = 1_000
    max_duration_ms: int = 7_000
    max_lines: int = 2
    cjk_chars_per_line: int = 20
    latin_chars_per_line: int = 42
    max_cjk_chars_per_second: float = 12.0
    max_latin_words_per_minute: float = 180.0


@dataclass(slots=True)
class ProjectSettings:
    translation_enabled: bool = False
    source_language: str = "ja"
    target_language: str = "zh-Hans"
    asr_model: str = "reazonspeech-k2-ja"
    translation_provider: str = "openai-compatible"
    translation_model: str = ""
    offline: bool = False
    subtitle: SubtitleFormatSettings = field(default_factory=SubtitleFormatSettings)

    @property
    def pipeline_mode(self) -> PipelineMode:
        if self.translation_enabled:
            return PipelineMode.TRANSCRIBE_AND_TRANSLATE
        return PipelineMode.TRANSCRIBE_ONLY

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ProjectSettings:
        data = dict(value)
        data["subtitle"] = SubtitleFormatSettings(**data.get("subtitle", {}))
        return cls(**data)


@dataclass(slots=True)
class Segment:
    start_ms: int
    end_ms: int
    source_text: str
    language: str = "ja"
    id: str = field(default_factory=lambda: str(uuid4()))
    order_key: int = 0
    translated_text: str | None = None
    confidence: float | None = None
    quality_flags: set[str] = field(default_factory=set)
    human_locked: bool = False
    source_revision: int = 1
    translation_source_revision: int | None = None

    @property
    def has_valid_translation(self) -> bool:
        return bool(self.translated_text) and (
            self.translation_source_revision == self.source_revision
        )


@dataclass(frozen=True, slots=True)
class AudioChunk:
    id: str
    path: str
    start_ms: int
    end_ms: int
    language_hint: str | None = None


@dataclass(frozen=True, slots=True)
class ASRCandidate:
    start_ms: int
    end_ms: int
    text: str
    language: str
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class TranslationItem:
    segment_id: str
    source_text: str


@dataclass(frozen=True, slots=True)
class TranslationResult:
    segment_id: str
    translated_text: str


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    structured_output: bool = False
    style_instructions: bool = True
    streaming: bool = False
    local: bool = False
    usage_reporting: bool = False


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    id: str
    display_name: str
    source: str
    version: str
    license: str
    sha256: str
    size_bytes: int
    languages: tuple[str, ...]
    recommended_vram_mb: int
    runtime: str


@dataclass(frozen=True, slots=True)
class VoiceRenderRequest:
    segment_id: str
    text: str
    start_ms: int
    end_ms: int
    voice_id: str
    text_language: str = "zh"
    model_directory: str = ""
    reference_audio_path: str = ""
    emotion_reference_path: str = ""
    emotion_strength: float = 0.8
    speed_factor: float = 1.0
    output_path: str = ""


@dataclass(frozen=True, slots=True)
class VoiceModelDescriptor:
    id: str
    display_name: str
    directory: str
    reference_audio_path: str
    version: str = "indextts-2.5"


@dataclass(slots=True)
class TranscriptionOptions:
    precompute_emotion_references: bool = False


@dataclass(slots=True)
class DubbingSettings:
    runtime_directory: str = ""
    model_directory: str = ""
    reference_audio_path: str = ""
    use_emotion_references: bool = True
    emotion_strength: float = 0.8
    output_format: str = "follow"
    max_speed_factor: float = 1.2
    coherent_phrases: bool = True


@dataclass(frozen=True, slots=True)
class DubbingResult:
    draft_directory: str
    voice_timeline_path: str
    mixed_audio_path: str
    preview_path: str | None = None
    overflow_segment_ids: tuple[str, ...] = ()
    reference_warning_count: int = 0


@dataclass(slots=True)
class EmotionReferenceManifest:
    version: int
    media_path: str
    media_fingerprint: str
    media_hash: str
    vocals_path: str
    background_path: str
    segment_references: dict[str, str]
    segment_timings: dict[str, tuple[int, int]]
    completed: bool = True
    reference_notes: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class DubbingDraftManifest:
    version: int
    media_path: str
    media_fingerprint: str
    input_hash: str
    srt_path: str
    model_id: str
    segment_audio: dict[str, str]
    segment_timings: dict[str, tuple[int, int]]
    overflow_segment_ids: list[str]
    voice_timeline_path: str
    mixed_audio_path: str
    preview_path: str = ""
    completed: bool = False
    # Each cue points at its unit's full WAV. Only the group head is placed on
    # the timeline; replaying it for every cue would duplicate the speech.
    render_groups: dict[str, list[str]] = field(default_factory=dict)
    reference_notes: dict[str, str] = field(default_factory=dict)
