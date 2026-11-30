from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import wave
from array import array
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from .domain import (
    DubbingDraftManifest,
    DubbingResult,
    DubbingSettings,
    EmotionReferenceManifest,
    Segment,
    VoiceModelDescriptor,
    VoiceRenderRequest,
)
from .dubbing_prosody import PROSODY_VERSION, RenderUnit, build_render_units, reference_window
from .index_tts_runtime import DemucsStemSeparator, IndexTTSClient, VoiceRuntimeManager
from .media import SpeechRange, extract_wav_range, wav_duration_ms
from .paths import AppPaths
from .project import quick_file_fingerprint
from .subtitles import parse_srt

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


class DubbingCancelledError(RuntimeError):
    pass


class DraftNotReadyError(RuntimeError):
    pass


class VoiceRenderer(Protocol):
    def render(self, request: VoiceRenderRequest) -> None: ...

    def close(self) -> None: ...


class StemSeparator(Protocol):
    def separate(
        self,
        media: Path,
        vocals: Path,
        background: Path,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> None: ...


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class VoiceModelManager:
    @staticmethod
    def inspect(
        directory: str | Path,
        *,
        reference_audio: str | Path = "",
    ) -> VoiceModelDescriptor:
        root = Path(directory).resolve()
        required = ("config.yaml", "gpt.pth", "s2mel.pth", "codec.pth")
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise ValueError("IndexTTS-2.5 模型不完整，缺少：" + "、".join(missing))
        chosen_ref = Path(reference_audio).resolve() if reference_audio else None
        if chosen_ref is None or not chosen_ref.is_file():
            raise ValueError("请选择 3–15 秒的目标声音 WAV，作为独立音色参考。")
        duration = wav_duration_ms(chosen_ref)
        if not 3_000 <= duration <= 15_000:
            raise ValueError("目标音色参考音频需要为 3–15 秒的清晰单人 WAV。")
        identity = _canonical_hash({
            "engine": "indextts-2.5",
            "weights": {name: quick_file_fingerprint(root / name) for name in required},
            "reference_sha256": _sha256(chosen_ref),
        })
        return VoiceModelDescriptor(
            id=identity,
            display_name=chosen_ref.stem,
            directory=str(root),
            reference_audio_path=str(chosen_ref),
            version="indextts-2.5",
        )


class DubbingService:
    def __init__(
        self,
        paths: AppPaths,
        settings: DubbingSettings,
        *,
        renderer_factory: Callable[[], VoiceRenderer] | None = None,
        separator: StemSeparator | None = None,
    ) -> None:
        self.paths = paths
        self.settings = settings
        self._model: VoiceModelDescriptor | None = None
        self._renderer_factory = renderer_factory or (
            lambda: IndexTTSClient(
                settings.runtime_directory, model_directory=settings.model_directory,
                logs_directory=paths.logs,
            )
        )
        self.separator = separator

    @property
    def model(self) -> VoiceModelDescriptor:
        if self._model is None:
            self._model = VoiceModelManager.inspect(
                self.settings.model_directory, reference_audio=self.settings.reference_audio_path,
            )
        return self._model

    def cache_directory(self, media: Path) -> Path:
        return self.paths.cache / "dubbing" / quick_file_fingerprint(media)

    def draft_directory(self, media: Path) -> Path:
        return self.paths.data / "dubbing-drafts" / quick_file_fingerprint(media)

    def prepare_cache(
        self,
        media: Path,
        segments: list[Segment],
        *,
        on_progress: Callable[[str, int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> EmotionReferenceManifest:
        media = media.resolve()
        root = self.cache_directory(media)
        manifest_path = root / "manifest.json"
        existing = self._load_emotion_manifest(manifest_path)
        if existing and self._emotion_manifest_valid(existing, media, segments):
            return existing
        vocals = root / "vocals.wav"
        background = root / "background.wav"
        root.mkdir(parents=True, exist_ok=True)
        if not vocals.is_file() or not background.is_file():
            if on_progress:
                on_progress("正在分离原人声与背景声（首次运行可能需要一些时间）", 0, 100)
            separator = self.separator or DemucsStemSeparator(
                self.settings.runtime_directory, ffmpeg=self._ffmpeg(),
                model_cache=self.paths.models / "separation",
            )
            separator.separate(media, vocals, background, should_stop=should_stop)
            if on_progress:
                on_progress("人声与背景声分离完成，正在准备逐句情绪参考", 0, 100)
        references: dict[str, str] = {}
        timings: dict[str, tuple[int, int]] = {}
        notes: dict[str, str] = {}
        duration = wav_duration_ms(vocals)
        for index, segment in enumerate(segments):
            if should_stop and should_stop():
                raise DubbingCancelledError("情绪参考准备已暂停。")
            start, end = _bounded_reference_range(segments, index, duration)
            window, note = reference_window(vocals, start, end)
            if window is not None:
                destination = root / "emotion-v2" / f"{index:06d}-{segment.id}.wav"
                extract_wav_range(vocals, destination, SpeechRange(*window))
                references[segment.id] = str(destination)
            else:
                notes[segment.id] = note
            timings[segment.id] = (segment.start_ms, segment.end_ms)
            if on_progress:
                on_progress("正在截取逐句情绪参考", index + 1, max(len(segments), 1))
        manifest = EmotionReferenceManifest(
            version=PROSODY_VERSION,
            media_path=str(media),
            media_fingerprint=quick_file_fingerprint(media),
            media_hash=_sha256(media),
            vocals_path=str(vocals),
            background_path=str(background),
            segment_references=references,
            segment_timings=timings,
            reference_notes=notes,
        )
        _write_json(manifest_path, asdict(manifest))
        return manifest

    def generate_draft(
        self,
        media: Path,
        chinese_srt: Path,
        *,
        on_progress: Callable[[str, int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> DubbingResult:
        media = media.resolve()
        chinese_srt = chinese_srt.resolve()
        segments = parse_srt(chinese_srt, language="zh")
        if not segments:
            raise ValueError("中文 SRT 没有可配音字幕。")
        _assign_stable_segment_ids(segments)
        units = build_render_units(segments, coherent=self.settings.coherent_phrases)
        render_segments = [unit.segment for unit in units]
        groups = {unit.segment.id: unit.cue_ids for unit in units}
        cache = self.prepare_cache(
            media, segments, on_progress=on_progress, should_stop=should_stop
        )
        root = self.draft_directory(media)
        root.mkdir(parents=True, exist_ok=True)
        input_hash = self._input_hash(media, chinese_srt)
        manifest_path = root / "manifest.json"
        existing = self._load_draft_manifest(manifest_path)
        segment_audio = (
            dict(existing.segment_audio)
            if existing and existing.input_hash == input_hash
            else {}
        )
        overflow: list[str] = []
        reference_notes: dict[str, str] = {}
        renderer: VoiceRenderer | None = None
        try:
            completed = 0
            for index, unit in enumerate(units):
                segment = unit.segment
                if should_stop and should_stop():
                    raise DubbingCancelledError("逐句配音已暂停，已生成内容会保留。")
                # Keep previous drafts' WAVs recoverable when settings/algorithm change.
                destination = root / "phrases-v2" / input_hash[:12] / f"{index:06d}.wav"
                if existing is not None and existing.input_hash == input_hash:
                    saved_path = Path(segment_audio.get(segment.id, ""))
                    if saved_path.parent == destination.parent:
                        destination = saved_path
                can_reuse = (
                    existing is not None
                    and existing.input_hash == input_hash
                    and existing.render_groups == groups
                    and destination.is_file()
                    and all(
                        segment_audio.get(cue.id) == str(destination)
                        and existing.segment_timings.get(cue.id) == (cue.start_ms, cue.end_ms)
                        for cue in unit.cues
                    )
                )
                emotion_reference, note = self._unit_reference(cache, unit, render_segments, index)
                if note and self.settings.use_emotion_references:
                    reference_notes[segment.id] = note
                if not can_reuse:
                    if renderer is None:
                        if on_progress:
                            on_progress(
                                "正在加载 IndexTTS-2.5 并准备配音", completed, len(segments)
                            )
                        renderer = self._renderer_factory()
                    if on_progress:
                        detail = f"连贯短句 {index + 1}/{len(units)}（含 {len(unit.cues)} 条字幕）"
                        if note and self.settings.use_emotion_references:
                            detail += " · " + note
                        on_progress(detail, completed, max(len(segments), 1))
                    self._render_segment(
                        renderer, segment, destination, cache, render_segments, index,
                        emotion_reference=emotion_reference, should_stop=should_stop,
                    )
                for cue in unit.cues:
                    segment_audio[cue.id] = str(destination)
                if self._segment_overflows(destination, render_segments, index):
                    overflow.extend(unit.cue_ids)
                partial = DubbingDraftManifest(
                    version=PROSODY_VERSION,
                    media_path=str(media),
                    media_fingerprint=quick_file_fingerprint(media),
                    input_hash=input_hash,
                    srt_path=str(chinese_srt),
                    model_id=self.model.id,
                    segment_audio=segment_audio,
                    segment_timings={item.id: (item.start_ms, item.end_ms) for item in segments},
                    overflow_segment_ids=overflow,
                    voice_timeline_path=str(root / "voice_timeline.wav"),
                    mixed_audio_path=str(root / "mixed.wav"),
                    completed=False,
                    render_groups=groups,
                    reference_notes=dict(reference_notes),
                )
                _write_json(manifest_path, asdict(partial))
                completed += len(unit.cues)
                if on_progress:
                    on_progress("正在生成自然语气中文配音", completed, max(len(segments), 1))
        finally:
            if renderer is not None:
                renderer.close()
        timeline = root / "voice_timeline.wav"
        mixed = root / "mixed.wav"
        if should_stop and should_stop():
            raise DubbingCancelledError("草稿重建已暂停，已生成短句会保留。")
        self._build_voice_timeline(segments, segment_audio, timeline, render_groups=groups)
        self._mix_audio(Path(cache.background_path), timeline, mixed)
        manifest = DubbingDraftManifest(
            version=PROSODY_VERSION,
            media_path=str(media),
            media_fingerprint=quick_file_fingerprint(media),
            input_hash=input_hash,
            srt_path=str(chinese_srt),
            model_id=self.model.id,
            segment_audio=segment_audio,
            segment_timings={item.id: (item.start_ms, item.end_ms) for item in segments},
            overflow_segment_ids=overflow,
            voice_timeline_path=str(timeline),
            mixed_audio_path=str(mixed),
            completed=True,
            render_groups=groups,
            reference_notes=reference_notes,
        )
        _write_json(manifest_path, asdict(manifest))
        return self._result(manifest)

    def rerender_segment(
        self,
        media: Path,
        chinese_srt: Path,
        segment_id: str,
        *,
        on_progress: Callable[[str, int, int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> DubbingResult:
        manifest = self.require_current_draft(media, chinese_srt, allow_overflow=True)
        segments = parse_srt(chinese_srt, language="zh")
        _assign_stable_segment_ids(segments)
        index = next((i for i, item in enumerate(segments) if item.id == segment_id), -1)
        if index < 0:
            # Imported SRT IDs are not stable across loads; match the persisted timing.
            timing = manifest.segment_timings.get(segment_id)
            index = next(
                (i for i, item in enumerate(segments) if (item.start_ms, item.end_ms) == timing),
                -1,
            )
        if index < 0:
            raise KeyError("所选字幕已改变，无法定位旧草稿。请重新生成整份配音。")
        units = build_render_units(segments, coherent=self.settings.coherent_phrases)
        selected_id = segments[index].id
        unit_index = next(i for i, unit in enumerate(units) if selected_id in unit.cue_ids)
        unit = units[unit_index]
        render_segments = [item.segment for item in units]
        # A failed/cancelled redo must leave the previous complete WAV untouched.
        destination = (
            self.draft_directory(media) / "phrases-v2" / manifest.input_hash[:12]
            / f"r-{uuid4().hex[:8]}.wav"
        )
        cache = self.prepare_cache(media, segments, should_stop=should_stop)
        emotion_reference, note = self._unit_reference(cache, unit, render_segments, unit_index)
        if should_stop and should_stop():
            raise DubbingCancelledError("选中短句组配音已暂停。")
        if on_progress:
            on_progress(f"正在重新生成所在短句组（{len(unit.cues)} 条字幕）", 0, 1)
        renderer = self._renderer_factory()
        try:
            self._render_segment(
                renderer, unit.segment, destination, cache, render_segments, unit_index,
                emotion_reference=emotion_reference, should_stop=should_stop,
            )
        finally:
            renderer.close()
        for cue_id in unit.cue_ids:
            manifest.segment_audio[cue_id] = str(destination)
        manifest.overflow_segment_ids = [
            value for value in manifest.overflow_segment_ids if value not in unit.cue_ids
        ]
        if self._segment_overflows(destination, render_segments, unit_index):
            manifest.overflow_segment_ids.extend(unit.cue_ids)
        manifest.reference_notes.pop(unit.segment.id, None)
        if note and self.settings.use_emotion_references:
            manifest.reference_notes[unit.segment.id] = note
        manifest.completed = False
        manifest.preview_path = ""
        _write_json(self.draft_directory(media) / "manifest.json", asdict(manifest))
        self._build_voice_timeline(
            segments, manifest.segment_audio, Path(manifest.voice_timeline_path),
            render_groups=manifest.render_groups,
        )
        self._mix_audio(
            Path(cache.background_path),
            Path(manifest.voice_timeline_path),
            Path(manifest.mixed_audio_path),
        )
        manifest.completed = True
        _write_json(self.draft_directory(media) / "manifest.json", asdict(manifest))
        if on_progress:
            on_progress("选中短句组已重新生成，其他组未改动", 1, 1)
        return self._result(manifest)

    def create_preview(self, media: Path, chinese_srt: Path) -> Path:
        manifest = self.require_current_draft(media, chinese_srt, allow_overflow=True)
        # Do not replay/overwrite an old preview, including a middle-of-track redo.
        mixed_stat = Path(manifest.mixed_audio_path).stat()
        preview_key = _canonical_hash({
            "input": manifest.input_hash, "audio": manifest.segment_audio,
            "mtime_ns": mixed_stat.st_mtime_ns, "size": mixed_stat.st_size,
        })[:16]
        preview = self.draft_directory(media) / "previews" / f"{preview_key}.mkv"
        preview.parent.mkdir(parents=True, exist_ok=True)
        if not preview.is_file():
            ffmpeg = self._ffmpeg()
            command = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
            if media.suffix.lower() in VIDEO_SUFFIXES:
                command += [
                    "-i",
                    str(media),
                    "-i",
                    manifest.mixed_audio_path,
                    "-map",
                    "0:v?",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "flac",
                    "-shortest",
                    str(preview),
                ]
            else:
                command += ["-i", manifest.mixed_audio_path, "-c:a", "flac", str(preview)]
            temporary = preview.with_suffix(".tmp.mkv")
            command[-1] = str(temporary)
            try:
                _run(command)
                temporary.replace(preview)
            finally:
                temporary.unlink(missing_ok=True)
        manifest.preview_path = str(preview)
        _write_json(self.draft_directory(media) / "manifest.json", asdict(manifest))
        return preview

    def require_current_draft(
        self, media: Path, chinese_srt: Path, *, allow_overflow: bool = False
    ) -> DubbingDraftManifest:
        manifest = self._load_draft_manifest(self.draft_directory(media) / "manifest.json")
        if manifest is None or not manifest.completed:
            raise DraftNotReadyError("尚未生成完整配音草稿。")
        if manifest.input_hash != self._input_hash(media, chinese_srt):
            raise DraftNotReadyError("字幕、音色或相关设置已改变，草稿需要更新。")
        grouped_ids = [cue for ids in manifest.render_groups.values() for cue in ids]
        if (
            manifest.version != PROSODY_VERSION
            or len(grouped_ids) != len(set(grouped_ids))
            or set(grouped_ids) != set(manifest.segment_timings)
            or set(manifest.segment_audio) != set(manifest.segment_timings)
        ):
            raise DraftNotReadyError("草稿短句组清单不完整，请重新生成配音。")
        required = [Path(manifest.voice_timeline_path), Path(manifest.mixed_audio_path)]
        required.extend(Path(value) for value in manifest.segment_audio.values())
        if not all(path.is_file() for path in required):
            raise DraftNotReadyError("草稿文件不完整，请重新生成配音。")
        if manifest.overflow_segment_ids and not allow_overflow:
            raise DraftNotReadyError(
                f"有 {len(manifest.overflow_segment_ids)} 条译文过长，请修改或重新生成后再合并。"
            )
        return manifest

    def merge(self, media: Path, chinese_srt: Path) -> Path:
        manifest = self.require_current_draft(media, chinese_srt)
        requested = self.settings.output_format.lower()
        suffix = media.suffix.lower() if requested == "follow" else f".{requested}"
        supported = {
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
            ".webm",
        }
        if suffix not in supported:
            suffix = ".mkv"
        output = _unique_output(media.with_name(f"{media.stem}_中文配音{suffix}"))
        ffmpeg = self._ffmpeg()
        command = [str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        if media.suffix.lower() in VIDEO_SUFFIXES:
            audio_codec = "aac" if suffix == ".mp4" else "flac"
            command += [
                "-i",
                str(media),
                "-i",
                manifest.mixed_audio_path,
                "-map",
                "0:v?",
                "-map",
                "1:a:0",
                "-map",
                "0:s?",
                "-c:v",
                "copy",
                "-c:s",
                "copy",
                "-c:a",
                audio_codec,
                "-shortest",
                str(output),
            ]
        else:
            codec = {
                ".wav": "pcm_s16le",
                ".flac": "flac",
                ".mkv": "flac",
                ".mp3": "libmp3lame",
                ".ogg": "libopus",
                ".opus": "libopus",
            }.get(suffix, "aac")
            command += ["-i", manifest.mixed_audio_path, "-c:a", codec, str(output)]
        try:
            _run(command)
        except subprocess.CalledProcessError:
            if suffix == ".mkv":
                raise
            output.unlink(missing_ok=True)
            output = _unique_output(media.with_name(f"{media.stem}_中文配音.mkv"))
            command[-1] = str(output)
            if "aac" in command:
                command[command.index("aac")] = "flac"
            _run(command)
        return output

    def _render_segment(
        self,
        renderer: VoiceRenderer,
        segment: Segment,
        destination: Path,
        cache: EmotionReferenceManifest,
        segments: list[Segment],
        index: int,
        *,
        emotion_reference: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        raw = destination.with_suffix(".raw.wav")
        candidate = destination.with_suffix(".candidate.wav")
        if emotion_reference is None and self.settings.use_emotion_references:
            reference = cache.segment_references.get(segment.id)
            if reference:
                emotion_reference = reference
            else:
                timing = (segment.start_ms, segment.end_ms)
                match = next(
                    (
                        v
                        for k, v in cache.segment_references.items()
                        if cache.segment_timings.get(k) == timing
                    ),
                    "",
                )
                if match:
                    emotion_reference = match
        emotion_reference = emotion_reference or ""
        request = VoiceRenderRequest(
            segment_id=segment.id,
            text=segment.source_text.replace("\n", " ").strip(),
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            voice_id=self.model.id,
            model_directory=self.model.directory,
            reference_audio_path=self.model.reference_audio_path,
            emotion_reference_path=emotion_reference,
            emotion_strength=self.settings.emotion_strength,
            speed_factor=1.0,
            output_path=str(raw),
        )
        try:
            renderer.render(request)
            self._normalize_render(raw, candidate)
            if should_stop and should_stop():
                raise DubbingCancelledError("当前短句组已暂停。")
            available = _available_duration(segments, index)
            duration = wav_duration_ms(candidate)
            if duration > available and self.settings.max_speed_factor > 1.0:
                speed = min(
                    1.2, self.settings.max_speed_factor, max(1.01, duration / available * 1.01)
                )
                request = VoiceRenderRequest(
                    **{**asdict(request), "speed_factor": speed, "output_path": str(raw)}
                )
                renderer.render(request)
                self._normalize_render(raw, candidate)
            if should_stop and should_stop():
                raise DubbingCancelledError("当前短句组已暂停。")
            candidate.replace(destination)
        finally:
            raw.unlink(missing_ok=True)
            candidate.unlink(missing_ok=True)

    def _unit_reference(
        self, cache: EmotionReferenceManifest, unit: RenderUnit,
        segments: list[Segment], index: int,
    ) -> tuple[str, str]:
        if not self.settings.use_emotion_references:
            return "", ""
        segment = unit.segment
        if len(unit.cues) == 1:
            key = next((
                key for key, timing in cache.segment_timings.items()
                if timing == (segment.start_ms, segment.end_ms)
            ), segment.id)
            return cache.segment_references.get(key, ""), cache.reference_notes.get(key, "")
        vocals = Path(cache.vocals_path)
        start, end = _bounded_reference_range(segments, index, wav_duration_ms(vocals))
        window, note = reference_window(vocals, start, end)
        if window is None:
            return "", note
        reference = vocals.parent / "emotion-v2" / "groups" / f"{segment.id}-{segment.end_ms}.wav"
        if not reference.is_file():
            extract_wav_range(vocals, reference, SpeechRange(*window))
        return str(reference), ""

    def _normalize_render(self, source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                str(self._ffmpeg()),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(destination),
            ]
        )

    @staticmethod
    def _segment_overflows(path: Path, segments: list[Segment], index: int) -> bool:
        return wav_duration_ms(path) > _available_duration(segments, index)

    def _build_voice_timeline(
        self, segments: list[Segment], segment_audio: dict[str, str], destination: Path,
        *, render_groups: dict[str, list[str]] | None = None,
    ) -> None:
        clips: list[tuple[int, Path]] = []
        heads = set(render_groups) if render_groups else {segment.id for segment in segments}
        for segment in segments:
            if segment.id not in heads:
                continue
            path_value = segment_audio.get(segment.id)
            if not path_value or not Path(path_value).is_file():
                raise DraftNotReadyError("短句组音频缺失，请重新生成草稿。")
            clips.append((segment.start_ms, Path(path_value)))
        total_ms = max((segment.end_ms for segment in segments), default=0)
        total_frames = round(total_ms * 44_100 / 1000)
        timeline = array("h", [0]) * total_frames
        for start_ms, path in clips:
            with wave.open(str(path), "rb") as source:
                format_ = (source.getnchannels(), source.getsampwidth(), source.getframerate())
                if format_ != (1, 2, 44_100):
                    raise ValueError("配音草稿音频格式无效，请重新生成。")
                samples = array("h")
                samples.frombytes(source.readframes(source.getnframes()))
            offset = round(start_ms * 44_100 / 1000)
            required = offset + len(samples)
            if required > len(timeline):
                timeline.extend([0] * (required - len(timeline)))
            for sample_index, sample in enumerate(samples):
                position = offset + sample_index
                timeline[position] = max(-32768, min(32767, timeline[position] + sample))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(destination), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(44_100)
            output.writeframes(timeline.tobytes())

    def _mix_audio(self, background: Path, voice: Path, destination: Path) -> None:
        _run(
            [
                str(self._ffmpeg()),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(background),
                "-i",
                str(voice),
                "-filter_complex",
                "[0:a]volume=2.0[bg];[1:a]volume=2.0[vo];"
                "[bg][vo]amix=inputs=2:duration=longest:dropout_transition=0,"
                "alimiter=limit=0.95",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(destination),
            ]
        )

    def _ffmpeg(self) -> Path:
        candidates = [
            self.paths.root / "runtime" / "ffmpeg.exe",
            Path(self.settings.runtime_directory) / "ffmpeg.exe",
            Path(self.settings.runtime_directory) / "runtime" / "ffmpeg.exe",
        ]
        runtime_root = VoiceRuntimeManager.locate_root(self.settings.runtime_directory)
        if runtime_root:
            candidates += [runtime_root / "ffmpeg.exe", runtime_root / "runtime" / "ffmpeg.exe"]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        located = shutil.which("ffmpeg")
        if located:
            return Path(located)
        raise FileNotFoundError("未找到 FFmpeg；请检查软件 runtime 目录。")

    def _input_hash(self, media: Path, chinese_srt: Path) -> str:
        return _canonical_hash(
            {
                "media": quick_file_fingerprint(media),
                "srt_sha256": _sha256(chinese_srt),
                "model": self.model.id,
                "engine": "indextts-2.5",
                "prosody_version": PROSODY_VERSION,
                "coherent_phrases": self.settings.coherent_phrases,
                "emotion_strength": self.settings.emotion_strength,
                "use_emotion_references": self.settings.use_emotion_references,
                "max_speed_factor": self.settings.max_speed_factor,
            }
        )

    @staticmethod
    def _load_emotion_manifest(path: Path) -> EmotionReferenceManifest | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            value["segment_timings"] = {
                key: tuple(timing) for key, timing in value["segment_timings"].items()
            }
            return EmotionReferenceManifest(**value)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    @staticmethod
    def _load_draft_manifest(path: Path) -> DubbingDraftManifest | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            value["segment_timings"] = {
                key: tuple(timing) for key, timing in value["segment_timings"].items()
            }
            return DubbingDraftManifest(**value)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    @staticmethod
    def _emotion_manifest_valid(
        manifest: EmotionReferenceManifest, media: Path, segments: list[Segment]
    ) -> bool:
        timings = {(item.start_ms, item.end_ms) for item in segments}
        cached_timings = {tuple(value) for value in manifest.segment_timings.values()}
        return (
            manifest.completed
            and manifest.version == PROSODY_VERSION
            and manifest.media_fingerprint == quick_file_fingerprint(media)
            and Path(manifest.vocals_path).is_file()
            and Path(manifest.background_path).is_file()
            and timings.issubset(cached_timings)
            and all(Path(path).is_file() for path in manifest.segment_references.values())
        )

    @staticmethod
    def _result(manifest: DubbingDraftManifest) -> DubbingResult:
        return DubbingResult(
            draft_directory=str(Path(manifest.voice_timeline_path).parent),
            voice_timeline_path=manifest.voice_timeline_path,
            mixed_audio_path=manifest.mixed_audio_path,
            preview_path=manifest.preview_path or None,
            overflow_segment_ids=tuple(manifest.overflow_segment_ids),
            reference_warning_count=len(manifest.reference_notes),
        )


def _available_duration(segments: list[Segment], index: int) -> int:
    segment = segments[index]
    next_start = segments[index + 1].start_ms if index + 1 < len(segments) else segment.end_ms
    return max(100, next_start - segment.start_ms - 40)


def _assign_stable_segment_ids(segments: list[Segment]) -> None:
    for index, segment in enumerate(segments):
        segment.id = f"{index:06d}-{segment.start_ms}-{segment.end_ms}"


def _bounded_reference_range(
    segments: list[Segment], index: int, media_duration_ms: int,
) -> tuple[int, int]:
    segment = segments[index]
    # Tiny handles, bounded by neighbours: never borrow another cue to reach 3s.
    left = segments[index - 1].end_ms if index else 0
    right = segments[index + 1].start_ms if index + 1 < len(segments) else media_duration_ms
    start = max(0, min(segment.start_ms, max(left, segment.start_ms - 80)))
    end = min(media_duration_ms, max(segment.end_ms, min(right, segment.end_ms + 80)))
    return start, max(start, end)


def _unique_output(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError("无法为输出文件生成不重名的名称。")


def _run(command: list[str]) -> None:
    subprocess.run(
        command,
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        shell=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
