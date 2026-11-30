from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .cache import translation_cache_key
from .domain import (
    ProjectSettings,
    Segment,
    TaskKind,
    TaskStatus,
    TranslationItem,
    TranslationResult,
)
from .project import Project
from .providers.base import TranslationProvider
from .providers.common import TranslationResponseError
from .providers.openai_compatible import ProviderRequestError, ProviderTransientError


@dataclass(slots=True)
class TranslationRunResult:
    task_id: str
    completed: int = 0
    cached: int = 0
    processed: int = 0
    total: int = 0
    stopped_by_switch: bool = False
    safely_paused: bool = False
    pause_requested: bool = False


class TranslationCancelledError(RuntimeError):
    pass


class _SafeTranslationPause(RuntimeError):
    pass


class PipelineCoordinator:
    def __init__(self, project: Project) -> None:
        self.project = project

    def set_translation_enabled(self, enabled: bool) -> None:
        settings = self.project.get_settings()
        settings.translation_enabled = enabled
        self.project.save_settings(settings)

    def translate_pending(
        self,
        provider: TranslationProvider,
        *,
        prompt: str = "",
        context: str = "",
        glossary: list[tuple[str, str]] | None = None,
        batch_size: int = 5,
        provider_parameters: dict | None = None,
        on_batch_complete: Callable[[int, int], None] | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        should_pause: Callable[[], bool] | None = None,
        should_stop: Callable[[], bool] | None = None,
        source_fingerprint: str = "",
        translation_fingerprint: str = "",
    ) -> TranslationRunResult:
        settings = self.project.get_settings()
        if not settings.translation_enabled:
            raise RuntimeError("当前项目未启用翻译。")
        # Keep provider requests deliberately small even when an older CLI or
        # caller still supplies the previous, larger batch size.
        batch_size = max(1, min(int(batch_size), 5))
        # Sakura-style local translators are more reliable with one plain-text
        # subtitle. The provider binds the result to the known ID in code.
        if provider.id == "local-gguf":
            batch_size = 1
        all_segments = self.project.list_segments()
        pending = [segment for segment in all_segments if not segment.has_valid_translation]
        batches = [
            pending[index : index + batch_size]
            for index in range(0, len(pending), batch_size)
        ]
        initial_processed = len(all_segments) - len(pending)
        task_id = self.project.create_task(
            TaskKind.TRANSLATE,
            total_batches=len(batches),
            payload={
                "total_items": len(all_segments),
                "completed_items": initial_processed,
                "source_fingerprint": source_fingerprint,
                "translation_fingerprint": translation_fingerprint,
            },
        )
        result = TranslationRunResult(
            task_id=task_id,
            processed=initial_processed,
            total=len(all_segments),
        )
        self.project.set_task_status(task_id, TaskStatus.RUNNING)
        self._report_progress(result, on_progress, "正在准备翻译")
        try:
            for batch_index, batch in enumerate(batches):
                if should_stop and should_stop():
                    raise TranslationCancelledError("翻译任务已被用户强制暂停。")
                switched_off = not self.project.get_settings().translation_enabled
                if (should_pause and should_pause()) or switched_off:
                    result.pause_requested = True
                    result.safely_paused = True
                    result.stopped_by_switch = switched_off
                    self.project.set_task_status(task_id, TaskStatus.PAUSED)
                    break
                self._translate_batch_with_split(
                    provider,
                    batch,
                    settings=settings,
                    prompt=prompt,
                    context=context,
                    glossary=glossary or [],
                    provider_parameters=provider_parameters or {},
                    result=result,
                    on_progress=on_progress,
                    should_pause=should_pause,
                    should_stop=should_stop,
                )
                self.project.complete_batch(
                    task_id,
                    batch_index,
                    {
                        "segment_ids": [segment.id for segment in batch],
                        "completed_items": result.processed,
                    },
                )
                if on_batch_complete:
                    on_batch_complete(batch_index + 1, len(batches))
            else:
                self.project.set_task_status(task_id, TaskStatus.COMPLETED)
                result.pause_requested = bool(should_pause and should_pause())
        except _SafeTranslationPause:
            result.pause_requested = True
            result.safely_paused = True
            self.project.set_task_status(task_id, TaskStatus.PAUSED)
        except TranslationCancelledError as exc:
            self.project.set_task_status(task_id, TaskStatus.INTERRUPTED, str(exc))
            raise
        except Exception as exc:
            if should_stop and should_stop():
                self.project.set_task_status(task_id, TaskStatus.INTERRUPTED, str(exc))
                raise TranslationCancelledError("翻译任务已被用户强制暂停。") from exc
            self.project.set_task_status(task_id, TaskStatus.FAILED, str(exc))
            raise
        self.project.update_task_payload(
            task_id,
            completed_items=result.processed,
            safely_paused=result.safely_paused,
        )
        return result

    def _translate_batch_with_split(
        self,
        provider: TranslationProvider,
        segments: list[Segment],
        *,
        settings: ProjectSettings,
        prompt: str,
        context: str,
        glossary: list[tuple[str, str]],
        provider_parameters: dict,
        result: TranslationRunResult,
        on_progress: Callable[[int, int, str], None] | None,
        should_pause: Callable[[], bool] | None,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        if should_stop and should_stop():
            raise TranslationCancelledError("翻译任务已被用户强制暂停。")
        if should_pause and should_pause():
            raise _SafeTranslationPause
        uncached: list[tuple[Segment, str]] = []
        for segment in segments:
            key = translation_cache_key(
                source_text=segment.source_text,
                source_revision=segment.source_revision,
                model=settings.translation_model,
                target_language=settings.target_language,
                prompt=prompt,
                glossary=glossary,
                provider_parameters=provider_parameters,
            )
            cached = self.project.cached_translation(key)
            if cached is not None:
                self.project.save_translation(segment.id, cached, key)
                result.cached += 1
                result.processed += 1
            else:
                uncached.append((segment, key))
        if len(uncached) != len(segments):
            self._report_progress(result, on_progress, "正在恢复已缓存译文")
        if not uncached:
            return

        translated: list[TranslationResult] | None = None
        failure: Exception | None = None
        delays = (2.0, 5.0)
        for attempt in range(3):
            if should_stop and should_stop():
                raise TranslationCancelledError("翻译任务已被用户强制暂停。")
            if attempt and should_pause and should_pause():
                raise _SafeTranslationPause
            try:
                translated = provider.translate(
                    [TranslationItem(segment.id, segment.source_text) for segment, _ in uncached],
                    target_language=settings.target_language,
                    model=settings.translation_model,
                    context=context,
                    glossary=glossary,
                    style_instruction=prompt,
                )
                failure = None
                break
            except ProviderTransientError as exc:
                failure = exc
                if attempt >= 2:
                    break
                reason = "超时" if "超时" in str(exc) else "连接中断"
                stage = f"第 {self._line_range(uncached)} 条{reason}，正在重试 {attempt + 1}/2"
                self._report_progress(result, on_progress, stage)
                self._wait_before_retry(
                    delays[attempt], should_pause=should_pause, should_stop=should_stop
                )
            except ProviderRequestError as exc:
                # Permanent HTTP errors and exhausted local format recovery must
                # not cause another retry storm. Still identify the failed cue.
                raise ProviderRequestError(
                    f"第 {self._line_range(uncached)} 条字幕翻译失败：{exc}",
                    status_code=exc.status_code,
                ) from exc
            except (TranslationResponseError, KeyError) as exc:
                failure = exc
                break

        if translated is not None:
            by_id: dict[str, TranslationResult] = {
                item.segment_id: item for item in translated
            }
            for segment, key in uncached:
                self.project.save_translation(
                    segment.id, by_id[segment.id].translated_text, key
                )
            result.completed += len(uncached)
            result.processed += len(uncached)
            self._report_progress(result, on_progress, "正在翻译字幕")
            return

        if len(uncached) == 1:
            line_number = uncached[0][0].order_key + 1
            raise ProviderRequestError(
                f"第 {line_number} 条字幕多次尝试后仍然失败：{failure}"
            ) from failure
        if should_pause and should_pause():
            raise _SafeTranslationPause
        middle = len(uncached) // 2
        self._report_progress(
            result,
            on_progress,
            f"第 {self._line_range(uncached)} 条请求失败，正在拆分小批次",
        )
        for part in (uncached[:middle], uncached[middle:]):
            self._translate_batch_with_split(
                provider,
                [item[0] for item in part],
                settings=settings,
                prompt=prompt,
                context=context,
                glossary=glossary,
                provider_parameters=provider_parameters,
                result=result,
                on_progress=on_progress,
                should_pause=should_pause,
                should_stop=should_stop,
            )

    def _report_progress(
        self,
        result: TranslationRunResult,
        callback: Callable[[int, int, str], None] | None,
        stage: str,
    ) -> None:
        self.project.update_task_payload(
            result.task_id,
            completed_items=result.processed,
            current_stage=stage,
        )
        if callback:
            callback(result.processed, result.total, stage)

    @staticmethod
    def _line_range(values: list[tuple[Segment, str]]) -> str:
        numbers = [segment.order_key + 1 for segment, _ in values]
        return str(numbers[0]) if len(numbers) == 1 else f"{numbers[0]}–{numbers[-1]}"

    @staticmethod
    def _wait_before_retry(
        seconds: float,
        *,
        should_pause: Callable[[], bool] | None,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if should_stop and should_stop():
                raise TranslationCancelledError("翻译任务已被用户强制暂停。")
            if should_pause and should_pause():
                raise _SafeTranslationPause
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
