from __future__ import annotations

from pathlib import Path

import pytest

from voice_subtitle_translator.domain import (
    ProjectSettings,
    ProviderCapabilities,
    Segment,
    TranslationItem,
    TranslationResult,
)
from voice_subtitle_translator.pipeline import PipelineCoordinator
from voice_subtitle_translator.project import Project
from voice_subtitle_translator.providers.common import (
    TranslationResponseError,
    parse_translation_response,
)
from voice_subtitle_translator.providers.openai_compatible import (
    ProviderRequestError,
    ProviderTransientError,
)


class FakeProvider:
    id = "fake"
    capabilities = ProviderCapabilities(structured_output=True)

    def __init__(self) -> None:
        self.calls = 0
        self.call_sizes: list[int] = []

    def translate(self, items: list[TranslationItem], **kwargs) -> list[TranslationResult]:
        self.calls += 1
        self.call_sizes.append(len(items))
        return [TranslationResult(item.segment_id, "译：" + item.source_text) for item in items]

    def close(self) -> None:
        pass


def test_response_validation_rejects_duplicate_missing_and_unknown_ids() -> None:
    with pytest.raises(TranslationResponseError, match="重复"):
        parse_translation_response(
            '{"translations":[{"id":"a","text":"1"},{"id":"a","text":"2"}]}',
            ["a"],
        )
    with pytest.raises(TranslationResponseError, match="缺少"):
        parse_translation_response('{"translations":[]}', ["a"])
    with pytest.raises(TranslationResponseError, match="未知"):
        parse_translation_response('{"translations":[{"id":"b","text":"1"}]}', ["a"])


def test_switch_off_stops_new_batches_but_keeps_completed_results(tmp_path: Path) -> None:
    settings = ProjectSettings(
        translation_enabled=True,
        translation_model="fake-model",
    )
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(3)
            ]
        )
        coordinator = PipelineCoordinator(project)
        result = coordinator.translate_pending(
            FakeProvider(),
            batch_size=1,
            on_batch_complete=lambda done, total: coordinator.set_translation_enabled(False)
            if done == 1
            else None,
        )
        segments = project.list_segments()
        assert result.stopped_by_switch
        assert segments[0].has_valid_translation
        assert not segments[1].has_valid_translation
        assert segments[0].translated_text == "译：0"


def test_reenable_translates_only_invalid_or_missing(tmp_path: Path) -> None:
    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = FakeProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        first = Segment(order_key=0, start_ms=0, end_ms=1000, source_text="a")
        second = Segment(order_key=1, start_ms=1000, end_ms=2000, source_text="b")
        project.add_segments([first, second])
        project.save_translation(first.id, "已有")
        result = PipelineCoordinator(project).translate_pending(provider)
        assert result.completed == 1
        assert project.get_segment(first.id).translated_text == "已有"


def test_translation_uses_five_item_batches_and_reports_item_progress(tmp_path: Path) -> None:
    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = FakeProvider()
    progress: list[tuple[int, int, str]] = []
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(12)
            ]
        )
        result = PipelineCoordinator(project).translate_pending(
            provider,
            on_progress=lambda done, total, stage: progress.append((done, total, stage)),
            source_fingerprint="source",
            translation_fingerprint="config",
        )
        task = project.task(result.task_id)

    assert provider.call_sizes == [5, 5, 2]
    assert result.processed == result.total == 12
    assert progress[-1][:2] == (12, 12)
    assert task["payload"]["completed_items"] == 12
    assert task["payload"]["source_fingerprint"] == "source"
    assert task["payload"]["translation_fingerprint"] == "config"


def test_translation_never_sends_more_than_five_items(tmp_path: Path) -> None:
    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = FakeProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(11)
            ]
        )
        PipelineCoordinator(project).translate_pending(provider, batch_size=20)

    assert provider.call_sizes == [5, 5, 1]


def test_local_gguf_saves_each_plain_text_result_as_its_own_batch(tmp_path: Path) -> None:
    settings = ProjectSettings(translation_enabled=True, translation_model="Sakura-14B")
    provider = FakeProvider()
    provider.id = "local-gguf"
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(3)
            ]
        )
        result = PipelineCoordinator(project).translate_pending(provider)

    assert provider.call_sizes == [1, 1, 1]
    assert result.processed == 3


def test_transient_failures_retry_twice_then_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FlakyProvider(FakeProvider):
        def translate(
            self, items: list[TranslationItem], **kwargs
        ) -> list[TranslationResult]:
            self.calls += 1
            self.call_sizes.append(len(items))
            if self.calls <= 3:
                raise ProviderTransientError("接口请求超时（120 秒）。")
            return [
                TranslationResult(item.segment_id, "译：" + item.source_text)
                for item in items
            ]

    monkeypatch.setattr(
        PipelineCoordinator,
        "_wait_before_retry",
        staticmethod(lambda *_args, **_kwargs: None),
    )
    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = FlakyProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(5)
            ]
        )
        result = PipelineCoordinator(project).translate_pending(provider)

    assert provider.call_sizes == [5, 5, 5, 2, 3]
    assert result.processed == 5


def test_permanent_provider_error_is_not_retried(tmp_path: Path) -> None:
    class RejectedProvider(FakeProvider):
        def translate(self, items: list[TranslationItem], **kwargs) -> list[TranslationResult]:
            self.calls += 1
            raise ProviderRequestError("接口请求失败（HTTP 401）。", status_code=401)

    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = RejectedProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segment(Segment(start_ms=0, end_ms=1000, source_text="a"))
        with pytest.raises(ProviderRequestError, match="401"):
            PipelineCoordinator(project).translate_pending(provider)
    assert provider.calls == 1


def test_safe_pause_finishes_current_batch_and_keeps_remaining(tmp_path: Path) -> None:
    pause_requested = False

    class PausingProvider(FakeProvider):
        def translate(self, items: list[TranslationItem], **kwargs) -> list[TranslationResult]:
            nonlocal pause_requested
            result = super().translate(items, **kwargs)
            pause_requested = True
            return result

    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = PausingProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(6)
            ]
        )
        result = PipelineCoordinator(project).translate_pending(
            provider, should_pause=lambda: pause_requested
        )
        translated = [item.has_valid_translation for item in project.list_segments()]

    assert provider.call_sizes == [5]
    assert result.safely_paused
    assert result.pause_requested
    assert result.processed == 5
    assert translated == [True, True, True, True, True, False]


def test_safe_pause_stops_between_recursively_split_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pause_requested = False

    class SplitThenPauseProvider(FakeProvider):
        def translate(
            self, items: list[TranslationItem], **kwargs
        ) -> list[TranslationResult]:
            nonlocal pause_requested
            self.calls += 1
            self.call_sizes.append(len(items))
            if self.calls <= 3:
                raise ProviderTransientError("接口请求超时（120 秒）。")
            pause_requested = True
            return [
                TranslationResult(item.segment_id, "译：" + item.source_text)
                for item in items
            ]

    monkeypatch.setattr(
        PipelineCoordinator,
        "_wait_before_retry",
        staticmethod(lambda *_args, **_kwargs: None),
    )
    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    provider = SplitThenPauseProvider()
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segments(
            [
                Segment(
                    order_key=index,
                    start_ms=index * 1000,
                    end_ms=(index + 1) * 1000,
                    source_text=str(index),
                )
                for index in range(5)
            ]
        )
        result = PipelineCoordinator(project).translate_pending(
            provider, should_pause=lambda: pause_requested
        )

    assert provider.call_sizes == [5, 5, 5, 2]
    assert result.safely_paused
    assert result.processed == 2


def test_pause_requested_during_last_batch_completes_task(tmp_path: Path) -> None:
    pause_requested = False

    class PausingProvider(FakeProvider):
        def translate(self, items: list[TranslationItem], **kwargs) -> list[TranslationResult]:
            nonlocal pause_requested
            result = super().translate(items, **kwargs)
            pause_requested = True
            return result

    settings = ProjectSettings(translation_enabled=True, translation_model="fake")
    with Project.create(tmp_path / "demo.vstproj", settings) as project:
        project.add_segment(Segment(start_ms=0, end_ms=1000, source_text="a"))
        result = PipelineCoordinator(project).translate_pending(
            PausingProvider(), should_pause=lambda: pause_requested
        )
        task = project.task(result.task_id)

    assert result.pause_requested
    assert not result.safely_paused
    assert task["status"] == "completed"
