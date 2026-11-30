import json

import httpx
import pytest

from voice_subtitle_translator.domain import ProjectSettings, Segment
from voice_subtitle_translator.pipeline import PipelineCoordinator
from voice_subtitle_translator.project import Project
from voice_subtitle_translator.providers.openai_compatible import (
    OpenAICompatibleProvider,
    ProviderConfig,
    ProviderRequestError,
)


def test_failed_local_format_keeps_prior_translations_and_restarts_at_failed_cue(tmp_path):
    path = tmp_path / "resume.vstproj"
    model = "asmr-qwen3.5-9b-zh-cn-gguf-v0.2-q6_k"
    with Project.create(path, ProjectSettings(
        translation_enabled=True, translation_provider="local-gguf", translation_model=model,
    )) as project:
        project.add_segments([
            Segment(order_key=i, start_ms=i * 1000, end_ms=(i + 1) * 1000,
                    source_text="おはようございます。") for i in range(3)
        ])
        rows = project.list_segments()
        project.save_translation(rows[0].id, "已确认译文一", "cache-one")
        project.save_translation(rows[1].id, "已确认译文二", "cache-two")
        timeline = [(s.id, s.start_ms, s.end_ms, s.source_text) for s in rows]

    requests = []
    valid_output = False

    def handler(request):
        requests.append(json.loads(request.content))
        raw = (json.dumps([{"ids": [1], "text": "早上好。"}])
               if valid_output else "invalid response must not be shown")
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": raw}}],
        })

    provider = OpenAICompatibleProvider(ProviderConfig(id="local-gguf"), client=httpx.Client(
        base_url="http://127.0.0.1:8080/v1", transport=httpx.MockTransport(handler),
    ))
    try:
        with Project.open(path) as project:
            with pytest.raises(ProviderRequestError, match="第 3 条字幕翻译失败"):
                PipelineCoordinator(project).translate_pending(provider)
            assert len(requests) == 3  # No second outer format-retry loop.
            assert sum(s.has_valid_translation for s in project.list_segments()) == 2
        valid_output = True
        with Project.open(path) as project:
            result = PipelineCoordinator(project).translate_pending(provider)
            rows = project.list_segments()
            assert result.processed == 3
            assert len(requests) == 4
            assert [s.translated_text for s in rows] == ["已确认译文一", "已确认译文二", "早上好。"]
            assert [(s.id, s.start_ms, s.end_ms, s.source_text) for s in rows] == timeline
    finally:
        provider.close()
