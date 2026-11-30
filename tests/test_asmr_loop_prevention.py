from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import httpx
import pytest

from voice_subtitle_translator.domain import TranslationItem, TranslationResult
from voice_subtitle_translator.providers.openai_compatible import (
    OpenAICompatibleProvider,
    ProviderConfig,
    ProviderRequestError,
)
from voice_subtitle_translator.providers.output_quality import translation_text_limit

MODEL = "ASMR-Qwen3.5-9B-zh-cn-gguf-v0.2-Q6_K"
BASE_URL = "http://127.0.0.1:8080/v1"


def _response(text: object, *, ids: object = None, finish_reason: str = "stop") -> httpx.Response:
    row = {"ids": [1] if ids is None else ids, "text": text, "start": 0, "end": 1}
    return httpx.Response(
        200,
        json={
            "choices": [{
                "message": {"content": json.dumps([row], ensure_ascii=False)},
                "finish_reason": finish_reason,
            }],
        },
    )


@contextmanager
def _provider(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Iterator[OpenAICompatibleProvider]:
    with httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler)) as client:
        yield OpenAICompatibleProvider(
            ProviderConfig(id="local-gguf", base_url=BASE_URL), client=client
        )


@pytest.mark.parametrize(
    "source",
    ["うん、わかった。", "ん？どうしたの？", "いや、待って。", "あっ、ありがとう。"],
)
def test_real_japanese_words_are_never_sent_through_nonverbal_bypass(source: str) -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        source_rows = json.loads(body["messages"][0]["content"].rsplit("逐字稿：\n", 1)[1])
        assert source_rows == [{"id": 1, "text": source, "start": 0, "end": 1}]
        return _response("好的。")

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("original-stable-id", source)],
            target_language="zh-Hans",
            model=MODEL,
        )

    assert len(requests) == 1
    assert results == [TranslationResult("original-stable-id", "好的。")]


@pytest.mark.parametrize("failure_kind", ["loop", "at-character-limit", "past-character-limit"])
def test_complete_json_with_a_loop_or_saturated_text_is_retried_not_trimmed(
    failure_kind: str,
) -> None:
    source = "待って"
    limit = translation_text_limit(source)
    candidates = {
        # Below the character limit: the independent repetition check must run.
        "loop": "等一下" * 10,
        "at-character-limit": "".join(chr(0x4E00 + index) for index in range(limit)),
        "past-character-limit": "".join(chr(0x4E00 + index) for index in range(limit + 1)),
    }
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _response(candidates[failure_kind] if len(requests) == 1 else "等一下。")

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("cue-507", source)], target_language="zh-Hans", model=MODEL
        )

    assert len(requests) == 2
    assert results == [TranslationResult("cue-507", "等一下。")]
    assert [body["temperature"] for body in requests] == [0.1, 0.6]
    assert [body["presence_penalty"] for body in requests] == [0.0, 0.6]


def test_three_generation_loops_stop_without_clipping_or_leaking_raw_text() -> None:
    requests: list[dict] = []
    rejected_text = "不要重复这句话" * 6

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _response(rejected_text)

    with _provider(handler) as provider, pytest.raises(ProviderRequestError) as failure:
        provider.translate(
            [TranslationItem("stable-project-cue-507", "待って")],
            target_language="zh-Hans",
            model=MODEL,
            context="角色是成年店员",
            glossary=[("店員", "店员")],
            style_instruction="自然口语，保留原有重复，不增加台词",
        )

    assert len(requests) == 3
    assert "3 次" in str(failure.value)
    assert "此前已完成译文保留" in str(failure.value)
    assert rejected_text not in str(failure.value)
    assert [body["temperature"] for body in requests] == [0.1, 0.6, 0.6]
    assert [body["presence_penalty"] for body in requests] == [0.0, 0.6, 1.0]
    assert [body["max_tokens"] for body in requests] == [256, 512, 1024]
    for attempt, body in enumerate(requests):
        assert body["repeat_penalty"] == 1.1
        assert body["repeat_last_n"] == 512
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["response_format"]["json_schema"]["strict"] is True
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["items"]["properties"]["text"]["maxLength"] == 48
        prompt = body["messages"][0]["content"]
        assert "自然口语，保留原有重复，不增加台词" in prompt
        assert "角色是成年店员" in prompt
        assert "店員" in prompt and "店员" in prompt
        assert '"id": 1' in prompt
        assert "stable-project-cue-507" not in prompt
        assert ("重试要求" in prompt) is (attempt > 0)


@pytest.mark.parametrize(
    ("source", "translated"),
    [
        ("だめ、だめ！", "不行、不行！"),
        ("だめ" * 10, "不行" * 10),
        ("待って" * 10, "等一下" * 10),
    ],
)
def test_source_repetition_is_preserved_without_a_recovery_request(
    source: str, translated: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response(translated)

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("repeated-dialogue", source)],
            target_language="zh-Hans",
            model=MODEL,
        )

    assert calls == 1
    assert results == [TranslationResult("repeated-dialogue", translated)]


def test_each_cue_has_its_own_character_budget_and_stable_id() -> None:
    sources = ["待って", "これは字幕ごとの上限が独立していることを確認するための台詞です。"]
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return _response("等一下。" if len(requests) == 1 else "这是一句用于检查的台词。")

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem(f"real-cue-{index}", source) for index, source in enumerate(sources)],
            target_language="zh-Hans",
            model=MODEL,
        )

    assert len(requests) == 2
    assert results == [
        TranslationResult("real-cue-0", "等一下。"),
        TranslationResult("real-cue-1", "这是一句用于检查的台词。"),
    ]
    for source, body in zip(sources, requests, strict=True):
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["items"]["properties"]["text"]["maxLength"] == translation_text_limit(source)
        assert schema["items"]["properties"]["ids"]["items"]["const"] == 1
        assert body["temperature"] == 0.1
        assert body["presence_penalty"] == 0.0


def test_recovery_logging_contains_budgets_but_not_subtitle_or_response_text(caplog) -> None:
    source = "PRIVATE_SOURCE_CONTENT"
    rejected = "PRIVATE_RESPONSE_CONTENT" * 20
    with _provider(lambda request: _response(rejected)) as provider:
        with pytest.raises(ProviderRequestError):
            provider.translate(
                [TranslationItem("private-cue", source)], target_language="zh-Hans", model=MODEL,
            )
    assert "attempt=1/3" in caplog.text
    assert "source_chars=" in caplog.text
    assert source not in caplog.text
    assert "PRIVATE_RESPONSE_CONTENT" not in caplog.text


@pytest.mark.parametrize("bad_ids", [[2], [1, 2], [True], []])
def test_loop_recovery_does_not_relax_id_validation(bad_ids: list) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response("等一下" * 10) if calls == 1 else _response("等一下。", ids=bad_ids)

    with _provider(handler) as provider, pytest.raises(ProviderRequestError, match="ID 不符"):
        provider.translate(
            [TranslationItem("real-id", "待って")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 3


@pytest.mark.parametrize("bad_text", ["", " \t\n", None, 1])
def test_loop_recovery_does_not_accept_empty_or_non_string_text(bad_text: object) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response("等一下" * 10) if calls == 1 else _response(bad_text)

    with _provider(handler) as provider, pytest.raises(ProviderRequestError, match="译文为空"):
        provider.translate(
            [TranslationItem("real-id", "待って")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 3


def test_complete_json_after_a_loop_is_still_rejected_when_finish_reason_is_length() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _response("等一下" * 10)
        if calls == 2:
            return _response("不可接受的截断候选", finish_reason="length")
        return _response("等一下。")

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("original-id", "待って")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 3
    assert results == [TranslationResult("original-id", "等一下。")]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_permanent_http_error_during_loop_recovery_stops_immediately(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _response("等一下" * 10)
        return httpx.Response(status, json={"error": {"message": "request failed"}})

    with _provider(handler) as provider, pytest.raises(ProviderRequestError) as failure:
        provider.translate(
            [TranslationItem("original-id", "待って")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 2
    assert type(failure.value) is ProviderRequestError
    assert failure.value.status_code == status
