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
    ProviderTransientError,
)

MODEL = "ASMR-Qwen3.5-9B-zh-cn-gguf-v0.2-Q6_K"
BASE_URL = "http://127.0.0.1:8080/v1"


def _translation(text: str = "欢迎回来。", *, ids: list | None = None) -> str:
    return json.dumps(
        [{"ids": [1] if ids is None else ids, "text": text, "start": 0, "end": 1}],
        ensure_ascii=False,
    )


def _response(
    raw: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int | None = None,
) -> httpx.Response:
    payload: dict = {
        "choices": [{"message": {"content": raw}, "finish_reason": finish_reason}],
    }
    if prompt_tokens is not None:
        payload["usage"] = {"prompt_tokens": prompt_tokens}
    return httpx.Response(200, json=payload)


@contextmanager
def _provider(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Iterator[OpenAICompatibleProvider]:
    with httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler)) as client:
        yield OpenAICompatibleProvider(
            ProviderConfig(id="local-gguf", base_url=BASE_URL), client=client
        )


@pytest.mark.parametrize(
    ("source", "expected"),
    [("...", "..."), ("んんっ、んっ、ん", "嗯嗯、嗯、嗯")],
)
def test_asmr_nonverbal_subtitles_do_not_invoke_http(
    source: str, expected: str
) -> None:
    def no_http(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Nonverbal cue unexpectedly requested {request.url.path}")

    with _provider(no_http) as provider:
        results = provider.translate(
            [TranslationItem("cue-108", source)], target_language="zh-Hans", model=MODEL
        )

    assert results == [TranslationResult("cue-108", expected)]


def test_asmr_truncated_but_valid_json_is_retried_with_bounded_growth() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) < 3:
            # A complete-looking object is not trustworthy when the server says
            # generation was truncated, so it must not be cached as a success.
            return _response(_translation("不可接受的截断候选"), finish_reason="length")
        return _response(_translation())

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("real-project-segment", "おかえりなさい。")],
            target_language="zh-Hans",
            model=MODEL,
            style_instruction="自然口语，不增加台词",
            context="角色是成年店员",
            glossary=[("店員", "店员")],
        )

    assert results == [TranslationResult("real-project-segment", "欢迎回来。")]
    assert [body["max_tokens"] for body in requests] == [256, 512, 1024]
    for body in requests:
        prompt = body["messages"][0]["content"]
        assert "自然口语，不增加台词" in prompt
        assert "角色是成年店员" in prompt
        assert "店員" in prompt and "店员" in prompt
        assert '"id": 1' in prompt
        assert "real-project-segment" not in prompt
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["minItems"] == schema["maxItems"] == 1


def test_asmr_invalid_json_recovers_on_second_request() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response("[{" if calls == 1 else _translation())

    with _provider(handler) as provider:
        results = provider.translate(
            [TranslationItem("source-id", "おかえり。")],
            target_language="zh-Hans",
            model=MODEL,
        )

    assert calls == 2
    assert results == [TranslationResult("source-id", "欢迎回来。")]


@pytest.mark.parametrize(
    "raw",
    [
        "```json\n" + _translation() + "\n```",
        "<think>只考虑内部格式</think>\n" + _translation(),
    ],
)
def test_asmr_accepts_fenced_json_and_optional_thinking_prefix(raw: str) -> None:
    with _provider(lambda request: _response(raw)) as provider:
        results = provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )
    assert results == [TranslationResult("a", "欢迎回来。")]


@pytest.mark.parametrize(
    "raw",
    [
        "not valid JSON PRIVATE-RESPONSE-BODY",
        _translation("PRIVATE-RESPONSE-BODY", ids=[1, 2]),
        _translation("PRIVATE-RESPONSE-BODY", ids=[2]),
        _translation("PRIVATE-RESPONSE-BODY", ids=[True]),
        _translation(""),
        _translation(" \n\t"),
        "[]",
        json.dumps([
            {"ids": [1], "text": "PRIVATE-RESPONSE-BODY"},
            {"ids": [1], "text": "extra"},
        ]),
        json.dumps({"ids": [1], "text": "PRIVATE-RESPONSE-BODY"}),
    ],
)
def test_asmr_invalid_single_subtitle_responses_stop_after_three_safe_attempts(
    raw: str,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response(raw)

    with _provider(handler) as provider, pytest.raises(ProviderRequestError) as failure:
        provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 3
    assert type(failure.value) is ProviderRequestError
    assert "3 次" in str(failure.value)
    assert "拒绝合并" in str(failure.value)
    assert "PRIVATE-RESPONSE-BODY" not in str(failure.value)


def test_asmr_context_usage_limits_the_recovery_budget() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return _response("[{", finish_reason="length", prompt_tokens=1700)
        return _response(_translation())

    with _provider(handler) as provider:
        provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )

    assert len(requests) == 2
    assert requests[1]["max_tokens"] > 0
    assert requests[1]["max_tokens"] + 1700 + 128 <= 2048


def test_asmr_context_exhaustion_stops_without_an_unbounded_retry() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _response("[{", finish_reason="length", prompt_tokens=1900)

    with _provider(handler) as provider, pytest.raises(
        ProviderRequestError, match="上下文.*不足"
    ):
        provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 503])
def test_asmr_http_failures_are_not_retried_as_response_format_errors(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": {"message": "request failed"}})

    with _provider(handler) as provider, pytest.raises(ProviderRequestError) as failure:
        provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 1
    assert failure.value.status_code == status
    if status < 408:
        assert type(failure.value) is ProviderRequestError


def test_asmr_transport_timeout_is_not_swallowed_by_format_recovery() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout", request=request)

    with _provider(handler) as provider, pytest.raises(ProviderTransientError):
        provider.translate(
            [TranslationItem("a", "おかえり。")], target_language="zh-Hans", model=MODEL
        )

    assert calls == 1


def test_asmr_multiple_input_cues_remain_separate_and_keep_original_ids() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        prompt = body["messages"][0]["content"]
        source = json.loads(prompt.rsplit("逐字稿：\n", 1)[1])
        assert len(source) == 1
        assert source[0]["id"] == 1
        return _response(_translation("译文" + str(len(requests))))

    with _provider(handler) as provider:
        results = provider.translate(
            [
                TranslationItem("first-stable-id", "おはよう。"),
                TranslationItem("nonverbal-stable-id", "..."),
                TranslationItem("second-stable-id", "おかえり。"),
            ],
            target_language="zh-Hans",
            model=MODEL,
        )

    assert len(requests) == 2
    assert results == [
        TranslationResult("first-stable-id", "译文1"),
        TranslationResult("nonverbal-stable-id", "..."),
        TranslationResult("second-stable-id", "译文2"),
    ]
